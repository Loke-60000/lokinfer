//! Park records (TENSORFOLD_PREEMPT_TURN): a decoding stream's state written behind as any evicted state is, under a
//! name of its own. Its block files are the disk tier's (named by their tokens, written once, shared with every
//! state); the record pins them, no cap evicts it, its bytes count against its own daily allowance, and it is
//! deleted when its stream comes back for good or ends. A record left by a crash fails the startup scan's name check
//! and is deleted there.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const chain = @import("rows_chain.zig");
const rows_store = @import("rows_store.zig");
const behind = @import("rows_behind.zig");
const write = @import("rows_write.zig");
const Rows = rows_store.Rows;
const Name = chain.Name;

/// A record's write: under way, published (its state readable), or given up.
pub const Phase = enum { writing, ready, failed };

/// A record: its write, its state once published, why it failed, and whether its read ahead was asked for.
pub const Record = struct { phase: Phase = .writing, state: ?rows_store.State = null, failure: ?anyerror = null, ahead: bool = false };

/// TENSORFOLD_PREEMPT_DAILY_GIB in bytes; unset is 1 TiB a day, 0 refuses every park.
pub fn dailyFromEnv() u64 {
    const gib = @import("sys").environment.read(u64, "TENSORFOLD_PREEMPT_DAILY_GIB", default_gib) catch default_gib;
    return std.math.mul(u64, gib, 1 << 30) catch std.math.maxInt(u64);
}

pub const default_gib = 1024;

/// The record's state name: never a learned state's (that is the hash of its tokens), so no lookup or scan takes it.
pub fn name(r: *const Rows, serial: u64) Name {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("tensorfold park 1");
    h.update(std.mem.asBytes(&r.keying.identity));
    h.update(std.mem.asBytes(&serial));
    return h.finalResult();
}

/// Whether `bytes` more fit today's park allowance (the day file `parked` under the root, apart from the learning one).
pub fn allowed(r: *const Rows, bytes: u64) bool {
    return r.day("parked").bytes +| bytes <= r.park_daily;
}

/// `bytes` written for a record count against today's park allowance.
pub fn spent(r: *Rows, bytes: u64) void {
    r.addDay("parked", bytes);
}

/// `h` (its entry the stream's state, its release what gives the stream's memory back) written behind as record
/// `serial`; error.RowsSync: the store writes synchronously and parks need the writer thread.
pub fn hand(r: *Rows, serial: u64, h: behind.Handoff) !void {
    if (r.behind == null) return error.RowsSync;
    if (r.parks.contains(serial)) return error.ParkTaken;
    try r.parks.put(r.gpa, serial, .{});
    var x = h;
    x.park = serial;
    behind.hand(r, x);
}

/// Record `serial`'s write, null when there is none.
pub fn phase(r: *const Rows, serial: u64) ?Phase {
    return if (r.parks.get(serial)) |rec| rec.phase else null;
}

/// Why record `serial`'s write was given up (null: it was not).
pub fn failure(r: *const Rows, serial: u64) ?anyerror {
    return if (r.parks.get(serial)) |rec| rec.failure else null;
}

/// The writer published record `serial`: its state readable, its blocks pinned. A record dropped meanwhile goes now.
pub fn published(r: *Rows, serial: u64, s: rows_store.State, wants: []const write.Want) !void {
    r.ref(wants, 1);
    const rec = r.parks.getPtr(serial) orelse {
        var gone = s;
        forget(r, &gone);
        return;
    };
    rec.* = .{ .phase = .ready, .state = s };
}

/// The writer gave record `serial` up (a full disk, the allowance spent, a failed copy, its stream gone).
pub fn failed(r: *Rows, serial: u64, err: anyerror) void {
    const rec = r.parks.getPtr(serial) orelse return;
    if (rec.phase == .writing) rec.* = .{ .phase = .failed, .failure = err };
}

/// Record `serial`'s files read ahead on the I/O thread while its stream waits; false when nothing reads ahead.
/// Asked once a written record: a later ask is false, so a return whose read finished reads it instead of waiting on
/// a read that is already in (the prefetcher names a read it holds whether or not it is still going).
pub fn readAhead(r: *Rows, serial: u64) bool {
    const f = r.fetch orelse return false;
    const rec = r.parks.getPtr(serial) orelse return false;
    const s = if (rec.state) |*x| x else return false;
    if (rec.ahead) return false;
    rec.ahead = true;
    return f.startOf(r, s) != null;
}

/// Whether record `serial`'s read ahead is still going.
pub fn reading(r: *Rows, serial: u64) bool {
    const f = r.fetch orelse return false;
    return f.pending(name(r, serial));
}

/// Record `serial` read into a new kept state of the family (its read ahead used when it is in).
pub fn read(r: *Rows, serial: u64) !pc.Saved {
    const rec = r.parks.getPtr(serial) orelse return error.UnknownPark;
    return switch (rec.phase) {
        .writing => error.Pending,
        .failed => rec.failure orelse error.ParkFailed,
        .ready => {
            const saved = try @import("rows_read.zig").readState(r, &rec.state.?);
            if (r.fetch) |f| f.forget(rec.state.?.name); // its host copy goes now: the prefetcher's reads are few
            rec.ahead = false; // read again, a later return asks again
            return saved;
        },
    };
}

/// Record `serial` gone: an unwritten one given up, a written one deleted with every block no other state names.
pub fn drop(r: *Rows, serial: u64) void {
    var kv = r.parks.fetchRemove(serial) orelse return;
    if (kv.value.phase == .writing) return behind.cancelPark(r, serial);
    if (kv.value.state) |*s| forget(r, s);
}

/// Every record dropped (the store closes).
pub fn dropAll(r: *Rows) void {
    var it = r.parks.iterator();
    while (it.next()) |kv| if (kv.value_ptr.state) |*s| forget(r, s);
    r.parks.deinit(r.gpa);
    r.parks = .empty;
}

fn forget(r: *Rows, s: *rows_store.State) void {
    if (r.fetch) |f| f.forget(s.name);
    write.fence(r);
    rows_store.unlinkName(r.dir, s.name, ".st");
    var wants: std.ArrayList(write.Want) = .empty;
    defer wants.deinit(r.gpa);
    r.wantsOf(r.gpa, s, &wants) catch {};
    r.ref(wants.items, -1);
    Rows.freeState(r.gpa, s);
    r.collect();
}

test {
    _ = @import("rows_park_test.zig");
}
