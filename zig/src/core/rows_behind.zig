//! TENSORFOLD_ROWS_ASYNC=1: an evicted state written behind, so the streams decoding meanwhile never wait on the disk.
//! Between rounds the engine copies its image out a block or a 16 MiB piece at a time (rows_write_sync's units), at
//! most `per_turn` bytes a turn and the store's staging permit ahead of a writer thread that packs, seals and writes
//! them; the state's memory goes back once its last piece is copied out, however long the writing then takes. A state
//! is published, as every write is, only once its file is whole: a lookup never finds a half-written one.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const image = @import("rows_image.zig");
const chain = @import("rows_chain.zig");
const file = @import("rows_file.zig");
const sync = @import("rows_write_sync.zig");
const io = @import("rows_io.zig");
const seal = @import("rows_seal.zig");
const rows_store = @import("rows_store.zig");
const Rows = rows_store.Rows;
const park = @import("rows_park.zig");
const Span = @import("cache_modes.zig").Span;

/// Pieces copied out and not yet written, at most (their bytes bounded by the staging permit too).
pub const depth = 1024;

/// Bytes the engine copies out in one turn at most, so a turn between rounds stays short.
pub const per_turn: u64 = 64 << 20;

/// TENSORFOLD_ROWS_ASYNC=1 (exactly 1; unset, empty and 0 are off; the environment check refuses anything else).
pub fn fromEnv() bool {
    const v = @import("sys").c.getenv("TENSORFOLD_ROWS_ASYNC") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// A state handed over: the evicted entry (its tokens, position and snapshot) and what gives its memory back.
pub const Handoff = struct {
    entry: *pc.Entry,
    release: Release,
    pages: []const u32 = &.{}, // the pool pages it holds until its release (a page store's), freed then if no one else holds them
    park: ?u64 = null, // a parked stream's record (rows_park.zig), by its serial
};

/// Called once, on the engine thread, when nothing reads the state any more: its last piece copied out, or the write
/// given up. The entry and everything it names belong to the callee from then on.
pub const Release = struct { ctx: *anyopaque, call: *const fn (ctx: *anyopaque, e: *pc.Entry) void };

const Kind = enum { block, piece, state, abort };

/// One unit for the writer: a whole block file, a piece of a state's own file, its end, or a state given up.
const Op = struct {
    kind: Kind,
    name: chain.Name,
    bytes: []u8 = &.{}, // io.allocator's, freed by the engine once reaped
    trailer: file.Trailer = undefined,
    meta: []const []const u8 = &.{},
    written: u64 = 0,
    failure: ?anyerror = null,
};

/// The writer thread and the ring of ops between it and the engine (one producer, one consumer).
const Pipe = struct {
    ops: [depth]Op = undefined,
    pushed: std.atomic.Value(u32) = .init(0),
    done: std.atomic.Value(u32) = .init(0),
    reaped: u32 = 0, // the engine's alone
    stopped: std.atomic.Value(bool) = .init(false),
    staged: u64 = 0, // the engine's alone: bytes copied out and not yet reaped
    limit: u64, // bytes copied out ahead of the writer at most: the store's staging permit
    dir: [:0]u8,
    key: ?seal.Key,
    compress: bool,
    file_io: file.IO,
    state: ?file.Writer = null, // the thread's alone: the state file being written
    poisoned: bool = false, // the thread's alone: an op of this state failed, so its file is never finished
    thread: std.Thread = undefined,

    fn room(p: *const Pipe) bool {
        return p.pushed.load(.monotonic) - p.reaped < depth and p.staged < p.limit;
    }

    fn push(p: *Pipe, op: Op) void {
        const n = p.pushed.load(.monotonic);
        std.debug.assert(n - p.reaped < depth);
        p.ops[n % depth] = op;
        p.staged += op.bytes.len;
        p.pushed.store(n + 1, .release);
    }

    /// The oldest op the thread finished, not yet reaped.
    fn finished(p: *Pipe) ?*Op {
        if (p.reaped == p.done.load(.acquire)) return null;
        return &p.ops[p.reaped % depth];
    }

    fn run(p: *Pipe) void {
        while (true) {
            const n = p.done.load(.monotonic);
            if (n == p.pushed.load(.acquire)) {
                if (p.stopped.load(.acquire)) break;
                io.nap();
                continue;
            }
            const op = &p.ops[n % depth];
            const ends = op.kind == .state or op.kind == .abort;
            if (p.poisoned) op.failure = error.Cancelled else p.write(op) catch |err| {
                op.failure = err;
                p.poisoned = true;
            };
            if (op.failure != null or ends) if (p.state) |*w| {
                if (op.failure != null or op.kind == .abort) w.abort();
                p.state = null;
            };
            if (ends) p.poisoned = false; // the next op is the next state's
            p.done.store(n + 1, .release);
        }
        if (p.state) |*w| w.abort();
    }

    fn write(p: *Pipe, op: *Op) !void {
        switch (op.kind) {
            .block => {
                var w = try file.Writer.open(p.dir, &chain.hex(op.name), ".blk", p.key);
                errdefer w.abort();
                w.io = p.file_io;
                if (p.compress) try w.compress();
                try w.append(op.bytes);
                op.written = try w.finish(op.trailer, &.{}, false);
            },
            .piece => try (try p.stateWriter(op.name)).append(op.bytes),
            .state => op.written = try (try p.stateWriter(op.name)).finish(op.trailer, op.meta, true),
            .abort => {},
        }
    }

    /// The state file being written, opened at its first piece.
    fn stateWriter(p: *Pipe, name: chain.Name) !*file.Writer {
        if (p.state == null) {
            p.state = try file.Writer.open(p.dir, &chain.hex(name), ".st", p.key);
            p.state.?.io = p.file_io;
            if (p.compress) try p.state.?.compress(); // a failure poisons the state, which aborts the writer
        }
        return &p.state.?;
    }
};

/// The state being written: its job (rows_write_sync's), what the state file's metadata and the index need once the
/// entry is gone, and how far the copying and the writing got.
const Current = struct {
    job: *sync.Job,
    handoff: Handoff,
    released: bool = false,
    at: u32,
    shared: bool,
    tokens: []u32,
    spans: []Span,
    counts: [3]u32,
    meta: [4][]const u8,
    pushed_end: bool = false, // its state op, or its abort, is in the ring
    out: u32 = 0, // its ops in the ring, not reaped
    failure: ?anyerror = null,
};

pub const Behind = struct {
    waiting: std.ArrayList(Handoff) = .empty,
    current: ?*Current = null,
    pipe: *Pipe,
    ended: u64 = 0, // states that left the writer, written or not, in the order they were handed over

    /// Copied-out bytes not yet written and states not yet released: whether anything waits on the writer.
    pub fn busy(b: *const Behind) bool {
        return b.current != null or b.waiting.items.len > 0;
    }

    /// Whether a handed state still holds its memory: not all of it copied out yet.
    pub fn holds(b: *const Behind) bool {
        return b.waiting.items.len > 0 or (if (b.current) |c| !c.released else false);
    }

    /// The pool pages the handed states hold that nobody else does: free once they are copied out.
    pub fn coming(b: *const Behind, pages: pc.Pages) usize {
        var n: usize = 0;
        if (b.current) |c| if (!c.released) {
            n += alone(c.handoff.pages, pages);
        };
        for (b.waiting.items) |h| n += alone(h.pages, pages);
        return n;
    }

    fn alone(ids: []const u32, pages: pc.Pages) usize {
        var n: usize = 0;
        for (ids) |id| n += @intFromBool(pages.vtable.holders(pages.ptr, id) == 1);
        return n;
    }
};

/// The writer for `r`'s evictions, its thread started.
pub fn open(r: *Rows) !void {
    std.debug.assert(r.behind == null);
    const b = try r.gpa.create(Behind);
    errdefer r.gpa.destroy(b);
    const p = try r.gpa.create(Pipe);
    errdefer r.gpa.destroy(p);
    p.* = .{ .dir = try r.gpa.dupeSentinel(u8, r.dir, 0), .limit = @max(r.staging_bytes, per_turn), .key = r.key, .compress = r.compress, .file_io = r.file_io };
    errdefer r.gpa.free(p.dir);
    p.thread = try std.Thread.spawn(.{}, Pipe.run, .{p});
    b.* = .{ .pipe = p };
    r.behind = b;
}

/// `h` waits its turn; from now on its state is the writer's until its release.
pub fn hand(r: *Rows, h: Handoff) void {
    const b = r.behind.?;
    if (h.park == null and !@import("rows_write.zig").worth(r, h.entry)) return h.release.call(h.release.ctx, h.entry); // as an inline write
    b.waiting.append(r.gpa, h) catch {
        r.counts.skipped += 1;
        pc.note("imprint: {d} evicted tokens stay unwritten (OutOfMemory)", .{h.entry.at});
        h.release.call(h.release.ctx, h.entry);
    };
}

/// The engine's turn between rounds: finished writes published, then pieces copied out while the writer has room.
/// Whether it did anything.
pub fn pump(r: *Rows) bool {
    const b = r.behind orelse return false;
    var did = reap(r, b);
    const before = b.pipe.staged;
    while (b.pipe.room() and b.pipe.staged - before < per_turn) {
        const c = b.current orelse {
            if (b.waiting.items.len == 0) break;
            begin(r, b, b.waiting.orderedRemove(0));
            did = true;
            continue;
        };
        if (c.pushed_end) break;
        if (c.failure == null) produce(r, b, c) else end(b, c); // the rest is not written: the writer drops its file
        did = true;
    }
    return did;
}

/// Every state that `prompt` would read back once written, written now: a lookup waits for it rather than prefill
/// what the disk is about to hold. Whether it waited.
pub fn settle(r: *Rows, prompt: []const u32) bool {
    const b = r.behind orelse return false;
    var last: ?u64 = null; // the order of the last state it extends: those before it go first
    if (b.current) |c| if (extends(prompt, c.tokens)) {
        last = b.ended;
    };
    const first = b.ended + @intFromBool(b.current != null);
    for (b.waiting.items, first..) |h, k| if (extends(prompt, h.entry.tokens)) {
        last = k;
    };
    const target = last orelse return false;
    const t0 = io.nowNs();
    while (b.ended <= target) if (!pump(r)) io.nap();
    pc.note("imprint: a lookup waited {d:.0} ms for the disk write of a state it reads back", .{@as(f64, @floatFromInt(io.nowNs() - t0)) / 1e6});
    return true;
}

/// Every handed state copied out, its memory back (a read back that needs room waits for it).
pub fn copyOut(r: *Rows) void {
    const b = r.behind orelse return;
    while (b.holds()) if (!pump(r)) io.nap();
}

fn extends(prompt: []const u32, tokens: []const u32) bool {
    return tokens.len <= prompt.len and std.mem.eql(u32, prompt[0..tokens.len], tokens);
}

/// Every state written, or `deadline_ns` (monotonic) passed: the states left are given up and released.
pub fn drain(r: *Rows, deadline_ns: i128) void {
    const b = r.behind orelse return;
    while (b.busy() and io.nowNs() < deadline_ns) {
        if (!pump(r)) io.nap();
    }
    if (b.busy()) pc.note("imprint: the stop's deadline passed with {d} evicted states unwritten", .{b.waiting.items.len + @intFromBool(b.current != null)});
    abort(r);
}

/// Every state given up and released, the writer idle (a store that forgets all, or stops).
pub fn abort(r: *Rows) void {
    const b = r.behind orelse return;
    for (b.waiting.items) |h| h.release.call(h.release.ctx, h.entry);
    b.ended += b.waiting.items.len;
    b.waiting.clearRetainingCapacity();
    while (b.current) |c| {
        if (c.failure == null) c.failure = error.Cancelled;
        if (!c.pushed_end and b.pipe.room()) end(b, c);
        if (!reap(r, b)) io.nap();
    }
}

/// Park record `serial`'s write given up (its stream ended): waiting, it leaves unwritten; under way, the rest of it
/// is not written and the writer drops its file.
pub fn cancelPark(r: *Rows, serial: u64) void {
    const b = r.behind orelse return;
    for (b.waiting.items, 0..) |h, i| if (h.park == serial) {
        _ = b.waiting.orderedRemove(i);
        b.ended += 1;
        h.release.call(h.release.ctx, h.entry);
        return;
    };
    if (b.current) |c| if (c.job.park == serial and c.failure == null) {
        c.failure = error.Cancelled;
    };
}

/// The state's abort in the ring: the writer drops its file; nothing reads the state any more.
fn end(b: *Behind, c: *Current) void {
    b.pipe.push(.{ .kind = .abort, .name = c.job.name });
    c.out += 1;
    c.pushed_end = true;
    release(c);
}

/// The writer stopped and freed (the store closes); every state given up first.
pub fn close(r: *Rows) void {
    const b = r.behind orelse return;
    abort(r);
    b.pipe.stopped.store(true, .release);
    b.pipe.thread.join();
    r.gpa.free(b.pipe.dir);
    if (b.pipe.key) |*k| std.crypto.secureZero(u8, k);
    r.gpa.destroy(b.pipe);
    b.waiting.deinit(r.gpa);
    r.gpa.destroy(b);
    r.behind = null;
}

/// Whether the state being written names the block of stem `n` (collection keeps it meanwhile).
pub fn wanted(r: *const Rows, n: chain.Stem) bool {
    const b = r.behind orelse return false;
    const c = b.current orelse return false;
    for (c.job.wants) |w| if (std.mem.eql(u8, w.name[0..16], &n)) return true;
    return false;
}

/// `h` made the state being written: on disk already, or past budget, cap or floor, it is released unwritten.
fn begin(r: *Rows, b: *Behind, h: Handoff) void {
    const e = h.entry;
    const j = (sync.prepare(r, .{ .entry = e, .starts = &.{}, .park = h.park }) catch |err| return refuse(r, b, h, err)) orelse {
        b.ended += 1;
        h.release.call(h.release.ctx, e); // on disk already
        return;
    };
    sync.admit(r, j) catch |err| {
        sync.discard(r, j, true);
        return refuse(r, b, h, err);
    };
    const c = r.gpa.create(Current) catch |err| {
        sync.discard(r, j, true);
        return refuse(r, b, h, err);
    };
    c.* = .{ .job = j, .handoff = h, .at = e.at, .shared = e.shared, .tokens = &.{}, .spans = &.{}, .counts = undefined, .meta = undefined };
    c.tokens = r.gpa.dupe(u32, e.tokens) catch |err| return failBegin(r, b, c, err);
    c.spans = r.gpa.dupe(Span, e.decode_spans) catch |err| return failBegin(r, b, c, err);
    c.counts = .{ @intCast(c.tokens.len), @intCast(c.spans.len), @intCast(j.starts.len) };
    c.meta = .{ std.mem.sliceAsBytes(&c.counts), std.mem.sliceAsBytes(c.tokens), std.mem.sliceAsBytes(c.spans), std.mem.sliceAsBytes(j.starts) };
    b.current = c;
}

fn failBegin(r: *Rows, b: *Behind, c: *Current, err: anyerror) void {
    const h = c.handoff;
    sync.discard(r, c.job, true);
    r.gpa.free(c.tokens);
    r.gpa.free(c.spans);
    r.gpa.destroy(c);
    refuse(r, b, h, err);
}

fn refuse(r: *Rows, b: *Behind, h: Handoff, err: anyerror) void {
    b.ended += 1;
    if (h.park) |serial| park.failed(r, serial, err);
    r.counts.skipped += 1;
    pc.note("imprint: {d} evicted tokens stay unwritten ({s})", .{ h.entry.at, @errorName(err) });
    h.release.call(h.release.ctx, h.entry);
}

/// The next unit copied out of the state into the ring: a block the disk lacks, a piece of its own file, then its end
/// (the state released first: nothing reads it after its last piece).
fn produce(r: *Rows, b: *Behind, c: *Current) void {
    const op = next(r, c) catch |err| {
        c.failure = err;
        return end(b, c);
    };
    b.pipe.push(op);
    c.out += 1;
    if (op.kind == .state) c.pushed_end = true;
}

fn next(r: *Rows, c: *Current) !Op {
    const j = c.job;
    const e = c.handoff.entry;
    if (r.img.whole) |whole| if (!whole(r.family.ptr, e.saved)) return error.NotWhole;
    while (j.next < j.wants.len and r.blocks.contains(chain.stem(j.wants[j.next].name))) j.next += 1;
    if (j.next < j.wants.len) {
        const w = j.wants[j.next];
        j.next += 1;
        var ranges: std.ArrayList(image.Range) = .empty;
        defer ranges.deinit(r.gpa);
        try image.blockRanges(j.parts, r.keying.block, w.window, w.k, &ranges, r.gpa);
        const bytes = try copied(r, e, ranges.items);
        return .{ .kind = .block, .name = w.name, .bytes = bytes, .trailer = .{ .kind = @backingInt(file.Kind.block), .payload = 0, .payload_hash = 0, .name = w.name, .block = r.keying.block } };
    }
    if (j.own_i < j.own.len) {
        var pieces: std.ArrayList(image.Range) = .empty;
        defer pieces.deinit(r.gpa);
        var n: u64 = 0;
        while (j.own_i < j.own.len and n < sync.piece) {
            const g = j.own[j.own_i];
            const take = @min(g.len - j.own_off, sync.piece - n);
            try pieces.append(r.gpa, .{ .off = g.off + j.own_off, .len = take });
            n += take;
            j.own_off += take;
            if (j.own_off == g.len) {
                j.own_i += 1;
                j.own_off = 0;
            }
        }
        return .{ .kind = .piece, .name = j.name, .bytes = try copied(r, e, pieces.items) };
    }
    release(c);
    return .{ .kind = .state, .name = j.name, .trailer = .{ .kind = @backingInt(file.Kind.state), .payload = 0, .payload_hash = 0, .name = j.name, .at = c.at, .block = r.keying.block, .flags = @intFromBool(c.shared) }, .meta = &c.meta };
}

/// `ranges` of the state's image, copied out into new host memory.
fn copied(r: *Rows, e: *pc.Entry, ranges: []const image.Range) ![]u8 {
    const out = try io.allocator.alloc(u8, @intCast(image.total(ranges)));
    errdefer io.allocator.free(out);
    try r.img.gather(r.family.ptr, e.saved, ranges, out);
    return out;
}

fn release(c: *Current) void {
    if (c.released) return;
    c.released = true;
    c.handoff.release.call(c.handoff.release.ctx, c.handoff.entry);
}

/// Ops the writer finished, oldest first: blocks indexed, the state published at its end; a failure gives it up.
fn reap(r: *Rows, b: *Behind) bool {
    var did = false;
    while (b.pipe.finished()) |op| {
        did = true;
        const c = b.current.?;
        b.pipe.staged -= op.bytes.len;
        if (op.bytes.len > 0) io.allocator.free(op.bytes);
        b.pipe.reaped += 1;
        c.out -= 1;
        if (op.failure) |err| {
            if (c.failure == null) c.failure = err;
        } else switch (op.kind) {
            // a block on disk is indexed even when its state fails: collection deletes it then, as any unnamed block
            .block => {
                r.blocks.put(r.gpa, chain.stem(op.name), .{ .bytes = op.written }) catch |err| {
                    if (c.failure == null) c.failure = err;
                };
                if (c.job.park != null) park.spent(r, op.written) else r.spent(op.written);
                c.job.blocks += 1;
            },
            .state => if (c.failure == null) publish(r, c, op.written) catch |err| {
                c.failure = err;
            },
            .piece, .abort => {},
        }
        if (c.pushed_end and c.out == 0) finish(r, b, c);
    }
    return did;
}

fn publish(r: *Rows, c: *Current, bytes: u64) !void {
    const j = c.job;
    var s: rows_store.State = .{ .name = j.name, .at = c.at, .tokens = c.tokens, .spans = c.spans, .starts = j.starts, .own = bytes, .rows = 0, .used = 0, .shared = c.shared };
    for (j.wants) |w| s.rows += w.bytes;
    if (j.park) |serial| { // its own list: no lookup offers it, no cap evicts it; its blocks pinned as any state's
        try park.published(r, serial, s, j.wants);
        park.spent(r, bytes);
        c.tokens = &.{};
        c.spans = &.{};
        j.starts = &.{};
        return;
    }
    try r.states.append(r.gpa, s);
    r.spent(bytes);
    c.tokens = &.{};
    c.spans = &.{};
    j.starts = &.{};
    r.ref(j.wants, 1);
    r.touch(r.states.items.len - 1);
    r.counts.writes += 1;
    const ms = @as(f64, @floatFromInt(io.nowNs() - j.began)) / 1e6;
    if (!@import("builtin").is_test) std.log.info("imprint: {d} evicted tokens on disk, written behind: {d} new blocks and its own {d} MiB ({d} MiB this state, {d} MiB of rows it shares) in {d:.0} ms", .{ c.at, j.blocks, bytes >> 20, j.bytes >> 20, s.rows >> 20, ms });
}

fn finish(r: *Rows, b: *Behind, c: *Current) void {
    if (c.failure) |err| if (c.job.park) |serial| {
        park.failed(r, serial, err);
        // dropped after its last piece reached the writer: the file may be whole on disk, and no record names it now
        rows_store.unlinkName(r.dir, c.job.name, ".st");
    };
    if (c.failure) |err| if (err != error.Cancelled) {
        r.counts.failed += 1;
        pc.note("imprint: writing {d} evicted tokens failed ({s}); they are not on disk", .{ c.at, @errorName(err) });
    };
    release(c);
    sync.discard(r, c.job, if (c.failure) |err| err == error.Cancelled else true); // a failed write backs the floor off
    r.gpa.free(c.tokens);
    r.gpa.free(c.spans);
    r.gpa.destroy(c);
    b.current = null;
    b.ended += 1;
    r.collect();
}
