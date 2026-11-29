//! Park records: written behind under their own name, read back equal, their blocks written once, never a lookup's or
//! the cap's, charged to their own allowance, and gone (file, unpinned blocks, memory) when dropped.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const behind = rows.behind;
const park = rows.park;
const fake = @import("rows_fake.zig");
const Fake = fake.Fake;
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const testing = std.testing;
const gpa = testing.allocator;

fn root(buf: []u8, tag: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "/tmp/tf-park-{s}-{d}", .{ tag, platform.c.getpid() }) catch unreachable;
}

/// A parked stream's state as a family hands it over: its entry and snapshot, released once.
const Handed = struct {
    f: *Fake,
    entry: pc.Entry,
    released: usize = 0,

    fn make(f: *Fake, p: []const u32, at: u32) !*Handed {
        f.prompt = p;
        f.at = at;
        const saved = try f.snapshots().vtable.save(f, null, at);
        const h = try gpa.create(Handed);
        h.* = .{ .f = f, .entry = .{ .tokens = try gpa.dupe(u32, p[0 .. at + 1]), .at = at, .saved = saved, .bytes = 0, .born = at, .used = 0, .last = &.{} } };
        return h;
    }

    fn handoff(h: *Handed) behind.Handoff {
        return .{ .entry = &h.entry, .release = .{ .ctx = h, .call = release } };
    }

    fn release(ctx: *anyopaque, e: *pc.Entry) void {
        const h: *Handed = @ptrCast(@alignCast(ctx));
        h.released += 1;
        h.f.snapshots().vtable.drop(h.f, e.saved);
        gpa.free(e.tokens);
    }
};

fn files(dir: [:0]const u8, ext: []const u8) usize {
    const d = platform.c.opendir(dir) orelse return 0;
    defer _ = platform.c.closedir(d);
    var n: usize = 0;
    while (platform.c.readdir(d)) |ent| n += @intFromBool(std.mem.endsWith(u8, std.mem.sliceTo(&ent.name, 0), ext));
    return n;
}

fn fill(out: []u32) void {
    for (out, 0..) |*t, i| t.* = @intCast(5000 + i * 17 % 3001);
}

/// The writer's pumps until record `serial` is written or given up.
fn settle(r: *rows.Rows, serial: u64) park.Phase {
    while (park.phase(r, serial).? == .writing) if (!behind.pump(r)) @import("rows_io.zig").nap();
    return park.phase(r, serial).?;
}

fn open(f: *Fake, dir: []const u8, daily: ?u64) !*rows.Rows {
    const r = try rows.Rows.open(gpa, f.snapshots(), .{ .sync_writes = true, .root = dir, .identity = 9, .cap = 1 << 34, .floor = 0, .daily = 1 << 40, .lookahead = 1, .spill = .evicted, .park_daily = daily });
    errdefer r.deinit();
    try behind.open(r);
    return r;
}

fn expectImage(f: *Fake, saved: pc.Saved, at: u32) !void {
    const want = try gpa.alloc(u8, f.snapshots().vtable.bytes(f, at));
    defer gpa.free(want);
    f.build(at, want);
    try testing.expectEqualSlices(u8, want, @as(*fake.Kept, @ptrCast(@alignCast(saved))).img);
}

test "park records: written behind under their own name, read back equal, a later park writing only new blocks" {
    var buf: [128]u8 = undefined;
    const dir = root(&buf, "write");
    defer rmTree(dir);
    var f: Fake = .{ .gpa = gpa };
    const r = try open(&f, dir, null);
    defer r.deinit();
    var p: [1400]u32 = undefined;
    fill(&p);
    const first = try Handed.make(&f, &p, 700);
    defer gpa.destroy(first);
    try park.hand(r, 1, first.handoff());
    try testing.expectEqual(park.Phase.writing, park.phase(r, 1).?);
    try testing.expectError(error.Pending, park.read(r, 1));
    try testing.expectEqual(park.Phase.ready, settle(r, 1));
    try testing.expectEqual(@as(usize, 1), first.released);
    try testing.expectEqual(@as(usize, 0), r.states.items.len); // no learned state: no lookup or cap sees it
    try testing.expectEqual(@as(?usize, null), r.best(&p, &.{}, &.{}, 0));
    try testing.expectEqual(@as(u64, 0), r.day("written").bytes); // the learning budget is untouched
    const once = r.day("parked").bytes;
    try testing.expect(once > 0);
    const back = try park.read(r, 1);
    defer f.snapshots().vtable.drop(&f, back);
    try expectImage(&f, back, 700);
    // the stream came back, ran on and parked again, longer: its first record pins its blocks until the second is
    // written, so they are not written again
    const second = try Handed.make(&f, &p, 1300);
    defer gpa.destroy(second);
    const whole = f.snapshots().vtable.bytes(&f, 1300);
    try park.hand(r, 2, second.handoff());
    try testing.expectEqual(park.Phase.ready, settle(r, 2));
    park.drop(r, 1);
    const again = r.day("parked").bytes - once;
    try testing.expect(again < whole);
    const back2 = try park.read(r, 2);
    defer f.snapshots().vtable.drop(&f, back2);
    try expectImage(&f, back2, 1300);
    park.drop(r, 2);
    try testing.expectEqual(@as(usize, 0), files(r.dir, ".st"));
    try testing.expectEqual(@as(usize, 0), files(r.dir, ".blk")); // no other state named them
}

test "park records: pinned blocks outlive the learned state that shared them; the cap never evicts a record" {
    var buf: [128]u8 = undefined;
    const dir = root(&buf, "pin");
    defer rmTree(dir);
    var f: Fake = .{ .gpa = gpa };
    const r = try open(&f, dir, null);
    defer r.deinit();
    var p: [900]u32 = undefined;
    fill(&p);
    const learned = try Handed.make(&f, &p, 512);
    defer gpa.destroy(learned);
    behind.hand(r, learned.handoff());
    behind.drain(r, rows.write.nowNs() + 10 * std.time.ns_per_s);
    try testing.expectEqual(@as(usize, 1), r.states.items.len);
    const parked = try Handed.make(&f, &p, 800);
    defer gpa.destroy(parked);
    try park.hand(r, 7, parked.handoff());
    try testing.expectEqual(park.Phase.ready, settle(r, 7));
    // the cap takes every learned state; the record and the blocks it names stay
    try testing.expect(!r.room(std.math.maxInt(u64) / 2));
    try testing.expectEqual(@as(usize, 0), r.states.items.len);
    const back = try park.read(r, 7);
    defer f.snapshots().vtable.drop(&f, back);
    try expectImage(&f, back, 800);
    park.drop(r, 7);
    try testing.expectEqual(@as(usize, 0), files(r.dir, ".blk"));
}

test "park records: past the allowance a park is refused and its memory released; dropped mid-write it is given up" {
    var buf: [128]u8 = undefined;
    const dir = root(&buf, "refuse");
    defer rmTree(dir);
    var f: Fake = .{ .gpa = gpa };
    {
        const r = try open(&f, dir, 1000); // far less than one record
        defer r.deinit();
        var p: [900]u32 = undefined;
        fill(&p);
        const h = try Handed.make(&f, &p, 700);
        defer gpa.destroy(h);
        try park.hand(r, 1, h.handoff());
        try testing.expectEqual(park.Phase.failed, settle(r, 1));
        try testing.expectEqual(@as(?anyerror, error.ParkAllowanceSpent), park.failure(r, 1));
        try testing.expectError(error.ParkAllowanceSpent, park.read(r, 1));
        try testing.expectEqual(@as(usize, 1), h.released);
        try testing.expectEqual(@as(u64, 0), r.day("parked").bytes);
        park.drop(r, 1);
    }
    {
        const r = try open(&f, dir, null);
        defer r.deinit();
        var p: [900]u32 = undefined;
        fill(&p);
        const waits = try Handed.make(&f, &p, 600); // behind another state: dropped while it waits
        defer gpa.destroy(waits);
        const busy = try Handed.make(&f, &p, 800); // being written: dropped mid-write
        defer gpa.destroy(busy);
        try park.hand(r, 1, busy.handoff());
        try park.hand(r, 2, waits.handoff());
        _ = behind.pump(r);
        park.drop(r, 2);
        try testing.expectEqual(@as(usize, 1), waits.released);
        park.drop(r, 1);
        behind.drain(r, rows.write.nowNs() + 10 * std.time.ns_per_s);
        try testing.expectEqual(@as(usize, 1), busy.released);
        try testing.expectEqual(@as(usize, 0), r.parks.count());
        try testing.expectEqual(@as(usize, 0), files(r.dir, ".st"));
        try testing.expectEqual(@as(usize, 0), files(r.dir, ".part"));
    }
    try testing.expectEqual(@as(usize, 0), f.live);
}

test "park records: a record the store did not drop is deleted at close, and one a crash left fails the next scan" {
    var buf: [128]u8 = undefined;
    const dir = root(&buf, "close");
    defer rmTree(dir);
    var f: Fake = .{ .gpa = gpa };
    var p: [900]u32 = undefined;
    fill(&p);
    var path: [1200]u8 = undefined;
    var copy: [1200]u8 = undefined;
    var st: [:0]const u8 = undefined;
    {
        const r = try open(&f, dir, null);
        defer r.deinit();
        const h = try Handed.make(&f, &p, 700);
        defer gpa.destroy(h);
        try park.hand(r, 3, h.handoff());
        try testing.expectEqual(park.Phase.ready, settle(r, 3));
        // a crash's leftover: a copy of the record's file that no close deletes
        st = try rows.file.path(&path, r.dir, &rows.chain.hex(park.name(r, 3)), ".st", false);
        const left = try std.fmt.bufPrintSentinel(&copy, "{s}/{s}.st", .{ r.dir, rows.chain.hex(rows.chain.state(r.keying, p[0..701], &.{}, &.{}, 700)) }, 0);
        try testing.expectEqual(@as(c_int, 0), platform.c.link(st, left));
    }
    try testing.expect(platform.c.access(st, 0) != 0); // the close deleted the record
    const r = try rows.Rows.open(gpa, f.snapshots(), .{ .root = dir, .identity = 9, .cap = 1 << 34, .floor = 0, .daily = 1 << 40, .lookahead = 1 });
    defer r.deinit();
    try testing.expectEqual(@as(usize, 0), r.states.items.len); // its name is not its tokens' hash: the scan drops it
    try testing.expectEqual(@as(usize, 0), files(r.dir, ".st"));
}

test "park records: read ahead by serial while the stream waits, then read back from what was read" {
    var buf: [128]u8 = undefined;
    const dir = root(&buf, "ahead");
    defer rmTree(dir);
    var f: Fake = .{ .gpa = gpa };
    const r = try open(&f, dir, null);
    defer r.deinit();
    const ahead = try @import("rows_prefetch.zig").make(r, testing.io, .{});
    var p: [900]u32 = undefined;
    fill(&p);
    const h = try Handed.make(&f, &p, 700);
    defer gpa.destroy(h);
    try park.hand(r, 4, h.handoff());
    try testing.expect(!park.readAhead(r, 4)); // nothing to read before it is written
    try testing.expectEqual(park.Phase.ready, settle(r, 4));
    try testing.expect(park.readAhead(r, 4));
    while (ahead.pending(park.name(r, 4))) @import("rows_io.zig").nap();
    const back = try park.read(r, 4);
    defer f.snapshots().vtable.drop(&f, back);
    try expectImage(&f, back, 700);
    try testing.expectEqual(@as(u64, 1), ahead.snapshot().counts.used);
    park.drop(r, 4);
}

test "park records: a burst of 20 parks, far past the staging permit, all written whole; each return waits for its own" {
    var buf: [128]u8 = undefined;
    const dir = root(&buf, "burst");
    defer rmTree(dir);
    var f: Fake = .{ .gpa = gpa };
    const r = try rows.Rows.open(gpa, f.snapshots(), .{ .sync_writes = true, .root = dir, .identity = 9, .cap = 1 << 34, .floor = 0, .daily = 1 << 40, .lookahead = 1, .spill = .evicted, .staging_bytes = 64 << 10 });
    defer r.deinit();
    try behind.open(r);
    var p: [1400]u32 = undefined;
    fill(&p);
    var handed: [20]*Handed = undefined;
    for (&handed, 0..) |*h, i| {
        h.* = try Handed.make(&f, &p, @intCast(300 + 50 * i)); // every one parked in the same turn, lanes all busy
        try park.hand(r, i + 1, h.*.handoff());
    }
    defer for (handed) |h| gpa.destroy(h);
    // the last one returns as soon as a lane frees: it waits, its record not written yet, and nothing fails
    try testing.expectError(error.Pending, park.read(r, 20));
    for (handed, 1..) |h, serial| {
        try testing.expectEqual(park.Phase.ready, settle(r, serial));
        const back = try park.read(r, serial);
        defer f.snapshots().vtable.drop(&f, back);
        try expectImage(&f, back, h.entry.at);
        park.drop(r, serial);
    }
    for (handed) |h| try testing.expectEqual(@as(usize, 1), h.released);
    try testing.expectEqual(@as(usize, 0), r.parks.count());
    try testing.expectEqual(@as(usize, 0), files(r.dir, ".st"));
}
