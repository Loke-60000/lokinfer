//! TENSORFOLD_ROWS_ASYNC=1's writer: an evicted state handed over returns at once, is written between pumps, read back
//! equal, sealed under a key, and given up whole (no `.part` file, its memory released) on a failure or a close.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const behind = rows.behind;
const Fake = @import("rows_fake.zig").Fake;
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const testing = std.testing;

fn root(buf: []u8, tag: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "/tmp/tf-behind-{s}-{d}", .{ tag, platform.c.getpid() }) catch unreachable;
}

/// An evicted state as a store hands it over: its own entry and snapshot, released once.
const Handed = struct {
    f: *Fake,
    entry: pc.Entry,
    released: usize = 0,

    fn make(f: *Fake, p: []const u32, at: u32) !*Handed {
        f.prompt = p;
        f.at = at;
        const saved = try f.snapshots().vtable.save(f, null, at);
        const h = try f.gpa.create(Handed);
        h.* = .{ .f = f, .entry = .{ .tokens = try f.gpa.dupe(u32, p[0 .. at + 1]), .at = at, .saved = saved, .bytes = 0, .born = at, .used = 0, .last = &.{} } };
        return h;
    }

    fn handoff(h: *Handed) behind.Handoff {
        return .{ .entry = &h.entry, .release = .{ .ctx = h, .call = release } };
    }

    fn release(ctx: *anyopaque, e: *pc.Entry) void {
        const h: *Handed = @ptrCast(@alignCast(ctx));
        std.debug.assert(e == &h.entry);
        h.released += 1;
        h.f.snapshots().vtable.drop(h.f, e.saved);
        h.f.gpa.free(e.tokens);
    }
};

fn partFiles(dir: [:0]const u8) usize {
    const d = platform.c.opendir(dir) orelse return 0;
    defer _ = platform.c.closedir(d);
    var n: usize = 0;
    while (platform.c.readdir(d)) |ent| n += @intFromBool(std.mem.endsWith(u8, std.mem.sliceTo(&ent.name, 0), ".part"));
    return n;
}

fn fill(out: []u32) void {
    for (out, 0..) |*t, i| t.* = @intCast(7000 + i * 13 % 4001);
}

test "rows behind: a handed state returns at once, is written between pumps, and reads back as it was kept" {
    const gpa = testing.allocator;
    var buf: [128]u8 = undefined;
    const dir = root(&buf, "write");
    defer rmTree(dir);
    for ([_]?rows.seal.Key{ null, @splat(0x5a) }) |key| {
        var f: Fake = .{ .gpa = gpa };
        const r = try rows.Rows.open(gpa, f.snapshots(), .{ .sync_writes = true, .root = dir, .identity = 3, .cap = 1 << 34, .floor = 0, .daily = 1 << 40, .lookahead = 1, .spill = .evicted, .key = key });
        defer r.deinit();
        try behind.open(r);
        var p: [900]u32 = undefined;
        fill(&p);
        const h = try Handed.make(&f, &p, 700);
        defer gpa.destroy(h);
        behind.hand(r, h.handoff());
        try testing.expectEqual(@as(usize, 0), r.states.items.len); // nothing written by the eviction itself
        try testing.expectEqual(@as(usize, 0), h.released);
        try testing.expect(r.behind.?.busy());
        _ = behind.pump(r); // one turn copies the whole small state out: its memory goes back before it is written
        try testing.expectEqual(@as(usize, 1), h.released);
        try testing.expect(!r.behind.?.holds());
        try testing.expect(behind.settle(r, &p)); // a lookup of the same conversation waits for it
        try testing.expect(!behind.settle(r, &p)); // and then has nothing to wait for
        try testing.expectEqual(@as(usize, 1), h.released);
        try testing.expectEqual(@as(usize, 1), r.states.items.len);
        try testing.expectEqual(@as(u64, 1), r.counts.writes);
        try testing.expectEqual(@as(usize, 0), partFiles(r.dir));
        const back = try rows.read.read(r, 0);
        defer f.snapshots().vtable.drop(&f, back);
        const want = try gpa.alloc(u8, f.snapshots().vtable.bytes(&f, 700));
        defer gpa.free(want);
        f.build(700, want);
        try testing.expectEqualSlices(u8, want, @as(*@import("rows_fake.zig").Kept, @ptrCast(@alignCast(back))).img);
        var name: [1200]u8 = undefined;
        const st = try rows.file.path(&name, r.dir, &rows.chain.hex(r.states.items[0].name), ".st", false);
        if (key != null) try testing.expectError(error.RowsKey, rows.file.open(st, .state, null, null)); // sealed
        _ = r.forgetAll();
        try testing.expectEqual(@as(usize, 1), f.live); // only the read-back state lives
    }
}

test "rows behind: a copy that fails, a close mid-write and a forget leave no part file and release every state once" {
    const gpa = testing.allocator;
    var buf: [128]u8 = undefined;
    const dir = root(&buf, "fail");
    defer rmTree(dir);
    var f: Fake = .{ .gpa = gpa };
    const r = try rows.Rows.open(gpa, f.snapshots(), .{ .sync_writes = true, .root = dir, .identity = 4, .cap = 1 << 34, .floor = 0, .daily = 1 << 40, .lookahead = 1, .spill = .evicted });
    defer r.deinit();
    try behind.open(r);
    var p: [900]u32 = undefined;
    fill(&p);
    // the second copy out fails: the state is given up, its blocks written so far kept, nothing published
    f.gathers = 1;
    const bad = try Handed.make(&f, &p, 700);
    defer gpa.destroy(bad);
    behind.hand(r, bad.handoff());
    behind.drain(r, rows.write.nowNs() + 10 * std.time.ns_per_s);
    try testing.expectEqual(@as(usize, 1), bad.released);
    try testing.expectEqual(@as(usize, 0), r.states.items.len);
    try testing.expectEqual(@as(u64, 1), r.counts.failed);
    try testing.expectEqual(@as(usize, 0), partFiles(r.dir));
    f.gathers = null;
    // two states waiting, the writer closed before either is written: both released unwritten
    const one = try Handed.make(&f, &p, 600);
    defer gpa.destroy(one);
    const two = try Handed.make(&f, &p, 800);
    defer gpa.destroy(two);
    behind.hand(r, one.handoff());
    behind.hand(r, two.handoff());
    _ = behind.pump(r);
    behind.close(r);
    try testing.expectEqual(@as(usize, 1), one.released);
    try testing.expectEqual(@as(usize, 1), two.released);
    try testing.expectEqual(@as(usize, 0), partFiles(r.dir));
    try testing.expectEqual(@as(usize, 0), f.live);
    try testing.expect(r.behind == null);
}
