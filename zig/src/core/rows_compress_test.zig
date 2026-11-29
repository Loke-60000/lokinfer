//! TENSORFOLD_ROWS_COMPRESS=1: a state written packed by any of the three writers reads back as it was kept, sealed or
//! not, and a store that packs still reads the plain files written before.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const fake = @import("rows_fake.zig");
const Fake = fake.Fake;
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const testing = std.testing;

const Writer = enum { sync, threaded, behind };

/// A state of `at` tokens of `p` written by `how`, as an eviction writes it.
fn write(r: *rows.Rows, f: *Fake, p: []const u32, at: u32, how: Writer) !void {
    f.prompt = p;
    f.at = at;
    const saved = try f.snapshots().vtable.save(f, null, at);
    const before = r.states.items.len;
    var e: pc.Entry = .{ .tokens = @constCast(p[0 .. at + 1]), .at = at, .saved = saved, .bytes = 0, .born = at, .used = 0, .last = &.{} };
    switch (how) {
        .sync, .threaded => {
            r.sync_writes = how == .sync;
            rows.write.queued(r, &e, &.{});
            rows.write.evicted(r, &e);
            rows.write.dropped(r, &e);
            while (r.states.items.len == before) {
                rows.write.reap(r);
                rows.write.io.nap();
            }
            f.snapshots().vtable.drop(f, saved);
        },
        .behind => {
            const Release = struct {
                fn call(ctx: *anyopaque, x: *pc.Entry) void {
                    const ff: *Fake = @ptrCast(@alignCast(ctx));
                    ff.snapshots().vtable.drop(ff, x.saved);
                }
            };
            rows.behind.hand(r, .{ .entry = &e, .release = .{ .ctx = f, .call = Release.call } });
            try testing.expect(rows.behind.settle(r, p));
        },
    }
    try testing.expectEqual(before + 1, r.states.items.len);
}

/// State `i` read back equal to a fresh pass's image, and whether its own file is packed.
fn readBack(r: *rows.Rows, f: *Fake, i: usize) !bool {
    const s = r.states.items[i];
    const back = try rows.read.read(r, i);
    defer f.snapshots().vtable.drop(f, back);
    const want = try f.gpa.alloc(u8, f.snapshots().vtable.bytes(f, s.at));
    defer f.gpa.free(want);
    f.build(s.at, want);
    try testing.expectEqualSlices(u8, want, @as(*fake.Kept, @ptrCast(@alignCast(back))).img);
    var buf: [1200]u8 = undefined;
    var o = try rows.file.open(try rows.file.path(&buf, r.dir, &rows.chain.hex(s.name), ".st", false), .state, s.name, r.key);
    defer o.close();
    return o.trailer.flags & rows.file.packed_flag != 0;
}

test "rows compress: each writer's packed state reads back as kept, sealed or not, beside a plain one" {
    const gpa = testing.allocator;
    var buf: [128]u8 = undefined;
    const dir = std.fmt.bufPrint(&buf, "/tmp/tf-compress-{d}", .{platform.c.getpid()}) catch unreachable;
    defer rmTree(dir);
    var p: [1200]u32 = undefined;
    for (&p, 0..) |*t, i| t.* = @intCast(3000 + i * 7 % 1999);
    for ([_]?rows.seal.Key{ null, @splat(0x3c) }) |key| {
        var f: Fake = .{ .gpa = gpa };
        const o: rows.Options = .{ .root = dir, .identity = 9, .cap = 1 << 34, .floor = 0, .daily = 1 << 40, .lookahead = 1, .spill = .evicted, .key = key };
        {
            const r = try rows.Rows.open(gpa, f.snapshots(), o); // plain, as before the setting
            defer r.deinit();
            try write(r, &f, &p, 300, .sync);
        }
        var packed_opts = o;
        packed_opts.compress = true;
        const r = try rows.Rows.open(gpa, f.snapshots(), packed_opts);
        defer r.deinit();
        try rows.behind.open(r);
        try write(r, &f, &p, 600, .sync);
        try write(r, &f, &p, 900, .threaded);
        try write(r, &f, &p, 1100, .behind);
        try testing.expectEqual(@as(usize, 4), r.states.items.len);
        for (r.states.items, 0..) |s, i| try testing.expectEqual(s.at != 300, try readBack(r, &f, i)); // only the plain one unpacked
        _ = r.forgetAll();
        try testing.expectEqual(@as(usize, 0), f.live);
    }
}
