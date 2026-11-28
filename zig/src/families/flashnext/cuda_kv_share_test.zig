//! TF_KV_SHARE on the real pool lanes: a run first, the store's pages adopted, only the rest promised.
const std = @import("std");
const cuda = @import("cuda");
const pages = @import("cuda_kv_lanes.zig");
const E = @import("cuda_prompt.zig").Engine;
const D = cuda.paging_test_device.Device;
const t = std.testing;

var queue: cuda.Stream = undefined;
fn engine(d: *cuda.Driver) E {
    var e: E = undefined;
    e.driver = d;
    queue = .{ .d = d, .handle = D.stream };
    e.stream = &queue;
    e.eos = 0;
    e.kv = .bf16;
    e.round_graph = .{};
    return e;
}

test "TF_KV_SHARE: a follower adopts the store's pages at the head of its table, promises the rest, and writes only past them" {
    var d = D.driver();
    var e = engine(&d);
    const l = pages.layout(.bf16, 64, 16, null, 0);
    const p = try pages.Pool.init(t.allocator, &e, l, 64, null, 2, 2 * l.runPages() + 16);
    defer p.deinit();
    var leader = try p.openRun(40);
    try t.expectEqual(@as(usize, 0), leader.paged.?.ids.len); // the run alone until the store's plan is known
    try p.cover(&leader, 40, &.{});
    try t.expectEqual(l.pages(40), leader.paged.?.ids.len);
    // the store keeps the leader's first two pages (its tree's hold), then a follower's plan takes them (one more)
    const kept = [2]u32{ leader.paged.?.ids[0], leader.paged.?.ids[1] };
    for (kept) |id| p.pool.retain(id);
    var follower = try p.openRun(40);
    for (kept) |id| p.pool.retain(id);
    const free = p.pool.available();
    try p.cover(&follower, 40, &kept);
    try t.expectEqualSlices(u32, &kept, follower.paged.?.ids[0..2]);
    try t.expectEqual(free - (l.pages(40) - kept.len), p.pool.available());
    try t.expectEqual(@as(u32, 3), p.pool.holders(kept[0])); // the leader, the store and the follower
    for (follower.paged.?.ids[2..]) |id| try t.expect(std.mem.indexOfScalar(u32, leader.paged.?.ids, id) == null);
    try t.expect(p.close(&leader));
    try t.expect(p.close(&follower));
    for (kept) |id| try t.expectEqual(@as(u32, 1), p.pool.holders(id)); // the store's alone now
    for (kept) |id| p.pool.release(id);
    try t.expect(p.pool.idle());
}

test "TF_KV_SHARE: a follower whose own pages don't fit gives the adopted ones back and its lane closes clean" {
    var d = D.driver();
    var e = engine(&d);
    const l = pages.layout(.bf16, 64, 16, null, 0);
    const p = try pages.Pool.init(t.allocator, &e, l, 64, null, 2, 2 * l.runPages() + 3);
    defer p.deinit();
    var leader = try p.openRun(40);
    try p.cover(&leader, 40, &.{});
    const kept = [1]u32{leader.paged.?.ids[0]};
    p.pool.retain(kept[0]);
    var follower = try p.openRun(40);
    p.pool.retain(kept[0]);
    try t.expectError(error.LaneMemory, p.cover(&follower, 40, &kept)); // 2 more pages, none free
    try t.expectEqual(@as(u32, 2), p.pool.holders(kept[0]));
    try t.expect(p.close(&follower));
    try t.expect(p.close(&leader));
    p.pool.release(kept[0]);
    try t.expect(p.pool.idle());
}

test "TF_KV_SHARE: with the MTP head loaded only a drafting lane keeps states; any lane keeps without the head" {
    try t.expect(pages.keepsStates(true, true));
    try t.expect(!pages.keepsStates(true, false)); // its pages' head rows were never written
    try t.expect(pages.keepsStates(false, false));
}
