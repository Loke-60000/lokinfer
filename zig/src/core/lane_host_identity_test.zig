//! LaneHost with the prompt cache and abliterated requests (Request.ablated): their states never meet a stock one's.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const LaneHost = api.LaneHost;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;
const Reason = api.Reason;

test "an ablated request keeps and resumes its own states: never a stock one's, nor a stock request its" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    const Snaps = struct {
        // each kept state's stream's flag, in order: the request's ablate reaches the backend's stream
        var kept: std.ArrayList(bool) = .empty;
        fn bytes(_: *anyopaque, at: u32) u64 {
            return 64 + 4 * @as(u64, at);
        }
        fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
            const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            const s: *lanes.Stream = @ptrCast(@alignCast(owner.?));
            try kept.append(std.testing.allocator, s.ablate);
            return f.save(s, at);
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
            return error.BackendRestores;
        }
        fn drop(ptr: *anyopaque, saved: pc.Saved) void {
            const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            f.drop(saved);
        }
    };
    defer Snaps.kept.deinit(gpa);
    var store = pc.Store.init(gpa, .{ .ptr = &target, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_gap = 4, .min_prompt = 0 }, 1 << 20);
    defer store.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    try host.start();
    defer host.stop();
    const Box = struct {
        mutex: std.Io.Mutex = .init,
        tokens: std.ArrayList(u32) = .empty,
        cached: ?u32 = null,
        done: ?Reason = null,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            switch (e.*) {
                .prefilled => |c| b.cached = c,
                .logprobs, .prompt_logprobs, .audio => {},
                .tokens => |t| b.tokens.appendSlice(gpa, t) catch {},
                .finished => |f| b.done = f.reason,
            }
        }
        fn wait(b: *@This()) Reason {
            while (true) {
                b.mutex.lockUncancelable(std.testing.io);
                const d = b.done;
                b.mutex.unlock(std.testing.io);
                if (d) |r| return r;
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
    };
    const e = host.engine();
    const t1 = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3 };
    // a stock turn keeps its state at the history's end
    var s1: Box = .{};
    defer s1.tokens.deinit(gpa);
    const rs1: Request = .{ .prompt = &t1, .max_tokens = 6, .history_len = 8 };
    try e.submit(1, &rs1, .{ .ctx = &s1, .event = Box.event });
    try std.testing.expectEqual(Reason.length, s1.wait());
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
    // the same tokens ablated: no resume from the stock state, a state of its own kept beside it
    var a1: Box = .{};
    defer a1.tokens.deinit(gpa);
    var ra1: Request = .{ .prompt = &t1, .max_tokens = 6, .history_len = 8 };
    try ra1.ablated(arena.allocator());
    try e.submit(2, &ra1, .{ .ctx = &a1, .event = Box.event });
    try std.testing.expectEqual(Reason.length, a1.wait());
    try std.testing.expectEqual(@as(?u32, 0), a1.cached);
    try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);
    try std.testing.expectEqual(@as(u64, 0), store.counts.hits);
    try std.testing.expectEqualSlices(bool, &.{ false, true }, Snaps.kept.items);
    // each mode's next turn resumes its own state
    var t2: std.ArrayList(u32) = .empty;
    defer t2.deinit(gpa);
    try t2.appendSlice(gpa, &t1);
    try t2.appendSlice(gpa, a1.tokens.items[0..4]);
    try t2.appendSlice(gpa, &.{ 7, 7, 5, 3 });
    var a2: Box = .{};
    defer a2.tokens.deinit(gpa);
    var ra2: Request = .{ .prompt = t2.items, .max_tokens = 12, .history_len = @intCast(t2.items.len - 2) };
    try ra2.ablated(arena.allocator());
    try e.submit(3, &ra2, .{ .ctx = &a2, .event = Box.event });
    try std.testing.expectEqual(Reason.length, a2.wait());
    try std.testing.expectEqual(@as(?u32, 8), a2.cached);
    try std.testing.expectEqual(@as(u64, 1), store.counts.hits);
    const by_a2 = Snaps.kept.items.len;
    var s2: Box = .{};
    defer s2.tokens.deinit(gpa);
    const rs2: Request = .{ .prompt = t2.items, .max_tokens = 12, .history_len = @intCast(t2.items.len - 2) };
    try e.submit(4, &rs2, .{ .ctx = &s2, .event = Box.event });
    try std.testing.expectEqual(Reason.length, s2.wait());
    try std.testing.expectEqual(@as(?u32, 8), s2.cached);
    try std.testing.expectEqual(@as(u64, 2), store.counts.hits);
    // the fake's replies read the whole history: a resume from the wrong state would change them
    try std.testing.expectEqualSlices(u32, s2.tokens.items, a2.tokens.items);
    for (Snaps.kept.items[2..], 2..) |on, i| try std.testing.expectEqual(i < by_a2, on);
}
