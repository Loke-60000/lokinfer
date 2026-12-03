//! LaneHost with the prompt cache and identities (Request.named): an identity's states meet no other's.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const LaneHost = api.LaneHost;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;
const Reason = api.Reason;

test "an identity keeps and resumes its own states: never a stock one's or another identity's, nor they its" {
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
        // each kept state's stream's identity, in order: the request's reaches the backend's stream
        var kept: std.ArrayList(u8) = .empty;
        fn bytes(_: *anyopaque, at: u32) u64 {
            return 64 + 4 * @as(u64, at);
        }
        fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
            const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            const s: *lanes.Stream = @ptrCast(@alignCast(owner.?));
            try kept.append(std.testing.allocator, s.identity);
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
    // the same tokens as identity 1: no resume from the stock state, a state of its own kept beside it
    var a1: Box = .{};
    defer a1.tokens.deinit(gpa);
    var ra1: Request = .{ .prompt = &t1, .max_tokens = 6, .history_len = 8 };
    try ra1.named(arena.allocator(), 1, false);
    try e.submit(2, &ra1, .{ .ctx = &a1, .event = Box.event });
    try std.testing.expectEqual(Reason.length, a1.wait());
    try std.testing.expectEqual(@as(?u32, 0), a1.cached);
    try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);
    try std.testing.expectEqual(@as(u64, 0), store.counts.hits);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1 }, Snaps.kept.items);
    // each mode's next turn resumes its own state
    var t2: std.ArrayList(u32) = .empty;
    defer t2.deinit(gpa);
    try t2.appendSlice(gpa, &t1);
    try t2.appendSlice(gpa, a1.tokens.items[0..4]);
    try t2.appendSlice(gpa, &.{ 7, 7, 5, 3 });
    var a2: Box = .{};
    defer a2.tokens.deinit(gpa);
    var ra2: Request = .{ .prompt = t2.items, .max_tokens = 12, .history_len = @intCast(t2.items.len - 2) };
    try ra2.named(arena.allocator(), 1, false);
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
    const by_s2 = Snaps.kept.items.len;
    for (Snaps.kept.items[2..by_s2], 2..) |id, i| try std.testing.expectEqual(@as(u8, if (i < by_a2) 1 else 0), id);
    // a second identity on the same tokens: neither the stock state nor the first identity's resumes it
    var b1: Box = .{};
    defer b1.tokens.deinit(gpa);
    var rb1: Request = .{ .prompt = t2.items, .max_tokens = 12, .history_len = @intCast(t2.items.len - 2) };
    try rb1.named(arena.allocator(), 2, false);
    try e.submit(5, &rb1, .{ .ctx = &b1, .event = Box.event });
    try std.testing.expectEqual(Reason.length, b1.wait());
    try std.testing.expectEqual(@as(?u32, 0), b1.cached);
    try std.testing.expectEqual(@as(u64, 2), store.counts.hits);
    try std.testing.expectEqualSlices(u32, s2.tokens.items, b1.tokens.items);
    for (Snaps.kept.items[by_s2..]) |id| try std.testing.expectEqual(@as(u8, 2), id);
    // identity 0 is the stock model: the request is left as it is
    var r0: Request = .{ .prompt = &t1, .max_tokens = 1 };
    try r0.named(arena.allocator(), 0, false);
    try std.testing.expectEqual(@as(usize, 0), r0.cache_key.len);
}

test "an ultrafast request's states are keyed apart from its base's, and each pair from every other" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const prompt = [_]u32{ 5, 6, 7 };
    var firsts: [4]u32 = undefined;
    for ([_]u8{ 0, 1 }, 0..) |id, i| for ([_]bool{ false, true }, 0..) |fast, j| {
        var r: Request = .{ .prompt = &prompt, .max_tokens = 1 };
        try r.named(arena.allocator(), id, fast);
        try std.testing.expectEqual(fast, r.ultrafast);
        try std.testing.expectEqual(id, r.identity);
        try std.testing.expectEqualSlices(u32, prompt[1..], r.cacheKey()[1..]);
        firsts[i * 2 + j] = r.cacheKey()[0];
    };
    for (firsts, 0..) |a, i| for (firsts[i + 1 ..]) |b| try std.testing.expect(a != b);
}

test "identities: the list in order, the legacy pair, the errors" {
    const identities = api.identities;
    var out: [identities.max]identities.Identity = undefined;
    const two = try identities.list(" skuld = /a/skuld.safetensors ,\nmuse=/b/muse.safetensors,", null, null, &out);
    try std.testing.expectEqual(@as(usize, 2), two.len);
    try std.testing.expectEqualStrings("skuld", two[0].id);
    try std.testing.expectEqualStrings("/a/skuld.safetensors", two[0].path);
    try std.testing.expectEqualStrings("muse", two[1].id);
    try std.testing.expectEqualStrings("/b/muse.safetensors", two[1].path);
    const legacy = try identities.list(null, "/a/skuld.safetensors", "abliterated", &out);
    try std.testing.expectEqual(@as(usize, 1), legacy.len);
    try std.testing.expectEqualStrings("abliterated", legacy[0].id);
    try std.testing.expectEqual(@as(usize, 0), (try identities.list(null, "/a/skuld.safetensors", null, &out)).len);
    // the list set, the legacy pair is ignored
    try std.testing.expectEqual(@as(usize, 0), (try identities.list("", "/a/skuld.safetensors", "abliterated", &out)).len);
    try std.testing.expectError(error.IdentitiesMalformed, identities.list("skuld", null, null, &out));
    try std.testing.expectError(error.IdentitiesMalformed, identities.list("=/a", null, null, &out));
    try std.testing.expectError(error.IdentitiesDuplicate, identities.list("a=/1,a=/2", null, null, &out));
    var long: [(identities.max + 1) * 12]u8 = undefined;
    var at: usize = 0;
    for (0..identities.max + 1) |i| at += (try std.fmt.bufPrint(long[at..], "i{d}=/p{d},", .{ i, i })).len;
    try std.testing.expectError(error.IdentitiesTooMany, identities.list(long[0..at], null, null, &out));
}
