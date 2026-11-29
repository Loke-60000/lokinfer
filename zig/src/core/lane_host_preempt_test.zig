//! Turns on the lanes (TENSORFOLD_PREEMPT_TURN): more requests than fit all finish, each reply the one it gives alone.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = api.LaneHost;
const Request = api.Request;
const Reason = api.Reason;
const gpa = std.testing.allocator;
const io = std.testing.io;

/// A client: the tokens it was sent, when the first came and when its reply ended.
const Reader = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    done: ?Reason = null,
    first_ns: i96 = 0,
    end_ns: i96 = 0,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const r: *Reader = @ptrCast(@alignCast(ctx));
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        const now = std.Io.Clock.awake.now(io).toNanoseconds();
        switch (e.*) {
            .tokens => |t| {
                if (r.tokens.items.len == 0) r.first_ns = now;
                r.tokens.appendSlice(gpa, t) catch {};
            },
            .finished => |f| {
                r.done = f.reason;
                r.end_ns = now;
            },
            else => {},
        }
    }
    fn finished(r: *Reader) ?Reason {
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        return r.done;
    }
    fn count(r: *Reader) usize {
        r.mutex.lockUncancelable(io);
        defer r.mutex.unlock(io);
        return r.tokens.items.len;
    }
    fn wait(r: *Reader) Reason {
        while (true) {
            if (r.finished()) |d| return d;
            std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

/// A fake pool counted in rows: a lane takes its prompt and reply's rows, as a family's pages at admission.
const Pool = struct {
    free: usize,

    fn fits(ctx: *anyopaque, rows: u32, max_tokens: u32) bool {
        const p: *Pool = @ptrCast(@alignCast(ctx));
        return p.free >= @as(usize, rows) + max_tokens;
    }
    fn take(ctx: *anyopaque, s: *lanes.Stream) anyerror!void {
        const p: *Pool = @ptrCast(@alignCast(ctx));
        const rows = s.prompt_len + s.max_new;
        if (p.free < rows) return error.LaneMemory;
        p.free -= rows;
    }
    fn give(ctx: *anyopaque, s: *lanes.Stream) void {
        const p: *Pool = @ptrCast(@alignCast(ctx));
        p.free += s.prompt_len + s.max_new;
    }
};

/// `turn` 0: off. `pool`: rows the fake pool holds (null: lanes alone bound the streams).
/// `ledger`: a byte ledger of this many rows prices each request (prompt plus reply rows), as Info.ledger does.
const Options = struct { lanes: u32 = 1, turn: u32 = 0, drafted: bool = false, pool: ?usize = null, busy: usize = 0, ledger: ?u64 = null, problem: ?[]const u8 = null };

/// A byte ledger's price of a request: one byte a row of its prompt and reply.
fn priceRows(_: *anyopaque, p: u32, most: u32) u64 {
    return @as(u64, p) + most;
}

const Rig = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    clock: lanes.fake.FixedClock = .{},
    core: lanes.Engine,
    host: LaneHost,
    pool: Pool = .{ .free = 0 },
    stopped: bool = false,

    fn init(r: *Rig, o: Options) !void {
        var costs: [16]lanes.config.Cost = undefined;
        for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
        r.cfg = if (o.drafted)
            try lanes.Config.init(gpa, .{ .exact_width = 16, .gpu_tokens = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .window_costs = &costs, .mtp_step_ms = 0.5, .hidden_rows = true, .batch_rows = 32, .max_streams = 8, .draft_streams = true }, 16, 15)
        else
            try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        r.target = .{ .gpa = gpa, .busy_parks = o.busy, .park_problem = o.problem };
        r.clock = .{};
        r.stopped = false;
        r.core = lanes.Engine.init(gpa, &r.cfg, r.target.parking(), r.clock.clock());
        r.host = LaneHost.init(gpa, io, &r.core, .{ .lanes = o.lanes, .ledger = if (o.ledger) |total| .{ .ctx = r, .total = total, .cost = priceRows } else null });
        r.host.turns = .{ .turn = o.turn };
        if (o.pool) |rows| {
            r.pool = .{ .free = rows };
            r.target.reserve = .{ .ctx = &r.pool, .take = Pool.take, .give = Pool.give };
            r.host.info_.admit = .{ .ctx = &r.pool, .fits = Pool.fits };
        }
        try r.host.start();
    }
    fn stop(r: *Rig) void {
        if (!r.stopped) r.host.stop();
        r.stopped = true;
    }
    fn deinit(r: *Rig) void {
        r.stop();
        r.core.deinit();
        r.target.deinit();
        r.cfg.deinit(gpa);
    }
    /// The host's turn counts, read under its lock.
    fn turns(r: *Rig) @import("lane_host_preempt.zig").Turns {
        r.host.mutex.lockUncancelable(io);
        defer r.host.mutex.unlock(io);
        return r.host.turns;
    }
};

fn prompt(i: usize) [8]u32 {
    var p: [8]u32 = undefined;
    for (&p, 0..) |*t, k| t.* = @intCast((i * 13 + k * 7 + 1) % lanes.fake.vocab);
    return p;
}

/// One request alone on a one-lane host with turns off: the reference tokens (the caller frees them).
fn reference(p: []const u32, most: u32, drafted: bool) !std.ArrayList(u32) {
    var rig: Rig = undefined;
    try rig.init(.{ .drafted = drafted });
    defer rig.deinit();
    var r: Reader = .{};
    const req: Request = .{ .prompt = p, .max_tokens = most, .drafts = drafted };
    try rig.host.engine().submit(1, &req, .{ .ctx = &r, .event = Reader.event });
    try std.testing.expectEqual(Reason.length, r.wait());
    return r.tokens;
}

const n = 6;
const max = 240;

/// As many requests as `readers` at once on `rig`, made with `o`: each reply checked against its reference.
fn crowd(rig: *Rig, o: Options, readers: []Reader) !void {
    const prompts = try gpa.alloc([8]u32, readers.len);
    defer gpa.free(prompts);
    const requests = try gpa.alloc(Request, readers.len);
    defer gpa.free(requests);
    const refs = try gpa.alloc(std.ArrayList(u32), readers.len);
    defer gpa.free(refs);
    for (prompts, requests, refs, 0..) |*p, *q, *x, i| {
        p.* = prompt(i);
        x.* = try reference(p, max, o.drafted);
        q.* = .{ .prompt = p, .max_tokens = max, .drafts = o.drafted };
    }
    defer for (refs) |*x| x.deinit(gpa);
    try rig.init(o);
    errdefer rig.deinit();
    const e = rig.host.engine();
    for (requests, readers, 1..) |*q, *r, id| try e.submit(@intCast(id), q, .{ .ctx = r, .event = Reader.event });
    for (readers) |*r| try std.testing.expectEqual(Reason.length, r.wait());
    rig.stop(); // the host is done with the streams: the fake's counts are settled
    for (readers, refs) |*r, x| try std.testing.expectEqualSlices(u32, x.items, r.tokens.items);
}

fn freeReaders(readers: *[n]Reader) void {
    for (readers) |*r| r.tokens.deinit(gpa);
}

test "turns: more requests than lanes all finish, each reply identical to the one it gives alone" {
    for ([_]bool{ false, true }) |drafted| {
        var readers: [n]Reader = @splat(.{});
        defer freeReaders(&readers);
        var rig: Rig = undefined;
        try crowd(&rig, .{ .lanes = 2, .turn = 24, .drafted = drafted }, &readers);
        defer rig.deinit();
        const t = rig.turns();
        try std.testing.expect(t.parks >= n); // every stream took several turns
        try std.testing.expectEqual(t.parks, t.unparks);
        try std.testing.expectEqual(@as(usize, 0), t.parked);
        // each row reached the disk once: a park writes only the rows added since that stream's last park
        try std.testing.expect(rig.target.park_rows <= n * (8 + max));
        try std.testing.expectEqual(t.parks, rig.target.park_states);
        try std.testing.expect(rig.target.unpark_rows > rig.target.park_rows); // a return reads the whole record
        try std.testing.expectEqual(@as(usize, 0), rig.target.records.count()); // every record went with its request
    }
}

test "turns: off by default, the same crowd queues as before and parks nothing" {
    var readers: [n]Reader = @splat(.{});
    defer freeReaders(&readers);
    var rig: Rig = undefined;
    try crowd(&rig, .{ .lanes = 2 }, &readers);
    defer rig.deinit();
    try std.testing.expectEqual(@as(u64, 0), rig.turns().parks);
    try std.testing.expectEqual(@as(u64, 0), rig.target.park_states);
    // first come, first served: the last request starts only after an earlier one has ended
    try std.testing.expect(readers[n - 1].first_ns > readers[0].end_ns or readers[n - 1].first_ns > readers[1].end_ns);
}

test "turns: no request starves; on one lane every request starts before any ends" {
    var readers: [n]Reader = @splat(.{});
    defer freeReaders(&readers);
    var rig: Rig = undefined;
    try crowd(&rig, .{ .lanes = 1, .turn = 16 }, &readers);
    defer rig.deinit();
    var last_first: i96 = 0;
    var first_end: i96 = std.math.maxInt(i96);
    for (&readers) |*r| {
        last_first = @max(last_first, r.first_ns);
        first_end = @min(first_end, r.end_ns);
    }
    try std.testing.expect(last_first < first_end);
}

test "turns: a full pool takes turns as full lanes do, the pool's rows all back at the end" {
    var readers: [n]Reader = @splat(.{});
    defer freeReaders(&readers);
    // eight lanes, rows for two requests: the pool alone bounds the streams
    var rig: Rig = undefined;
    try crowd(&rig, .{ .lanes = 8, .turn = 24, .pool = 2 * (8 + max) }, &readers);
    defer rig.deinit();
    try std.testing.expect(rig.turns().parks >= n);
    try std.testing.expectEqual(@as(usize, 2 * (8 + max)), rig.pool.free);
}

test "turns: a park the disk refuses leaves the stream running, and requests queue as before" {
    var readers: [n]Reader = @splat(.{});
    defer freeReaders(&readers);
    var prompts: [n][8]u32 = undefined;
    var requests: [n]Request = undefined;
    for (0..n) |i| {
        prompts[i] = prompt(i);
        requests[i] = .{ .prompt = &prompts[i], .max_tokens = max };
    }
    var rig: Rig = undefined;
    try rig.init(.{ .lanes = 2, .turn = 24 });
    defer rig.deinit();
    rig.target.fail_parks = 1000; // before any request: the engine thread reads it only once a stream is due
    const e = rig.host.engine();
    for (0..n) |i| try e.submit(@intCast(i + 1), &requests[i], .{ .ctx = &readers[i], .event = Reader.event });
    for (&readers) |*r| try std.testing.expectEqual(Reason.length, r.wait());
    rig.stop();
    const t = rig.turns();
    try std.testing.expectEqual(@as(u64, 0), t.parks);
    try std.testing.expect(t.refused >= 1);
    for (&readers, 0..) |*r, i| {
        var x = try reference(&prompts[i], max, false);
        defer x.deinit(gpa);
        try std.testing.expectEqualSlices(u32, x.items, r.tokens.items);
    }
}

test "turns: a return whose read is not in yet waits for it, then resumes exact" {
    var readers: [n]Reader = @splat(.{});
    defer freeReaders(&readers);
    var prompts: [n][8]u32 = undefined;
    var requests: [n]Request = undefined;
    for (0..n) |i| {
        prompts[i] = prompt(i);
        requests[i] = .{ .prompt = &prompts[i], .max_tokens = max };
    }
    var rig: Rig = undefined;
    try rig.init(.{ .lanes = 2, .turn = 24 });
    defer rig.deinit();
    rig.target.pending_unparks = 20;
    const e = rig.host.engine();
    for (0..n) |i| try e.submit(@intCast(i + 1), &requests[i], .{ .ctx = &readers[i], .event = Reader.event });
    for (&readers) |*r| try std.testing.expectEqual(Reason.length, r.wait());
    rig.stop();
    try std.testing.expectEqual(@as(usize, 0), rig.target.pending_unparks);
    try std.testing.expect(rig.turns().unparks >= 1);
    for (&readers, 0..) |*r, i| {
        var x = try reference(&prompts[i], max, false);
        defer x.deinit(gpa);
        try std.testing.expectEqualSlices(u32, x.items, r.tokens.items);
    }
}

test "turns: a request cancelled while parked ends cancelled, its record dropped, the others unchanged" {
    var readers: [3]Reader = @splat(.{});
    defer for (&readers) |*r| r.tokens.deinit(gpa);
    var prompts: [3][8]u32 = undefined;
    var requests: [3]Request = undefined;
    for (0..3) |i| {
        prompts[i] = prompt(i);
        requests[i] = .{ .prompt = &prompts[i], .max_tokens = 600 };
    }
    var rig: Rig = undefined;
    try rig.init(.{ .lanes = 1, .turn = 16 });
    defer rig.deinit();
    const e = rig.host.engine();
    for (0..3) |i| try e.submit(@intCast(i + 1), &requests[i], .{ .ctx = &readers[i], .event = Reader.event });
    // the first request's turn ends while the others wait: it parks
    const parked: api.Id = while (true) {
        rig.host.mutex.lockUncancelable(io);
        const id: ?api.Id = for (rig.host.admitted.items) |j| {
            if (j.swap.parked) break j.id;
        } else null;
        rig.host.mutex.unlock(io);
        if (id) |x| break x;
        std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    };
    e.cancel(parked);
    try std.testing.expectEqual(Reason.cancelled, readers[parked - 1].wait());
    for (&readers, 1..) |*r, id| if (id != parked) try std.testing.expectEqual(Reason.length, r.wait());
    rig.stop();
    try std.testing.expectEqual(@as(usize, 0), rig.turns().parked);
    try std.testing.expectEqual(@as(usize, 0), rig.target.records.count());
    for (&readers, 0..) |*r, i| if (i + 1 != parked) {
        var x = try reference(&prompts[i], 600, false);
        defer x.deinit(gpa);
        try std.testing.expectEqualSlices(u32, x.items, r.tokens.items);
    };
}

test "turns: status counts a parked request as parked, not running, and every request in one count" {
    var readers: [3]Reader = @splat(.{});
    defer for (&readers) |*r| r.tokens.deinit(gpa);
    var prompts: [3][8]u32 = undefined;
    var requests: [3]Request = undefined;
    for (0..3) |i| {
        prompts[i] = prompt(i);
        requests[i] = .{ .prompt = &prompts[i], .max_tokens = 600 };
    }
    var rig: Rig = undefined;
    try rig.init(.{ .lanes = 1, .turn = 16 });
    defer rig.deinit();
    const e = rig.host.engine();
    for (0..3) |i| try e.submit(@intCast(i + 1), &requests[i], .{ .ctx = &readers[i], .event = Reader.event });
    var saw_parked = false;
    var buf: [64]u32 = undefined;
    while (readers[0].finished() == null or readers[1].finished() == null or readers[2].finished() == null) {
        var s: api.Status = .{};
        e.status(&s, &buf);
        try std.testing.expect(s.running <= 1); // one lane: a parked request never counts as running
        try std.testing.expect(s.running + s.waiting + s.parked_turns <= 3);
        saw_parked = saw_parked or s.parked_turns > 0;
        std.Io.sleep(io, .fromMicroseconds(200), .awake) catch {};
    }
    try std.testing.expect(saw_parked);
}

test "turns: while a park's memory is still being copied out, no other stream parks; every reply is still exact" {
    var readers: [n]Reader = @splat(.{});
    defer freeReaders(&readers);
    var rig: Rig = undefined;
    try crowd(&rig, .{ .lanes = 2, .turn = 24, .busy = 3 }, &readers);
    defer rig.deinit();
    try std.testing.expect(rig.target.busy_asked > 0); // the scheduler asked and waited
    try std.testing.expect(rig.turns().parks >= n);
}

test "turns: the Spark's shape, 30 requests on 15 lanes with the pool the limit, all finish exact and many park" {
    var readers: [30]Reader = @splat(.{});
    defer for (&readers) |*r| r.tokens.deinit(gpa);
    var rig: Rig = undefined;
    try crowd(&rig, .{ .lanes = 15, .turn = 24, .pool = 10 * (8 + max) }, &readers);
    defer rig.deinit();
    try std.testing.expect(rig.turns().parks >= 20);
    try std.testing.expectEqual(@as(usize, 10 * (8 + max)), rig.pool.free);
}

test "turns: with a byte ledger pricing the streams a park gives its lease back and a return promises it again" {
    var readers: [30]Reader = @splat(.{});
    defer for (&readers) |*r| r.tokens.deinit(gpa);
    var rig: Rig = undefined;
    try crowd(&rig, .{ .lanes = 15, .turn = 24, .ledger = 10 * (8 + max) }, &readers);
    defer rig.deinit();
    try std.testing.expect(rig.turns().parks >= 20);
    try std.testing.expectEqual(@as(u64, 0), rig.host.kv.?.promised); // every lease back, none promised twice
}

test "turns: a backend whose load cannot park (no disk tier) takes no turns, and says why" {
    var readers: [n]Reader = @splat(.{});
    defer freeReaders(&readers);
    var rig: Rig = undefined;
    try crowd(&rig, .{ .lanes = 2, .turn = 24, .problem = "no disk tier" }, &readers);
    defer rig.deinit();
    try std.testing.expectEqual(@as(u64, 0), rig.turns().parks);
    try std.testing.expectEqualStrings("no disk tier", @import("lane_host_preempt.zig").problem(&rig.host).?);
}
