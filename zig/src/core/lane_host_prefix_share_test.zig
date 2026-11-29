//! The prefix wait under TF_KV_SHARE: the family's store over pool pages (prompt_radix) answers the host's questions,
//! and a follower adopts the leader's kept pages instead of prefilling them (fake backend and pages, real store).
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const radix = @import("prompt_radix.zig");
const LaneHost = api.LaneHost;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;
const Reason = api.Reason;
const gpa = std.testing.allocator;

const page = 16;
const system_len = 1030; // the shared system prompt
const cut = 1024; // its last page edge, the cut its fill keeps
const prompt_len = system_len + 16;
const unrelated = 4; // the request at this index starts with another system prompt

/// Page holders as kv_pool counts them (that pool is a module of its own, outside the engine seam).
const Pages = struct {
    refs: [512]u32 = @splat(0),

    fn of(ptr: *anyopaque) *Pages {
        return @ptrCast(@alignCast(ptr));
    }
    fn view(p: *Pages) radix.Pages {
        return .{ .ptr = p, .bytes = 1, .vtable = &.{ .retain = retain, .release = release, .holders = holders, .available = available } };
    }
    fn retain(ptr: *anyopaque, id: u32) void {
        of(ptr).refs[id] += 1;
    }
    fn release(ptr: *anyopaque, id: u32) void {
        of(ptr).refs[id] -= 1;
    }
    fn holders(ptr: *anyopaque, id: u32) u32 {
        return of(ptr).refs[id];
    }
    fn available(ptr: *anyopaque) usize {
        var n: usize = 0;
        for (of(ptr).refs) |r| n += @intFromBool(r == 0);
        return n;
    }
    /// A free page, held once.
    fn take(p: *Pages) !u32 {
        const id = std.mem.indexOfScalar(u32, &p.refs, 0) orelse return error.LaneMemory;
        p.refs[id] = 1;
        return @intCast(id);
    }
};

/// A backend keeping its prompts as a family on the pool does: the store's plan at its first chunk (the deepest kept
/// state restored, its pages adopted), a keep at each mark, then the host's hook. The fake's own functions run the rest.
const Family = struct {
    target: *lanes.fake.Fake,
    fake: *const lanes.backend.Backend.VTable,
    store: *radix.Store,
    pool: *Pages,
    lanes: std.AutoHashMapUnmanaged(*lanes.Stream, Lane) = .empty,
    adopted: [8]usize = @splat(0), // pages each request adopted, by its first prompt token's slot

    const Lane = struct { ids: std.ArrayList(u32) = .empty, marks: []const u32 = &.{}, host: ?lanes.stream.MarkHook = null };
    var it: *Family = undefined; // the fake's functions take the fake: the test's one family

    fn step(ptr: *anyopaque, s: *lanes.Stream, rows: u32) anyerror!bool {
        if (!it.lanes.contains(s)) try it.open(s);
        return it.fake.prefill_step.?(ptr, s, rows);
    }

    fn open(f: *Family, s: *lanes.Stream) !void {
        var adopt: std.ArrayList(u32) = .empty;
        defer adopt.deinit(gpa);
        const plan = try f.store.begin(gpa, .of(s.prompt()), s.history_len, s.shared_prefixes, s, &adopt);
        var l: Lane = .{ .marks = plan.marks, .host = s.reuse.hook };
        try l.ids.appendSlice(gpa, adopt.items);
        while (l.ids.items.len < (s.prompt().len + page - 1) / page) try l.ids.append(gpa, try f.pool.take());
        f.adopted[slot(s)] = adopt.items.len;
        s.reuse.marks = plan.marks;
        s.reuse.hook = .{ .ptr = f, .at = keep };
        try f.lanes.put(gpa, s, l);
    }

    fn slot(s: *const lanes.Stream) usize {
        const p = s.prompt();
        if (p.len <= system_len) return 7; // a short chat's (shortRound): not counted
        return (p[system_len] - 300) >> 4;
    }

    fn keep(ptr: *anyopaque, s: *lanes.Stream, at: u32) void {
        const f: *Family = @ptrCast(@alignCast(ptr));
        const l = f.lanes.getPtr(s).?;
        var path: [prompt_len / page]u32 = undefined;
        const n = at / page;
        const kept = f.store.keep(.of(s.prompt()), at, s, l.ids.items[0..n], path[0..n]);
        for (path[0..kept.shared], l.ids.items[0..kept.shared]) |id, *mine| if (id != mine.*) { // the store's copy for the stream's
            Pages.retain(f.pool, id);
            Pages.release(f.pool, mine.*);
            mine.* = id;
        };
        if (l.host) |h| h.at(h.ptr, s, at);
    }

    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        if (it.lanes.fetchRemove(s)) |e| {
            var l = e.value;
            for (l.ids.items) |id| Pages.release(it.pool, id);
            l.ids.deinit(gpa);
            gpa.free(l.marks);
        }
        it.fake.release(ptr, s);
    }

    fn bytes(_: *anyopaque, at: u32) u64 {
        return 64 + @as(u64, at);
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!radix.Saved {
        const t: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        return t.save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(_: *anyopaque, owner: ?*anyopaque, saved: radix.Saved) anyerror!void {
        const s: *lanes.Stream = @ptrCast(@alignCast(owner.?));
        const kept: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
        s.reuse.saved = saved; // the fake seeds its history from it at the first chunk
        s.reuse.at = @intCast(kept.items.len);
    }
    fn drop(ptr: *anyopaque, saved: radix.Saved) void {
        const t: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        t.drop(saved);
    }
};

const Box = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    cached: ?u32 = null,
    done: ?Reason = null,
    fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (e.*) {
            .prefilled => |c| b.cached = c,
            .tokens => |t| b.tokens.appendSlice(gpa, t) catch {},
            .finished => |f| b.done = f.reason,
            else => {},
        }
    }
    fn wait(b: *Box) Reason {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) |r| return r;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

const Run = struct {
    boxes: [8]Box = @splat(.{}),
    cached: [8]?u32 = @splat(null),
    adopted: [8]usize = @splat(0),
    waits: u64 = 0,
    idle: bool = false,

    fn deinit(r: *Run) void {
        for (&r.boxes) |*b| b.tokens.deinit(gpa);
    }
};

fn promptOf(buf: *[prompt_len]u32, i: usize) []const u32 {
    const seed: u32 = if (i == unrelated) 500 else 100;
    for (buf[0..system_len], 0..) |*t, k| t.* = seed + @as(u32, @intCast(k % 97));
    for (buf[system_len..], 0..) |*t, k| t.* = 300 + @as(u32, @intCast(i * 16 + k));
    return buf;
}

/// Five requests queued before the host starts, so they arrive together; `wait_ms` 0 turns the wait off.
fn fanout(wait_ms: ?u32, out: *Run) !void {
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 13 };
    defer target.deinit();
    var pool: Pages = .{};
    const copies: radix.Snapshots = .{ .ptr = &target, .vtable = &.{ .bytes = Family.bytes, .save = Family.save, .restore = Family.restore, .drop = Family.drop } };
    var store = try radix.Store.init(gpa, copies, pool.view(), .{ .page = page, .min_gap = 256, .min_prompt = 0 });
    errdefer store.deinit();
    store.limit(.{ .pages = 512, .snaps = 8 });
    var backend = target.stepped();
    var family: Family = .{ .target = &target, .fake = backend.vtable, .store = &store, .pool = &pool };
    defer family.lanes.deinit(gpa);
    Family.it = &family;
    var vtable = backend.vtable.*;
    vtable.prefill_step = Family.step;
    vtable.release = Family.release;
    backend.vtable = &vtable;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, backend, clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 8 });
    host.shared = &store;
    if (wait_ms) |ms| host.prefix.ns = @as(i96, ms) * std.time.ns_per_ms;
    const e = host.engine();
    var bufs: [5][prompt_len]u32 = undefined;
    var reqs: [5]Request = undefined;
    const shared = [_]u32{system_len};
    for (0..5) |i| {
        reqs[i] = .{ .prompt = promptOf(&bufs[i], i), .max_tokens = 6, .shared_prefixes = &shared };
        try e.submit(@intCast(i + 1), &reqs[i], .{ .ctx = &out.boxes[i], .event = Box.event });
    }
    try host.start();
    for (0..5) |i| {
        try std.testing.expectEqual(Reason.length, out.boxes[i].wait());
        out.cached[i] = out.boxes[i].cached;
    }
    host.stop();
    out.waits = host.prefix.waits;
    out.adopted = family.adopted;
    store.deinit(); // the tree's pages back: the streams gave theirs at release
    out.idle = Pages.available(&pool) == pool.refs.len;
}

test "TF_KV_SHARE prefix wait: requests on a system prompt another is filling wait for its keep and adopt its pages" {
    var on: Run = .{};
    defer on.deinit();
    try fanout(null, &on);
    var off: Run = .{};
    defer off.deinit();
    try fanout(0, &off);
    for (0..5) |i| try std.testing.expectEqualSlices(u32, off.boxes[i].tokens.items, on.boxes[i].tokens.items); // resumed == fresh
    // the first fills the system prompt; three wait for its cut and adopt its 64 pages; the unrelated one neither waits nor is waited for
    try std.testing.expectEqualSlices(?u32, &.{ 0, cut, cut, cut, 0 }, on.cached[0..5]);
    try std.testing.expectEqualSlices(usize, &.{ 0, cut / page, cut / page, cut / page, 0 }, on.adopted[0..5]);
    try std.testing.expectEqual(@as(u64, 3), on.waits);
    try std.testing.expect(on.idle);
    // off (TENSORFOLD_PREFIX_WAIT_MS=0): every prompt filling side by side computes the system prompt itself
    try std.testing.expectEqualSlices(?u32, &.{ 0, 0, 0, 0, 0 }, off.cached[0..5]);
    try std.testing.expectEqual(@as(u64, 0), off.waits);
    try std.testing.expect(off.idle);
}

const chat_len = 12; // a short chat: below one page
const chat_history = 9; // its history; the generation prompt's 3 tokens after it

/// Five identical short chats queued before the host starts, as a family without prefill_many fills them: one at a
/// time. `below` is the store's below_page rule.
fn shortRound(below: bool, out: *Run) !void {
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 1 };
    defer target.deinit();
    var pool: Pages = .{};
    const copies: radix.Snapshots = .{ .ptr = &target, .vtable = &.{ .bytes = Family.bytes, .save = Family.save, .restore = Family.restore, .drop = Family.drop } };
    // the rules native/cuda_prompt_pages.zig gives Flash Next
    var store = try radix.Store.init(gpa, copies, pool.view(), .{ .page = page, .lookahead = 1, .min_gap = 256, .min_prompt = 0, .tail = true, .below_page = below });
    errdefer store.deinit();
    store.limit(.{ .pages = 512, .snaps = 8 });
    var backend = target.stepped();
    var family: Family = .{ .target = &target, .fake = backend.vtable, .store = &store, .pool = &pool };
    defer family.lanes.deinit(gpa);
    Family.it = &family;
    var vtable = backend.vtable.*;
    vtable.prefill_step = Family.step;
    vtable.release = Family.release;
    vtable.prefill_many = null; // as Flash Next's: no prompts in one pass
    vtable.many_rows = 0;
    backend.vtable = &vtable;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, backend, clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 8 });
    host.shared = &store;
    const e = host.engine();
    var prompt: [chat_len]u32 = undefined;
    for (&prompt, 0..) |*t, k| t.* = 700 + @as(u32, @intCast(k));
    var reqs: [5]Request = undefined;
    for (0..5) |i| {
        reqs[i] = .{ .prompt = &prompt, .max_tokens = 6, .history_len = chat_history };
        try e.submit(@intCast(i + 1), &reqs[i], .{ .ctx = &out.boxes[i], .event = Box.event });
    }
    try host.start();
    for (0..5) |i| {
        try std.testing.expectEqual(Reason.length, out.boxes[i].wait());
        out.cached[i] = out.boxes[i].cached;
    }
    host.stop();
    store.deinit();
    out.idle = Pages.available(&pool) == pool.refs.len;
}

test "TF_KV_SHARE: identical short chats resume the first one's history state, as they did from the copy store" {
    var on: Run = .{};
    defer on.deinit();
    try shortRound(true, &on);
    var off: Run = .{};
    defer off.deinit();
    try shortRound(false, &off);
    for (0..5) |i| try std.testing.expectEqualSlices(u32, off.boxes[i].tokens.items, on.boxes[i].tokens.items); // resumed == fresh
    // the first prefills all 12 tokens and keeps its history at 9; the four after it prefill 3 each
    try std.testing.expectEqualSlices(?u32, &.{ 0, chat_history, chat_history, chat_history, chat_history }, on.cached[0..5]);
    try std.testing.expect(on.idle);
    // without the rule the history's mark rounds down to page 0: every chat prefills in full, one after another
    try std.testing.expectEqualSlices(?u32, &.{ 0, 0, 0, 0, 0 }, off.cached[0..5]);
    try std.testing.expect(off.idle);
}
