//! TENSORFOLD_ROWS_ASYNC through a lane host: a lone request whose lane open evicts a big state written behind waits
//! for its pages to be copied out, then runs; it is never refused as if nothing could free them.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api");
const kv = @import("kv_pool");
const radix = api.prompt_radix;
const pc = api.prompt_cache;
const rows = pc.rows;
const Pool = kv.Pool;
const testing = std.testing;

const page = 256; // tokens a page holds
const row = 4; // bytes a token's row takes

/// A family over the pool: a kept state is 16 bytes of its own beside its rows, which live on its pages (host memory
/// standing in for the device); written behind, its image is read through a `Held`.
const Family = struct {
    mem: [8][page * row]u8 = @splat(@splat(0)),
    live: usize = 0,

    const Snap = struct { own: [16]u8 };

    fn of(p: *anyopaque) *Family {
        return @ptrCast(@alignCast(p));
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 16;
    }
    fn save(p: *anyopaque, _: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const st = try testing.allocator.create(Snap);
        for (&st.own, 0..) |*b, i| b.* = @intCast((i * 7 + at) % 251);
        of(p).live += 1;
        return st;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}
    fn drop(p: *anyopaque, saved: pc.Saved) void {
        testing.allocator.destroy(@as(*Snap, @ptrCast(@alignCast(saved))));
        of(p).live -= 1;
    }
    fn parts(_: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: std.mem.Allocator) anyerror!void {
        try out.append(a, .{ .bytes = 16 });
        try out.append(a, .{ .bytes = @as(u64, at) * row, .row = row });
    }
    fn gather(p: *anyopaque, saved: pc.Saved, ranges: []const rows.image.Range, out: []u8) anyerror!void {
        const h: *Held = @ptrCast(@alignCast(saved));
        var o: usize = 0;
        for (ranges) |g| for (0..g.len) |k| {
            const off = g.off + k;
            out[o] = if (off < 16) h.snap.own[@intCast(off)] else blk: {
                const r: usize = @intCast((off - 16) / row);
                break :blk of(p).mem[h.pages[r / page]][(r % page) * row + @as(usize, @intCast((off - 16) % row))];
            };
            o += 1;
        };
    }
    fn blank(_: *anyopaque, _: u32) anyerror!pc.Saved {
        return error.Unused;
    }
    fn scatter(_: *anyopaque, _: pc.Saved, _: []const rows.image.Range, _: []const u8) anyerror!void {
        return error.Unused;
    }
    const image: rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter };
    const vtable: pc.Snapshots.VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop, .rows = &image };
};

/// An evicted state the writer holds: a hold on each of its pages and its snapshot, until it is copied out.
const Held = struct {
    w: *World,
    entry: pc.Entry,
    snap: *Family.Snap,
    pages: []u32,

    fn release(ctx: *anyopaque, e: *pc.Entry) void {
        const h: *Held = @fieldParentPtr("entry", e);
        _ = ctx;
        for (h.pages) |id| h.w.pool.release(id);
        Family.drop(&h.w.family, h.snap);
        testing.allocator.free(h.pages);
        testing.allocator.free(h.entry.tokens);
        h.w.released += 1;
        testing.allocator.destroy(h);
    }
};

/// The pool, the page store over it with its disk tier writing behind, and the lane host's fake streams' leases.
const World = struct {
    pool: Pool,
    family: Family = .{},
    store: radix.Store = undefined,
    disk: *rows.Rows = undefined,
    leases: std.AutoHashMapUnmanaged(*const lanes.Stream, kv.Lease) = .empty,
    released: usize = 0,

    fn reclaim(ctx: *anyopaque, want: usize) bool {
        return @as(*radix.Store, @ptrCast(@alignCast(ctx))).reclaim(want);
    }
    fn frees(ctx: *anyopaque, out: []bool) void {
        @as(*radix.Store, @ptrCast(@alignCast(ctx))).frees(out);
    }

    /// The tree's eviction, as the CUDA adapter writes it behind: the pages held and the snapshot taken.
    fn spill(ctx: *anyopaque, tokens: []const u32, at: u32, saved: pc.Saved, pages: []const u32, leaving: bool) bool {
        const w: *World = @ptrCast(@alignCast(ctx));
        if (!leaving) return false;
        const h = testing.allocator.create(Held) catch return false;
        const ids = testing.allocator.dupe(u32, pages) catch unreachable;
        for (ids) |id| w.pool.retain(id);
        h.* = .{ .w = w, .snap = @ptrCast(@alignCast(saved)), .pages = ids, .entry = .{ .tokens = testing.allocator.dupe(u32, tokens) catch unreachable, .at = at, .saved = undefined, .bytes = 0, .born = at, .used = 0, .last = &.{} } };
        h.entry.saved = h;
        rows.behind.hand(w.disk, .{ .entry = &h.entry, .release = .{ .ctx = w, .call = Held.release }, .pages = ids });
        return true;
    }

    /// A stream's four pages, promised and taken as a lane open takes them (LaneMemory: not now).
    fn take(ctx: *anyopaque, s: *lanes.Stream) anyerror!void {
        const w: *World = @ptrCast(@alignCast(ctx));
        var l: kv.Lease = .{};
        errdefer w.pool.finish(&l);
        try w.pool.promise(&l, 4);
        try w.pool.cover(&l, 4, null);
        try w.leases.put(testing.allocator, s, l);
    }
    fn give(ctx: *anyopaque, s: *lanes.Stream) void {
        const w: *World = @ptrCast(@alignCast(ctx));
        var e = w.leases.fetchRemove(s) orelse return;
        w.pool.finish(&e.value);
    }
    fn fits(ctx: *anyopaque, _: u32, _: u32) bool {
        return @as(*World, @ptrCast(@alignCast(ctx))).pool.fits(4);
    }
};

const Box = struct {
    mutex: std.Io.Mutex = .init,
    done: ?api.Reason = null,
    message: []const u8 = "",
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(testing.io);
        defer b.mutex.unlock(testing.io);
        switch (e.*) {
            .finished => |f| {
                b.done = f.reason;
                b.message = f.message;
            },
            else => {},
        }
    }
    fn waitFor(b: *@This(), ms: usize) ?api.Reason {
        for (0..ms) |_| {
            b.mutex.lockUncancelable(testing.io);
            const d = b.done;
            b.mutex.unlock(testing.io);
            if (d) |r| return r;
            std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
        }
        return null;
    }
};

test "a lone request whose lane open evicts a state written behind waits for its pages, then runs" {
    const gpa = testing.allocator;
    var w: World = .{ .pool = try Pool.init(gpa, 8, page * row) };
    defer w.pool.deinit();
    defer w.leases.deinit(gpa);
    const snapshots: pc.Snapshots = .{ .ptr = &w.family, .vtable = &Family.vtable };
    w.store = try radix.Store.init(gpa, snapshots, radix.pagesOf(Pool, &w.pool, w.pool.page_bytes), .{ .page = page, .min_gap = 1, .min_prompt = 0 });
    w.store.limit(.{ .pages = 8, .snaps = 4 });
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(testing.io, ".", gpa);
    defer gpa.free(root);
    w.disk = try rows.Rows.open(gpa, snapshots, .{ .root = root, .identity = 5, .cap = 1 << 30, .floor = 0, .daily = 1 << 30, .spill = .evicted, .sync_writes = true });
    w.store.disk = w.disk;
    w.store.tree.spill = .{ .ctx = &w, .call = World.spill };
    try rows.behind.open(w.disk);
    try w.pool.joinReclaim(.{ .ctx = &w.store, .call = World.reclaim, .frees = World.frees });
    // a big kept state: six of the eight pages, the store's alone
    var prompt: [6 * page]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(1000 + i);
    var first: kv.Lease = .{};
    try w.pool.promise(&first, 6);
    try w.pool.cover(&first, 6, null);
    for (first.ids.items, 0..) |id, k| for (&w.family.mem[id], 0..) |*b, i| {
        b.* = @truncate(i * 31 + k * 5 + 3);
    };
    var path: [6]u32 = undefined;
    try testing.expect(w.store.keep(.of(&prompt), 6 * page, null, first.ids.items, &path).held);
    w.pool.finish(&first);
    try testing.expectEqual(@as(usize, 2), w.pool.available());
    // a lone request needing four pages: its lane open evicts the state, which the writer copies out between turns
    const gpa_cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    var cfg = gpa_cfg;
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .reserve = .{ .ctx = &w, .take = World.take, .give = World.give } };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(gpa, testing.io, &core, .{ .lanes = 3, .admit = .{ .ctx = &w, .fits = World.fits } });
    host.shared = &w.store;
    try host.start();
    var box: Box = .{};
    const tokens = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
    const r: api.Request = .{ .prompt = &tokens, .max_tokens = 4 };
    try host.engine().submit(1, &r, .{ .ctx = &box, .event = Box.event });
    const done = box.waitFor(5000);
    host.stop();
    try testing.expectEqual(@as(?api.Reason, .length), done); // it ran, never refused for memory
    try testing.expectEqual(@as(usize, 1), w.released); // the state was copied out, its pages back
    rows.behind.drain(w.disk, rows.write.nowNs() + 10 * std.time.ns_per_s); // its write may still be under way
    try testing.expectEqual(@as(usize, 1), w.disk.states.items.len); // then on disk
    try testing.expectEqual(@as(usize, 0), w.leases.count());
    w.pool.leaveReclaim(&w.store);
    rows.behind.close(w.disk);
    w.store.deinit();
    w.disk.deinit();
    try testing.expectEqual(@as(usize, 0), w.family.live);
    try testing.expect(w.pool.idle() and w.pool.available() == 8);
}
