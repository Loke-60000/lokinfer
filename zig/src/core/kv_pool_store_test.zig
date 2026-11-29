//! The pool under the paged prompt store: random admits, keeps, resumes and ends leave every page free or the store's.
const std = @import("std");
const kv = @import("kv_pool");
const radix = @import("engine_api").prompt_radix;
const Pool = kv.Pool;
const Lease = kv.Lease;
const Allocator = std.mem.Allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

const page = 4;
const layout: kv.Layout = .{ .fixed_bytes = 0, .token_bytes = 25, .page_tokens = page, .snap_bytes = 100 };

/// A family whose state is the row it was kept at; saves and restores fail on demand.
const Family = struct {
    gpa: Allocator,
    live: usize = 0,
    fail_save: bool = false,
    fail_restore: bool = false,

    const State = struct { at: u32 };

    fn of(ptr: *anyopaque) *Family {
        return @ptrCast(@alignCast(ptr));
    }
    fn snapshots(f: *Family) radix.Snapshots {
        return .{ .ptr = f, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } };
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 100;
    }
    fn save(ptr: *anyopaque, _: ?*anyopaque, at: u32) anyerror!radix.Saved {
        const f = of(ptr);
        if (f.fail_save) return error.CopyFailed;
        const st = try f.gpa.create(State);
        st.* = .{ .at = at };
        f.live += 1;
        return st;
    }
    fn restore(ptr: *anyopaque, _: ?*anyopaque, _: radix.Saved) anyerror!void {
        if (of(ptr).fail_restore) return error.CopyFailed;
    }
    fn drop(ptr: *anyopaque, saved: radix.Saved) void {
        const f = of(ptr);
        f.gpa.destroy(@as(*State, @ptrCast(@alignCast(saved))));
        f.live -= 1;
    }
};

/// A stream's device page table that fails its next write when told to.
const Table = struct {
    fail: bool = false,
    fn table(t: *Table) kv.Table {
        return .{ .ctx = t, .write = write };
    }
    fn write(ctx: *anyopaque, _: []const u32, _: usize) anyerror!void {
        const t: *Table = @ptrCast(@alignCast(ctx));
        if (t.fail) return error.UploadFailed;
    }
};

/// A pool, a paged store over it, and the live streams' leases, as a backend holds them.
const World = struct {
    gpa: Allocator,
    pool: Pool,
    store: radix.Store,
    family: *Family,
    streams: std.ArrayList(Lease) = .empty,
    table: Table = .{},
    refused: usize = 0,
    failed: usize = 0,

    fn reclaim(ctx: *anyopaque, want: usize) bool {
        const s: *radix.Store = @ptrCast(@alignCast(ctx));
        return s.reclaim(want);
    }

    fn frees(ctx: *anyopaque, out: []bool) void {
        const s: *radix.Store = @ptrCast(@alignCast(ctx));
        s.frees(out);
    }

    /// What the pool counts as reclaimable is exactly what eviction frees: a reclaim for `want` pages succeeds when
    /// they fit, and frees every counted page, and no other, when they do not.
    fn probe(w: *World, want: usize) !void {
        const counted = w.pool.reclaimable();
        const before = w.pool.available();
        const fits = w.pool.fits(want);
        try expectEqual(before + counted >= want, fits);
        try expectEqual(fits, w.store.reclaim(want));
        try expect(w.pool.available() <= before + counted); // no page it did not count
        if (!fits) try expectEqual(before + counted, w.pool.available()); // and every page it counted
    }

    /// A request as the backend admits it: resume, promise the rest of its need, cover it, keep at its marks.
    fn admit(w: *World, a: Allocator, prompt: []const u32, history: u32, max_new: u32) !void {
        var adopt: std.ArrayList(u32) = .empty;
        defer adopt.deinit(w.gpa);
        const plan = try w.store.begin(a, .of(prompt), history, &.{}, null, &adopt);
        var l: Lease = .{};
        errdefer w.pool.finish(&l);
        try w.pool.adopt(&l, adopt.items);
        const need = layout.need(prompt.len, max_new, 1);
        const fits = w.pool.fits(need - adopt.items.len);
        w.pool.promise(&l, need - adopt.items.len) catch |e| {
            try expect(!fits); // admission said no too
            return e;
        };
        try expect(fits); // and never refused what it admitted
        try w.pool.cover(&l, need, w.table.table());
        for (plan.marks) |m| {
            var path: [64]u32 = undefined;
            const n = m / page;
            const kept = w.store.keep(.of(prompt), m, null, l.ids.items[0..n], path[0..n]);
            for (path[0..kept.shared], 0..) |id, i| w.pool.share(&l, i, id);
        }
        try w.streams.append(w.gpa, l);
    }

    fn end(w: *World, i: usize) void {
        var l = w.streams.swapRemove(i);
        w.pool.finish(&l);
    }

    /// Every page's holders are the leases mapping it and the store's node holding it; the free list is the rest.
    fn check(w: *const World) !void {
        const n = w.pool.total();
        var refs: [64]u32 = @splat(0);
        var leased: [64]u32 = @splat(0);
        var promised: usize = 0;
        for (w.streams.items) |l| {
            promised += l.promised;
            for (l.ids.items) |id| {
                refs[id] += 1;
                leased[id] += 1;
            }
        }
        held(w.store.tree.root, &refs);
        try std.testing.expectEqualSlices(u32, refs[0..n], w.pool.refs);
        try std.testing.expectEqualSlices(u32, leased[0..n], w.pool.leased);
        try expectEqual(promised, w.pool.promised);
        var seen: [64]bool = @splat(false);
        for (w.pool.free[0..w.pool.nfree]) |id| {
            try expect(!seen[id] and refs[id] == 0);
            seen[id] = true;
        }
        var zero: usize = 0;
        var kept: usize = 0;
        var mapped: usize = 0;
        for (refs[0..n], leased[0..n]) |r, l| {
            zero += @intFromBool(r == 0);
            kept += @intFromBool(r > l);
            mapped += @intFromBool(l > 0);
        }
        try expectEqual(zero, w.pool.nfree);
        try expectEqual(kv.Census{ .total = n, .free = zero, .promised = promised, .kept = kept, .leased = mapped }, w.pool.census());
        const reclaimable = w.pool.reclaimable();
        for (w.pool.marks, refs[0..n], leased[0..n]) |m, r, l| if (m) try expect(r == 1 and l == 0); // never a page in use
        for (0..n + 1) |need| try expectEqual(zero - promised + reclaimable >= need, w.pool.fits(need));
    }

    fn held(node: *const radix.Node, refs: *[64]u32) void {
        for (node.pages) |id| refs[id] += 1;
        for (node.kids.items) |k| held(k, refs);
    }
};

/// One random run: conversations grow turn by turn over a shared block; streams end, fail or are refused at random.
fn run(w: *World, seed: u64, pages: usize) !void {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const family = try gpa.create(Family);
    family.* = .{ .gpa = gpa };
    w.* = .{ .gpa = gpa, .pool = try Pool.init(gpa, pages, layout.pageBytes()), .store = undefined, .family = family };
    w.store = try radix.Store.init(gpa, family.snapshots(), radix.pagesOf(Pool, &w.pool, w.pool.page_bytes), .{ .page = page, .min_gap = 8, .min_prompt = 0, .tail = true });
    w.store.limit(.{ .pages = pages / 2, .snaps = 4 });
    try w.pool.joinReclaim(.{ .ctx = &w.store, .call = World.reclaim, .frees = World.frees });
    var convs: [4][64]u32 = undefined;
    var lens: [4]u32 = @splat(0);
    for (&convs, 0..) |*c, k| for (c, 0..) |*t, i| {
        t.* = if (i < 8) @intCast(i + 1) else @intCast(1000 * (k + 1) + i); // an 8-token block every conversation shares
    };
    for (0..80) |_| {
        _ = arena.reset(.retain_capacity);
        switch (rnd.uintLessThan(u8, 10)) {
            0...4 => { // the next turn of a conversation (an edit now and then: its earlier turn no longer matches)
                const k = rnd.uintLessThan(usize, 4);
                const history = lens[k];
                lens[k] = @min(56, history + 3 + rnd.uintLessThan(u32, 9));
                if (rnd.uintLessThan(u8, 8) == 0) convs[k][rnd.uintLessThan(usize, 48) + 8] +%= 1;
                w.table.fail = rnd.uintLessThan(u8, 10) == 0;
                w.family.fail_save = rnd.uintLessThan(u8, 10) == 0;
                w.family.fail_restore = rnd.uintLessThan(u8, 12) == 0;
                w.admit(arena.allocator(), convs[k][0..lens[k]], history, rnd.uintLessThan(u32, 9)) catch |e| switch (e) {
                    error.LaneMemory => w.refused += 1, // the host requeues it until a stream ends
                    error.UploadFailed => w.failed += 1,
                    else => return e,
                };
            },
            5...7 => if (w.streams.items.len > 0) w.end(rnd.uintLessThan(usize, w.streams.items.len)), // finish or cancel
            8 => w.store.limit(.{ .pages = rnd.uintLessThan(usize, pages), .snaps = rnd.uintLessThan(usize, 6) }),
            else => try w.probe(rnd.uintLessThan(usize, pages + 4)),
        }
        try w.check();
    }
}

test "page accounting: random admits, keeps, resumes, finishes, cancels and failures agree with store ownership" {
    var refused: usize = 0;
    var failed: usize = 0;
    var adopted: usize = 0;
    for (0..300) |seed| {
        var w: World = undefined;
        try run(&w, seed, 24 + seed % 17);
        refused += w.refused;
        failed += w.failed;
        adopted += w.store.tree.counts.hits;
        while (w.streams.items.len > 0) w.end(0);
        try w.check();
        try expect(w.pool.idle()); // the idle server's line: promised 0, free + store == total
        w.store.limit(.{}); // the store cleared
        try w.check();
        for (w.pool.refs) |r| try expectEqual(@as(u32, 0), r);
        try expectEqual(w.pool.total(), w.pool.nfree);
        try expectEqual(@as(usize, 0), w.family.live);
        w.streams.deinit(w.gpa);
        w.store.deinit();
        w.pool.deinit();
        w.gpa.destroy(w.family);
    }
    try expect(refused > 0 and failed > 0 and adopted > 0); // the runs met full pools, failed uploads and resumes
}

/// A legacy family whose save holds pool pages for its copy (as the CUDA ring families' blobs do), one more than free.
const HoldingFamily = struct {
    pool: *Pool,
    fail: bool = false,
    live: usize = 0,

    const State = struct { ids: [8]u32, n: usize };

    fn of(ptr: *anyopaque) *HoldingFamily {
        return @ptrCast(@alignCast(ptr));
    }
    fn snapshots(f: *HoldingFamily) radix.Snapshots {
        return .{ .ptr = f, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } };
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 1;
    }
    fn save(ptr: *anyopaque, _: ?*anyopaque, _: u32) anyerror!radix.Saved {
        const f = of(ptr);
        if (f.fail) return error.CopyFailed;
        const st = try std.testing.allocator.create(State);
        st.n = f.pool.available() + 1; // the pool must reclaim from the store to give them
        if (!f.pool.hold(st.ids[0..st.n])) {
            std.testing.allocator.destroy(st);
            return error.NoCachePages;
        }
        f.live += 1;
        return st;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: radix.Saved) anyerror!void {}
    fn drop(ptr: *anyopaque, saved: radix.Saved) void {
        const f = of(ptr);
        const st: *State = @ptrCast(@alignCast(saved));
        for (st.ids[0..st.n]) |id| f.pool.release(id);
        std.testing.allocator.destroy(st);
        f.live -= 1;
    }
};

fn reclaimStore(ctx: *anyopaque, want: usize) bool {
    const s: *radix.Store = @ptrCast(@alignCast(ctx));
    return s.reclaim(want);
}

test "a legacy save that reclaims pool pages while keeping onto a leaf with no entry never prunes that leaf" {
    var pool = try Pool.init(std.testing.allocator, 6, 1);
    defer pool.deinit();
    var f: HoldingFamily = .{ .pool = &pool };
    var store = try radix.Store.init(std.testing.allocator, f.snapshots(), radix.pagesOf(Pool, &pool, 1), .{ .page = page, .min_gap = 1, .min_prompt = 0 });
    store.limit(.{ .pages = 6, .snaps = 4 });
    try pool.joinReclaim(.{ .ctx = &store, .call = reclaimStore });
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var path: [2]u32 = undefined;
    var first: Lease = .{};
    try pool.promise(&first, 2);
    try pool.cover(&first, 2, null);
    f.fail = true; // a failed save leaves the path in the tree, a leaf with no entry
    try expect(!store.keep(.of(&prompt), 8, null, first.ids.items, &path).held);
    pool.finish(&first); // the leaf's pages are the store's alone: the only ones reclaim could free
    try expectEqual(@as(usize, 2), store.tree.heldPages());
    var second: Lease = .{};
    try pool.promise(&second, 2);
    try pool.cover(&second, 2, null);
    f.fail = false;
    const kept = store.keep(.of(&prompt), 8, null, second.ids.items, &path); // onto that leaf; its save reclaims
    try expect(!kept.held); // the pinned leaf could not be taken, so the save found no page
    try expectEqual(@as(usize, 2), store.tree.heldPages()); // the leaf survived the keep that was writing to it
    try expectEqual(@as(usize, 0), f.live);
    pool.finish(&second);
    pool.leaveReclaim(&store);
    store.deinit();
    try expect(pool.idle() and pool.available() == pool.total());
}

test "an idle page above a running stream's path is not reclaimable: fits, a promise and a run's claim agree" {
    const a = std.testing.allocator;
    var pool = try Pool.init(a, 6, 1);
    defer pool.deinit();
    const family = try a.create(Family);
    defer a.destroy(family);
    family.* = .{ .gpa = a };
    var store = try radix.Store.init(a, family.snapshots(), radix.pagesOf(Pool, &pool, 1), .{ .page = page, .min_gap = 1, .min_prompt = 0 });
    store.limit(.{ .pages = 6, .snaps = 8 });
    try pool.joinReclaim(.{ .ctx = &store, .call = World.reclaim, .frees = World.frees });
    const xy = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 101, 102, 103, 104, 0 };
    const xz = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 201, 202, 203, 204, 0 };
    var path: [3]u32 = undefined;
    var first: Lease = .{};
    try pool.promise(&first, 3);
    try pool.cover(&first, 3, null); // pages 0, 1, 2
    try expect(store.keep(.of(&xy), 12, null, first.ids.items, &path).held);
    pool.finish(&first); // X on 0 and 1, Y on 2: the store's alone
    var running: Lease = .{};
    try pool.promise(&running, 3);
    try pool.cover(&running, 3, null); // pages 3, 4, 5: its own copy of X, then Z
    try expect(store.keep(.of(&xz), 12, null, running.ids.items, &path).held); // X splits off, Y and Z below it
    try expectEqual(@as(u32, 2), pool.holders(5)); // Z: the running stream's and the store's
    try expectEqual(@as(usize, 0), pool.available());
    // Y's page can go; X's two stay while Z, below them, is mapped by a running stream
    try expectEqual(@as(usize, 1), pool.reclaimable());
    try expect(pool.fits(1) and !pool.fits(2));
    try expect(pool.runFits(1) and !pool.runFits(2) and !pool.runFits(3));
    var later: Lease = .{};
    try std.testing.expectError(error.LaneMemory, pool.promise(&later, 2)); // refused, as fits said
    try pool.promise(&later, 1); // Y's page is reclaimed for it
    try expectEqual(@as(?u32, 2), pool.claimRun(&later, 1));
    pool.releaseRun(2, 1);
    pool.finish(&later);
    pool.finish(&running); // Z idle: X goes once Z does
    try expectEqual(@as(usize, 3), pool.reclaimable()); // X's two and Z's
    try expect(pool.runFits(6));
    try expect(store.reclaim(pool.total()));
    try expectEqual(pool.total(), pool.available());
    pool.leaveReclaim(&store);
    store.deinit();
    try expect(pool.idle());
}
