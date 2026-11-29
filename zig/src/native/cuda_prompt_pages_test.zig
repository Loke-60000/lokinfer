//! TF_KV_SHARE's adapter on host fakes over a real pool: kept prompts, the disk tier and park records.
const std = @import("std");
const core = @import("core");
const pages = @import("cuda_prompt_pages.zig");
const Adapter = pages.Adapter;
const could = pages.could;
const hint = pages.hint;
const kv = core.kv_pool;
const hooks = core.kv_prompts;
const pc = @import("engine_api").prompt_cache;
const rows = pc.rows;
const Allocator = std.mem.Allocator;
const testing = std.testing;

/// A family over a real pool whose states are a byte each, its pages its streams' (a host test's stand-in).
const Fake = struct {
    pool: kv.Pool,
    prompts: ?hooks.Prompts = null,
    saved: u8 = 0,
    restored: ?*anyopaque = null,

    fn of(p: *anyopaque) *Fake {
        return @ptrCast(@alignCast(p));
    }
    pub fn share_pool(p: *anyopaque) ?*kv.Pool {
        return &of(p).pool;
    }
    pub fn share_attach(p: *anyopaque, prompts: ?hooks.Prompts) void {
        of(p).prompts = prompts;
    }
    pub fn snap_bytes(_: *anyopaque, _: u32) u64 {
        return 1;
    }
    pub fn snap_save(p: *anyopaque, _: ?*anyopaque, _: u32) anyerror!*anyopaque {
        return @ptrCast(&of(p).saved);
    }
    pub fn snap_restore(p: *anyopaque, _: ?*anyopaque, saved: *anyopaque) anyerror!void {
        of(p).restored = saved;
    }
    pub fn snap_drop(_: *anyopaque, _: *anyopaque) void {}
    pub const snap_lookahead: u32 = 0;
};

test "TF_KV_SHARE's adapter: a kept prompt's pages resume a later one, adopted; closing gives every page back" {
    var f: Fake = .{ .pool = try kv.Pool.init(testing.allocator, 8, 1) };
    defer f.pool.deinit();
    const x = (try Adapter.open(Fake, testing.allocator, &f, 4, 4)).?;
    const p = f.prompts.?;
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    var lease: kv.Lease = .{};
    try f.pool.promise(&lease, 3);
    try f.pool.cover(&lease, 3, null);
    var path: [2]u32 = undefined;
    var owner: u8 = 0;
    try testing.expectEqual(@as(usize, 2), p.keep(.of(&prompt), 8, &owner, lease.ids.items[0..2], &path));
    try testing.expectEqualSlices(u32, lease.ids.items[0..2], &path);
    f.pool.finish(&lease);
    var adopt: std.ArrayList(u32) = .empty;
    defer adopt.deinit(testing.allocator);
    const plan = try p.begin(.of(&prompt), 10, &.{}, &owner, &adopt);
    defer p.free(plan.marks);
    try testing.expectEqual(@as(u32, 8), plan.from);
    try testing.expectEqualSlices(u32, &path, adopt.items);
    try testing.expect(f.restored != null);
    for (adopt.items) |id| f.pool.release(id);
    x.close();
    try testing.expect(f.prompts == null and f.pool.idle() and f.pool.available() == 8);
}

test "TF_KV_SHARE's adapter: a picture under the same key words reaches the store, so text pages share and image pages don't" {
    var f: Fake = .{ .pool = try kv.Pool.init(testing.allocator, 8, 1) };
    defer f.pool.deinit();
    const x = (try Adapter.open(Fake, testing.allocator, &f, 4, 4)).?;
    defer x.close();
    const p = f.prompts.?;
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }; // rows 4..8 an image's, its key words alike for any picture
    const a = [_]hooks.Image{.{ .at = 4, .tokens = 4, .gh = 2, .gw = 2, .hash = 0xa }};
    const b = [_]hooks.Image{.{ .at = 4, .tokens = 4, .gh = 2, .gw = 2, .hash = 0xb }};
    var qa: hooks.Query = .of(&prompt);
    qa.images = &a;
    var qb: hooks.Query = .of(&prompt);
    qb.images = &b;
    var la: kv.Lease = .{};
    defer f.pool.finish(&la);
    try f.pool.promise(&la, 2);
    try f.pool.cover(&la, 2, null);
    var lb: kv.Lease = .{};
    defer f.pool.finish(&lb);
    try f.pool.promise(&lb, 2);
    try f.pool.cover(&lb, 2, null);
    var path: [2]u32 = undefined;
    var owner: u8 = 0;
    try testing.expectEqual(@as(usize, 2), p.keep(qa, 8, &owner, la.ids.items, &path));
    try testing.expectEqual(@as(usize, 2), p.keep(qb, 8, &owner, lb.ids.items, &path));
    try testing.expectEqual(la.ids.items[0], path[0]); // the text page: a's
    try testing.expectEqual(lb.ids.items[1], path[1]); // the image's page: b's own
    var adopt: std.ArrayList(u32) = .empty;
    defer adopt.deinit(testing.allocator);
    const plan = try p.begin(qa, 10, &.{}, &owner, &adopt); // a again resumes a's pages
    defer p.free(plan.marks);
    try testing.expectEqualSlices(u32, la.ids.items, adopt.items);
    for (adopt.items) |id| f.pool.release(id);
}

test "TF_KV_SHARE: a state past the unpaged cache's whole budget names it where the family on pages could keep it" {
    const l: kv.Layout = .{ .fixed_bytes = 0, .token_bytes = 1, .page_tokens = 4, .snap_bytes = 0 };
    const paged: struct { layout: ?kv.Layout } = .{ .layout = l };
    const windows: struct { layout: ?kv.Layout } = .{ .layout = null };
    try testing.expect(std.mem.indexOf(u8, hint(Fake, paged), "TF_KV_SHARE=n") != null);
    try testing.expectEqualStrings("", hint(Fake, windows)); // a window a stream: the store cannot share
    try testing.expectEqualStrings("", hint(struct {}, paged)); // a family without the store's hooks
}

/// A host family on a real pool: 16 own bytes a state, 4-byte token rows on 256-token pages, TF_KV_SHARE's disk image.
const Paged = struct {
    pool: kv.Pool,
    mem: [8][256 * row]u8 = @splat(@splat(0)),
    prompts: ?hooks.Prompts = null,
    restored: ?*State = null,

    const row = 4;
    const State = struct { at: u32, own: [16]u8, whole: bool = true };

    fn of(p: *anyopaque) *Paged {
        return @ptrCast(@alignCast(p));
    }
    pub fn share_pool(p: *anyopaque) ?*kv.Pool {
        return &of(p).pool;
    }
    pub fn share_attach(p: *anyopaque, prompts: ?hooks.Prompts) void {
        of(p).prompts = prompts;
    }
    pub fn snap_bytes(_: *anyopaque, _: u32) u64 {
        return 16;
    }
    pub fn snap_save(_: *anyopaque, _: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const st = try testing.allocator.create(State);
        st.* = .{ .at = at, .own = undefined };
        for (&st.own, 0..) |*b, i| b.* = @intCast(i * 7 + at % 251);
        return st;
    }
    pub fn snap_restore(p: *anyopaque, _: ?*anyopaque, saved: *anyopaque) anyerror!void {
        of(p).restored = @ptrCast(@alignCast(saved));
    }
    pub fn snap_drop(_: *anyopaque, saved: *anyopaque) void {
        testing.allocator.destroy(@as(*State, @ptrCast(@alignCast(saved))));
    }
    pub const snap_lookahead: u32 = 0;

    pub const share_disk = struct {
        const image: rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter, .whole = whole };

        /// As a family's whole check: a state labelled other than the engine's kept ones is refused.
        fn whole(_: *anyopaque, saved: pc.Saved) bool {
            const w: *hooks.PagedState = @ptrCast(@alignCast(saved));
            return @as(*State, @ptrCast(@alignCast(w.saved))).whole;
        }
        pub const vtable: pc.Snapshots.VTable = .{ .bytes = snap_bytes, .save = snap_save, .restore = snap_restore, .drop = drop, .rows = &image };

        fn parts(_: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) anyerror!void {
            try out.append(a, .{ .bytes = 16 });
            try out.append(a, .{ .bytes = @as(u64, at) * row, .row = row });
        }
        /// Byte `off` of a paged state's image: its own bytes, then each row on its page.
        fn byte(p: *Paged, w: *hooks.PagedState, off: u64) *u8 {
            const st: *State = @ptrCast(@alignCast(w.saved));
            if (off < 16) return &st.own[@intCast(off)];
            const r: usize = @intCast((off - 16) / row);
            return &p.mem[w.pages[r / 256]][(r % 256) * row + @as(usize, @intCast((off - 16) % row))];
        }
        fn gather(ptr: *anyopaque, saved: pc.Saved, ranges: []const rows.image.Range, out: []u8) anyerror!void {
            var o: usize = 0;
            for (ranges) |g| for (0..g.len) |k| {
                out[o] = byte(of(ptr), @ptrCast(@alignCast(saved)), g.off + k).*;
                o += 1;
            };
        }
        fn scatter(ptr: *anyopaque, saved: pc.Saved, ranges: []const rows.image.Range, in: []const u8) anyerror!void {
            var o: usize = 0;
            for (ranges) |g| for (0..g.len) |k| {
                byte(of(ptr), @ptrCast(@alignCast(saved)), g.off + k).* = in[o];
                o += 1;
            };
        }
        fn blank(ptr: *anyopaque, at: u32) anyerror!pc.Saved {
            const pool = &of(ptr).pool;
            const st = try testing.allocator.create(State);
            errdefer testing.allocator.destroy(st);
            st.* = .{ .at = at, .own = @splat(0) };
            const w = try pool.gpa.create(hooks.PagedState);
            errdefer pool.gpa.destroy(w);
            w.* = .{ .saved = st, .pages = try hooks.holdBlob(pool.gpa, pool, (at + 255) / 256) };
            return w;
        }
        fn drop(ptr: *anyopaque, saved: pc.Saved) void {
            const pool = &of(ptr).pool;
            const w: *hooks.PagedState = @ptrCast(@alignCast(saved));
            snap_drop(ptr, w.saved);
            hooks.dropBlob(pool.gpa, pool, &w.pages);
            pool.gpa.destroy(w);
        }
    };
};

test "TF_KV_SHARE's disk tier: a state the tree evicts is written, its pages go, and a lookup reads it back byte for byte" {
    const a = testing.allocator;
    var f: Paged = .{ .pool = try kv.Pool.init(a, 8, 256 * Paged.row) };
    defer f.pool.deinit();
    const x = (try Adapter.open(Paged, a, &f, 256, 4)).?;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
    defer a.free(root);
    const p = f.prompts.?;
    try x.attachDisk(Paged, .{ .root = root, .identity = 7, .cap = 1 << 30, .floor = 0, .daily = 1 << 30, .spill = .evicted, .sync_writes = true }, 0);
    var prompt: [520]u32 = undefined;
    for (&prompt, 0..) |*tk, i| tk.* = @intCast(1000 + i);
    // a stream's two pages of rows, kept at 512 (a state of 16 bytes beside them)
    var lease: kv.Lease = .{};
    try f.pool.promise(&lease, 2);
    try f.pool.cover(&lease, 2, null);
    for (lease.ids.items, 0..) |id, k| for (&f.mem[id], 0..) |*b, i| {
        b.* = @truncate(i * 31 + k * 5 + 3);
    };
    const before = f.mem;
    const ids = [2]u32{ lease.ids.items[0], lease.ids.items[1] };
    var path: [2]u32 = undefined;
    var owner: u8 = 0;
    try testing.expectEqual(@as(usize, 2), p.keep(.of(&prompt), 512, &owner, lease.ids.items, &path));
    f.pool.finish(&lease);
    var want: [16]u8 = undefined;
    for (&want, 0..) |*b, i| b.* = @intCast(i * 7 + 512 % 251);
    // evicted: written first, then its pages back to the pool and its snapshot gone
    try testing.expect(x.store.tree.evictLeaf());
    try testing.expectEqual(@as(usize, 1), x.disk.?.states.items.len);
    try testing.expectEqual(@as(usize, 8), f.pool.available());
    for (ids) |id| @memset(&f.mem[id], 0xee); // the freed pages reused by someone else
    // a later prompt reads it back into pages it holds, and resumes there with its rows and its own bytes as kept
    var adopt: std.ArrayList(u32) = .empty;
    defer adopt.deinit(a);
    const plan = try p.begin(.of(&prompt), 520, &.{}, &owner, &adopt);
    try testing.expectEqual(@as(u32, 512), plan.from);
    try testing.expectEqual(@as(usize, 2), adopt.items.len);
    try testing.expectEqualSlices(u8, &want, &f.restored.?.own);
    for (adopt.items, ids) |id, old| try testing.expectEqualSlices(u8, &before[old], &f.mem[id]);
    for (adopt.items) |id| f.pool.release(id);
    p.free(plan.marks);
    x.close();
    try testing.expect(f.pool.idle() and f.pool.available() == 8);
}

test "TF_KV_SHARE's disk tier written behind: the eviction returns at once, its pages held and never counted free, a lookup waits for the write" {
    const a = testing.allocator;
    var f: Paged = .{ .pool = try kv.Pool.init(a, 8, 256 * Paged.row) };
    defer f.pool.deinit();
    const x = (try Adapter.open(Paged, a, &f, 256, 4)).?;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
    defer a.free(root);
    const p = f.prompts.?;
    try x.attachDisk(Paged, .{ .root = root, .identity = 7, .cap = 1 << 30, .floor = 0, .daily = 1 << 30, .spill = .evicted, .sync_writes = true }, 0);
    try rows.behind.open(x.disk.?); // TENSORFOLD_ROWS_ASYNC=1
    const r = x.disk.?;
    var prompt: [520]u32 = undefined;
    for (&prompt, 0..) |*tk, i| tk.* = @intCast(1000 + i);
    var lease: kv.Lease = .{};
    try f.pool.promise(&lease, 2);
    try f.pool.cover(&lease, 2, null);
    for (lease.ids.items, 0..) |id, k| for (&f.mem[id], 0..) |*b, i| {
        b.* = @truncate(i * 31 + k * 5 + 3);
    };
    const before = f.mem;
    const ids = [2]u32{ lease.ids.items[0], lease.ids.items[1] };
    var path: [2]u32 = undefined;
    var owner: u8 = 0;
    try testing.expectEqual(@as(usize, 2), p.keep(.of(&prompt), 512, &owner, lease.ids.items, &path));
    f.pool.finish(&lease);
    try testing.expectEqual(@as(usize, 2), f.pool.reclaimable());
    // evicted: handed to the writer, nothing written yet, its pages held for it and no page counted as eviction's
    try testing.expect(x.store.tree.evictLeaf());
    try testing.expectEqual(@as(usize, 0), r.states.items.len);
    try testing.expectEqual(@as(usize, 6), f.pool.available());
    try testing.expectEqual(@as(usize, 0), f.pool.reclaimable());
    try testing.expect(!f.pool.fits(7));
    var later: kv.Lease = .{};
    try testing.expectError(error.LaneMemory, f.pool.promise(&later, 7)); // refused, as fits said: it waits
    // a lookup of the same conversation waits for the write, then reads it back into pages it holds
    var adopt: std.ArrayList(u32) = .empty;
    defer adopt.deinit(a);
    const plan = try p.begin(.of(&prompt), 520, &.{}, &owner, &adopt);
    try testing.expectEqual(@as(usize, 1), r.states.items.len);
    try testing.expectEqual(@as(u32, 512), plan.from);
    for (adopt.items, ids) |id, old| try testing.expectEqualSlices(u8, &before[old], &f.mem[id]);
    for (adopt.items) |id| f.pool.release(id);
    p.free(plan.marks);
    try testing.expect(!r.behind.?.busy());
    // a second eviction left in flight: closing writes it, then gives every page back
    try testing.expect(x.store.tree.evictLeaf());
    try testing.expect(r.behind.?.busy());
    x.close();
    try testing.expect(f.pool.idle() and f.pool.available() == 8);
}

test "TENSORFOLD_PREEMPT_TURN: a park record holds the stream's pages until copied out, then reads back into new pages byte for byte, its partial last page too" {
    const a = testing.allocator;
    var f: Paged = .{ .pool = try kv.Pool.init(a, 8, 256 * Paged.row) };
    defer f.pool.deinit();
    const x = (try Adapter.open(Paged, a, &f, 256, 4)).?;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
    defer a.free(root);
    const p = f.prompts.?;
    try x.attachDisk(Paged, .{ .root = root, .identity = 7, .cap = 1 << 30, .floor = 0, .daily = 1 << 30, .spill = .evicted, .sync_writes = true }, 0);
    const r = x.disk.?;
    var tokens: [301]u32 = undefined;
    for (&tokens, 0..) |*tk, i| tk.* = @intCast(2000 + i);
    var lease: kv.Lease = .{};
    try f.pool.promise(&lease, 2);
    try f.pool.cover(&lease, 2, null);
    for (lease.ids.items, 0..) |id, k| for (&f.mem[id], 0..) |*b, i| {
        b.* = @truncate(i * 29 + k * 3 + 1);
    };
    const before = f.mem;
    const ids = [2]u32{ lease.ids.items[0], lease.ids.items[1] };
    // refused at once while the stream holds its lane, so it keeps running instead of failing later on its return
    try rows.behind.open(r);
    const unwhole = try Paged.snap_save(&f, null, 300);
    @as(*Paged.State, @ptrCast(@alignCast(unwhole))).whole = false;
    try testing.expectError(error.NotWhole, p.vtable.park.?(p.ctx, .{ .serial = 8, .tokens = &tokens, .spans = &.{.{ 200, 300 }}, .at = 300, .saved = unwhole, .pages = lease.ids.items }));
    try testing.expectEqual(@as(?rows.park.Phase, null), rows.park.phase(r, 8));
    try testing.expectEqual(@as(u32, 1), f.pool.holders(lease.ids.items[0])); // nothing held for it
    rows.behind.close(r);
    // without the writer thread a park is refused, its snapshot dropped, nothing held
    try testing.expectError(error.RowsSync, p.vtable.park.?(p.ctx, .{ .serial = 9, .tokens = &tokens, .spans = &.{.{ 200, 300 }}, .at = 300, .saved = try Paged.snap_save(&f, null, 300), .pages = lease.ids.items }));
    try rows.behind.open(r); // TENSORFOLD_ROWS_ASYNC=1
    const saved = try Paged.snap_save(&f, null, 300);
    const want = @as(*Paged.State, @ptrCast(@alignCast(saved))).own;
    try p.vtable.park.?(p.ctx, .{ .serial = 1, .tokens = &tokens, .spans = &.{.{ 200, 300 }}, .at = 300, .saved = saved, .pages = lease.ids.items });
    f.pool.finish(&lease); // the lane closes: its pages stay held for the copy, neither free nor eviction's
    try testing.expectEqual(@as(usize, 6), f.pool.available());
    try testing.expectEqual(@as(usize, 0), f.pool.reclaimable());
    try testing.expect(p.vtable.parking.?(p.ctx));
    try testing.expectEqual(@as(usize, 2), r.behind.?.coming(x.store.tree.pages)); // they come back without a request ending
    try testing.expectError(error.Pending, p.vtable.unpark.?(p.ctx, 1));
    while (rows.park.phase(r, 1).? == .writing) if (!rows.behind.pump(r)) rows.write.io.nap();
    try testing.expectEqual(rows.park.Phase.ready, rows.park.phase(r, 1).?);
    try testing.expect(!p.vtable.parking.?(p.ctx));
    try testing.expectEqual(@as(usize, 8), f.pool.available());
    for (ids) |id| @memset(&f.mem[id], 0xee); // the pages reused by another stream meanwhile
    const back = try p.vtable.unpark.?(p.ctx, 1);
    try testing.expectEqual(@as(usize, 2), back.pages.len);
    try testing.expectEqualSlices(u8, &want, &@as(*Paged.State, @ptrCast(@alignCast(back.saved))).own);
    try testing.expectEqualSlices(u8, &before[ids[0]], &f.mem[back.pages[0]]);
    try testing.expectEqualSlices(u8, before[ids[1]][0 .. 44 * Paged.row], f.mem[back.pages[1]][0 .. 44 * Paged.row]); // rows 256..300
    for (back.pages) |id| f.pool.release(id);
    f.pool.gpa.free(back.pages);
    Paged.snap_drop(&f, back.saved);
    p.vtable.drop_park.?(p.ctx, 1);
    try testing.expectEqual(@as(?rows.park.Phase, null), rows.park.phase(r, 1));
    x.close();
    try testing.expect(f.pool.idle() and f.pool.available() == 8);
}

test "TENSORFOLD_PREEMPT_TURN: parked streams come back on an idle engine once their records are written and read ahead (they waited forever once the read was in)" {
    const a = testing.allocator;
    var f: Paged = .{ .pool = try kv.Pool.init(a, 8, 256 * Paged.row) };
    defer f.pool.deinit();
    const x = (try Adapter.open(Paged, a, &f, 256, 4)).?;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
    defer a.free(root);
    const p = f.prompts.?;
    try x.attachDisk(Paged, .{ .root = root, .identity = 7, .cap = 1 << 30, .floor = 0, .daily = 1 << 30, .spill = .evicted, .sync_writes = true }, 0);
    const r = x.disk.?;
    try rows.behind.open(r); // TENSORFOLD_ROWS_ASYNC=1
    _ = try rows.prefetch.make(r, testing.io, .{}); // the serving host's reads ahead
    var tokens: [301]u32 = undefined;
    for (&tokens, 0..) |*tk, i| tk.* = @intCast(3000 + i);
    // three streams park, each its own page; then nothing decodes, as on a host whose every stream is parked
    var owns: [3][16]u8 = undefined;
    for (0..3) |k| {
        var lease: kv.Lease = .{};
        try f.pool.promise(&lease, 1);
        try f.pool.cover(&lease, 1, null);
        @memset(&f.mem[lease.ids.items[0]], @intCast(0x40 + k));
        const saved = try Paged.snap_save(&f, null, @intCast(30 + k));
        owns[k] = @as(*Paged.State, @ptrCast(@alignCast(saved))).own;
        try p.vtable.park.?(p.ctx, .{ .serial = k + 1, .tokens = tokens[0 .. 31 + k], .spans = &.{}, .at = @intCast(30 + k), .saved = saved, .pages = lease.ids.items });
        f.pool.finish(&lease);
    }
    // the idle engine's turn, over and over: the writer pumped, then each parked stream asked to come back
    var back: [3]?hooks.PagedState = @splat(null);
    var turns: usize = 0;
    while (turns < 20_000) : (turns += 1) {
        _ = rows.behind.pump(r);
        var all = true;
        for (&back, 1..) |*b, serial| if (b.* == null) {
            b.* = p.vtable.unpark.?(p.ctx, serial) catch |err| switch (err) {
                error.Pending => null,
                else => return err,
            };
            all = all and b.* != null;
        };
        if (all) break;
        rows.write.io.nap();
    }
    try testing.expect(turns < 20_000); // every one came back
    for (back, 0..) |b, k| {
        const st = b.?;
        try testing.expectEqualSlices(u8, &owns[k], &@as(*Paged.State, @ptrCast(@alignCast(st.saved))).own);
        try testing.expectEqual(@as(u8, @intCast(0x40 + k)), f.mem[st.pages[0]][0]);
        for (st.pages) |id| f.pool.release(id);
        f.pool.gpa.free(st.pages);
        Paged.snap_drop(&f, st.saved);
        p.vtable.drop_park.?(p.ctx, k + 1);
    }
    try testing.expectEqual(@as(usize, 0), r.fetch.?.snapshot().held_reads); // each read ahead let go once read back
    x.close();
    try testing.expect(f.pool.idle() and f.pool.available() == 8);
}
