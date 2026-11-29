//! Flash Next's CUDA kept states on disk (--learn-conversations): their image, device copies out and in, the probe.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const lanes = @import("lanes");
const snap = @import("cuda_snap.zig");
const pages_mod = @import("cuda_pages.zig");
const kp = @import("core").kv_prompts;
const rows = api.prompt_cache.rows;
const sh = snap.shape;
const Kv = @import("cuda_kv.zig").Kv;
const Allocator = std.mem.Allocator;

const words = 32; // the n-gram history, the position, whether the MTP head's rows follow
const KeptWords = extern struct { history: [2]i64, at: u64, head: u64 };

/// An engine's --kv-cache format (bf16 where it keeps none, as the host fakes).
fn kvOf(e: anytype) Kv {
    const T = @TypeOf(e);
    const S = if (@typeInfo(T) == .pointer) @typeInfo(T).pointer.child else T;
    return if (@hasField(S, "kv")) e.kv else .bf16;
}

/// The image's parts at `at`: words, then the state's own.
pub fn partsOf(at: u32, head: bool, out: *std.ArrayList(rows.image.Part), a: Allocator) !void {
    try partsOfKv(.bf16, at, if (head) .bf16 else null, out, a);
}

/// partsOf with the attention rows in format `kv` (--kv-cache) and the head's, when `head_kv` is not null, in its own.
pub fn partsOfKv(kv: Kv, at: u32, head_kv: ?Kv, out: *std.ArrayList(rows.image.Part), a: Allocator) !void {
    try out.append(a, .{ .bytes = words });
    try body(kv, at, head_kv, out, a);
}

/// DeltaNet tails and states, each attention piece by layer, the tail, the head's.
fn body(kv: Kv, at: u32, head_kv: ?Kv, out: *std.ArrayList(rows.image.Part), a: Allocator) !void {
    try out.append(a, .{ .bytes = sh.linear * sh.conv });
    try out.append(a, .{ .bytes = sh.linear * sh.state });
    try attention(kv, at, sh.attn, out, a);
    try out.append(a, .{ .bytes = sh.tail });
    if (head_kv) |hk| try attention(hk, at, 1, out, a);
}

/// As cuda_snap.zig's move lays them: every layer's keys, then values, indexer keys, and pooled rows of `ratio`.
fn attention(kv: Kv, at: u32, layers: usize, out: *std.ArrayList(rows.image.Part), a: Allocator) !void {
    for (0..layers) |_| try out.append(a, .{ .bytes = @as(u64, at) * kv.keyRow(), .row = @intCast(kv.keyRow()) });
    for (0..layers) |_| try out.append(a, .{ .bytes = @as(u64, at) * kv.valueRow(), .row = @intCast(kv.valueRow()) });
    for (0..layers) |_| try out.append(a, .{ .bytes = @as(u64, at) * sh.index_row, .row = sh.index_row });
    for (0..layers) |_| try out.append(a, .{ .bytes = @as(u64, at / sh.ratio) * sh.index_row, .row = sh.index_row, .per = sh.ratio });
}

/// The disk tier's view of a Flash Next namespace `F` (native/cuda_kept.zig; its Cuda is the prompt cache's target).
pub fn View(comptime F: type) type {
    return struct {
        pub const Target = F.Cuda;
        pub const State = snap.Snap;
        pub const Words = KeptWords;
        pub const probe_seed: u64 = 0x666e;
        pub const one_rank = true; // the states are one tensor rank's

        /// The formats of the attention rows and of the head's (null: this server does not draft) a state on disk holds:
        /// the engine's --kv-cache, and the head cache's a stream takes whenever it fits (cuda_mtp_draft.zig headPreferred).
        pub fn formats(c: *const Target) struct { Kv, ?Kv } {
            const kv = kvOf(c.engine);
            return .{ kv, if (c.head != null) @import("cuda_mtp_draft.zig").headPreferred(kv) else null };
        }

        pub fn driver(c: *Target) *const cuda.Driver {
            return c.engine.driver;
        }

        pub fn stream(c: *Target) cuda.Stream {
            return c.stream;
        }

        pub fn buffers(st: *const State) [2]?cuda.DeviceBuffer {
            return .{ st.buf, null };
        }

        pub fn drafts(c: *const Target) bool {
            return c.head != null;
        }

        pub fn wordsOf(st: *const State) Words {
            return .{ .history = st.history, .at = st.at, .head = @intFromBool(st.head) };
        }

        /// A state read back stands where it was kept, with the head's rows as kept: else it restores nowhere.
        pub fn setWords(st: *State, w: Words) !void {
            if (w.at != st.at or w.head != @intFromBool(st.head)) return error.KeptWordsDiffer;
            st.history = w.history;
        }

        pub fn parts(c: *const Target, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) !void {
            const kv, const head_kv = formats(c);
            try body(kv, at, head_kv, out, a);
        }

        pub fn save(c: *Target, s: *lanes.Stream, at: u32) !*State {
            return @ptrCast(@alignCast(try F.snap_save(c, s, at)));
        }

        pub fn drop(c: *Target, st: *State) void {
            F.snap_drop(c, st);
        }

        /// A device buffer for `at` tokens with the head's rows if this server drafts, filled by `scatter`.
        pub fn blank(c: *Target, at: u32) !*State {
            const kv, const head_kv = formats(c);
            const st = try c.gpa.create(snap.Snap);
            errdefer c.gpa.destroy(st);
            st.* = .{ .buf = try cuda.DeviceBuffer.alloc(c.engine.driver, snap.bytesKv(at, .full, kv, head_kv)), .at = at, .history = .{ 0, 0 }, .head = head_kv != null, .kv = kv, .head_kv = head_kv orelse .bf16 };
            return st;
        }

        /// A state from a stream that did not draft lacks the head's rows this server's parts name, and one whose head's
        /// rows are in another format (a stream near the full window keeps them in the main one): it stays off disk.
        pub fn whole(c: *const Target, st: *const State) bool {
            return !st.paged and wholeSnap(c, st);
        }

        /// A state of this server's rows: the head's in its format if it drafts, none if not, one rank's whole heads.
        pub fn wholeSnap(c: *const Target, st: *const snap.Snap) bool {
            const kv, const head_kv = formats(c);
            if (st.head != (head_kv != null) or st.rank_id != 0 or !st.heads.eql(.full) or st.kv != kv) return false;
            return if (head_kv) |hk| st.head_kv == hk else true;
        }

        /// What else the states depend on: whether the MTP head's rows are part of them, and the identities' files.
        pub fn facts(c: *const Target) [2]u64 {
            return .{ @intFromBool(c.head != null), if (c.engine.abl) |a| a.hash else 0 };
        }

        /// The native key extends with policyOf under this domain (native/cuda_disk.zig keptKey).
        pub const policy_domain = "flash-cuda-policy-v1";
        pub fn policy(target: anytype) [13]u64 {
            return policyOf(@as(*const Target, @ptrCast(@alignCast(target))));
        }
    };
}

/// TF_KV_SHARE's disk tier: a kept state's attention rows (and the head's) on pool pages, the rest in a paged snapshot
/// (Snap.paged). Its image is Kept's byte for byte, so a state either store wrote reads back into the other.
pub fn SharedKept(comptime F: type) type {
    return struct {
        pub const image: rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .blank_bytes = blankBytes, .scatter = scatter, .whole = whole };
        /// The family the disk tier reads into: states it makes (blank) and drops when a read fails.
        pub const vtable: api.prompt_cache.Snapshots.VTable = .{ .bytes = blankBytes, .save = unsaved, .restore = unrestored, .drop = drop, .rows = &image };

        fn of(ptr: *anyopaque) *F.Cuda {
            return @ptrCast(@alignCast(ptr));
        }

        fn stateOf(saved: api.prompt_cache.Saved) *kp.PagedState {
            return @ptrCast(@alignCast(saved));
        }

        /// The pool's pages as one stream's table would map `ids`.
        fn pagesOf(c: *const F.Cuda, ids: []u32) Pages {
            const pool = c.kv.pool.?;
            const kv, const head_kv = View(F).formats(c);
            return .{ .base = pool.arena.buf.ptr, .tokens = pool.layout.page_tokens, .ids = ids, .kv = kv, .head_kv = head_kv };
        }

        /// The words, then View(F)'s parts: the image native/cuda_kept.zig gives a state in device buffers.
        fn parts(ptr: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) anyerror!void {
            const kv, const head_kv = View(F).formats(of(ptr));
            try partsOfKv(kv, at, head_kv, out, a);
        }

        fn gather(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, out: []u8) anyerror!void {
            const c = of(ptr);
            const w = stateOf(saved);
            try copyPaged(c.engine.driver, c.stream, @ptrCast(@alignCast(w.saved)), pagesOf(c, w.pages), ranges, out, true);
        }

        fn scatter(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, in: []const u8) anyerror!void {
            const c = of(ptr);
            const w = stateOf(saved);
            try copyPaged(c.engine.driver, c.stream, @ptrCast(@alignCast(w.saved)), pagesOf(c, w.pages), ranges, @constCast(in), false);
        }

        /// The pages a state of `at` rows is on: the store's states end at a page edge, a parked stream's anywhere (its
        /// last page partly filled, those rows in the state's own file).
        fn pageCount(c: *const F.Cuda, at: u32) !usize {
            const tokens = c.kv.pool.?.layout.page_tokens;
            return (at + tokens - 1) / tokens;
        }

        /// A paged snapshot for `at` tokens and pool pages the disk tier holds for its rows, filled by `scatter`.
        fn blank(ptr: *anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
            const c = of(ptr);
            const pool = &c.kv.pool.?.pool;
            const kv, const head_kv = View(F).formats(c);
            const st = try snap.prepare(c.gpa, c.engine.driver, at, .{ 0, 0 }, .full, kv, head_kv, true);
            errdefer snap.drop(c.gpa, c.stream, st);
            const w = try pool.gpa.create(kp.PagedState);
            errdefer pool.gpa.destroy(w);
            w.* = .{ .saved = st, .pages = try kp.holdBlob(pool.gpa, pool, try pageCount(c, at)) };
            errdefer kp.dropBlob(pool.gpa, pool, &w.pages);
            // a lazy arena maps a page as it is first used: the pages this read lands in, before any copy
            const owner = c.kv.pool.?;
            const pb = owner.layout.pageBytes();
            for (w.pages) |id| try owner.arena.ensure(@as(u64, id) * pb, pb, c.stream.handle);
            return @ptrCast(w);
        }

        fn blankBytes(ptr: *anyopaque, at: u32) u64 {
            const c = of(ptr);
            const kv, _ = View(F).formats(c);
            const n = pageCount(c, at) catch 0;
            return snap.bytesKv(0, .full, kv, null) + n * c.kv.pool.?.layout.pageBytes();
        }

        /// A state read back that failed: its pages back to the pool, its snapshot freed.
        fn drop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
            const c = of(ptr);
            const pool = &c.kv.pool.?.pool;
            const w = stateOf(saved);
            snap.drop(c.gpa, c.stream, @ptrCast(@alignCast(w.saved))); // drains: no copy into its pages is queued
            kp.dropBlob(pool.gpa, pool, &w.pages);
            pool.gpa.destroy(w);
        }

        /// As Kept.whole, and its rows on pages: every page of its `at` tokens.
        fn whole(ptr: *anyopaque, saved: api.prompt_cache.Saved) bool {
            const c = of(ptr);
            const w = stateOf(saved);
            const st: *const snap.Snap = @ptrCast(@alignCast(w.saved));
            const n = pageCount(c, @intCast(st.at)) catch return false;
            return st.paged and w.pages.len == n and View(F).wholeSnap(c, st);
        }

        fn unsaved(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!api.prompt_cache.Saved {
            return error.DiskTierSaves;
        }

        fn unrestored(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {
            return error.DiskTierRestores;
        }
    };
}

/// The pool pages a paged state's rows sit on, as a stream's table maps them (cuda_pages.Paged without a table).
pub const Pages = struct {
    base: u64,
    tokens: usize,
    ids: []u32,
    kv: Kv,
    head_kv: ?Kv,

    fn paged(p: Pages, d: *const cuda.Driver) pages_mod.Paged {
        return .{ .base = p.base, .table = .{ .d = d, .ptr = 0, .len = 0, .borrowed = true }, .ids = p.ids, .tokens = p.tokens, .own_ids = false, .kv = p.kv, .head = p.head_kv };
    }
};

/// `ranges` of a paged state's image to `host` (out) or from it: the words, then each part where it lives, the
/// DeltaNet pieces and the tail in `st`'s buffer and each row on its page, a page's run of a part's rows a copy.
pub fn copyPaged(d: *const cuda.Driver, stream: cuda.Stream, st: *snap.Snap, p: Pages, ranges: []const rows.image.Range, host: []u8, out: bool) !void {
    errdefer cuda.completion.drain(d, stream, "a failed kept-state copy did not drain");
    if (!st.paged or p.ids.len != (st.at + p.tokens - 1) / p.tokens) return error.BadKeptRange; // a partial last page too
    var list: [8 + 4 * (sh.attn + 1)]rows.image.Part = undefined;
    var fba = std.heap.FixedBufferAllocator.init(std.mem.sliceAsBytes(&list));
    var parts: std.ArrayList(rows.image.Part) = try .initCapacity(fba.allocator(), list.len);
    try partsOfKv(p.kv, @intCast(st.at), p.head_kv, &parts, fba.allocator());
    const pg = p.paged(d);
    var w: KeptWords = .{ .history = st.history, .at = st.at, .head = @intFromBool(st.head) };
    const run_state = sh.linear * (sh.conv + sh.state); // the tail's offset in a buffer without rows
    var o: usize = 0;
    for (ranges) |g| {
        var start: u64 = 0;
        for (parts.items, 0..) |part, i| {
            defer start += part.bytes;
            const lo = @max(g.off, start);
            const hi = @min(g.off + g.len, start + part.bytes);
            if (lo >= hi) continue;
            const h = host[o + @as(usize, @intCast(lo - g.off)) ..][0..@intCast(hi - lo)];
            const rel = lo - start;
            const attn = 4 * sh.attn;
            if (i == 0) {
                if (out) @memcpy(h, std.mem.asBytes(&w)[@intCast(rel)..][0..h.len]) else @memcpy(std.mem.asBytes(&w)[@intCast(rel)..][0..h.len], h);
            } else if (i < 3 or i == 3 + attn) { // the conv windows, the states, the tail: the snapshot's own buffer
                const base: u64 = if (i == 1) 0 else if (i == 2) sh.linear * sh.conv else run_state;
                try oneCopy(d, stream, st.buf.ptr + base + rel, h, out);
            } else {
                const j = if (i < 3 + attn) i - 3 else i - 4 - attn;
                const layer = if (i < 3 + attn) j % sh.attn else sh.attn;
                const kind: pages_mod.Part = @fromBackingInt(@intCast(if (i < 3 + attn) j / sh.attn else j));
                const per = pages_mod.rows(kind, p.tokens);
                var at = rel;
                var hp: usize = 0;
                while (at < hi - start) {
                    const r: usize = @intCast(at / part.row);
                    const within = at % part.row;
                    const n = @min(hi - start - at, (per - r % per) * part.row - within);
                    try oneCopy(d, stream, pg.rowAt(layer, kind, r) + within, h[hp..][0..@intCast(n)], out);
                    at += n;
                    hp += @intCast(n);
                }
            }
        }
        if (g.off + g.len > start) return error.BadKeptRange;
        o += @intCast(g.len);
    }
    try stream.synchronize(); // `host` is the store's staging, reused by its next piece
    if (out) return;
    if (w.at != st.at or w.head != @intFromBool(st.head)) return error.KeptWordsDiffer;
    st.history = w.history;
}

fn oneCopy(d: *const cuda.Driver, stream: cuda.Stream, dev: u64, h: []u8, out: bool) !void {
    if (out) return d.check(d.api.cuMemcpyDtoHAsync_v2(h.ptr, dev, h.len, stream.handle), "cuMemcpyDtoHAsync");
    try d.check(d.api.cuMemcpyHtoDAsync_v2(dev, h.ptr, h.len, stream.handle), "cuMemcpyHtoDAsync");
}

/// What a prompt pass that writes a kept state was resolved with at load: its rows, kernel forms and expert grids.
pub fn policyOf(c: anytype) [13]u64 {
    const e = c.engine;
    const k = &e.batch_k;
    const f = k.forms;
    var grids = std.hash.Wyhash.init(0); // resident blocks a grid takes, which pick the experts' decode forms
    grids.update(std.mem.asBytes(&k.nvfp4.resident));
    grids.update(std.mem.asBytes(&k.fp8.resident));
    if (k.expert_tile) |x| grids.update(std.mem.asBytes(&x.resident));
    grids.update(std.mem.asBytes(&k.native_lane.prompt_sms)); // a BF16 prompt tile runs over half these SMs' worth
    // TF_FLASHNEXT_PROMPT_MX128: the MXFP8 projections on the relaxed prompt tile; the exact-order one keeps the exact
    // kernels' bits, so TF_FLASHNEXT_PROMPT_MX_EXACT=1 keys as 0 does
    const mx_min_n: usize = if (f.mx_exact) 0 else f.mx_min_n;
    grids.update(std.mem.asBytes(&mx_min_n));
    return .{
        // TF_FLASHNEXT_CHUNK_SOLO and _CHUNK as resolved: a pass's rows alone, and beside a decoding stream
        e.chunk,
        e.busy_chunk,
        // TF_FLASHNEXT_GDN_FUSED, and TF_FLASHNEXT_GDN_CHAIN_TPR in bit 1 (unset leaves the key as it was)
        @intFromBool(f.gdn_fused) | @as(u64, @intFromBool(f.gdn_chain_tpr)) << 1,
        // TF_FLASHNEXT_HC_FUSE, and TF_FLASHNEXT_READOUT_FUSED in bit 1
        @intFromBool(f.hc_fuse) | @as(u64, @intFromBool(f.readout_fused)) << 1,
        @intFromBool(f.in_pass),
        f.readout_rows,
        f.fact_rows,
        // TF_FLASHNEXT_PROMPT_EXPERT_TILE, _PROMPT_BF16 and TF_NVFP4_DECODE_WARPS as the kernels loaded
        if (k.expert_tile) |x| 1 + @as(u64, @backingInt(x.selection)) else 0,
        @intFromBool(k.native_lane.prompt != null),
        // TF_QMMF_HALF_BELOW: a pass of 16 rows or fewer takes the lane's 32-column BF16 and MXFP8 tile below it
        k.native_lane.half_below,
        k.nvfp4.warps,
        grids.final(),
        // a captured set in use, and the entries TF_FLASHNEXT_OWNED runs on our glue beside it
        if (c.set != null) 1 + @as(u64, c.glue.mixed) else 0,
    };
}

test {
    _ = @import("cuda_disk_share_test.zig");
}

test "the image covers a state's device bytes once, its rows split into 256-token blocks, with and without the head" {
    const a = std.testing.allocator;
    for (std.enums.values(Kv)) |kv| for ([_]?Kv{ null, kv, .bf16 }) |head| for ([_]u32{ 1, 3, 256, 1000, 4137 }) |at| {
        var parts: std.ArrayList(rows.image.Part) = .empty;
        defer parts.deinit(a);
        try partsOfKv(kv, at, head, &parts, a);
        try std.testing.expect(rows.image.valid(parts.items, at, rows.block_tokens));
        try std.testing.expectEqual(words + snap.bytesKv(at, .full, kv, head), rows.image.imageBytes(parts.items));
    };
    // the bf16 image is the one partsOf always named
    for ([_]bool{ false, true }) |head| {
        var x: std.ArrayList(rows.image.Part) = .empty;
        defer x.deinit(a);
        var y: std.ArrayList(rows.image.Part) = .empty;
        defer y.deinit(a);
        try partsOf(1000, head, &x, a);
        try partsOfKv(.bf16, 1000, if (head) .bf16 else null, &y, a);
        try std.testing.expectEqualSlices(rows.image.Part, x.items, y.items);
        for (x.items[3..][0 .. 2 * sh.attn]) |p| try std.testing.expectEqual(@as(u32, @intCast(sh.kv_row)), p.row);
    }
}

test "the image's parts are cuda_snap.move's pieces in its order: sizes, offsets and rows, with and without the head" {
    const a = std.testing.allocator;
    for (std.enums.values(Kv)) |kv| for ([_]?Kv{ null, kv, .bf16 }) |head| for ([_]u32{ 0, 1, 3, 4, 255, 256, 1000, 4136, 4137 }) |at| {
        var parts: std.ArrayList(rows.image.Part) = .empty;
        defer parts.deinit(a);
        try partsOfKv(kv, at, head, &parts, a);
        try std.testing.expectEqual(@as(u64, words), parts.items[0].bytes);
        const o = snap.orderKv(at, .full, kv, head);
        var i: usize = 1;
        var off: u64 = words; // the image's offset; move's buffer offset is this less the words
        var moved: u64 = 0;
        for (o.p[0..o.len]) |p| {
            if (p.row == 0) { // the DeltaNet's pieces and the tail: one part of every layer's bytes
                try std.testing.expectEqual(@as(u64, p.layers * p.n), parts.items[i].bytes);
                try std.testing.expectEqual(@as(u32, 0), parts.items[i].row);
                off += parts.items[i].bytes;
                moved += p.layers * p.n;
                i += 1;
                continue;
            }
            for (0..p.layers) |_| { // each layer's rows: keys, values, indexer keys, pooled blocks
                const x = parts.items[i];
                try std.testing.expectEqual(@as(u64, p.n), x.bytes);
                try std.testing.expectEqual(@as(u64, p.row), x.row);
                try std.testing.expectEqual(@as(u64, p.per), x.per);
                try std.testing.expectEqual(off - words, moved);
                off += x.bytes;
                moved += p.n;
                i += 1;
            }
        }
        try std.testing.expectEqual(parts.items.len, i);
        try std.testing.expectEqual(@as(u64, snap.bytesKv(at, .full, kv, head)), moved);
        try std.testing.expectEqual(rows.image.imageBytes(parts.items), off);
    };
}
