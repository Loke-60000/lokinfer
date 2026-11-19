//! --kv-cache fp8 on the device: the quantizing write (fn_attn_prep_kv8) against cuda_kv.zig's model of the format, the
//! widening reads (fn_attn_chunks_kv8, fn_attn_fused_kv8) against the bf16 kernels run on the dequantized rows, and the
//! paged (TF_FLASHNEXT_KV_PAGES) and one-launch lanes (TF_FLASHNEXT_ATTN_LANES) forms against the contiguous fp8 ones,
//! byte for byte; `runKv4` the same over TF_FLASHNEXT_KV4's NVFP4 rows (the _kv8v4 and _kv4 kernels, cuda_kv4.zig).
const std = @import("std");
const cuda = @import("cuda");
const flash = @import("flashnext");
const check = @import("check.zig");
const rig = @import("flashnext_rig.zig");

const kvf = flash.kv_format;
const Rig = rig.Rig;
const bf = rig.bf;

const q_heads = 24;
const kv_heads = 2;
const head_dim = 256;
const index_heads = 4;
const index_dim = 128;
const half = 32;
const proj_n = 13952;
const eps: f32 = 1e-6;
const cap = 3072;
const idw = 2052;
const nch = 5;
const Kv = kvf.Kv;
/// The paged checks' positions a page: no 512-key chunk divides it.
const ptok = 48;

/// A page's bytes in format `kv`: its positions' key rows, value rows, indexer keys, then pooled rows.
fn pageBytes(kv: Kv) usize {
    return ptok * (kv.keyRow() + kv.valueRow() + index_dim * 2) + ptok / 4 * index_dim * 2;
}

/// A check's name with its format's in front.
fn label(r: *Rig, kv: Kv, what: []const u8) []const u8 {
    return std.fmt.allocPrint(r.a, "{s} {s}", .{ @tagName(kv), what }) catch what;
}

fn inverse(r: *Rig) ![]f32 {
    const inv = try r.a.alloc(f32, half);
    for (inv, 0..) |*o, i| o.* = @floatCast(std.math.pow(f64, 10_000_000.0, -@as(f64, @floatFromInt(i)) / half));
    return inv;
}

fn f32of(h: u16) f32 {
    return @floatCast(bf(h));
}

/// Reversed pages of `ptok` positions for `cap` positions: the device table and the host ids, pages of `page` bytes.
const Pages = struct {
    ids: []i32,
    table: u64,
    page: usize = 0,

    fn init(r: *Rig) !Pages {
        const ids = try r.a.alloc(i32, cap / ptok);
        for (ids, 0..) |*id, i| id.* = @intCast(ids.len - 1 - i);
        return .{ .ids = ids, .table = try r.dev(std.mem.sliceAsBytes(ids)) };
    }

    fn of(p: Pages, kv: Kv) Pages {
        var q = p;
        q.page = pageBytes(kv);
        return q;
    }

    fn pg(p: Pages) flash.Pg {
        return .{ .pt = p.table, .ps = @intCast(p.page / 2), .ptok = ptok };
    }

    /// Byte offset of position `pos`'s row of `row` bytes in a page part starting `part` bytes into the page.
    fn at(p: Pages, pos: usize, part: usize, row: usize) usize {
        return @as(usize, @intCast(p.ids[pos / ptok])) * p.page + part + pos % ptok * row;
    }
};

/// The write: the bf16 kernel's key and value rows through the model must be the fp8 kernel's bytes, and everything else it writes
/// (queries, indexer queries and keys) the bf16 kernel's bytes; the paged write the contiguous one's rows.
fn prep(r: *Rig, g: *const flash.Glue, pages: Pages) !void {
    const kv = g.narrow;
    const key_row = kv.keyRow();
    const value_row = kv.valueRow();
    const ks = key_row / kv_heads;
    const vs = value_row / kv_heads;
    const rows = 17;
    const pos0 = 700;
    const p = r.bfs(rows * proj_n, 2);
    // row 1's values are all zero (a zero row: scale 2^-126, zero codes)
    const v_at = q_heads * 2 * head_dim + kv_heads * head_dim;
    @memset(p[proj_n + v_at ..][0 .. kv_heads * head_dim], 0);
    const qw = r.f32s(head_dim, 0.5, 1.5);
    const kw = r.f32s(head_dim, 0.5, 1.5);
    const iw = r.f32s(index_dim, 0.5, 1.5);
    const inv = try inverse(r);
    const dp = try r.dev(std.mem.sliceAsBytes(p));
    const dpos = try r.dev(std.mem.sliceAsBytes(&[_]i32{ pos0, 0, 0, 0 }));
    const dqw = try r.dev(std.mem.sliceAsBytes(qw));
    const dkw = try r.dev(std.mem.sliceAsBytes(kw));
    const diw = try r.dev(std.mem.sliceAsBytes(iw));
    const dinv = try r.dev(std.mem.sliceAsBytes(inv));
    // bf16 caches, then fp8 ones
    const q_b = try r.out(rows * q_heads * head_dim * 2);
    const iq_b = try r.out(rows * index_heads * index_dim * 2);
    const kc_b = try r.out(cap * kv_heads * head_dim * 2);
    const vc_b = try r.out(cap * kv_heads * head_dim * 2);
    const ikc_b = try r.out(cap * index_dim * 2);
    try g.attnPrep(r.s, dp, dpos, dqw, dkw, diw, dinv, q_b, kc_b, vc_b, iq_b, ikc_b, eps, rows, .full, .{});
    const q_8 = try r.out(rows * q_heads * head_dim * 2);
    const iq_8 = try r.out(rows * index_heads * index_dim * 2);
    const kc_8 = try r.out(cap * key_row);
    const vc_8 = try r.out(cap * value_row);
    const ikc_8 = try r.out(cap * index_dim * 2);
    try g.attnPrepKv8(r.s, dp, dpos, dqw, dkw, diw, dinv, q_8, kc_8, vc_8, iq_8, ikc_8, eps, rows, .full, .{});

    try r.sameRows(label(r, kv, "prep queries"), u16, q_8, try r.back(u16, q_b, rows * q_heads * head_dim));
    try r.sameRows(label(r, kv, "prep indexer queries"), u16, iq_8, try r.back(u16, iq_b, rows * index_heads * index_dim));
    try r.sameRows(label(r, kv, "prep indexer keys"), u16, ikc_8 + pos0 * index_dim * 2, (try r.back(u16, ikc_b, cap * index_dim))[pos0 * index_dim ..][0 .. rows * index_dim]);

    const kb = try r.back(u16, kc_b, cap * kv_heads * head_dim);
    const vb = try r.back(u16, vc_b, cap * kv_heads * head_dim);
    const k8 = try r.back(u8, kc_8, cap * key_row);
    const v8 = try r.back(u8, vc_8, cap * value_row);
    var k: [head_dim]f32 = undefined;
    var v: [head_dim]f32 = undefined;
    var want_k: [kvf.key_stride]u8 = undefined;
    var want_v: [head_dim]u8 = undefined;
    for (0..rows) |row| for (0..kv_heads) |h| {
        const slot = kvf.slotOf(pos0 + row, h);
        for (&k, &v, 0..) |*a, *b, d| {
            a.* = f32of(kb[slot * head_dim + d]);
            b.* = f32of(vb[slot * head_dim + d]);
        }
        kvf.packRowsFor(kv, &k, &v, want_k[0..ks], want_v[0..vs]);
        try check.sameBytes(label(r, kv, "prep key row (codes, scales, zero tail)"), k8[slot * ks ..][0..ks], want_k[0..ks]);
        try check.sameBytes(label(r, kv, "prep value row"), v8[slot * vs ..][0..vs], want_v[0..vs]);
    };
    // positions the launch did not write stay as filled
    try check.expect(k8[kvf.slotOf(pos0 - 1, 1) * ks] == 0xff and v8[kvf.slotOf(pos0 + rows, 0) * vs] == 0xff, "{s} prep writes only its rows' positions", .{@tagName(kv)});
    // the zero value row of row 1: zero codes (and block scales) and the smallest scale
    const zero_slot = kvf.slotOf(pos0 + 1, 0);
    for (v8[zero_slot * vs ..][0..vs]) |c| try check.expect(c == 0, "a zero value row has zero codes", .{});
    const sv: f32 = @bitCast(std.mem.readInt(u32, k8[zero_slot * ks + ks - 12 ..][0..4], .little));
    try check.expect(sv == 0x1p-126, "a zero value row's scale is 2^-126", .{});

    // the paged write: each position's rows where its page keeps them, the same bytes
    const arena = try r.out(pages.ids.len * pages.page);
    const q_p = try r.out(rows * q_heads * head_dim * 2);
    const iq_p = try r.out(rows * index_heads * index_dim * 2);
    try g.attnPrepKv8(r.s, dp, dpos, dqw, dkw, diw, dinv, q_p, arena, arena + ptok * key_row, iq_p, arena + ptok * (key_row + value_row), eps, rows, .full, pages.pg());
    try r.sameRows(label(r, kv, "paged prep queries"), u16, q_p, try r.back(u16, q_8, rows * q_heads * head_dim));
    const paged = try r.back(u8, arena, pages.ids.len * pages.page);
    for (pos0..pos0 + rows) |pos| {
        try check.sameBytes(label(r, kv, "paged prep key rows"), paged[pages.at(pos, 0, key_row)..][0..key_row], k8[pos * key_row ..][0..key_row]);
        try check.sameBytes(label(r, kv, "paged prep value rows"), paged[pages.at(pos, ptok * key_row, value_row)..][0..value_row], v8[pos * value_row ..][0..value_row]);
    }
}

/// A cache's rows of bf16 values, each row of a different size, as the format's bytes (kc8, vc8) and the bf16 rows they dequantize to.
const Cache = struct {
    kc8: []u8,
    vc8: []u8,
    kcd: []u16,
    vcd: []u16,
};

fn cache(r: *Rig, kv: Kv) !Cache {
    const slots = cap * kv_heads;
    const ks = kv.keyRow() / kv_heads;
    const vs = kv.valueRow() / kv_heads;
    const c: Cache = .{
        .kc8 = try r.a.alloc(u8, slots * ks),
        .vc8 = try r.a.alloc(u8, slots * vs),
        .kcd = try r.a.alloc(u16, slots * head_dim),
        .vcd = try r.a.alloc(u16, slots * head_dim),
    };
    var k: [head_dim]f32 = undefined;
    var v: [head_dim]f32 = undefined;
    var kd: [head_dim]f32 = undefined;
    var vd: [head_dim]f32 = undefined;
    for (0..slots) |slot| {
        const size = std.math.ldexp(@as(f32, 1.0), @as(i32, @intCast(slot * 7 % 9)) - 4);
        for (&k, &v) |*a, *b| {
            a.* = @floatCast(bf(rig.bf16(@floatCast((r.rng.float(f32) * 2 - 1) * size))));
            b.* = @floatCast(bf(rig.bf16(@floatCast((r.rng.float(f32) * 2 - 1) * size * 0.5))));
        }
        const kr = c.kc8[slot * ks ..][0..ks];
        const vr = c.vc8[slot * vs ..][0..vs];
        kvf.packRowsFor(kv, &k, &v, kr, vr);
        kvf.unpackRowsFor(kv, kr, vr, &kd, &vd);
        for (kd, c.kcd[slot * head_dim ..][0..head_dim]) |a, *o| o.* = rig.bf16(a);
        for (vd, c.vcd[slot * head_dim ..][0..head_dim]) |a, *o| o.* = rig.bf16(a);
    }
    return c;
}

/// `rows` rows from `pos0`: their key lists (sparse: the indexer's picks; dense: every key) as attention takes them.
const Rows = struct { ids: u64, nk: u64, spr: u64 };

fn rowsOf(r: *Rig, pos0: usize, rows: usize, sparse: bool) !Rows {
    const ids = try r.a.alloc(i32, rows * idw);
    const nk = try r.a.alloc(i32, rows);
    const spr = try r.a.alloc(i32, rows);
    for (0..rows) |row| {
        nk[row] = @intCast(if (sparse) idw - 1 - row % 3 else pos0 + row + 1);
        spr[row] = @intFromBool(sparse);
        for (0..idw) |i| ids[row * idw + i] = @intCast((i * 1237 + row * 31) % (pos0 + row + 1));
    }
    return .{ .ids = try r.dev(std.mem.sliceAsBytes(ids)), .nk = try r.dev(std.mem.sliceAsBytes(nk)), .spr = try r.dev(std.mem.sliceAsBytes(spr)) };
}

/// The read: the fp8 kernels over the codes against the bf16 kernels over the dequantized rows, dense and sparse, 1, 3 and 20 rows
/// (the bf16 side reads ahead for up to 16 rows, one tile at a time past that), and the fused prompt launch; then the paged fp8
/// launches against the contiguous fp8 ones.
fn attention(r: *Rig, g: *const flash.Glue, c: Cache, pages: Pages, sparse: bool) !void {
    const kv = g.narrow;
    const key_row = kv.keyRow();
    const value_row = kv.valueRow();
    const counts = [_]usize{ 1, 3, 20 };
    const rows = counts[counts.len - 1];
    const pos0: usize = if (sparse) 2600 else 1100;
    const q = r.bfs(rows * q_heads * head_dim, 1);
    const sel = try rowsOf(r, pos0, rows, sparse);
    const dq = try r.dev(std.mem.sliceAsBytes(q));
    const dkc8 = try r.dev(c.kc8);
    const dvc8 = try r.dev(c.vc8);
    const dkcd = try r.dev(std.mem.sliceAsBytes(c.kcd));
    const dvcd = try r.dev(std.mem.sliceAsBytes(c.vcd));
    const dpos = try r.dev(std.mem.sliceAsBytes(&[_]i32{ @intCast(pos0), 0, 0, 0 }));
    // the same rows on reversed pages
    const host = try r.a.alloc(u8, pages.ids.len * pages.page);
    @memset(host, 0xff);
    for (0..cap) |pos| {
        @memcpy(host[pages.at(pos, 0, key_row)..][0..key_row], c.kc8[pos * key_row ..][0..key_row]);
        @memcpy(host[pages.at(pos, ptok * key_row, value_row)..][0..value_row], c.vc8[pos * value_row ..][0..value_row]);
    }
    const arena = try r.dev(host);
    const po = try r.out(rows * nch * q_heads * head_dim * 4);
    const pm = try r.out(rows * nch * q_heads * 4);
    const pl = try r.out(rows * nch * q_heads * 4);
    const name = label(r, kv, if (sparse) "attention sparse" else "attention dense");
    const paged_name = label(r, kv, if (sparse) "paged attention sparse" else "paged attention dense");
    for (counts) |m| {
        const chunks = if (sparse) (idw + 511) / 512 else (pos0 + m + 511) / 512;
        const want = try r.out(m * q_heads * head_dim * 2);
        try g.attnChunks(r.s, dq, dkcd, dvcd, dpos, po, pm, pl, sel.ids, sel.nk, sel.spr, m, .full, chunks, true, .{});
        try g.attnMerge(r.s, po, pm, pl, dpos, want, sel.nk, sel.spr, m, .full, true);
        const got = try r.out(m * q_heads * head_dim * 2);
        try g.attnChunksKv8(r.s, dq, dkc8, dvc8, dpos, po, pm, pl, sel.ids, sel.nk, sel.spr, m, .full, chunks, true, .{});
        try g.attnMerge(r.s, po, pm, pl, dpos, got, sel.nk, sel.spr, m, .full, true);
        const fp8 = try r.back(u16, got, m * q_heads * head_dim);
        try r.sameRows(name, u16, want, fp8);
        const paged = try r.out(m * q_heads * head_dim * 2);
        try g.attnChunksKv8(r.s, dq, arena, arena + ptok * key_row, dpos, po, pm, pl, sel.ids, sel.nk, sel.spr, m, .full, chunks, true, pages.pg());
        try g.attnMerge(r.s, po, pm, pl, dpos, paged, sel.nk, sel.spr, m, .full, true);
        try r.sameRows(paged_name, u16, paged, fp8);
    }
    const want = try r.out(rows * q_heads * head_dim * 2);
    try g.attnFused(r.s, dq, dkcd, dvcd, dpos, want, sel.ids, sel.nk, sel.spr, rows, .full, .{});
    const got = try r.out(rows * q_heads * head_dim * 2);
    try g.attnFusedKv8(r.s, dq, dkc8, dvc8, dpos, got, sel.ids, sel.nk, sel.spr, rows, .full, .{});
    const fp8 = try r.back(u16, got, rows * q_heads * head_dim);
    try r.sameRows(label(r, kv, if (sparse) "attention sparse fused" else "attention dense fused"), u16, want, fp8);
    const paged = try r.out(rows * q_heads * head_dim * 2);
    try g.attnFusedKv8(r.s, dq, arena, arena + ptok * key_row, dpos, paged, sel.ids, sel.nk, sel.spr, rows, .full, pages.pg());
    try r.sameRows(label(r, kv, if (sparse) "paged attention sparse fused" else "paged attention dense fused"), u16, paged, fp8);
}

/// A shared round's two lanes (a dense and a sparse stream) in one launch a kernel against a launch a lane: the prep's rows
/// and the attention's outputs, byte for byte.
fn lanes(r: *Rig, g: *const flash.Glue, c: Cache) !void {
    const kv = g.narrow;
    const lane_pos = [2]usize{ 1100, 2600 };
    const lane_rows = [2]usize{ 3, 5 };
    const rows = lane_rows[0] + lane_rows[1];
    const p = r.bfs(rows * proj_n, 2);
    const dp = try r.dev(std.mem.sliceAsBytes(p));
    const dqw = try r.dev(std.mem.sliceAsBytes(r.f32s(head_dim, 0.5, 1.5)));
    const dkw = try r.dev(std.mem.sliceAsBytes(r.f32s(head_dim, 0.5, 1.5)));
    const diw = try r.dev(std.mem.sliceAsBytes(r.f32s(index_dim, 0.5, 1.5)));
    const dinv = try r.dev(std.mem.sliceAsBytes(try inverse(r)));
    const dpos = try r.dev(std.mem.sliceAsBytes(&[_]i32{ @intCast(lane_pos[0]), 0, 0, 0, @intCast(lane_pos[1]), 0, 0, 0 }));
    // each lane's caches twice: the one-launch round's and the per-lane reference's, both from the same rows
    var caches: [2][2][4]u64 = undefined; // [launch][lane][k, v, indexer k, pooled]
    for (&caches) |*launch| for (launch) |*l| {
        l.* = .{ try r.dev(c.kc8), try r.dev(c.vc8), try r.out(cap * index_dim * 2), try r.out(cap / 4 * index_dim * 2) };
    };
    const tab = try r.a.alloc(u8, flash.batch_state.lanes_bytes);
    @memset(tab, 0);
    var row0: usize = 0;
    for (0..2) |i| {
        flash.batch_lanes.putCaches(tab, 0, i, caches[0][i][0], caches[0][i][1], caches[0][i][2], caches[0][i][3]);
        flash.batch_lanes.putLane(tab, i, row0, lane_pos[i], lane_rows[i]);
        row0 += lane_rows[i];
    }
    const dtab = try r.dev(tab);
    const li = dtab + flash.batch_state.lanes_ptrs;
    const q_l = try r.out(rows * q_heads * head_dim * 2);
    const iq_l = try r.out(rows * index_heads * index_dim * 2);
    try g.attnPrepLanesKv8(r.s, dp, dtab, li, dqw, dkw, diw, dinv, q_l, iq_l, eps, rows);
    const q_1 = try r.out(rows * q_heads * head_dim * 2);
    const iq_1 = try r.out(rows * index_heads * index_dim * 2);
    row0 = 0;
    for (0..2) |i| {
        const x = caches[1][i];
        try g.attnPrepKv8(r.s, dp + row0 * proj_n * 2, dpos + 16 * i, dqw, dkw, diw, dinv, q_1 + row0 * q_heads * head_dim * 2, x[0], x[1], iq_1 + row0 * index_heads * index_dim * 2, x[2], eps, lane_rows[i], .full, .{});
        row0 += lane_rows[i];
    }
    try r.sameRows(label(r, kv, "lanes prep queries"), u16, q_l, try r.back(u16, q_1, rows * q_heads * head_dim));
    try r.sameRows(label(r, kv, "lanes prep indexer queries"), u16, iq_l, try r.back(u16, iq_1, rows * index_heads * index_dim));
    for (0..2) |i| {
        try r.sameRows(label(r, kv, "lanes prep key rows"), u8, caches[0][i][0], try r.back(u8, caches[1][i][0], cap * kv.keyRow()));
        try r.sameRows(label(r, kv, "lanes prep value rows"), u8, caches[0][i][1], try r.back(u8, caches[1][i][1], cap * kv.valueRow()));
    }
    // attention over each lane's keys: the dense lane's every key, the sparse lane's picks
    const a = try rowsOf(r, lane_pos[0], lane_rows[0], false);
    const b = try rowsOf(r, lane_pos[1], lane_rows[1], true);
    const ids = try r.out(rows * idw * 4);
    const nk = try r.out(rows * 4);
    const spr = try r.out(rows * 4);
    for ([_]Rows{ a, b }, [_]usize{ 0, lane_rows[0] }, lane_rows) |x, at, n| {
        for ([_][2]u64{ .{ ids, x.ids }, .{ nk, x.nk }, .{ spr, x.spr } }, [_]usize{ idw * 4, 4, 4 }) |pair, w| {
            try r.gpu.d.check(r.gpu.d.api.cuMemcpyDtoDAsync_v2(pair[0] + at * w, pair[1], n * w, r.s.handle), "cuMemcpyDtoDAsync");
        }
    }
    const po = try r.out(rows * nch * q_heads * head_dim * 4);
    const pm = try r.out(rows * nch * q_heads * 4);
    const pl = try r.out(rows * nch * q_heads * 4);
    const got = try r.out(rows * q_heads * head_dim * 2);
    try g.attnChunksLanesKv8(r.s, q_l, dtab, li, po, pm, pl, ids, nk, spr, rows, kv_heads, nch);
    try g.attnMergeLanes(r.s, po, pm, pl, li, got, nk, spr, rows, kv_heads);
    const want = try r.out(rows * q_heads * head_dim * 2);
    row0 = 0;
    for (0..2) |i| {
        const x = caches[1][i];
        const q = q_l + row0 * q_heads * head_dim * 2;
        try g.attnChunksKv8(r.s, q, x[0], x[1], dpos + 16 * i, po, pm, pl, ids + row0 * idw * 4, nk + row0 * 4, spr + row0 * 4, lane_rows[i], .full, nch, true, .{});
        try g.attnMerge(r.s, po, pm, pl, dpos + 16 * i, want + row0 * q_heads * head_dim * 2, nk + row0 * 4, spr + row0 * 4, lane_rows[i], .full, true);
        row0 += lane_rows[i];
    }
    try r.sameRows(label(r, kv, "lanes attention"), u16, got, try r.back(u16, want, rows * q_heads * head_dim));
}

/// The MTP head's own cache in bf16 on a pool's pages beside twelve narrow layers (the glue's) (cuda_pages.zig Paged.head): the bf16
/// kernels through the mixed page's table and stride, at the head's layer, write and read what they do on contiguous rows.
fn headPages(r: *Rig, g: *const flash.Glue, pages: Pages, c: Cache) !void {
    const layout = flash.pages;
    const kv_b = kvf.Kv.bf16.keyRow();
    const page = layout.pageBytesOf(g.narrow, ptok, .bf16);
    const p: layout.Paged = .{ .base = 0, .table = undefined, .ids = &.{}, .tokens = ptok, .kv = g.narrow, .head = .bf16 };
    // the head's layer follows the model's: pageBytes counts the model's alone
    const attn_n = layout.pageBytes(g.narrow, ptok) / layout.layerBytes(g.narrow, ptok);
    const key_at = p.at(attn_n, .key);
    const value_at = p.at(attn_n, .value);
    const index_at = p.at(attn_n, .index);
    try check.expect(key_at == layout.pageBytes(g.narrow, ptok), "the head's share starts after the model's layers", .{});
    try check.expect(value_at - key_at == ptok * kv_b and index_at - value_at == ptok * kv_b, "the head's share of a page holds bf16 rows", .{});
    const pg: flash.Pg = .{ .pt = pages.table, .ps = @intCast(page / 2), .ptok = ptok };
    const at = struct {
        fn of(x: Pages, n: usize, pos: usize, part: usize) usize {
            return @as(usize, @intCast(x.ids[pos / ptok])) * n + part + pos % ptok * kvf.Kv.bf16.keyRow();
        }
    }.of;

    // the write: contiguous bf16 rows, then the same launch through the mixed pages
    const rows = 17;
    const pos0 = 700;
    const dp = try r.dev(std.mem.sliceAsBytes(r.bfs(rows * proj_n, 2)));
    const dpos = try r.dev(std.mem.sliceAsBytes(&[_]i32{ pos0, 0, 0, 0 }));
    const dqw = try r.dev(std.mem.sliceAsBytes(r.f32s(head_dim, 0.5, 1.5)));
    const dkw = try r.dev(std.mem.sliceAsBytes(r.f32s(head_dim, 0.5, 1.5)));
    const diw = try r.dev(std.mem.sliceAsBytes(r.f32s(index_dim, 0.5, 1.5)));
    const dinv = try r.dev(std.mem.sliceAsBytes(try inverse(r)));
    const q = try r.out(rows * q_heads * head_dim * 2);
    const iq = try r.out(rows * index_heads * index_dim * 2);
    const kc = try r.out(cap * kv_b);
    const vc = try r.out(cap * kv_b);
    const ikc = try r.out(cap * index_dim * 2);
    try g.attnPrep(r.s, dp, dpos, dqw, dkw, diw, dinv, q, kc, vc, iq, ikc, eps, rows, .full, .{});
    const arena = try r.out(pages.ids.len * page);
    const q_p = try r.out(rows * q_heads * head_dim * 2);
    const iq_p = try r.out(rows * index_heads * index_dim * 2);
    try g.attnPrep(r.s, dp, dpos, dqw, dkw, diw, dinv, q_p, arena + key_at, arena + value_at, iq_p, arena + index_at, eps, rows, .full, pg);
    try r.sameRows("head paged prep queries", u16, q_p, try r.back(u16, q, rows * q_heads * head_dim));
    const got = try r.back(u8, arena, pages.ids.len * page);
    const kb = try r.back(u8, kc, cap * kv_b);
    const vb = try r.back(u8, vc, cap * kv_b);
    for (pos0..pos0 + rows) |pos| {
        try check.sameBytes("head paged prep key rows", got[at(pages, page, pos, key_at)..][0..kv_b], kb[pos * kv_b ..][0..kv_b]);
        try check.sameBytes("head paged prep value rows", got[at(pages, page, pos, value_at)..][0..kv_b], vb[pos * kv_b ..][0..kv_b]);
    }

    // the reads over the head's bf16 rows, dense and sparse, chunked (1, 3 and 20 rows) and fused
    const host = try r.a.alloc(u8, pages.ids.len * page);
    @memset(host, 0xff);
    const kd = std.mem.sliceAsBytes(c.kcd);
    const vd = std.mem.sliceAsBytes(c.vcd);
    for (0..cap) |pos| {
        @memcpy(host[at(pages, page, pos, key_at)..][0..kv_b], kd[pos * kv_b ..][0..kv_b]);
        @memcpy(host[at(pages, page, pos, value_at)..][0..kv_b], vd[pos * kv_b ..][0..kv_b]);
    }
    const mixed = try r.dev(host);
    const dkc = try r.dev(kd);
    const dvc = try r.dev(vd);
    for ([_]bool{ false, true }) |sparse| {
        const counts = [_]usize{ 1, 3, 20 };
        const most = counts[counts.len - 1];
        const p0: usize = if (sparse) 2600 else 1100;
        const dq = try r.dev(std.mem.sliceAsBytes(r.bfs(most * q_heads * head_dim, 1)));
        const sel = try rowsOf(r, p0, most, sparse);
        const dp0 = try r.dev(std.mem.sliceAsBytes(&[_]i32{ @intCast(p0), 0, 0, 0 }));
        const po = try r.out(most * nch * q_heads * head_dim * 4);
        const pm = try r.out(most * nch * q_heads * 4);
        const pl = try r.out(most * nch * q_heads * 4);
        for (counts) |m| {
            const chunks = if (sparse) (idw + 511) / 512 else (p0 + m + 511) / 512;
            const want = try r.out(m * q_heads * head_dim * 2);
            try g.attnChunks(r.s, dq, dkc, dvc, dp0, po, pm, pl, sel.ids, sel.nk, sel.spr, m, .full, chunks, true, .{});
            try g.attnMerge(r.s, po, pm, pl, dp0, want, sel.nk, sel.spr, m, .full, true);
            const paged = try r.out(m * q_heads * head_dim * 2);
            try g.attnChunks(r.s, dq, mixed + key_at, mixed + value_at, dp0, po, pm, pl, sel.ids, sel.nk, sel.spr, m, .full, chunks, true, pg);
            try g.attnMerge(r.s, po, pm, pl, dp0, paged, sel.nk, sel.spr, m, .full, true);
            try r.sameRows("head paged attention", u16, paged, try r.back(u16, want, m * q_heads * head_dim));
        }
        const want = try r.out(most * q_heads * head_dim * 2);
        try g.attnFused(r.s, dq, dkc, dvc, dp0, want, sel.ids, sel.nk, sel.spr, most, .full, .{});
        const paged = try r.out(most * q_heads * head_dim * 2);
        try g.attnFused(r.s, dq, mixed + key_at, mixed + value_at, dp0, paged, sel.ids, sel.nk, sel.spr, most, .full, pg);
        try r.sameRows("head paged attention fused", u16, paged, try r.back(u16, want, most * q_heads * head_dim));
    }
}

pub fn run(gpu: check.Gpu) !void {
    var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(61);
    var r = try Rig.init(gpu, arena.allocator(), prng.random());
    defer r.deinit();
    var g = try flash.Glue.load(gpu.d);
    defer g.deinit();
    try format(&r, &g, try Pages.init(&r));
    check.pass("flashnext-kv8: the quantizing write equals the format's model byte for byte; the widening reads equal the bf16 kernels on the dequantized rows, dense and sparse, chunked and fused; paged and one-launch lanes equal the contiguous fp8 launches; the MTP head's bf16 share of an fp8 pool page equals contiguous bf16", .{});
}

/// One narrow format (the glue's): the write, the reads (contiguous, paged, lanes), and the MTP head's bf16 share of a page.
fn format(r: *Rig, g: *const flash.Glue, all: Pages) !void {
    const pages = all.of(g.narrow);
    try prep(r, g, pages);
    const c = try cache(r, g.narrow);
    try attention(r, g, c, pages, false);
    try attention(r, g, c, pages, true);
    try lanes(r, g, c);
    try headPages(r, g, pages, c);
}

/// `run` over TF_FLASHNEXT_KV4's rows: values (fp8 keys, NVFP4 values) and all (NVFP4 keys and values).
pub fn runKv4(gpu: check.Gpu) !void {
    var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(62);
    var r = try Rig.init(gpu, arena.allocator(), prng.random());
    defer r.deinit();
    const pages = try Pages.init(&r);
    for ([_]Kv{ .fp8_nvfp4, .nvfp4 }) |kv| {
        var g = try flash.Glue.loadFor(gpu.d, kv);
        defer g.deinit();
        try format(&r, &g, pages);
    }
    check.pass("flashnext-kv4: for fp8 keys with NVFP4 values and for NVFP4 keys and values, the quantizing write equals cuda_kv4.zig's model byte for byte; the widening reads equal the bf16 kernels on the dequantized rows, dense and sparse, chunked and fused; paged and one-launch lanes equal the contiguous launches; the MTP head's bf16 page share beside them equals contiguous bf16", .{});
}
