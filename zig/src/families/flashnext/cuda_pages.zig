//! Flash Next's attention caches as pages: per attention layer, keys, values (bf16 or --kv-cache fp8 rows, cuda_kv.zig),
//! indexer keys, then pooled rows (bf16).

const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const Pg = @import("cuda_glue.zig").Pg;
const Kv = @import("cuda_kv.zig").Kv;

const index_row = wt.index_dim * 2;
const ratio = wt.index_ratio;

pub const Part = enum { key, value, index, pooled };

/// Bytes one row of `part` takes: a position's (a block's for pooled).
pub fn rowBytes(kv: Kv, part: Part) usize {
    return switch (part) {
        .key => kv.keyRow(),
        .value => kv.valueRow(),
        .index, .pooled => index_row,
    };
}

/// Rows of `part` a page of `tokens` positions holds.
pub fn rows(part: Part, tokens: usize) usize {
    return if (part == .pooled) tokens / ratio else tokens;
}

/// Bytes one attention layer's share of a page takes.
pub fn layerBytes(kv: Kv, tokens: usize) usize {
    return tokens * kv.position() + tokens / ratio * index_row;
}

/// Bytes a page takes: every attention layer's share.
pub fn pageBytes(kv: Kv, tokens: usize) usize {
    return pageBytesOf(kv, tokens, null);
}

/// Bytes a page takes with the MTP head's cache after the model's layers when it drafts, its share in format `head`.
pub fn pageBytesOf(kv: Kv, tokens: usize, head: ?Kv) usize {
    return wt.attn_n * layerBytes(kv, tokens) + if (head) |h| layerBytes(h, tokens) else 0;
}

/// Where `part` of attention layer `layer` starts inside a page.
pub fn offset(kv: Kv, tokens: usize, layer: usize, part: Part) usize {
    return layer * layerBytes(kv, tokens) + partAt(kv, tokens, part);
}

/// Where `part` starts inside one layer's share of a page.
fn partAt(kv: Kv, tokens: usize, part: Part) usize {
    return switch (part) {
        .key => 0,
        .value => tokens * kv.keyRow(),
        .index => tokens * kv.kvRow(),
        .pooled => tokens * kv.position(),
    };
}

/// A page size the kernels take: whole blocks of the indexer's ratio.
pub fn valid(tokens: usize) bool {
    return tokens > 0 and tokens <= wt.window and tokens <= std.math.maxInt(c_int) and tokens % ratio == 0;
}

/// TF_FLASHNEXT_KV_PAGE_TEST=n: each stream's caches read through reversed n-position pages; 0 when unset or blank.
pub fn pageTest() !usize {
    const n = (try @import("sys").environment.read(?usize, "TF_FLASHNEXT_KV_PAGE_TEST", null)) orelse return 0;
    if (!valid(n)) return error.BadFlashNextPageTest;
    return n;
}

/// A bounded diagnostic allocation: the padded arena, table, and their combined device charge.
pub const Layout = struct { pages: usize, arena: usize, table: usize, total: usize };

pub fn checkedLayout(kv: Kv, cap: usize, tokens: usize) !Layout {
    if (cap == 0 or cap > wt.window or !valid(tokens)) return error.BadFlashNextPageTest;
    const n = cap / tokens + @intFromBool(cap % tokens != 0);
    if (n > std.math.maxInt(c_int)) return error.BadFlashNextPageTest;
    const stride = std.math.mul(usize, tokens, wt.attn_n * (kv.position() + index_row / ratio)) catch return error.BadFlashNextPageTest;
    const arena = std.math.mul(usize, n, stride) catch return error.BadFlashNextPageTest;
    const table = std.math.mul(usize, n, @sizeOf(u32)) catch return error.BadFlashNextPageTest;
    if (arena / 2 > std.math.maxInt(i64)) return error.BadFlashNextPageTest;
    const total = std.math.add(usize, arena, table) catch return error.BadFlashNextPageTest;
    return .{ .pages = n, .arena = arena, .table = table, .total = total };
}

/// One stream's pages: page i of its positions at `base` + ids[i] pages.
pub const Paged = struct {
    /// Where page 0 of the arena starts.
    base: u64,
    /// The stream's table on the device, an int a page (`ids` uploaded).
    table: cuda.DeviceBuffer,
    ids: []u32,
    /// Positions a page holds.
    tokens: usize,
    /// The paged state owns `ids` (the page test's); a pool's lane maps its lease's.
    own_ids: bool = true,
    /// The page test's own arena.
    arena: ?cuda.DeviceBuffer = null,
    /// The format of the model's key and value rows (the engine's --kv-cache).
    kv: Kv = .bf16,
    /// In a pool's pages, the MTP head's cache after the model's layers (layer attn_n), its rows in this format (Head.kv).
    head: ?Kv = null,
    stream: ?cuda.Stream = null,

    pub fn pg(p: *const Paged) Pg {
        return .{ .pt = p.table.ptr, .ps = @intCast(pageBytesOf(p.kv, p.tokens, p.head) / 2), .ptok = @intCast(p.tokens) };
    }

    /// The format of attention layer `layer`'s rows: the model's, or the head's for the layer after them.
    pub fn format(p: *const Paged, layer: usize) Kv {
        return if (layer == wt.attn_n) p.head.? else p.kv;
    }

    /// `part` of attention layer `layer` in page 0: the cache pointer a kernel takes beside pg().
    pub fn at(p: *const Paged, layer: usize, part: Part) u64 {
        return p.base + layer * layerBytes(p.kv, p.tokens) + partAt(p.format(layer), p.tokens, part);
    }

    /// Byte address of row `row` of `part` of `layer` (a position, or a block for pooled).
    pub fn rowAt(p: *const Paged, layer: usize, part: Part, row: usize) u64 {
        const per = rows(part, p.tokens);
        return p.at(layer, part) + @as(u64, p.ids[row / per]) * pageBytesOf(p.kv, p.tokens, p.head) + (row % per) * rowBytes(p.format(layer), part);
    }

    /// Borrowed views of each attention layer's `part` in page 0 (what kc, vc, ikc and pooled hold when paged).
    pub fn views(p: *const Paged, gpa: std.mem.Allocator, d: *const cuda.Driver, part: Part) ![]cuda.DeviceBuffer {
        const out = try gpa.alloc(cuda.DeviceBuffer, wt.attn_n);
        for (out, 0..) |*b, layer| b.* = .{ .d = d, .ptr = p.at(layer, part), .len = 0, .borrowed = true };
        return out;
    }

    pub fn deinit(p: *Paged, gpa: std.mem.Allocator) void {
        if (p.stream) |stream| cuda.completion.drain(p.table.d, stream, "diagnostic pages did not drain");
        p.table.free();
        if (p.own_ids) gpa.free(p.ids);
        if (p.arena) |*a| a.free();
    }
};

/// The page test's zeroed pages for `cap` positions in one buffer, in reverse order (no contiguous layout matches).
pub fn testPages(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, kv: Kv, cap: usize, tokens: usize) !Paged {
    const layout = try checkedLayout(kv, cap, tokens);
    const n = layout.pages;
    var arena = try cuda.DeviceBuffer.alloc(d, layout.arena);
    errdefer arena.free();
    const ids = try gpa.alloc(u32, n);
    errdefer gpa.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast(n - 1 - i);
    var table = try cuda.DeviceBuffer.alloc(d, layout.table);
    errdefer table.free();
    errdefer cuda.completion.drain(d, stream, "diagnostic page construction did not drain");
    try arena.fill8(0, stream.handle);
    try d.check(d.api.cuMemcpyHtoDAsync_v2(table.ptr, ids.ptr, layout.table, stream.handle), "cuMemcpyHtoDAsync");
    try stream.synchronize();
    return .{ .base = arena.ptr, .table = table, .ids = ids, .tokens = tokens, .kv = kv, .arena = arena, .stream = stream };
}

test "a page's parts tile it in order and pooled rows follow their positions' page" {
    const t = 16;
    const kv_row = wt.kv_heads * wt.head_dim * 2;
    try std.testing.expectEqual(@as(usize, 0), offset(.bf16, t, 0, .key));
    try std.testing.expectEqual(t * kv_row, offset(.bf16, t, 0, .value));
    try std.testing.expectEqual(offset(.bf16, t, 0, .pooled) + t / ratio * index_row, offset(.bf16, t, 1, .key));
    try std.testing.expectEqual(pageBytes(.bf16, t), offset(.bf16, t, wt.attn_n - 1, .pooled) + t / ratio * index_row);
    try std.testing.expect(!valid(6) and valid(8) and !valid(0));
    var ids = [_]u32{ 2, 0, 1 };
    const p: Paged = .{ .base = 1 << 20, .table = .{ .d = undefined, .ptr = 0, .len = 0, .borrowed = true }, .ids = &ids, .tokens = t };
    // position 17 is page 1 (id 0) row 1; block 5 (positions 20..23) is page 1 row 1 of the pooled rows
    try std.testing.expectEqual(p.base + offset(.bf16, t, 3, .value) + kv_row, p.rowAt(3, .value, 17));
    try std.testing.expectEqual(p.base + offset(.bf16, t, 3, .pooled) + index_row, p.rowAt(3, .pooled, 5));
    try std.testing.expectEqual(p.base + 2 * pageBytes(.bf16, t) + offset(.bf16, t, 0, .index), p.rowAt(0, .index, 0));
}

test "fp8 pages: 544-byte key rows then 512-byte value rows a position, the indexer's and pooled rows as in bf16" {
    const t = 16;
    try std.testing.expectEqual(t * 544, offset(.fp8, t, 0, .value));
    try std.testing.expectEqual(t * (544 + 512), offset(.fp8, t, 0, .index));
    try std.testing.expectEqual(t * (544 + 512 + index_row) + t / ratio * index_row, layerBytes(.fp8, t));
    try std.testing.expectEqual(t * wt.attn_n * (2048 - 1056), pageBytes(.bf16, t) - pageBytes(.fp8, t));
    var ids = [_]u32{ 1, 0 };
    const p: Paged = .{ .base = 0, .table = .{ .d = undefined, .ptr = 0x100, .len = 0, .borrowed = true }, .ids = &ids, .tokens = t, .kv = .fp8 };
    // position 17 is page 1 (id 0) row 1; the kernels' page stride is pg().ps elements
    try std.testing.expectEqual(offset(.fp8, t, 2, .key) + 544, p.rowAt(2, .key, 17));
    try std.testing.expectEqual(pageBytes(.fp8, t) + offset(.fp8, t, 2, .value) + 3 * 512, p.rowAt(2, .value, 3));
    try std.testing.expectEqual(@as(i64, @intCast(pageBytes(.fp8, t) / 2)), p.pg().ps);
    try std.testing.expectEqual(@as(usize, 0), pageBytes(.fp8, t) % 16);
}

test "blank TF_FLASHNEXT_KV_PAGE_TEST: unset, empty or whitespace-only text reads 0 pages, a size keeps its meaning" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    const env = @import("sys").env;
    const name = "TF_FLASHNEXT_KV_PAGE_TEST";
    const before = if (std.c.getenv(name)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(name, v, 1);
            t.allocator.free(v);
        } else _ = env.unsetenv(name);
    }
    _ = env.unsetenv(name);
    try t.expectEqual(@as(usize, 0), try pageTest());
    for ([_][:0]const u8{ "", " ", "\t", " \t\r\n" }) |v| {
        try t.expectEqual(@as(c_int, 0), env.setenv(name, v, 1));
        try t.expectEqual(@as(usize, 0), try pageTest());
    }
    try t.expectEqual(@as(c_int, 0), env.setenv(name, "8", 1));
    try t.expectEqual(@as(usize, 8), try pageTest());
}

test "NVFP4 pages (TF_FLASHNEXT_KV4): 544- or 320-byte key rows, then 288-byte value rows, 16-byte aligned" {
    const t = 16;
    try std.testing.expectEqual(t * 544, offset(.fp8_nvfp4, t, 0, .value));
    try std.testing.expectEqual(t * (544 + 288), offset(.fp8_nvfp4, t, 0, .index));
    try std.testing.expectEqual(t * 320, offset(.nvfp4, t, 0, .value));
    try std.testing.expectEqual(t * (320 + 288), offset(.nvfp4, t, 0, .index));
    try std.testing.expectEqual(t * wt.attn_n * (1056 - 608), pageBytes(.fp8, t) - pageBytes(.nvfp4, t));
    var ids = [_]u32{ 1, 0 };
    for ([_]Kv{ .fp8_nvfp4, .nvfp4 }) |kv| {
        const p: Paged = .{ .base = 0, .table = .{ .d = undefined, .ptr = 0x100, .len = 0, .borrowed = true }, .ids = &ids, .tokens = t, .kv = kv, .head = .bf16 };
        const page = pageBytesOf(kv, t, .bf16);
        try std.testing.expectEqual(@as(usize, 0), page % 16);
        try std.testing.expectEqual(@as(i64, @intCast(page / 2)), p.pg().ps);
        try std.testing.expectEqual(page + offset(kv, t, 2, .value) + 3 * 288, p.rowAt(2, .value, 3));
        try std.testing.expectEqual(wt.attn_n * layerBytes(kv, t) + t * 1024, p.at(wt.attn_n, .value));
    }
}

test "a pool's page with the MTP head's cache in bf16 after twelve fp8 layers: its share and rows in bf16" {
    const t = 16;
    var ids = [_]u32{ 1, 0 };
    const p: Paged = .{ .base = 0, .table = .{ .d = undefined, .ptr = 0x100, .len = 0, .borrowed = true }, .ids = &ids, .tokens = t, .kv = .fp8, .head = .bf16 };
    const page = pageBytesOf(.fp8, t, .bf16);
    try std.testing.expectEqual(pageBytes(.fp8, t) + layerBytes(.bf16, t), page);
    try std.testing.expectEqual(@as(i64, @intCast(page / 2)), p.pg().ps);
    // the model's layers as on a page without the head
    try std.testing.expectEqual(page + offset(.fp8, t, 5, .value) + 3 * 512, p.rowAt(5, .value, 3));
    // the head's: after the model's, 1,024-byte key and value rows
    const head = wt.attn_n * layerBytes(.fp8, t);
    try std.testing.expectEqual(head, p.at(wt.attn_n, .key));
    try std.testing.expectEqual(head + t * 1024, p.at(wt.attn_n, .value));
    try std.testing.expectEqual(head + t * 2048, p.at(wt.attn_n, .index));
    try std.testing.expectEqual(page + head + t * 1024 + 3 * 1024, p.rowAt(wt.attn_n, .value, 3));
    try std.testing.expectEqual(head + t * (2048 + index_row) + index_row, p.rowAt(wt.attn_n, .pooled, 5));
    try std.testing.expectEqual(page, head + layerBytes(.bf16, t));
}

test {
    _ = @import("cuda_page_test_safety.zig");
}
