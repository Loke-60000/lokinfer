//! TF_KV_SHARE's disk image is Kept's byte for byte: every byte a paged state's copy reads comes from the sequence
//! byte a copy store's state at the same position holds (recorded copies, no device memory).
const std = @import("std");
const cuda = @import("cuda");
const disk = @import("cuda_disk.zig");
const pages = @import("cuda_pages.zig");
const prompt = @import("cuda_prompt.zig");
const snap = @import("cuda_snap.zig");
const wt = @import("cuda_prompt_wt.zig");
const rows = @import("engine_api").prompt_cache.rows;
const Kv = @import("cuda_kv.zig").Kv;
const t = std.testing;

/// A driver that hands out addresses and records each copy as (destination, source, bytes); host pointers as integers.
const Record = struct {
    var copies: std.ArrayList([3]u64) = .empty;
    var next: u64 = 0xa000_0000;
    fn alloc(out: *u64, n: usize) callconv(.c) c_int {
        out.* = next;
        next += n + 4096;
        return 0;
    }
    fn free(_: u64) callconv(.c) c_int {
        return 0;
    }
    fn add(dst: u64, src: u64, n: usize) c_int {
        copies.append(t.allocator, .{ dst, src, n }) catch return 1;
        return 0;
    }
    fn dtod(dst: u64, src: u64, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
        return add(dst, src, n);
    }
    fn dtoh(dst: ?*anyopaque, src: u64, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
        return add(@intFromPtr(dst), src, n);
    }
    fn htod(dst: u64, src: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) c_int {
        return add(dst, @intFromPtr(src), n);
    }
    fn wait(_: cuda.abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn driver() cuda.Driver {
        copies.clearRetainingCapacity();
        next = 0xa000_0000;
        var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemcpyDtoDAsync_v2 = dtod;
        d.api.cuMemcpyDtoHAsync_v2 = dtoh;
        d.api.cuMemcpyHtoDAsync_v2 = htod;
        d.api.cuStreamSynchronize = wait;
        d.api.cuCtxSynchronize = wait2;
        return d;
    }
    fn wait2() callconv(.c) c_int {
        return 0;
    }
    /// Where byte `addr` of a buffer that `list`'s copies filled came from (null: no copy wrote it).
    fn source(list: []const [3]u64, addr: u64) ?u64 {
        for (list) |c| if (addr >= c[0] and addr < c[0] + c[2]) return c[1] + (addr - c[0]);
        return null;
    }
};

/// A sequence of 4 shuffled 64-token pages (256 tokens) and its own DeltaNet buffers, as views only.
const Fixture = struct {
    conv: [wt.linear_n]cuda.DeviceBuffer,
    states: [wt.linear_n]cuda.DeviceBuffer,
    kv: [4][wt.attn_n]cuda.DeviceBuffer,
    ids: [4]u32 = .{ 7, 2, 11, 0 },
    format: Kv,

    const base = 0x4000_0000;

    fn seq(f: *Fixture, d: *const cuda.Driver) prompt.Seq {
        return f.seqAt(d, 256);
    }
    fn seqAt(f: *Fixture, d: *const cuda.Driver, fed: usize) prompt.Seq {
        for (&f.conv, &f.states, 0..) |*cv, *st, i| {
            cv.* = .{ .d = d, .ptr = 0x10000 + i * 0x100000, .len = 0, .borrowed = true };
            st.* = .{ .d = d, .ptr = 0x2000_0000 + i * 0x400000, .len = 0, .borrowed = true };
        }
        const p = f.paged(d);
        for (std.enums.values(pages.Part), 0..) |part, i| for (&f.kv[i], 0..) |*v, layer| {
            v.* = .{ .d = d, .ptr = p.at(layer, part), .len = 0, .borrowed = true };
        };
        return .{ .conv = &f.conv, .state = &f.states, .kc = &f.kv[0], .vc = &f.kv[1], .ikc = &f.kv[2], .pooled = &f.kv[3], .paged = p, .tail = .{ .d = d, .ptr = 0x9000_0000, .len = 0, .borrowed = true }, .history = .{ 5, 9 }, .fed = fed, .logits = &.{}, .cap = 300, .kv = f.format };
    }
    fn paged(f: *Fixture, d: *const cuda.Driver) pages.Paged {
        return .{ .base = base, .table = .{ .d = d, .ptr = 0x5000, .len = 0, .borrowed = true }, .ids = &f.ids, .tokens = 64, .own_ids = false, .kv = f.format };
    }
};

test "TF_KV_SHARE disk image: a paged state's every image byte is the byte a copy store's state at 256 holds" {
    for ([_]Kv{ .bf16, .fp8, .nvfp4 }) |kv| try sameImage(kv, 256);
}

test "TENSORFOLD_PREEMPT_TURN disk image: a parked stream's state off a page edge (200 of 256 rows) reads its partial last page byte for byte" {
    for ([_]Kv{ .bf16, .fp8, .nvfp4 }) |kv| try sameImage(kv, 200);
}

fn sameImage(kv: Kv, at: usize) !void {
    const a = t.allocator;
    defer {
        Record.copies.deinit(a);
        Record.copies = .empty;
    }
    var d = Record.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    var f: Fixture = .{ .conv = undefined, .states = undefined, .kv = undefined, .format = kv };
    var seq = f.seqAt(&d, at);
    const full = try snap.save(a, &d, stream, &seq, null);
    defer snap.drop(a, stream, full);
    const copied = try a.dupe([3]u64, Record.copies.items); // the copy store's state: its buffer from the sequence
    defer a.free(copied);
    Record.copies.clearRetainingCapacity();
    const paged = try snap.saveAs(a, &d, stream, &seq, null, true);
    defer snap.drop(a, stream, paged);
    const own = try a.dupe([3]u64, Record.copies.items); // the paged state's buffer: the DeltaNet pieces and the tail
    defer a.free(own);
    // the image's ranges past the words: a conv window's start, the conv and state seam, every row part, the tail
    var parts: std.ArrayList(rows.image.Part) = .empty;
    defer parts.deinit(a);
    try disk.partsOfKv(kv, @intCast(at), null, &parts, a);
    const conv = parts.items[1].bytes;
    const rows_at = 32 + conv + parts.items[2].bytes;
    var rows_len: u64 = 0;
    for (parts.items[3 .. 3 + 4 * wt.attn_n]) |p| rows_len += p.bytes;
    const tail = parts.items[3 + 4 * wt.attn_n].bytes;
    const ranges = [_]rows.image.Range{ .{ .off = 32, .len = 4096 }, .{ .off = 32 + conv - 4096, .len = 8192 }, .{ .off = rows_at, .len = rows_len }, .{ .off = rows_at + rows_len, .len = tail } };
    const host = try a.alloc(u8, @intCast(rows.image.total(&ranges)));
    defer a.free(host);
    Record.copies.clearRetainingCapacity();
    try disk.copyPaged(&d, stream, paged, .{ .base = Fixture.base, .tokens = 64, .ids = &f.ids, .kv = kv, .head_kv = null }, &ranges, host, true);
    // each copy out: its host bytes' image offsets, through the copy store's buffer, name the sequence bytes it read
    var checked: u64 = 0;
    for (Record.copies.items) |c| {
        const h = c[0] - @intFromPtr(host.ptr);
        var image_off: u64 = undefined;
        var o: u64 = 0;
        for (ranges) |g| {
            if (h >= o and h < o + g.len) image_off = g.off + (h - o);
            o += g.len;
        }
        for ([_]u64{ 0, c[2] - 1 }) |k| {
            const want = Record.source(copied, full.buf.ptr + image_off + k - 32).?;
            const read = c[1] + k;
            const got = if (read >= paged.buf.ptr and read < paged.buf.ptr + paged.buf.len) Record.source(own, read).? else read;
            try t.expectEqual(want, got);
        }
        checked += c[2];
    }
    try t.expectEqual(rows.image.total(&ranges), checked); // every byte of the ranges came from one copy
}

test "TF_KV_SHARE disk image: a state off its pages, or a range past its image, is refused before any copy" {
    const a = t.allocator;
    defer {
        Record.copies.deinit(a);
        Record.copies = .empty;
    }
    var d = Record.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    var f: Fixture = .{ .conv = undefined, .states = undefined, .kv = undefined, .format = .bf16 };
    var seq = f.seq(&d);
    const paged = try snap.saveAs(a, &d, stream, &seq, null, true);
    defer snap.drop(a, stream, paged);
    var host: [64]u8 = undefined;
    const p: disk.Pages = .{ .base = Fixture.base, .tokens = 64, .ids = f.ids[0..3], .kv = .bf16, .head_kv = null };
    Record.copies.clearRetainingCapacity();
    try t.expectError(error.BadKeptRange, disk.copyPaged(&d, stream, paged, p, &.{.{ .off = 0, .len = 64 }}, &host, true)); // 3 pages for 256 tokens
    try t.expectEqual(@as(usize, 0), Record.copies.items.len);
    var whole = p;
    whole.ids = &f.ids;
    const end = 32 + snap.bytesKv(256, .full, .bf16, null);
    try t.expectError(error.BadKeptRange, disk.copyPaged(&d, stream, paged, whole, &.{.{ .off = end - 32, .len = 64 }}, &host, true));
}

/// An engine as the disk image's whole check sees it: its attention format, and a head loaded or not.
const Loaded = struct {
    const Engine = struct { kv: Kv };
    pub const Cuda = struct { engine: *const Engine, head: ?*const u8 };
};

test "TENSORFOLD_PREEMPT_TURN: a parked snapshot of an engine with the MTP head is whole (one without the head's label was refused: NotWhole)" {
    const a = t.allocator;
    defer {
        Record.copies.deinit(a);
        Record.copies = .empty;
    }
    var d = Record.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    var f: Fixture = .{ .conv = undefined, .states = undefined, .kv = undefined, .format = .fp8 };
    var seq = f.seqAt(&d, 200);
    const engine: Loaded.Engine = .{ .kv = .fp8 };
    const head: u8 = 0;
    const c: Loaded.Cuda = .{ .engine = &engine, .head = &head };
    const V = disk.View(Loaded);
    _, const head_kv = V.formats(&c);
    try t.expect(head_kv != null);
    const unlabelled = try snap.saveAs(a, &d, stream, &seq, null, true); // how a park took it: the tier refused it
    defer snap.drop(a, stream, unlabelled);
    try t.expect(!V.wholeSnap(&c, unlabelled));
    const parked = try snap.saveParked(a, &d, stream, &seq, head_kv);
    defer snap.drop(a, stream, parked);
    try t.expect(V.wholeSnap(&c, parked));
    try t.expectEqual(@as(usize, 200), parked.at);
    try t.expectEqual(unlabelled.buf.len, parked.buf.len); // the same states and tail: a paged state holds no rows
}
