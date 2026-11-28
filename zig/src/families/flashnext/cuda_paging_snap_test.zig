//! Snapshot copy arguments across shuffled pages, using only initialized borrowed address views.
const std = @import("std");
const cuda = @import("cuda");
const pages = @import("cuda_pages.zig");
const prompt = @import("cuda_prompt.zig");
const wt = @import("cuda_prompt_wt.zig");
const snap = @import("cuda_snap.zig");
const Kv = @import("cuda_kv.zig").Kv;

const Fake = struct {
    var copies: [512][3]u64 = @splat(.{ 0, 0, 0 });
    var n: usize = 0;
    var pending = false;
    var fail_copy: usize = 0;
    var fail_wait = false;
    var early_free = false;
    fn alloc(out: *u64, _: usize) callconv(.c) c_int {
        out.* = 0x8000_0000;
        return 0;
    }
    fn free(_: u64) callconv(.c) c_int {
        early_free = early_free or pending;
        return 0;
    }
    fn copy(dst: u64, src: u64, size: usize, _: cuda.abi.Stream) callconv(.c) c_int {
        copies[n] = .{ dst, src, size };
        n += 1;
        pending = true;
        return if (n == fail_copy) cuda.abi.error_not_ready else 0;
    }
    fn wait(_: cuda.abi.Stream) callconv(.c) c_int {
        if (fail_wait) return cuda.abi.error_not_ready;
        pending = false;
        return 0;
    }
    fn context() callconv(.c) c_int {
        pending = false;
        return 0;
    }
    fn driver() cuda.Driver {
        n = 0;
        pending = false;
        fail_copy = 0;
        fail_wait = false;
        early_free = false;
        var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemcpyDtoDAsync_v2 = copy;
        d.api.cuStreamSynchronize = wait;
        d.api.cuCtxSynchronize = context;
        return d;
    }
};

const Fixture = struct {
    conv: [wt.linear_n]cuda.DeviceBuffer,
    states: [wt.linear_n]cuda.DeviceBuffer,
    kv: [4][wt.attn_n]cuda.DeviceBuffer,
    ids: [4]u32 = .{ 7, 2, 11, 0 },
    /// The pages' and the sequence's rows (--kv-cache).
    format: Kv,
    fn init(f: *Fixture, d: *const cuda.Driver) void {
        for (&f.conv, &f.states, 0..) |*cv, *st, i| {
            cv.* = .{ .d = d, .ptr = 0x10000 + i * 0x1000, .len = 0, .borrowed = true };
            st.* = .{ .d = d, .ptr = 0x20000 + i * 0x1000, .len = 0, .borrowed = true };
        }
        const p = f.paged(d);
        for (std.enums.values(pages.Part), 0..) |part, i| for (&f.kv[i], 0..) |*v, layer| {
            v.* = .{ .d = d, .ptr = p.at(layer, part), .len = 0, .borrowed = true };
        };
    }
    fn paged(f: *Fixture, d: *const cuda.Driver) pages.Paged {
        return .{ .base = 0x4000_0000, .table = .{ .d = d, .ptr = 0x5000, .len = 0, .borrowed = true }, .ids = &f.ids, .tokens = 64, .own_ids = false, .kv = f.format };
    }
    fn seq(f: *Fixture, d: *const cuda.Driver) prompt.Seq {
        return .{ .conv = &f.conv, .state = &f.states, .kc = &f.kv[0], .vc = &f.kv[1], .ikc = &f.kv[2], .pooled = &f.kv[3], .paged = f.paged(d), .tail = .{ .d = d, .ptr = 0x9000_0000, .len = 0, .borrowed = true }, .history = .{ 5, 9 }, .fed = 150, .logits = &.{}, .cap = 200, .kv = f.format };
    }
};

test "paged snapshots: save and restore keep contiguous order across partial shuffled pages, bf16 or fp8 rows" {
    for (std.enums.values(Kv)) |kv| try shuffled(kv);
}

fn shuffled(kv: Kv) !void {
    var d = Fake.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    var f: Fixture = undefined;
    f.ids = .{ 7, 2, 11, 0 };
    f.format = kv;
    f.init(&d);
    var seq = f.seq(&d);
    const kept = try snap.save(std.testing.allocator, &d, stream, &seq, null);
    defer snap.drop(std.testing.allocator, stream, kept);
    const saved = Fake.copies;
    const n = Fake.n;
    var off: u64 = 0;
    for (saved[0..n]) |copy| {
        try std.testing.expectEqual(kept.buf.ptr + off, copy[0]);
        off += copy[2];
    }
    try std.testing.expectEqual(@as(u64, snap.bytesKv(150, .full, kv, null)), off);
    const p = f.paged(&d);
    var i: usize = 2 * wt.linear_n;
    for (std.enums.values(pages.Part)) |part| for (0..wt.attn_n) |layer| {
        const per = pages.rows(part, 64);
        const count: usize = if (part == .pooled) 150 / 4 else 150;
        var r: usize = 0;
        while (r < count) : (i += 1) {
            const take = @min(per, count - r);
            try std.testing.expectEqual(p.rowAt(layer, part, r), saved[i][1]);
            try std.testing.expectEqual(take * pages.rowBytes(kv, part), saved[i][2]);
            r += take;
        }
    };
    try std.testing.expectEqual(n - 1, i);
    Fake.n = 0;
    seq.fed = 0;
    try snap.restore(stream, &seq, null, kept);
    try std.testing.expectEqual(n, Fake.n);
    for (saved[0..n], Fake.copies[0..n]) |a, b| try std.testing.expectEqual([3]u64{ a[1], a[0], a[2] }, b);
    try std.testing.expectEqual(@as(usize, 150), seq.fed);
    var flat = seq;
    flat.paged = null;
    Fake.n = 0;
    try snap.restore(stream, &flat, null, kept);
    try std.testing.expectEqual(@as(usize, 2 * wt.linear_n + 4 * wt.attn_n + 1), Fake.n);
}

test "paged snapshots: a failed copy drains before freeing the snapshot destination" {
    var d = Fake.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    var f: Fixture = undefined;
    f.ids = .{ 7, 2, 11, 0 };
    f.format = .bf16;
    f.init(&d);
    var seq = f.seq(&d);
    Fake.fail_copy = 5;
    Fake.fail_wait = true;
    try std.testing.expectError(error.NotReady, snap.save(std.testing.allocator, &d, stream, &seq, null));
    try std.testing.expect(!Fake.pending and !Fake.early_free);
}

test "paged snapshots: drop requires context proof when its stream wait fails" {
    var d = Fake.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    var f: Fixture = undefined;
    f.ids = .{ 7, 2, 11, 0 };
    f.format = .bf16;
    f.init(&d);
    var seq = f.seq(&d);
    const kept = try snap.save(std.testing.allocator, &d, stream, &seq, null);
    Fake.pending = true;
    Fake.fail_wait = true;
    snap.drop(std.testing.allocator, stream, kept);
    try std.testing.expect(!Fake.pending and !Fake.early_free);
}

test "paged snapshots: the pooled MTP head occupies the thirteenth layer with the same logical byte order" {
    // the head's rows in bf16 beside bf16, fp8 or NVFP4 layers, and in their format (TF_FLASHNEXT_HEAD_KV=fp8)
    for ([_][2]Kv{ .{ .bf16, .bf16 }, .{ .fp8, .bf16 }, .{ .fp8, .fp8 }, .{ .fp8_nvfp4, .bf16 }, .{ .nvfp4, .bf16 }, .{ .nvfp4, .nvfp4 } }) |kvs| try pooledHead(kvs[0], kvs[1]);
}

fn pooledHead(kv: Kv, head_kv: Kv) !void {
    var d = Fake.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    var f: Fixture = undefined;
    f.ids = .{ 7, 2, 11, 0 };
    f.format = kv;
    f.init(&d);
    var seq = f.seq(&d);
    var p = f.paged(&d);
    p.head = head_kv;
    seq.paged = p;
    const Draft = @import("cuda_mtp_draft.zig").Draft;
    var head = try Draft.initIn(std.testing.allocator, &d, 200, 8, 16, &p, 0xa000_0000, Draft.runBytes(8, 16));
    defer head.deinit();
    try std.testing.expectEqual(head_kv, head.kv);
    // the head's layer starts after the model's twelve, its parts at its own rows' offsets
    try std.testing.expectEqual(p.base + wt.attn_n * pages.layerBytes(kv, 64) + 64 * head_kv.keyRow(), head.vc.ptr);
    try std.testing.expectEqual(@as(i64, @intCast(pages.pageBytesOf(kv, 64, head_kv) / 2)), head.pg.ps);
    head.len = seq.fed;
    const kept = try snap.save(std.testing.allocator, &d, stream, &seq, &head);
    defer snap.drop(std.testing.allocator, stream, kept);
    const saved = Fake.copies;
    const n = Fake.n;
    var i: usize = 2 * wt.linear_n;
    for (std.enums.values(pages.Part)) |part| {
        const count: usize = if (part == .pooled) 150 / 4 else 150;
        i += wt.attn_n * ((count + pages.rows(part, 64) - 1) / pages.rows(part, 64));
    }
    i += 1;
    for (std.enums.values(pages.Part)) |part| {
        const per = pages.rows(part, 64);
        const count: usize = if (part == .pooled) 150 / 4 else 150;
        var row: usize = 0;
        while (row < count) : (i += 1) {
            const take = @min(per, count - row);
            try std.testing.expectEqual(p.rowAt(wt.attn_n, part, row), saved[i][1]);
            try std.testing.expectEqual(take * pages.rowBytes(head_kv, part), saved[i][2]);
            row += take;
        }
    }
    try std.testing.expectEqual(n, i);
    var off: u64 = 0;
    for (saved[0..n]) |copy| {
        try std.testing.expectEqual(kept.buf.ptr + off, copy[0]);
        off += copy[2];
    }
    try std.testing.expectEqual(@as(u64, snap.bytesKv(150, .full, kv, head_kv)), off);
    Fake.n = 0;
    seq.fed = 0;
    try snap.restore(stream, &seq, &head, kept);
    try std.testing.expectEqual(n, Fake.n);
    for (saved[0..n], Fake.copies[0..n]) |a, b| try std.testing.expectEqual([3]u64{ a[1], a[0], a[2] }, b);
    try std.testing.expectEqual(@as(usize, 150), head.len);
}

test "TF_KV_SHARE: a state on the store's pages copies the DeltaNet states and the n-gram tail alone, the head's rows left too" {
    for ([_]Kv{ .bf16, .fp8, .nvfp4 }) |kv| for ([_]bool{ false, true }) |drafting| try onPages(kv, drafting);
}

fn onPages(kv: Kv, drafting: bool) !void {
    var d = Fake.driver();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    var f: Fixture = undefined;
    f.ids = .{ 7, 2, 11, 0 };
    f.format = kv;
    f.init(&d);
    var seq = f.seq(&d);
    var p = f.paged(&d);
    p.head = .bf16;
    seq.paged = p;
    const Draft = @import("cuda_mtp_draft.zig").Draft;
    var head = try Draft.initIn(std.testing.allocator, &d, 200, 8, 16, &p, 0xa000_0000, Draft.runBytes(8, 16));
    defer head.deinit();
    head.len = seq.fed;
    const kept = try snap.saveAs(std.testing.allocator, &d, stream, &seq, if (drafting) &head else null, true);
    defer snap.drop(std.testing.allocator, stream, kept);
    try std.testing.expectEqual(@as(usize, 150), kept.at);
    try std.testing.expectEqual(@as(usize, 0), kept.rows());
    try std.testing.expectEqual(drafting, kept.head);
    // the conv windows and states, then the tail: no page is read, and the head's rows stay on the pages
    try std.testing.expectEqual(@as(usize, 2 * wt.linear_n + 1), Fake.n);
    var off: u64 = 0;
    for (Fake.copies[0..Fake.n]) |copy| {
        try std.testing.expect(copy[1] < p.base or copy[1] == seq.tail.ptr);
        try std.testing.expectEqual(kept.buf.ptr + off, copy[0]);
        off += copy[2];
    }
    try std.testing.expectEqual(@as(u64, snap.bytesKv(0, .full, kv, null)), off);
    // an in-pass mark writes its tail where this state's buffer holds it (Mark.rows)
    try std.testing.expectEqual(off - snap.layout.tail_size, snap.layout.tail(kept.rows(), kv));
    Fake.n = 0;
    seq.fed = 0;
    seq.history = .{ 0, 0 };
    head.len = 0;
    try snap.restore(stream, &seq, if (drafting) &head else null, kept);
    try std.testing.expectEqual(@as(usize, 2 * wt.linear_n + 1), Fake.n);
    try std.testing.expectEqual(@as(usize, 150), seq.fed);
    try std.testing.expectEqual([2]i64{ 5, 9 }, seq.history);
    if (drafting) try std.testing.expectEqual(@as(usize, 150), head.len);
    // a drafting stream takes no state kept without the head's rows
    if (!drafting) try std.testing.expectError(error.NoHeadState, snap.restore(stream, &seq, &head, kept));
}
