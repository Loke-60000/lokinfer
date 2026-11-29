//! The exact-order MXFP8 prompt tile (qmmf.cu prompt_mx_body EXACT, TF_FLASHNEXT_PROMPT_MX_EXACT) against the exact lane:
//! at each shape, how many outputs differ in bits from the lane's (fp32 and bf16 out) for the relaxed tile and this tile,
//! which must be none, then the median time of the three on bf16 out.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const rig = @import("flashnext_rig.zig");

const Shape = struct { n: usize, k: usize };

/// Widths of 1,024 to 4,096 columns and an odd multiple of 64 at Flash Next's K (2,560 inputs, 6,144 for the mixer
/// output), then its two widest projections; the weights' K slices are 1, 2, 4 and 8 among these.
const shapes = [_]Shape{
    .{ .n = 1024, .k = 2560 },
    .{ .n = 2048, .k = 2560 },
    .{ .n = 4096, .k = 2560 },
    .{ .n = 2112, .k = 2560 },
    .{ .n = 1024, .k = 6144 },
    .{ .n = 2560, .k = 6144 },
    .{ .n = 16480, .k = 2560 },
    .{ .n = 13952, .k = 2560 },
};
const row_counts = [_]usize{ 1, 64, 128, 300, 1024, 3072 };
const max_rows = row_counts[row_counts.len - 1];
const runs = 9;

/// Random e4m3 codes (no NaN) and UE8M0 scales from 2^-15 to 2^8 with some 2^-127 bytes, packed for the lane.
fn weight(r: *rig.Rig, a: std.mem.Allocator, rng: std.Random, sh: Shape) !cuda.qmmf.Weight {
    const codes = try a.alloc(u8, sh.n * sh.k);
    for (codes) |*c| {
        const v = rng.int(u8);
        c.* = if (v & 0x7F == 0x7F) 0 else v;
    }
    const scales = try a.alloc(u8, sh.n * sh.k / 32);
    for (scales, 0..) |*s, i| s.* = if (i % 97 == 0) 0 else 112 + rng.uintLessThan(u8, 24);
    const pc = try a.alloc(u8, cuda.mxfp8.padded(sh.n) * sh.k);
    cuda.mxfp8.packCodes(pc, codes, sh.n, sh.k);
    const ps = try a.alloc(u8, cuda.mxfp8.padded(sh.n) * (sh.k / 32));
    cuda.mxfp8.packScales(ps, scales, sh.n, sh.k);
    var w = cuda.mxfp8.weight(try r.dev(pc), try r.dev(ps), sh.n, sh.k);
    w.scale = 0.8125; // the tensor scale multiplies each sum once
    return w;
}

fn call(lane: *const cuda.qmmf.Lane, which: usize, s: cuda.Stream, x: u64, ldx: usize, m: usize, w: cuda.qmmf.Weight, y: u64, part: u64, out: cuda.qmmf.Out) !void {
    switch (which) {
        0 => try lane.matmulOut(s, x, ldx, m, w, y, out, part),
        1 => try lane.matmulPromptMxTile(s, x, ldx, m, w, y, out, m <= cuda.qmmf.prompt_mx_small_rows),
        else => try lane.matmulPromptMxExact(s, x, ldx, m, w, y, out),
    }
}

/// Outputs whose bits differ from `want`'s.
fn differing(comptime T: type, got: []const T, want: []const T) usize {
    var n: usize = 0;
    for (got, want) |g, w| n += @intFromBool(g != w);
    return n;
}

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x3128_0e);
    var r = try rig.Rig.init(gpu, a, prng.random());
    defer r.deinit();
    var lane = try cuda.qmmf.Lane.load(gpu.d, @intCast(try gpu.ctx.capability() / 10));
    defer lane.unload();
    try lane.loadPromptMx(1024, true);
    var start = try cuda.Event.init(gpu.d, true);
    defer start.deinit();
    var stop = try cuda.Event.init(gpu.d, true);
    defer stop.deinit();
    var checked: usize = 0;
    for (shapes) |sh| {
        const w = try weight(&r, a, prng.random(), sh);
        const ldx = sh.k + 64; // rows apart, as a pass's views are
        const x = try r.dev(std.mem.sliceAsBytes(r.bfs(max_rows * ldx, 1.0)));
        var part_bytes: usize = 16;
        for (row_counts) |m| part_bytes = @max(part_bytes, lane.partBytes(m, w));
        const part = try r.out(part_bytes);
        const bytes = max_rows * sh.n * 4;
        var ys: [3]u64 = undefined;
        for (&ys) |*y| y.* = try r.out(bytes);
        for (row_counts) |m| {
            const total = m * sh.n;
            var diff: [2][2]usize = undefined; // relaxed, exact-order; fp32 then bf16
            for ([_]cuda.qmmf.Out{ .f32, .bf16 }, 0..) |out, oi| {
                for (ys, 0..) |y, which| {
                    // 0xff bytes first, so an output a kernel never writes reads as a difference
                    try gpu.d.check(gpu.d.api.cuMemsetD8Async(y, 0xff, bytes, r.s.handle), "cuMemsetD8Async");
                    try call(&lane, which, r.s, x, ldx, m, w, y, part, out);
                }
                try r.s.synchronize();
                if (out == .f32) {
                    const want = try r.back(u32, ys[0], total);
                    for (0..2) |t| diff[t][oi] = differing(u32, try r.back(u32, ys[t + 1], total), want);
                } else {
                    const want = try r.back(u16, ys[0], total);
                    for (0..2) |t| diff[t][oi] = differing(u16, try r.back(u16, ys[t + 1], total), want);
                }
            }
            var us: [3]f64 = undefined;
            for (&us, 0..) |*u, which| {
                for (0..2) |_| try call(&lane, which, r.s, x, ldx, m, w, ys[which], part, .bf16);
                var t: [runs]f64 = undefined;
                for (&t) |*v| {
                    try start.record(r.s);
                    try call(&lane, which, r.s, x, ldx, m, w, ys[which], part, .bf16);
                    try stop.record(r.s);
                    try stop.synchronize();
                    v.* = @as(f64, try start.elapsedMs(stop)) * 1e3;
                }
                std.mem.sort(f64, &t, {}, std.sort.asc(f64));
                u.* = t[runs / 2];
            }
            std.debug.print("qmmf-prompt-mx-exact n={d} k={d} sk={d} m={d}: outputs differing from the lane (fp32/bf16 of {d}): relaxed {d}/{d}, exact-order {d}/{d}; median us: lane {d:.1}, relaxed {d:.1}, exact-order {d:.1}\n", .{ sh.n, sh.k, cuda.qmmf.slices(w), m, total, diff[0][0], diff[0][1], diff[1][0], diff[1][1], us[0], us[1], us[2] });
            try check.expect(diff[1][0] == 0 and diff[1][1] == 0, "exact-order tile n={d} k={d} m={d}: {d} fp32 and {d} bf16 outputs differ from the exact lane", .{ sh.n, sh.k, m, diff[1][0], diff[1][1] });
            checked += 2 * total;
        }
    }
    check.pass("exact-order MXFP8 prompt tile: all {d} outputs (fp32 and bf16, {d} shapes x {d} row counts) carry the exact lane's bits", .{ checked, shapes.len, row_counts.len });
}
