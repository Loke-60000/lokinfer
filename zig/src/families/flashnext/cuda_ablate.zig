//! Per-request abliteration, an identity a model id: a baked W' = W - R diag(lam) R^T W's output on its rows.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const identities = @import("lanes").identities;
const wt = @import("cuda_prompt_wt.zig");
const zs = @import("cuda_zero_slice.zig");

const dims = wt.dims;
const slots = wt.slots;
const layers_n = wt.layers_n;

pub const max_k = 4;
/// Floats an identity takes in the table: max_k directions, then max_k lam_attn and max_k lam_shared (k of each used).
const stride = max_k * dims + 2 * max_k;
/// Floats one per-layer entry takes: its direction, its row scale (D's diagonal), its lam.
const entry = 2 * dims + 1;

/// TENSORFOLD_IDENTITIES' files: `directions` [k, dims] fp32 orthonormal, `lam_attn`, `lam_shared` [k], `first_layer`.
pub const Ablation = struct {
    /// [n * stride] fp32: each identity's [k * dims directions | k lam_attn | k lam_shared] from its block's start
    table: cuda.DeviceBuffer,
    /// [n * 2] i32: each identity's k (0: a per-layer identity) and first layer
    meta: cuda.DeviceBuffer,
    /// [entries * entry] fp32: the per-layer identities' [direction | row scale | lam], one entry a listed layer
    layer_table: cuda.DeviceBuffer,
    /// [n * layers_n] i32: identity i's entry for a layer, -1 where it leaves the layer alone (every global identity's)
    layer_map: cuda.DeviceBuffer,
    n: usize,
    /// Each identity's layers by kind (bit l: layer l): a launch that no asking row's identity reaches is skipped.
    reach: [identities.max][2]u64,
    /// Every identity's floats and layers, hashed: a disk state's identity takes it (cuda_disk.zig).
    hash: u64,

    /// lam_attn on a token mixer's output projection, lam_shared on the shared expert's down projection.
    pub const Kind = enum(u8) { attn = 0, shared = 1 };

    /// The listed identities' files on the device, strengths times TENSORFOLD_ABLATE_SCALE; null: none listed.
    pub fn fromEnv(gpa: std.mem.Allocator, io: std.Io, drv: *const cuda.Driver) !?Ablation {
        var names: [identities.max]identities.Identity = undefined;
        const listed = try identities.fromEnv(&names);
        if (listed.len == 0) return null;
        const scale: f32 = if (env("TENSORFOLD_ABLATE_SCALE")) |v| std.fmt.parseFloat(f32, v) catch return error.BadAblateScale else 1;
        if (!std.math.isFinite(scale)) return error.BadAblateScale;
        const host = try gpa.alloc(f32, listed.len * stride);
        defer gpa.free(host);
        @memset(host, 0);
        var meta: [identities.max * 2]i32 = @splat(0);
        const map = try gpa.alloc(i32, listed.len * layers_n);
        defer gpa.free(map);
        @memset(map, -1);
        var entries: std.ArrayList(f32) = .empty;
        defer entries.deinit(gpa);
        var a: Ablation = .{ .table = undefined, .meta = undefined, .layer_table = undefined, .layer_map = undefined, .n = listed.len, .reach = @splat(.{ 0, 0 }), .hash = 0 };
        for (listed, 0..) |ident, i| {
            const block = host[i * stride ..][0..stride];
            var file = core.safetensors.File.open(gpa, io, ident.path) catch |err| return failed(i, ident, err);
            defer file.close(io);
            if (file.get("layers") != null) {
                const before = entries.items.len / entry;
                const reach = loadLayers(gpa, &file, scale, &entries, map[i * layers_n ..][0..layers_n]) catch |err| return failed(i, ident, err);
                meta[2 * i + 1] = @intCast(@ctz(reach)); // meta[2 * i] stays 0: per-layer
                a.reach[i] = .{ reach, 0 };
                std.log.info("identity {d} {s}: {s}, one direction at each of {d} layers from layer {d} (mixers only, scale {d})", .{ i + 1, ident.id, ident.path, entries.items.len / entry - before, @ctz(reach), scale });
                continue;
            }
            const got = load(&file, scale, block) catch |err| return failed(i, ident, err);
            meta[2 * i] = @intCast(got.k);
            meta[2 * i + 1] = @intCast(got.first);
            const from = ~@as(u64, 0) << @intCast(got.first);
            a.reach[i] = .{ from, from };
            std.log.info("identity {d} {s}: {s}, {d} directions from layer {d}, lam_attn {any}, lam_shared {any} (scale {d})", .{ i + 1, ident.id, ident.path, got.k, got.first, block[got.k * dims ..][0..got.k], block[got.k * dims + got.k ..][0..got.k], scale });
        }
        // a buffer is never empty: a list with no per-layer identity keeps one unused entry
        if (entries.items.len == 0) try entries.appendNTimes(gpa, 0, entry);
        const used = meta[0 .. 2 * listed.len];
        var h = std.hash.Wyhash.init(listed.len);
        for ([_][]const u8{ std.mem.sliceAsBytes(host), std.mem.sliceAsBytes(used), std.mem.sliceAsBytes(entries.items), std.mem.sliceAsBytes(map) }) |b| h.update(b);
        a.hash = h.final();
        a.table = try cuda.DeviceBuffer.fromHost(drv, std.mem.sliceAsBytes(host));
        errdefer a.table.free();
        a.meta = try cuda.DeviceBuffer.fromHost(drv, std.mem.sliceAsBytes(used));
        errdefer a.meta.free();
        a.layer_table = try cuda.DeviceBuffer.fromHost(drv, std.mem.sliceAsBytes(entries.items));
        errdefer a.layer_table.free();
        a.layer_map = try cuda.DeviceBuffer.fromHost(drv, std.mem.sliceAsBytes(map));
        return a;
    }

    fn failed(i: usize, ident: identities.Identity, err: anyerror) anyerror {
        std.log.err("identity {d} {s}: {s}: {s}", .{ i + 1, ident.id, ident.path, @errorName(err) });
        return err;
    }

    const Loaded = struct { k: usize, first: usize };

    /// One identity's directions, then lam_attn and lam_shared times `scale`, packed from `out`'s start.
    fn load(file: *const core.safetensors.File, scale: f32, out: []f32) !Loaded {
        const dirs = file.get("directions") orelse return error.AblateFileMissesDirections;
        if (dirs.dtype != .f32 or dirs.rank != 2 or dirs.shape[1] != dims) return error.AblateDirectionsShape;
        const k = dirs.shape[0];
        if (k < 1 or k > max_k) return error.AblateDirectionsShape;
        const lam_attn = file.get("lam_attn") orelse return error.AblateFileMissesLambdas;
        const lam_shared = file.get("lam_shared") orelse return error.AblateFileMissesLambdas;
        if (!lam_attn.is(.f32, &.{k}) or !lam_shared.is(.f32, &.{k})) return error.AblateLambdaShape;
        const first_t = file.get("first_layer") orelse return error.AblateFileMissesFirstLayer;
        if (!first_t.is(.i64, &.{1})) return error.AblateFirstLayerShape;
        const first = std.mem.readInt(i64, first_t.bytes[0..8], .little);
        if (first < 0 or first >= layers_n) return error.AblateFirstLayerShape;
        // the mapped bytes may be unaligned: copied out before they are read as floats
        @memcpy(std.mem.sliceAsBytes(out[0 .. k * dims]), dirs.bytes);
        @memcpy(std.mem.sliceAsBytes(out[k * dims ..][0..k]), lam_attn.bytes);
        @memcpy(std.mem.sliceAsBytes(out[k * dims + k ..][0..k]), lam_shared.bytes);
        for (0..k) |a| for (0..k) |b| {
            var dot: f64 = 0;
            for (out[a * dims ..][0..dims], out[b * dims ..][0..dims]) |x, y| dot += @as(f64, x) * y;
            const want: f64 = if (a == b) 1 else 0;
            // written so a NaN fails it too
            if (!(@abs(dot - want) <= 1e-3)) return error.AblateDirectionsNotOrthonormal;
        };
        for (out[k * dims ..][0 .. 2 * k]) |*l| {
            if (!std.math.isFinite(l.*)) return error.AblateLambdaShape;
            l.* *= scale;
        }
        return .{ .k = k, .first = @intCast(first) };
    }

    /// A per-layer file (a baked W' = D (W - lam v v^T W) on its mixers) into `entries` and `map`; its layers' bits.
    fn loadLayers(gpa: std.mem.Allocator, file: *const core.safetensors.File, scale: f32, entries: *std.ArrayList(f32), map: []i32) !u64 {
        // `layers` [n] i64 rising, `directions` [n, dims] unit rows, `lam` [n], `row_scale` [n, dims] (absent: ones)
        const which = file.get("layers").?;
        if (which.dtype != .i64 or which.rank != 1 or which.shape[0] < 1 or which.shape[0] > layers_n) return error.AblateLayersShape;
        const n = which.shape[0];
        const dirs = file.get("directions") orelse return error.AblateFileMissesDirections;
        if (!dirs.is(.f32, &.{ n, dims })) return error.AblateDirectionsShape;
        const lam = file.get("lam") orelse return error.AblateFileMissesLambdas;
        if (!lam.is(.f32, &.{n})) return error.AblateLambdaShape;
        const rows = file.get("row_scale");
        if (rows) |r| if (!r.is(.f32, &.{ n, dims })) return error.AblateRowScaleShape;
        const base = entries.items.len / entry;
        const block = try entries.addManyAsSlice(gpa, n * entry);
        var reach: u64 = 0;
        var last: i64 = -1;
        for (0..n) |j| {
            const layer = std.mem.readInt(i64, which.bytes[8 * j ..][0..8], .little);
            if (layer <= last or layer >= layers_n) return error.AblateLayersShape;
            last = layer;
            const e = block[j * entry ..][0..entry];
            // the mapped bytes may be unaligned: copied out before they are read as floats
            @memcpy(std.mem.sliceAsBytes(e[0..dims]), dirs.bytes[4 * dims * j ..][0 .. 4 * dims]);
            if (rows) |r| @memcpy(std.mem.sliceAsBytes(e[dims..][0..dims]), r.bytes[4 * dims * j ..][0 .. 4 * dims]) else @memset(e[dims..][0..dims], 1);
            @memcpy(std.mem.sliceAsBytes(e[2 * dims ..][0..1]), lam.bytes[4 * j ..][0..4]);
            var norm: f64 = 0;
            for (e[0..dims]) |x| norm += @as(f64, x) * x;
            if (!(@abs(norm - 1) <= 1e-3)) return error.AblateDirectionsNotOrthonormal;
            for (e[dims..][0..dims]) |x| if (!std.math.isFinite(x) or x <= 0) return error.AblateRowScaleShape;
            if (!std.math.isFinite(e[2 * dims])) return error.AblateLambdaShape;
            e[2 * dims] *= scale;
            map[@intCast(layer)] = @intCast(base + j);
            reach |= @as(u64, 1) << @intCast(layer);
        }
        return reach;
    }

    pub fn deinit(a: *Ablation) void {
        a.table.free();
        a.meta.free();
        a.layer_table.free();
        a.layer_map.free();
        a.* = undefined;
    }

    /// A writer's fp32 rows, `row_stride` apart and the sum of `slices` slices `slice_stride` apart, by `who`.
    pub fn apply(a: *const Ablation, f: cuda.Function, stream: cuda.Stream, layer: usize, kind: Kind, y: u64, row_stride: usize, slice_stride: usize, slices: usize, who: u64, rows: usize) !void {
        if (rows == 0) return;
        if (rows > 65535 or slices < 1 or row_stride < dims) return error.AblateRows;
        var args: cuda.Args = .{};
        args.add(y);
        args.add(@as(c_longlong, @intCast(row_stride)));
        args.add(@as(c_longlong, @intCast(slice_stride)));
        args.add(@as(c_int, @intCast(slices)));
        args.add(who);
        args.add(a.table.ptr);
        args.add(a.meta.ptr);
        args.add(@as(c_int, stride));
        args.add(@as(c_int, @backingInt(kind)));
        args.add(@as(c_int, @intCast(layer)));
        args.add(@as(c_int, dims));
        args.add(a.layer_table.ptr);
        args.add(a.layer_map.ptr);
        args.add(@as(c_int, layers_n));
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &args);
    }

    /// Whether identity `id` (1..n) corrects `kind` at `layer`.
    fn reaches(a: *const Ablation, id: u8, layer: usize, kind: Kind) bool {
        if (id == 0 or id > a.n) return false;
        return a.reach[id - 1][@backingInt(kind)] >> @intCast(layer) & 1 != 0;
    }
};

/// Refused at load before anything is read: the correction runs on one rank (the shared expert's rank sum).
pub fn check(tp: usize) !void {
    var names: [identities.max]identities.Identity = undefined;
    if (tp != 1 and (try identities.fromEnv(&names)).len > 0) return error.IdentitiesNeedOneRank;
}

/// Each row of a pass's `n` in the scratch's `who`: its lane's (or the lone sequence's) identity, 0 the stock model.
pub fn stage(pass: anytype, n: usize) !void {
    if (pass.m.abl == null) return;
    if (pass.lanes.len == 0) {
        if (pass.seq.identity != 0) try fill(pass, 0, n, pass.seq.identity);
        return;
    }
    for (pass.lanes) |l| {
        if (l.seq.identity != 0) break;
    } else return; // all stock: nothing reads `who`
    var at: usize = 0;
    for (pass.lanes) |l| {
        try fill(pass, at, l.rows, l.seq.identity);
        at += l.rows;
    }
}

/// The mixer's output in part, its K slices as the layer's write-back sums them, before that write-back.
pub fn mixer(pass: anytype, layer: usize) !void {
    const a = pass.m.abl orelse return;
    if (!asked(pass, a, layer, .attn)) return;
    const s = pass.s;
    const sl = zs.slices(pass.zero_slices, s.cap, pass.rows, pass.out_slices);
    try a.apply(pass.k.ablate, pass.stream, layer, .attn, s.part, dims, sl.stride, sl.count, s.who, pass.rows);
}

/// The shared expert's output before the router's weight: y's last slot, or where a write-back reads it in place.
pub fn shared(pass: anytype, layer: usize) !void {
    const a = pass.m.abl orelse return;
    if (!asked(pass, a, layer, .shared)) return;
    const s = pass.s;
    // ponytail: shared_direct (patch 0016's in-place read, once ported) leaves y's slot unwritten
    if (@hasField(@TypeOf(pass.*), "shared_direct") and pass.shared_direct) return a.apply(pass.k.ablate, pass.stream, layer, .shared, s.shared_out, dims, 0, 1, s.who, pass.rows);
    try a.apply(pass.k.ablate, pass.stream, layer, .shared, s.y + (slots - 1) * dims * 4, slots * dims, 0, 1, s.who, pass.rows);
}

/// Whether some row of the pass has an identity that corrects `kind` at `layer`; none: no launch.
fn asked(pass: anytype, a: *const Ablation, layer: usize, kind: Ablation.Kind) bool {
    if (pass.lanes.len == 0) return a.reaches(pass.seq.identity, layer, kind);
    for (pass.lanes) |l| if (a.reaches(l.seq.identity, layer, kind)) return true;
    return false;
}

fn fill(pass: anytype, at: usize, rows: usize, id: u8) !void {
    const d = pass.stream.d;
    try d.check(d.api.cuMemsetD32Async(pass.s.who + at * 4, id, rows, pass.stream.handle), "cuMemsetD32Async");
}

fn env(name: [:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

test "identities are refused at --tp 2 before anything loads, the legacy pair too; a malformed list is refused" {
    const sys = @import("sys").env;
    try check(2);
    _ = sys.setenv("TENSORFOLD_IDENTITIES", "skuld=/a/skuld.safetensors", 1);
    try std.testing.expectError(error.IdentitiesNeedOneRank, check(2));
    try check(1);
    _ = sys.setenv("TENSORFOLD_IDENTITIES", "skuld", 1);
    try std.testing.expectError(error.IdentitiesMalformed, check(2));
    _ = sys.unsetenv("TENSORFOLD_IDENTITIES");
    _ = sys.setenv("TENSORFOLD_ABLATE", "/a/skuld.safetensors", 1);
    defer _ = sys.unsetenv("TENSORFOLD_ABLATE");
    try check(2); // the path alone names no identity
    _ = sys.setenv("TENSORFOLD_ABLATE_MODEL", "abliterated", 1);
    defer _ = sys.unsetenv("TENSORFOLD_ABLATE_MODEL");
    try std.testing.expectError(error.IdentitiesNeedOneRank, check(2));
}

test "a launch runs only at the layers and kinds an asking row's identity reaches" {
    var a: Ablation = .{ .table = undefined, .meta = undefined, .layer_table = undefined, .layer_map = undefined, .n = 2, .reach = @splat(.{ 0, 0 }), .hash = 0 };
    a.reach[0] = .{ ~@as(u64, 0) << 3, ~@as(u64, 0) << 3 };
    a.reach[1] = .{ 1 << 7, 0 };
    const Seq = struct { identity: u8 };
    const Lane = struct { seq: Seq, rows: usize = 1 };
    const P = struct { lanes: []const Lane, seq: Seq = .{ .identity = 0 } };
    const stock = [_]Lane{ .{ .seq = .{ .identity = 0 } }, .{ .seq = .{ .identity = 0 } } };
    try std.testing.expect(!asked(&P{ .lanes = &stock }, &a, 10, .attn));
    const mixed = [_]Lane{ .{ .seq = .{ .identity = 0 } }, .{ .seq = .{ .identity = 2 } } };
    try std.testing.expect(asked(&P{ .lanes = &mixed }, &a, 7, .attn));
    try std.testing.expect(!asked(&P{ .lanes = &mixed }, &a, 7, .shared));
    try std.testing.expect(!asked(&P{ .lanes = &mixed }, &a, 8, .attn));
    try std.testing.expect(!asked(&P{ .lanes = &.{}, .seq = .{ .identity = 1 } }, &a, 2, .attn));
    try std.testing.expect(asked(&P{ .lanes = &.{}, .seq = .{ .identity = 1 } }, &a, 3, .shared));
    try std.testing.expect(!asked(&P{ .lanes = &.{}, .seq = .{ .identity = 3 } }, &a, 40, .attn));
}

const Named = struct { name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8 };

/// A safetensors file of `list` at `path` in `dir` (the tests' stand-in for an identity's file).
fn writeFile(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, list: []const Named) !void {
    var header: std.Io.Writer.Allocating = .init(a);
    defer header.deinit();
    try header.writer.writeAll("{");
    var at: usize = 0;
    for (list, 0..) |s, i| {
        try header.writer.print("{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ if (i == 0) "" else ",", s.name, s.dtype });
        for (s.shape, 0..) |d, j| try header.writer.print("{s}{d}", .{ if (j == 0) "" else ",", d });
        try header.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ at, at + s.bytes.len });
        at += s.bytes.len;
    }
    try header.writer.writeAll("}");
    const head = header.written();
    const image = try a.alloc(u8, 8 + head.len + at);
    defer a.free(image);
    std.mem.writeInt(u64, image[0..8], head.len, .little);
    @memcpy(image[8..][0..head.len], head);
    var p: usize = 8 + head.len;
    for (list) |s| {
        @memcpy(image[p..][0..s.bytes.len], s.bytes);
        p += s.bytes.len;
    }
    try dir.writeFile(io, .{ .sub_path = path, .data = image });
}

test "an identity's files: a global one packed and scaled, a per-layer one mapped, their shapes refused" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var dirs: [2 * dims]f32 = @splat(0);
    dirs[0] = 1;
    dirs[dims + 1] = 1;
    const lam = [_]f32{ 1, 0.5 };
    const first = [_]i64{3};
    const layers = [_]i64{ 3, 7 };
    try writeFile(a, io, tmp.dir, "g.safetensors", &.{ .{ .name = "directions", .dtype = "F32", .shape = &.{ 2, dims }, .bytes = std.mem.sliceAsBytes(&dirs) }, .{ .name = "lam_attn", .dtype = "F32", .shape = &.{2}, .bytes = std.mem.sliceAsBytes(&lam) }, .{ .name = "lam_shared", .dtype = "F32", .shape = &.{2}, .bytes = std.mem.sliceAsBytes(&lam) }, .{ .name = "first_layer", .dtype = "I64", .shape = &.{1}, .bytes = std.mem.sliceAsBytes(&first) } });
    try writeFile(a, io, tmp.dir, "l.safetensors", &.{ .{ .name = "layers", .dtype = "I64", .shape = &.{2}, .bytes = std.mem.sliceAsBytes(&layers) }, .{ .name = "directions", .dtype = "F32", .shape = &.{ 2, dims }, .bytes = std.mem.sliceAsBytes(&dirs) }, .{ .name = "lam", .dtype = "F32", .shape = &.{2}, .bytes = std.mem.sliceAsBytes(&lam) } });
    const backwards = [_]i64{ 7, 3 };
    try writeFile(a, io, tmp.dir, "b.safetensors", &.{ .{ .name = "layers", .dtype = "I64", .shape = &.{2}, .bytes = std.mem.sliceAsBytes(&backwards) }, .{ .name = "directions", .dtype = "F32", .shape = &.{ 2, dims }, .bytes = std.mem.sliceAsBytes(&dirs) }, .{ .name = "lam", .dtype = "F32", .shape = &.{2}, .bytes = std.mem.sliceAsBytes(&lam) } });
    var skew = dirs;
    skew[1] = 1; // the first row no longer unit, nor orthogonal to the second
    try writeFile(a, io, tmp.dir, "s.safetensors", &.{ .{ .name = "directions", .dtype = "F32", .shape = &.{ 2, dims }, .bytes = std.mem.sliceAsBytes(&skew) }, .{ .name = "lam_attn", .dtype = "F32", .shape = &.{2}, .bytes = std.mem.sliceAsBytes(&lam) }, .{ .name = "lam_shared", .dtype = "F32", .shape = &.{2}, .bytes = std.mem.sliceAsBytes(&lam) }, .{ .name = "first_layer", .dtype = "I64", .shape = &.{1}, .bytes = std.mem.sliceAsBytes(&first) } });
    const at = struct {
        fn open(gpa: std.mem.Allocator, dir: []const u8, name: []const u8) !core.safetensors.File {
            const path = try std.fs.path.join(gpa, &.{ dir, name });
            defer gpa.free(path);
            return core.safetensors.File.open(gpa, std.testing.io, path);
        }
    };
    var block: [stride]f32 = @splat(0);
    var g = try at.open(a, root, "g.safetensors");
    defer g.close(io);
    const got = try Ablation.load(&g, 2, &block);
    try std.testing.expectEqual(@as(usize, 2), got.k);
    try std.testing.expectEqual(@as(usize, 3), got.first);
    try std.testing.expectEqualSlices(f32, &.{ 2, 1, 2, 1 }, block[2 * dims ..][0..4]);
    var l = try at.open(a, root, "l.safetensors");
    defer l.close(io);
    var entries: std.ArrayList(f32) = .empty;
    defer entries.deinit(a);
    var map: [layers_n]i32 = @splat(-1);
    try std.testing.expectEqual(@as(u64, 1 << 3 | 1 << 7), try Ablation.loadLayers(a, &l, 2, &entries, &map));
    try std.testing.expectEqual(@as(i32, 0), map[3]);
    try std.testing.expectEqual(@as(i32, 1), map[7]);
    try std.testing.expectEqual(@as(i32, -1), map[4]);
    try std.testing.expectEqual(@as(usize, 2 * entry), entries.items.len);
    try std.testing.expectEqual(@as(f32, 1), entries.items[entry + 1]); // the second entry's direction
    try std.testing.expectEqual(@as(f32, 1), entries.items[entry + dims + 5]); // its row scale, ones when absent
    try std.testing.expectEqual(@as(f32, 1), entries.items[entry + 2 * dims]); // its lam, 0.5 times the scale
    var b = try at.open(a, root, "b.safetensors");
    defer b.close(io);
    try std.testing.expectError(error.AblateLayersShape, Ablation.loadLayers(a, &b, 1, &entries, &map));
    var s = try at.open(a, root, "s.safetensors");
    defer s.close(io);
    try std.testing.expectError(error.AblateDirectionsNotOrthonormal, Ablation.load(&s, 1, &block));
}
