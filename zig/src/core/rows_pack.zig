//! TENSORFOLD_ROWS_COMPRESS=1: a disk file's payload as frames. A frame keeps a piece's even bytes as they are and
//! Huffman codes its odd ones with the standard library's deflate: a little-endian bf16's odd byte is its sign and
//! exponent, which take few values and code short, while its mantissa byte barely would. Lossless: a frame decodes to
//! the very bytes it took.
const std = @import("std");
const flate = std.compress.flate;

/// Raw bytes a frame holds at most: a longer append goes out as several frames.
pub const frame = 4 << 20;

/// A frame's header: the raw bytes it holds and the coded bytes of its odd plane (0: the frame is raw, as it came).
const Header = extern struct { raw: u32, coded: u32 };

/// Room for one frame's odd plane and its coded bytes; one a writer.
pub const Packer = struct {
    plane: []u8,
    out: []u8,

    pub fn init(a: std.mem.Allocator) !Packer {
        const plane = try a.alloc(u8, frame / 2);
        errdefer a.free(plane);
        return .{ .plane = plane, .out = try a.alloc(u8, @sizeOf(Header) + frame) };
    }

    pub fn deinit(p: *Packer, a: std.mem.Allocator) void {
        a.free(p.plane);
        a.free(p.out);
    }

    /// `bytes` (at most `frame`) as one frame, in `p.out`: the even plane (and an odd length's last byte), then the odd
    /// plane coded, when that is shorter; else the bytes raw.
    pub fn pack(p: *Packer, bytes: []const u8) []const u8 {
        std.debug.assert(bytes.len <= frame);
        const half = bytes.len / 2;
        const kept = bytes.len - half; // the even plane, an odd length's last byte with it
        const body = p.out[@sizeOf(Header)..];
        for (0..half) |i| {
            body[i] = bytes[2 * i];
            p.plane[i] = bytes[2 * i + 1];
        }
        if (bytes.len % 2 == 1) body[half] = bytes[bytes.len - 1];
        const coded = code(p.plane[0..half], body[kept..][0..half -| 1]) orelse 0;
        const h: Header = .{ .raw = @intCast(bytes.len), .coded = @intCast(coded) };
        @memcpy(p.out[0..@sizeOf(Header)], std.mem.asBytes(&h));
        if (coded == 0) @memcpy(body[0..bytes.len], bytes);
        return p.out[0 .. @sizeOf(Header) + if (coded == 0) bytes.len else kept + coded];
    }
};

/// Every frame of `in` decoded into `out`, which must be exactly the raw payload's length.
pub fn unpack(a: std.mem.Allocator, in: []const u8, out: []u8) !void {
    const plane = try a.alloc(u8, @min(frame, out.len) / 2);
    defer a.free(plane);
    const window = try a.alloc(u8, flate.max_window_len); // the decoder's history: a direct read is not safe here
    defer a.free(window);
    var at: usize = 0;
    var done: usize = 0;
    while (at < in.len) {
        if (in.len - at < @sizeOf(Header)) return error.RowsPack;
        const h = std.mem.bytesToValue(Header, in[at..][0..@sizeOf(Header)]);
        at += @sizeOf(Header);
        const half = h.raw / 2;
        const kept = h.raw - half;
        const stored: usize = if (h.coded == 0) h.raw else kept + h.coded;
        if (h.raw > frame or h.raw > out.len - done or stored > in.len - at) return error.RowsPack;
        const dest = out[done..][0..h.raw];
        if (h.coded == 0) @memcpy(dest, in[at..][0..h.raw]) else {
            var r: std.Io.Reader = .fixed(in[at + kept ..][0..h.coded]);
            var d: flate.Decompress = .init(&r, .raw, window);
            d.reader.readSliceAll(plane[0..half]) catch return error.RowsPack;
            const even = in[at..][0..kept];
            for (0..half) |i| {
                dest[2 * i] = even[i];
                dest[2 * i + 1] = plane[i];
            }
            if (h.raw % 2 == 1) dest[h.raw - 1] = even[half];
        }
        at += stored;
        done += h.raw;
    }
    if (done != out.len) return error.RowsPack;
}

/// `plane` Huffman coded into `out`; null when it does not fit there (no shorter than it is).
fn code(plane: []const u8, out: []u8) ?usize {
    if (plane.len < 64) return null; // nothing to gain, and the coder wants room for its header
    var w: std.Io.Writer = .fixed(out);
    var buf: [1 << 16]u8 = undefined;
    var h = flate.Compress.Huffman.init(&w, &buf, .raw) catch return null;
    h.writer.writeAll(plane) catch return null;
    h.finish() catch return null;
    return w.end;
}

/// Bytes a payload of `raw` bytes takes at most once packed: its frames' headers beside it.
pub fn bound(raw: u64) u64 {
    return raw + (raw / frame + 1) * @sizeOf(Header);
}

const testing = std.testing;

/// `n` bf16 values as an attention cache holds them: each channel of 128 its own scale (log-normal), values normal.
fn rows(a: std.mem.Allocator, n: usize, seed: u64) ![]u8 {
    const out = try a.alloc(u8, 2 * n);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var scales: [128]f32 = undefined;
    for (&scales) |*s| s.* = 0.5 * @exp(rnd.floatNorm(f32));
    for (0..n) |i| {
        const v: f32 = rnd.floatNorm(f32) * scales[i % scales.len];
        const bits: u32 = @bitCast(v);
        const b: u16 = @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16); // round to nearest even, as a cast does
        std.mem.writeInt(u16, out[2 * i ..][0..2], b, .little);
    }
    return out;
}

fn now() i128 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(i128, t.sec) * std.time.ns_per_s + t.nsec;
}

/// `bytes` packed frame by frame, as a writer appends them.
fn packAll(a: std.mem.Allocator, bytes: []const u8) ![]u8 {
    var p = try Packer.init(a);
    defer p.deinit(a);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var at: usize = 0;
    while (at < bytes.len) {
        const n = @min(frame, bytes.len - at);
        try out.appendSlice(a, p.pack(bytes[at..][0..n]));
        at += n;
    }
    return out.toOwnedSlice(a);
}

test "rows pack: bf16 rows, random bytes, an odd length and nothing at all decode to the very bytes they were" {
    const a = testing.allocator;
    const bf16 = try rows(a, (frame + 12345) / 2, 7); // two frames, the second short
    defer a.free(bf16);
    const noise = try a.alloc(u8, 70_001);
    defer a.free(noise);
    var prng = std.Random.DefaultPrng.init(3);
    prng.random().bytes(noise);
    for ([_][]const u8{ bf16, noise, noise[0..1], &.{} }) |raw| {
        const packed_ = try packAll(a, raw);
        defer a.free(packed_);
        try testing.expect(packed_.len <= bound(raw.len));
        const back = try a.alloc(u8, raw.len);
        defer a.free(back);
        try unpack(a, packed_, back);
        try testing.expectEqualSlices(u8, raw, back);
    }
    const packed_ = try packAll(a, bf16);
    defer a.free(packed_);
    try testing.expect(packed_.len * 5 < bf16.len * 4); // bf16 rows: 1.25x at least
    const short = try a.alloc(u8, bf16.len - 1);
    defer a.free(short);
    try testing.expectError(error.RowsPack, unpack(a, packed_, short)); // a length that is not the payload's
    const back = try a.alloc(u8, bf16.len);
    defer a.free(back);
    try testing.expectError(error.RowsPack, unpack(a, packed_[0 .. packed_.len - 1], back)); // cut short
}

test "rows pack: ratio and time a GiB on bf16 rows (TF_ROWS_PACK_BENCH=1 prints them)" {
    const a = testing.allocator;
    if (!std.mem.eql(u8, std.mem.span(std.c.getenv("TF_ROWS_PACK_BENCH") orelse ""), "1")) return;
    const raw = try rows(a, 64 << 20, 11); // 128 MiB
    defer a.free(raw);
    var t0 = now();
    const packed_ = try packAll(a, raw);
    defer a.free(packed_);
    const pack_ns = now() - t0;
    const back = try a.alloc(u8, raw.len);
    defer a.free(back);
    t0 = now();
    try unpack(a, packed_, back);
    const unpack_ns = now() - t0;
    try testing.expectEqualSlices(u8, raw, back);
    const gib = @as(f64, @floatFromInt(raw.len)) / (1 << 30);
    std.debug.print("rows pack: {d:.3}x on {d} MiB of bf16 rows; pack {d:.2} s a GiB, unpack {d:.2} s a GiB\n", .{
        @as(f64, @floatFromInt(raw.len)) / @as(f64, @floatFromInt(packed_.len)),
        raw.len >> 20,
        @as(f64, @floatFromInt(pack_ns)) / 1e9 / gib,
        @as(f64, @floatFromInt(unpack_ns)) / 1e9 / gib,
    });
}
