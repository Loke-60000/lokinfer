//! Row block and state files: payload, a state's tokens, then a trailer; read past the page cache and checked first.
const std = @import("std");
const platform = @import("sys");
const builtin = @import("builtin");
const chain = @import("rows_chain.zig");
const aead = @import("rows_seal.zig");
const pack = @import("rows_pack.zig");
const Name = chain.Name;

const MAGIC: u32 = 0x42524654; // "TFRB"
const VERSION: u32 = 1;

/// Offsets, lengths and buffers of uncached reads align to this (a Mac's VM page; Linux O_DIRECT needs 4 KiB of it).
pub const alignment = 16384;
pub const Stage = []align(alignment) u8;

pub const Kind = enum(u32) { block = 1, state = 2 };

/// A trailer flag: the payload and metadata are sealed under TENSORFOLD_ROWS_KEY_FILE's key (bit 0 is a state's own).
pub const sealed: u32 = 2;

/// A trailer flag: the payload is packed frames (TENSORFOLD_ROWS_COMPRESS, rows_pack.zig), sealed after packing, and
/// the trailer's `reserved` word holds its length unpacked.
pub const packed_flag: u32 = 4;

/// A file's payload bytes once read: unpacked when it is packed.
pub fn rawLen(t: Trailer) u64 {
    return if (t.flags & packed_flag != 0) t.reserved else t.payload;
}

/// Every file's last 96 bytes: what it is, its sizes and hashes, its name and (a state) its position.
pub const Trailer = extern struct {
    magic: u32 = MAGIC,
    version: u32 = VERSION,
    kind: u32,
    flags: u32 = 0,
    payload: u64,
    payload_hash: u64,
    meta: u64 = 0,
    meta_hash: u64 = 0,
    name: Name,
    at: u32 = 0,
    block: u32 = 0,
    reserved: u64 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Trailer) == 96);
}

extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;

/// A file's path: `dir`/`stem``ext` (and `.part` while it is written).
pub fn path(buf: []u8, dir: []const u8, stem: []const u8, ext: []const u8, part: bool) ![:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "{s}/{s}{s}{s}", .{ dir, stem, ext, if (part) ".part" else "" }, 0);
}

/// A fixed-bucket latency histogram in milliseconds: the bucket edge a percentile reports.
pub const Latency = struct {
    pub const edges = [_]f64{ 1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000 };
    counts: [edges.len + 1]u64 = @splat(0), // the top bucket is past the last edge
    n: u64 = 0,

    pub fn observe(l: *Latency, ms: f64) void {
        l.n += 1;
        for (edges, 0..) |edge, i| if (ms <= edge) {
            l.counts[i] += 1;
            return;
        };
        l.counts[edges.len] += 1;
    }

    /// The edge of the bucket `p` of the observations fall under (0: none yet, past the top edge: the top edge).
    pub fn percentile(l: *const Latency, p: f64) f64 {
        if (l.n == 0) return 0;
        const half = @as(f64, @floatFromInt(l.n)) * p;
        var seen: f64 = 0;
        for (edges, 0..) |edge, i| {
            seen += @floatFromInt(l.counts[i]);
            if (seen >= half) return edge;
        }
        return edges[edges.len - 1];
    }
};

/// The filesystem calls for one writer; tests supply per-store faults without a process-wide hook.
pub const IO = struct {
    ctx: ?*anyopaque = null,
    read_ms_last: f64 = 0,
    read_ms_ema: f64 = 0,
    write_ms_last: f64 = 0,
    write_ms_ema: f64 = 0, // last and smoothed read/write milliseconds (0: none yet)
    read_lat: Latency = .{},
    write_lat: Latency = .{}, // read/write latency histograms (percentiles are bucket edges)
    last_read_ms: i64 = 0, // wall-clock ms since epoch of the last read (0: none)
    last_write_ms: i64 = 0, // wall-clock ms since epoch of the last write (0: none)
    write: *const fn (?*anyopaque, c_int, []const u8) anyerror!usize = writeDefault,
    sync: *const fn (?*anyopaque, c_int) anyerror!void = syncDefault,

    fn writeDefault(_: ?*anyopaque, fd: c_int, bytes: []const u8) !usize {
        while (true) {
            const n = platform.c.write(fd, bytes.ptr, bytes.len);
            if (n < 0 and platform.c.errno(n) == .INTR) continue;
            if (n < 0) return error.RowsWrite;
            return @intCast(n);
        }
    }

    fn syncDefault(_: ?*anyopaque, fd: c_int) !void {
        if (platform.c.fsync(fd) != 0) return error.RowsWrite;
    }
};

/// One file written front to back through a `.part` name (0600, past the page cache), renamed into place last.
pub const Writer = struct {
    fd: c_int,
    tmp: [1200]u8 = undefined,
    tmp_len: usize = 0,
    hash: std.hash.Wyhash = .init(0),
    payload: u64 = 0,
    io: IO = .{},
    dest: [1200]u8 = undefined,
    dest_len: usize = 0,
    sealing: ?Sealing = null,
    packer: ?*pack.Packer = null, // TENSORFOLD_ROWS_COMPRESS: each append packed before it is sealed and written
    raw: u64 = 0, // payload bytes appended, before packing

    /// A sealed file's key and its payload's stream (its metadata's starts when the trailer is known).
    const Sealing = struct { key: aead.Key, payload: aead.Stream };

    /// `key`: the file is sealed under it; null writes it plain, as the store always has.
    pub fn open(dir: []const u8, stem: []const u8, ext: []const u8, key: ?aead.Key) !Writer {
        var w: Writer = .{ .fd = -1 };
        const t = try path(&w.tmp, dir, stem, ext, true);
        w.tmp_len = t.len;
        w.dest_len = (try path(&w.dest, dir, stem, ext, false)).len;
        try w.startSealing(stem, ext, key);
        w.fd = platform.c.open(t, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0o600));
        if (w.fd < 0) return error.RowsWrite;
        if (builtin.os.tag == .macos) _ = platform.c.fcntl(w.fd, platform.c.F.NOCACHE, @as(c_int, 1));
        return w;
    }

    /// A private temporary name remains safe if a timed-out writer outlives its store.
    pub fn openUnique(dir: []const u8, stem: []const u8, ext: []const u8, nonce: u64, key: ?aead.Key) !Writer {
        var w: Writer = .{ .fd = -1 };
        const d = try path(&w.dest, dir, stem, ext, false);
        w.dest_len = d.len;
        try w.startSealing(stem, ext, key);
        const t = try std.fmt.bufPrintSentinel(&w.tmp, "{s}.{x}.part", .{ d, nonce }, 0);
        w.tmp_len = t.len;
        w.fd = platform.c.open(t, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0o600));
        if (w.fd < 0) return error.RowsWrite;
        if (builtin.os.tag == .macos) _ = platform.c.fcntl(w.fd, platform.c.F.NOCACHE, @as(c_int, 1));
        return w;
    }

    fn startSealing(w: *Writer, stem: []const u8, ext: []const u8, key: ?aead.Key) !void {
        const k = key orelse return;
        const ad = aead.Context.of(stem, ext, .payload, &.{});
        w.sealing = .{ .key = k, .payload = try .init(&k, ad.bytes()) };
    }

    fn tmpPath(w: *const Writer) [:0]const u8 {
        return w.tmp[0..w.tmp_len :0];
    }

    /// The payload packed from here on (TENSORFOLD_ROWS_COMPRESS): frames of at most `pack.frame` bytes each append.
    pub fn compress(w: *Writer) !void {
        std.debug.assert(w.payload == 0 and w.packer == null);
        const p = try pack_memory.create(pack.Packer);
        errdefer pack_memory.destroy(p);
        p.* = try pack.Packer.init(pack_memory);
        w.packer = p;
    }

    fn dropPacker(w: *Writer) void {
        const p = w.packer orelse return;
        p.deinit(pack_memory);
        pack_memory.destroy(p);
        w.packer = null;
    }

    /// Payload bytes, appended (packed first when it compresses; sealed, they are hashed as they land on disk).
    pub fn append(w: *Writer, bytes: []const u8) !void {
        w.raw += bytes.len;
        const p = w.packer orelse return w.write(bytes);
        var at: usize = 0;
        while (at < bytes.len) {
            const n = @min(pack.frame, bytes.len - at);
            try w.write(p.pack(bytes[at..][0..n]));
            at += n;
        }
    }

    /// Payload bytes as they go on disk.
    fn write(w: *Writer, bytes: []const u8) !void {
        if (w.sealing) |*s| try w.sealedPut(&s.payload, bytes, &w.hash) else {
            w.hash.update(bytes);
            try put(w.io, w.fd, bytes);
        }
        w.payload += bytes.len;
    }

    /// `bytes` encrypted by `s` through a bounce buffer, hashed by `h` and written.
    fn sealedPut(w: *Writer, s: *aead.Stream, bytes: []const u8, h: *std.hash.Wyhash) !void {
        var buf: [64 << 10]u8 = undefined;
        var done: usize = 0;
        while (done < bytes.len) {
            const n = @min(buf.len, bytes.len - done);
            s.update(buf[0..n], bytes[done..][0..n]);
            h.update(buf[0..n]);
            try put(w.io, w.fd, buf[0..n]);
            done += n;
        }
    }

    /// The metadata pieces and the trailer, then (a state) fsync, then the rename that makes it a file of the store.
    pub fn finish(w: *Writer, t: Trailer, pieces: []const []const u8, sync: bool) !u64 {
        const bytes = try w.seal(t, pieces, sync);
        try w.publish();
        return bytes;
    }

    /// The complete file is closed after its requested sync, still under its private temporary name.
    pub fn seal(w: *Writer, t: Trailer, pieces: []const []const u8, sync: bool) !u64 {
        var trailer = t;
        trailer.payload = w.payload;
        trailer.payload_hash = w.hash.final();
        if (w.packer != null) {
            trailer.flags |= packed_flag; // authenticated with the metadata, sealed
            trailer.reserved = w.raw;
        }
        w.dropPacker();
        var mh = std.hash.Wyhash.init(1);
        if (w.sealing) |*s| {
            // the metadata, then the envelope, both under the metadata's hash: every byte between payload and trailer
            trailer.flags |= sealed;
            const ad = metaContext(std.fs.path.basename(w.dest[0..w.dest_len]), "", trailer);
            var ms = try aead.Stream.init(&s.key, ad.bytes());
            for (pieces) |m| {
                try w.sealedPut(&ms, m, &mh);
                trailer.meta += m.len;
            }
            const env: aead.Envelope = .{ .payload_nonce = s.payload.nonce, .payload_tag = s.payload.final(), .meta_nonce = ms.nonce, .meta_tag = ms.final() };
            mh.update(std.mem.asBytes(&env));
            try put(w.io, w.fd, std.mem.asBytes(&env));
            trailer.meta += @sizeOf(aead.Envelope);
        } else for (pieces) |m| {
            mh.update(m);
            try put(w.io, w.fd, m);
            trailer.meta += m.len;
        }
        trailer.meta_hash = mh.final();
        try put(w.io, w.fd, std.mem.asBytes(&trailer));
        if (sync) try w.io.sync(w.io.ctx, w.fd);
        if (builtin.os.tag == .linux) {
            _ = platform.c.fdatasync(w.fd);
            _ = posix_fadvise(w.fd, 0, 0, 4); // POSIX_FADV_DONTNEED: written pages leave the cache
        }
        _ = platform.c.close(w.fd);
        w.fd = -1;
        return trailer.payload + trailer.meta + @sizeOf(Trailer);
    }

    /// A sealed file made visible; the owner must check its generation first.
    pub fn publish(w: *Writer) !void {
        if (platform.c.rename(w.tmpPath(), w.dest[0..w.dest_len :0]) != 0) return error.RowsWrite;
    }

    /// A write given up: the `.part` file goes.
    pub fn abort(w: *Writer) void {
        w.dropPacker();
        if (w.fd >= 0) _ = platform.c.close(w.fd);
        w.fd = -1;
        _ = platform.c.unlink(w.tmpPath());
    }
};

fn put(io: IO, fd: c_int, bytes: []const u8) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const n = try io.write(io.ctx, fd, bytes[done..][0..@min(bytes.len - done, 1 << 30)]);
        if (n == 0 or n > bytes.len - done) return error.RowsWrite;
        done += n;
    }
}

fn get(fd: c_int, dest: []u8, at: u64) bool {
    var done: usize = 0;
    while (done < dest.len) {
        const n = platform.c.pread(fd, dest.ptr + done, @min(dest.len - done, 1 << 30), @intCast(at + done));
        if (n < 0 and platform.c.errno(n) == .INTR) continue;
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

/// What a sealed file's metadata authenticates: its name, and the trailer's position, block size and flags.
fn metaContext(stem: []const u8, ext: []const u8, t: Trailer) aead.Context {
    return aead.Context.of(stem, ext, .meta, &.{ t.at, t.block, t.flags });
}

/// An open file of the store and its checked trailer.
pub const Opened = struct {
    fd: c_int,
    trailer: Trailer,
    key: ?aead.Key = null, // the store's key, when the file is sealed (open refuses a file sealed or not unlike its store)
    envelope: aead.Envelope = undefined,

    /// A unit's authenticated context, from the trailer the file carries: a renamed file does not open.
    fn context(o: *const Opened, unit: enum { payload, meta }) aead.Context {
        const stem = chain.hex(o.trailer.name);
        const ext: []const u8 = if (o.trailer.kind == @backingInt(Kind.state)) ".st" else ".blk";
        return if (unit == .payload) aead.Context.of(&stem, ext, .payload, &.{}) else metaContext(&stem, ext, o.trailer);
    }

    pub fn close(o: *Opened) void {
        _ = platform.c.close(o.fd);
        o.fd = -1;
    }
};

/// `file` opened past the page cache, its trailer read and checked against its size, kind and (when given) its name;
/// a store with `key` opens only files sealed (error.RowsKey otherwise), a store without one only plain files.
pub fn open(file: [:0]const u8, kind: Kind, name: ?Name, key: ?aead.Key) !Opened {
    var fd: c_int = -1;
    if (builtin.os.tag == .linux) fd = platform.c.open(file, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NOFOLLOW = true, .DIRECT = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) fd = platform.c.open(file, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NOFOLLOW = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.RowsMissing;
    errdefer _ = platform.c.close(fd);
    if (builtin.os.tag == .macos) _ = platform.c.fcntl(fd, platform.c.F.NOCACHE, @as(c_int, 1));
    const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
    if (end < @sizeOf(Trailer)) return error.RowsRead;
    var t: Trailer = undefined;
    var raw: [@sizeOf(Trailer) + 2 * 4096]u8 align(4096) = undefined; // O_DIRECT: an aligned read around the trailer
    const at: u64 = @as(u64, @intCast(end)) - @sizeOf(Trailer);
    const lo = std.mem.alignBackward(u64, at, 4096);
    const span = std.mem.alignForward(u64, @as(u64, @intCast(end)) - lo, 4096);
    const n = platform.c.pread(fd, &raw, @intCast(span), @intCast(lo));
    if (n < @as(isize, @intCast(@as(u64, @intCast(end)) - lo))) return error.RowsRead;
    @memcpy(std.mem.asBytes(&t), raw[@intCast(at - lo)..][0..@sizeOf(Trailer)]);
    if (t.magic != MAGIC or t.version != VERSION or t.kind != @backingInt(kind)) return error.RowsRead;
    // the two sizes are the file's own bytes: a pair that wraps past 2^64 names no file of the store
    const sizes = std.math.add(u64, t.payload, t.meta) catch return error.RowsRead;
    if (sizes != @as(u64, @intCast(end)) - @sizeOf(Trailer)) return error.RowsRead;
    if (name) |want| if (!std.mem.eql(u8, &want, &t.name)) return error.RowsRead;
    if ((t.flags & sealed != 0) != (key != null)) return error.RowsKey;
    var o: Opened = .{ .fd = fd, .trailer = t, .key = key };
    if (key != null) {
        if (t.meta < @sizeOf(aead.Envelope)) return error.RowsRead;
        if (!readUnaligned(fd, std.mem.asBytes(&o.envelope), sizes - @sizeOf(aead.Envelope))) return error.RowsRead;
    }
    return o;
}

/// Where a writer's packing buffers and a packed payload's read live (page-sized, freed whole).
const pack_memory = std.heap.page_allocator;

/// The payload into `into`, checked against its hash (and opened, sealed), unpacked when it is packed: its first
/// `rawLen` bytes. A packed payload is read into a buffer of its own first.
pub fn payload(o: *const Opened, into: Stage) ![]u8 {
    if (o.trailer.flags & packed_flag == 0) return stored(o, into);
    const raw = o.trailer.reserved;
    if (std.mem.alignForward(u64, raw, alignment) > into.len) return error.RowsStage;
    const buf = try stage(pack_memory, o.trailer.payload);
    defer pack_memory.free(buf);
    const got = try stored(o, buf);
    pack.unpack(pack_memory, got, into[0..@intCast(raw)]) catch return error.RowsRead; // checked, yet no frames: damaged
    return into[0..@intCast(raw)];
}

/// The payload as stored into `into` (aligned reads from offset 0), checked against its hash; its first `payload` bytes.
fn stored(o: *const Opened, into: Stage) ![]u8 {
    const n = o.trailer.payload;
    const span = std.mem.alignForward(u64, n, alignment);
    if (span > into.len) return error.RowsStage;
    var done: u64 = 0;
    while (done < n) { // past the payload the read may run into the metadata or come back short at the file's end
        const from = std.mem.alignBackward(u64, done, 4096); // a short O_DIRECT read resumes on an aligned boundary
        const r = platform.c.pread(o.fd, into.ptr + from, @intCast(@min(span - from, 1 << 30)), @intCast(from));
        if (r < 0 and platform.c.errno(r) == .INTR) continue;
        if (r <= 0) return error.RowsRead;
        const next = from + @as(u64, @intCast(r));
        if (next <= done) return error.RowsRead;
        done = next;
    }
    const out = into[0..@intCast(n)];
    if (std.hash.Wyhash.hash(0, out) != o.trailer.payload_hash) return error.RowsHash;
    if (o.key) |*k| try aead.open(out, o.envelope.payload_nonce, o.envelope.payload_tag, o.context(.payload).bytes(), k);
    return out;
}

/// The metadata (a state's tokens, spans and starts) into `a`'s memory, checked against its hash (and opened, sealed).
pub fn meta(o: *const Opened, a: std.mem.Allocator) ![]u8 {
    const m = try a.alloc(u8, @intCast(o.trailer.meta));
    errdefer a.free(m);
    if (!readUnaligned(o.fd, m, o.trailer.payload)) return error.RowsRead;
    var mh = std.hash.Wyhash.init(1);
    mh.update(m);
    if (mh.final() != o.trailer.meta_hash) return error.RowsHash;
    const k = o.key orelse return m;
    const plain = m.len - @sizeOf(aead.Envelope); // open took no sealed file shorter than its envelope
    const env = std.mem.bytesToValue(aead.Envelope, m[plain..]);
    try aead.open(m[0..plain], env.meta_nonce, env.meta_tag, o.context(.meta).bytes(), &k);
    return a.realloc(m, plain);
}

/// `dest.len` bytes at `at` of `fd`, through an aligned bounce buffer (O_DIRECT allows no other).
fn readUnaligned(fd: c_int, dest: []u8, at: u64) bool {
    var bounce: [64 * 1024]u8 align(4096) = undefined;
    var done: usize = 0;
    while (done < dest.len) {
        const pos = at + done;
        const lo = std.mem.alignBackward(u64, pos, 4096);
        const skip: usize = @intCast(pos - lo);
        const want = @min(dest.len - done, bounce.len - skip);
        const span = std.mem.alignForward(usize, skip + want, 4096);
        var got: usize = 0;
        while (got < skip + want) {
            const n = platform.c.pread(fd, bounce[got..].ptr, span - got, @intCast(lo + got));
            if (n < 0 and platform.c.errno(n) == .INTR) continue;
            if (n <= 0) return false;
            got += @intCast(n);
        }
        @memcpy(dest[done..][0..want], bounce[skip..][0..want]);
        done += want;
    }
    return true;
}

/// A staging buffer that holds `bytes` read in aligned spans.
pub fn stage(a: std.mem.Allocator, bytes: u64) !Stage {
    return a.alignedAlloc(u8, .fromByteUnits(alignment), @intCast(std.mem.alignForward(u64, @max(bytes, 1), alignment)));
}

test "a latency histogram reports the bucket edges at p50 and p95, and nothing before any sample" {
    var l: Latency = .{};
    try std.testing.expectEqual(@as(f64, 0), l.percentile(0.5));
    for ([_]f64{ 3, 4, 6, 7 }) |ms| l.observe(ms); // four of five under the 10 ms edge
    l.observe(500);
    try std.testing.expectEqual(@as(f64, 10), l.percentile(0.5));
    try std.testing.expectEqual(@as(f64, 500), l.percentile(0.95)); // past 95%: the 500 ms edge it fell under
    l.observe(99999);
    try std.testing.expectEqual(@as(f64, 5000), l.percentile(0.95)); // past the top edge: the top edge, not a guess
}

test "a block file reads back byte for byte, and a flipped byte, a cut tail or another name is refused" {
    const a = std.testing.allocator;
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrintSentinel(&dir_buf, "/tmp/tf-rows-file-{d}", .{platform.c.getpid()}, 0);
    _ = platform.c.mkdir(dir, 0o700);
    defer _ = platform.c.rmdir(dir);
    const body = try a.alloc(u8, 70_000);
    defer a.free(body);
    for (body, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
    const name: Name = @splat(5);
    var w = try Writer.open(dir, "b", ".blk", null);
    try w.append(body[0..1000]);
    try w.append(body[1000..]);
    const bytes = try w.finish(.{ .kind = @backingInt(Kind.block), .payload = 0, .payload_hash = 0, .name = name }, &.{}, false);
    try std.testing.expectEqual(@as(u64, body.len + 96), bytes);
    var buf: [128]u8 = undefined;
    const file = try path(&buf, dir, "b", ".blk", false);
    defer _ = platform.c.unlink(file);
    const s = try stage(a, body.len);
    defer a.free(s);
    {
        var o = try open(file, .block, name, null);
        defer o.close();
        try std.testing.expectEqualSlices(u8, body, try payload(&o, s));
    }
    try std.testing.expectError(error.RowsRead, open(file, .block, @splat(6), null));
    try std.testing.expectError(error.RowsRead, open(file, .state, null, null));
    const fd = platform.c.open(file, .{ .ACCMODE = .RDWR }, @as(platform.c.mode_t, 0));
    try std.testing.expect(fd >= 0);
    defer _ = platform.c.close(fd);
    try std.testing.expectEqual(@as(isize, 1), platform.c.pwrite(fd, "X", 1, 12345));
    {
        var o = try open(file, .block, name, null);
        defer o.close();
        try std.testing.expectError(error.RowsHash, payload(&o, s));
    }
    try std.testing.expectEqual(@as(c_int, 0), platform.c.ftruncate(fd, 5000));
    try std.testing.expectError(error.RowsRead, open(file, .block, name, null));
}

test "a state file's metadata reads back checked, and an aborted write leaves nothing" {
    const a = std.testing.allocator;
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrintSentinel(&dir_buf, "/tmp/tf-rows-meta-{d}", .{platform.c.getpid()}, 0);
    _ = platform.c.mkdir(dir, 0o700);
    defer _ = platform.c.rmdir(dir);
    const tokens = [_]u32{ 1, 2, 3, 4, 5 };
    var w = try Writer.open(dir, "s", ".st", null);
    try w.append("own bytes");
    _ = try w.finish(.{ .kind = @backingInt(Kind.state), .payload = 0, .payload_hash = 0, .name = @splat(1), .at = 4 }, &.{std.mem.sliceAsBytes(&tokens)}, true);
    var buf: [128]u8 = undefined;
    const file = try path(&buf, dir, "s", ".st", false);
    defer _ = platform.c.unlink(file);
    var o = try open(file, .state, null, null);
    defer o.close();
    try std.testing.expectEqual(@as(u32, 4), o.trailer.at);
    const m = try meta(&o, a);
    defer a.free(m);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&tokens), m);
    var gone = try Writer.open(dir, "g", ".st", null);
    try gone.append("half");
    gone.abort();
    var part: [128]u8 = undefined;
    try std.testing.expectError(error.RowsMissing, open(try path(&part, dir, "g", ".st", true), .state, null, null));
}

test "a trailer whose two sizes wrap past 2^64 to the file's own size is refused, not read" {
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrintSentinel(&dir_buf, "/tmp/tf-rows-wrap-{d}", .{platform.c.getpid()}, 0);
    _ = platform.c.mkdir(dir, 0o700);
    defer _ = platform.c.rmdir(dir);
    const name: Name = @splat(3);
    var w = try Writer.open(dir, "w", ".blk", null);
    try w.append("payload");
    _ = try w.finish(.{ .kind = @backingInt(Kind.block), .payload = 0, .payload_hash = 0, .name = name }, &.{}, false);
    var buf: [128]u8 = undefined;
    const file = try path(&buf, dir, "w", ".blk", false);
    defer _ = platform.c.unlink(file);
    const fd = platform.c.open(file, .{ .ACCMODE = .RDWR }, @as(platform.c.mode_t, 0));
    try std.testing.expect(fd >= 0);
    defer _ = platform.c.close(fd);
    const at = platform.c.lseek(fd, 0, platform.c.SEEK.END) - @sizeOf(Trailer);
    var t: Trailer = undefined;
    try std.testing.expectEqual(@as(isize, @sizeOf(Trailer)), platform.c.pread(fd, std.mem.asBytes(&t), @sizeOf(Trailer), at));
    // each size alone claims more bytes than the file holds; together they add up to its size only by wrapping
    t.payload += 1 << 63;
    t.meta += 1 << 63;
    try std.testing.expectEqual(@as(isize, @sizeOf(Trailer)), platform.c.pwrite(fd, std.mem.asBytes(&t), @sizeOf(Trailer), at));
    try std.testing.expectError(error.RowsRead, open(file, .block, name, null));
}

test "a file shortened after open stops its payload or metadata read with RowsRead, off or on a 4 KiB boundary" {
    const a = std.testing.allocator;
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrintSentinel(&dir_buf, "/tmp/tf-rows-cut-{d}", .{platform.c.getpid()}, 0);
    _ = platform.c.mkdir(dir, 0o700);
    defer _ = platform.c.rmdir(dir);
    const body = try a.alloc(u8, 70_000);
    defer a.free(body);
    for (body, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
    var tokens: [3000]u32 = undefined;
    for (&tokens, 0..) |*x, i| x.* = @intCast(i * 7);
    const s = try stage(a, body.len);
    defer a.free(s);
    // the metadata runs from 70000 to 82000: two cuts in the payload, two in the metadata
    for ([_]u64{ 50_001, 12 * 4096, 75_001, 19 * 4096 }) |cut| {
        var w = try Writer.open(dir, "c", ".st", null);
        try w.append(body);
        _ = try w.finish(.{ .kind = @backingInt(Kind.state), .payload = 0, .payload_hash = 0, .name = @splat(2) }, &.{std.mem.sliceAsBytes(&tokens)}, false);
        var buf: [128]u8 = undefined;
        const file = try path(&buf, dir, "c", ".st", false);
        defer _ = platform.c.unlink(file);
        var o = try open(file, .state, null, null);
        defer o.close();
        const fd = platform.c.open(file, .{ .ACCMODE = .RDWR }, @as(platform.c.mode_t, 0));
        try std.testing.expect(fd >= 0);
        defer _ = platform.c.close(fd);
        try std.testing.expectEqual(@as(c_int, 0), platform.c.ftruncate(fd, @intCast(cut)));
        if (cut < body.len) {
            try std.testing.expectError(error.RowsRead, payload(&o, s));
            continue;
        }
        try std.testing.expectEqualSlices(u8, body, try payload(&o, s));
        try std.testing.expectError(error.RowsRead, meta(&o, a));
    }
}
