//! TENSORFOLD_ROWS_KEY_FILE: the disk tier's files sealed with AES-256-GCM, a fresh random nonce for each unit.
const std = @import("std");
const platform = @import("sys");
const Gcm = std.crypto.aead.aes_gcm.Aes256Gcm;
const Aes = std.crypto.core.aes.Aes256;
const Ghash = std.crypto.onetimeauth.Ghash;

pub const setting = "TENSORFOLD_ROWS_KEY_FILE";
pub const Key = [Gcm.key_length]u8;
pub const Nonce = [Gcm.nonce_length]u8;
pub const Tag = [Gcm.tag_length]u8;

/// What a sealed file holds between its metadata and its trailer: the payload's nonce and tag, then the metadata's.
pub const Envelope = extern struct { payload_nonce: Nonce, payload_tag: Tag, meta_nonce: Nonce, meta_tag: Tag };

comptime {
    std.debug.assert(@sizeOf(Envelope) == 56);
}

/// What the store's directory is keyed by: the first 8 bytes of the key's SHA-256, never the key.
pub fn fingerprint(k: *const Key) [8]u8 {
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(k, &d, .{});
    return d[0..8].*;
}

/// What a unit authenticates beside its bytes: its file's stem and extension, which unit, and (the metadata) the
/// trailer's position, block size and flags, so a sealed file moved under another name or retagged does not open.
pub const Context = struct {
    buf: [64]u8 = undefined,
    len: usize = 0,

    pub fn of(stem: []const u8, ext: []const u8, unit: enum { payload, meta }, tail: []const u32) Context {
        var c: Context = .{};
        for ([_][]const u8{ stem, ext, if (unit == .payload) "p" else "m", std.mem.sliceAsBytes(tail) }) |part| {
            @memcpy(c.buf[c.len..][0..part.len], part);
            c.len += part.len;
        }
        return c;
    }

    pub fn bytes(c: *const Context) []const u8 {
        return c.buf[0..c.len];
    }
};

/// AES-256-GCM over a unit that arrives in pieces of any size: the same bytes and tag as one `Gcm.encrypt` call.
pub const Stream = struct {
    aes: std.crypto.core.aes.AesEncryptCtx(Aes),
    mac: Ghash,
    mask: [16]u8, // the first counter block encrypted: what the tag is xored with
    next: u128, // the counter block the next keystream block comes from
    pad: [16]u8 = undefined, // the keystream block under way, its last `left` bytes unused
    left: u8 = 0,
    ad_len: u64,
    len: u64 = 0,
    nonce: Nonce,

    /// A unit under a fresh nonce from the OS's secure source (no process state: a forked writer repeats none).
    pub fn init(key: *const Key, ad: []const u8) std.Io.RandomSecureError!Stream {
        var nonce: Nonce = undefined;
        try std.Io.Threaded.global_single_threaded.io().randomSecure(&nonce);
        return withNonce(key, ad, nonce);
    }

    fn withNonce(key: *const Key, ad: []const u8, nonce: Nonce) Stream {
        const aes = Aes.initEnc(key.*);
        var h: [16]u8 = undefined;
        aes.encrypt(&h, &@splat(0));
        var j: [16]u8 = undefined;
        j[0..12].* = nonce;
        std.mem.writeInt(u32, j[12..16], 1, .big);
        var s: Stream = .{ .aes = aes, .mac = Ghash.init(&h), .mask = undefined, .next = std.mem.readInt(u128, &j, .big) + 1, .ad_len = ad.len, .nonce = nonce };
        aes.encrypt(&s.mask, &j);
        s.mac.update(ad);
        s.mac.pad();
        return s;
    }

    /// `src` encrypted into `dst` (as long), continuing the unit.
    pub fn update(s: *Stream, dst: []u8, src: []const u8) void {
        std.debug.assert(dst.len == src.len);
        var i: usize = 0;
        while (s.left > 0 and i < src.len) : (i += 1) {
            dst[i] = src[i] ^ s.pad[16 - s.left];
            s.left -= 1;
        }
        const whole = (src.len - i) / 16 * 16;
        if (whole > 0) {
            var iv: [16]u8 = undefined;
            std.mem.writeInt(u128, &iv, s.next, .big);
            std.crypto.core.modes.ctr(@TypeOf(s.aes), s.aes, dst[i..][0..whole], src[i..][0..whole], iv, .big);
            s.next +%= whole / 16;
            i += whole;
        }
        if (i < src.len) {
            var iv: [16]u8 = undefined;
            std.mem.writeInt(u128, &iv, s.next, .big);
            s.aes.encrypt(&s.pad, &iv);
            s.next +%= 1;
            s.left = 16;
            for (dst[i..], src[i..]) |*d, x| {
                d.* = x ^ s.pad[16 - s.left];
                s.left -= 1;
            }
        }
        s.mac.update(dst);
        s.len += src.len;
    }

    pub fn final(s: *Stream) Tag {
        s.mac.pad();
        var lengths: [16]u8 = undefined;
        std.mem.writeInt(u64, lengths[0..8], s.ad_len * 8, .big);
        std.mem.writeInt(u64, lengths[8..16], s.len * 8, .big);
        s.mac.update(&lengths);
        var tag: Tag = undefined;
        s.mac.final(&tag);
        for (&tag, s.mask) |*t, m| t.* ^= m;
        return tag;
    }
};

/// A sealed unit opened in place: `bytes` become the plaintext, or error.RowsAuth (their contents then undefined).
pub fn open(bytes: []u8, nonce: Nonce, tag: Tag, ad: []const u8, key: *const Key) error{RowsAuth}!void {
    Gcm.decrypt(bytes, bytes, tag, ad, nonce, key.*) catch return error.RowsAuth;
}

/// TENSORFOLD_ROWS_KEY_FILE's key, null when unset or blank; a set file that holds no key refuses the disk tier.
pub fn fromEnv() error{RowsKeyFile}!?Key {
    return load(if (platform.c.getenv(setting)) |v| std.mem.span(v) else null);
}

/// The key in the file `raw` names: exactly 32 raw bytes, or 64 hex digits once surrounding whitespace is trimmed.
pub fn load(raw: ?[]const u8) error{RowsKeyFile}!?Key {
    const path = (platform.environment.path(setting, raw) catch return refuse("is not a path: it holds control characters", .{})) orelse return null;
    var pbuf: [4096]u8 = undefined;
    const p = std.fmt.bufPrintSentinel(&pbuf, "{s}", .{path}, 0) catch return refuse("names a path longer than {d} bytes", .{pbuf.len - 1});
    const fd = platform.c.open(p, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return refuse("names a file that cannot be opened", .{});
    defer _ = platform.c.close(fd);
    var secret: [256]u8 = undefined;
    defer std.crypto.secureZero(u8, &secret);
    var got: usize = 0;
    while (got < secret.len) {
        const n = platform.c.read(fd, secret[got..].ptr, secret.len - got);
        if (n < 0 and platform.c.errno(n) == .INTR) continue;
        if (n < 0) return refuse("names a file that cannot be read", .{});
        if (n == 0) break;
        got += @intCast(n);
    }
    var key: Key = undefined;
    const text = std.mem.trim(u8, secret[0..got], " \t\r\n");
    if (text.len == 64) {
        if (std.fmt.hexToBytes(&key, text)) |_| return key else |_| {}
    }
    if (got == key.len) return secret[0..key.len].*;
    return refuse("names a file that holds neither 32 raw key bytes nor 64 hex digits; write one with openssl rand -hex 32", .{});
}

fn refuse(comptime why: []const u8, args: anytype) error{RowsKeyFile} {
    if (!@import("builtin").is_test) std.log.err(setting ++ " " ++ why ++ "; the disk tier does not start", args);
    return error.RowsKeyFile;
}

const testing = std.testing;

test "rows seal: a unit streamed in uneven pieces is the bytes and tag of one Aes256Gcm call, and opens back" {
    const key: Key = @splat(0x42);
    const nonce: Nonce = @splat(7);
    var m: [1000]u8 = undefined;
    for (&m, 0..) |*b, i| b.* = @truncate(i *% 13 +% 5);
    var want: [m.len]u8 = undefined;
    var want_tag: Tag = undefined;
    Gcm.encrypt(&want, &want_tag, &m, "ad", nonce, key);
    for ([_][]const usize{ &.{1000}, &.{ 1, 15, 16, 17, 500, 451 }, &.{ 7, 9, 0, 3, 981 }, &.{ 256, 256, 488 } }) |cuts| {
        var s = Stream.withNonce(&key, "ad", nonce);
        var got: [m.len]u8 = undefined;
        var at: usize = 0;
        for (cuts) |n| {
            s.update(got[at..][0..n], m[at..][0..n]);
            at += n;
        }
        try testing.expectEqualSlices(u8, &want, &got);
        try testing.expectEqualSlices(u8, &want_tag, &s.final());
        try open(&got, nonce, want_tag, "ad", &key);
        try testing.expectEqualSlices(u8, &m, &got);
    }
    var bad = want;
    try testing.expectError(error.RowsAuth, open(&bad, nonce, want_tag, "other", &key));
    bad = want;
    bad[500] ^= 1;
    try testing.expectError(error.RowsAuth, open(&bad, nonce, want_tag, "ad", &key));
}

test "rows seal: two streams under one key take different nonces" {
    const key: Key = @splat(1);
    var a = try Stream.init(&key, "");
    var b = try Stream.init(&key, "");
    try testing.expect(!std.mem.eql(u8, &a.nonce, &b.nonce));
    _ = a.final();
    _ = b.final();
}

test "rows seal: a key file holds 32 raw bytes or 64 hex digits; anything else, or a missing file, is refused" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const hex = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    var want: Key = undefined;
    _ = try std.fmt.hexToBytes(&want, hex);
    const raw: Key = @splat('\n'); // raw bytes are taken whole, never trimmed
    const cases = [_]struct { data: []const u8, ok: ?Key }{
        .{ .data = hex, .ok = want },
        .{ .data = "  " ++ hex ++ "\n", .ok = want },
        .{ .data = &raw, .ok = raw },
        .{ .data = hex[0..63], .ok = null },
        .{ .data = hex[0..62] ++ "zz", .ok = null },
        .{ .data = raw[0..31], .ok = null },
        .{ .data = "", .ok = null },
        .{ .data = hex ++ hex, .ok = null },
    };
    for (cases, 0..) |c, i| {
        var name_buf: [16]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "k{d}", .{i});
        try tmp.dir.writeFile(testing.io, .{ .sub_path = name, .data = c.data });
        var buf: [256]u8 = undefined;
        const path = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, name });
        if (c.ok) |k| try testing.expectEqualSlices(u8, &k, &(try load(path)).?) else try testing.expectError(error.RowsKeyFile, load(path));
    }
    try testing.expectError(error.RowsKeyFile, load("/nonexistent/tf-rows-key"));
    try testing.expectError(error.RowsKeyFile, load("/tmp/key\nfile"));
    try testing.expectEqual(@as(?Key, null), try load(null));
    try testing.expectEqual(@as(?Key, null), try load(" "));
}
