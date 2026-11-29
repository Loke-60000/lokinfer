//! TENSORFOLD_ROWS_KEY_FILE: sealed states read back equal under their key, are never found under another key or none,
//! and an altered one is a miss; a store without a key writes its files as it always has.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const note = @import("prompt_cache_note.zig");
const waits = @import("rows_test_wait.zig");
const Fake = @import("rows_fake.zig").Fake;
const fresh = @import("rows_fake.zig").fresh;
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const Key = rows.seal.Key;
const t = std.testing;
const gpa = t.allocator;

const rules: pc.Rules = .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 };
const key_a: Key = @splat(0xa1);
const key_b: Key = @splat(0xb2);

fn root(a: std.mem.Allocator, tag: []const u8) ![]u8 {
    const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else ".";
    return std.fmt.allocPrint(a, "{s}/tf-rows-seal-{s}-{d}", .{ tmp, tag, platform.c.getpid() });
}

fn options(dir: []const u8, key: ?Key, sync: bool) rows.Options {
    return .{ .sync_writes = sync, .root = dir, .identity = 7, .cap = 1 << 34, .floor = 0, .daily = 1 << 40, .lookahead = 1, .key = key };
}

/// A conversation of 1500 tokens whose state at 1400 is kept, and its next turn, which resumes there when it can.
fn turns(a: std.mem.Allocator) ![2][]u32 {
    const one = try a.alloc(u32, 1500);
    for (one, 0..) |*x, i| x.* = @intCast(0x5ea1_0000 + i);
    return .{ one, try std.mem.concat(a, u32, &.{ one[0..1401], &[_]u32{ 9, 8, 7, 6 } }) };
}

const Turn = struct { from: u32, sum: u64, ok: bool, states: usize };

/// One request on a new store under `key` (its plan, a pass, its states written); where it resumed and what it saw.
fn request(a: std.mem.Allocator, dir: []const u8, key: ?Key, sync: bool, p: []const u32, history: u32) !Turn {
    var f: Fake = .{ .gpa = gpa };
    const r = try rows.Rows.open(gpa, f.snapshots(), options(dir, key, sync));
    defer r.deinit();
    r.verify = true; // TF_IMPRINT_VERIFY: each write read back through the seal and compared
    var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 30);
    defer s.deinit();
    s.disk = r;
    const states = r.states.items.len;
    f.prompt = p;
    const plan = try s.begin(a, p, history, &.{}, f.starts, null, f.spans);
    const sum = f.pass(&s, plan);
    try waits.published(r);
    try t.expectEqual(@as(u64, 0), r.counts.differed);
    try t.expectEqual(@as(u64, 0), r.counts.skipped);
    return .{ .from = plan.from, .sum = sum, .ok = f.restored_ok, .states = states };
}

const Seen = struct { files: usize = 0, found: usize = 0, sealed: usize = 0 };

/// Every file under `dir` with extension `ext`: whether `needle` is in its bytes, and whether its trailer says sealed.
fn scan(dir: [:0]const u8, ext: []const u8, needle: []const u8) !Seen {
    var out: Seen = .{};
    const d = platform.c.opendir(dir) orelse return error.NoDir;
    defer _ = platform.c.closedir(d);
    while (platform.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!std.mem.endsWith(u8, name, ext)) continue;
        var buf: [1400]u8 = undefined;
        const bytes = try readAll(try std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ dir, name }, 0));
        defer gpa.free(bytes);
        const trailer = std.mem.bytesToValue(rows.file.Trailer, bytes[bytes.len - @sizeOf(rows.file.Trailer) ..]);
        out.files += 1;
        out.found += @intFromBool(std.mem.indexOf(u8, bytes, needle) != null);
        out.sealed += @intFromBool(trailer.flags & rows.file.sealed != 0);
    }
    return out;
}

fn readAll(p: [:0]const u8) ![]u8 {
    const fd = platform.c.open(p, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    defer _ = platform.c.close(fd);
    const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
    const out = try gpa.alloc(u8, @intCast(end));
    errdefer gpa.free(out);
    if (platform.c.pread(fd, out.ptr, out.len, 0) != end) return error.ReadFailed;
    return out;
}

/// The directory a store of identity 7 under `key` uses beneath `dir`.
fn storeDir(dir: []const u8, key: ?Key) ![:0]u8 {
    var f: Fake = .{ .gpa = gpa };
    const r = try rows.Rows.open(gpa, f.snapshots(), options(dir, key, true));
    defer r.deinit();
    return gpa.dupeSentinel(u8, r.dir, 0);
}

test "rows sealed: a state written under a key reads back equal, by either writer, its tokens nowhere in plain text" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const conv = try turns(a);
    for ([_]bool{ true, false }) |sync| {
        const dir = try root(a, if (sync) "trip-sync" else "trip-async");
        defer rmTree(dir);
        _ = try request(a, dir, key_a, sync, conv[0], 1400);
        const got = try request(a, dir, key_a, sync, conv[1], 1404);
        try t.expectEqual(@as(usize, 1), got.states);
        try t.expectEqual(@as(u32, 1400), got.from);
        try t.expect(got.ok);
        try t.expectEqual(fresh(conv[1]), got.sum);
        const sd = try storeDir(dir, key_a);
        defer gpa.free(sd);
        const needle = std.mem.sliceAsBytes(conv[0][0..8]);
        for ([_][]const u8{ ".st", ".blk" }) |ext| {
            const seen = try scan(sd, ext, needle);
            try t.expect(seen.files > 0);
            try t.expectEqual(seen.files, seen.sealed);
            try t.expectEqual(@as(usize, 0), seen.found);
        }
    }
}

test "rows sealed: another key, or none, finds no state; the state stays for its own key" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const conv = try turns(a);
    const dir = try root(a, "other");
    defer rmTree(dir);
    _ = try request(a, dir, key_a, true, conv[0], 1400);
    for ([_]?Key{ key_b, null }) |key| {
        var f: Fake = .{ .gpa = gpa };
        const r = try rows.Rows.open(gpa, f.snapshots(), options(dir, key, true));
        defer r.deinit();
        try t.expectEqual(@as(usize, 0), r.states.items.len);
    }
    const again = try request(a, dir, key_a, true, conv[1], 1404);
    try t.expectEqual(@as(u32, 1400), again.from);
    try t.expect(!std.mem.eql(u8, &rows.seal.fingerprint(&key_a), &rows.seal.fingerprint(&key_b)));
}

test "rows sealed: a block altered past its hash fails authentication, is named once and is a miss, not a crash" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const conv = try turns(a);
    const dir = try root(a, "altered");
    defer rmTree(dir);
    _ = try request(a, dir, key_a, true, conv[0], 1400);
    const sd = try storeDir(dir, key_a);
    defer gpa.free(sd);
    // every block flipped once with its payload hash made to match: only the seal can tell
    const d = platform.c.opendir(sd) orelse return error.NoDir;
    var altered: usize = 0;
    while (platform.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!std.mem.endsWith(u8, name, ".blk")) continue;
        var buf: [1400]u8 = undefined;
        const p = try std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ sd, name }, 0);
        const bytes = try readAll(p);
        defer gpa.free(bytes);
        const at = bytes.len - @sizeOf(rows.file.Trailer);
        var tr = std.mem.bytesToValue(rows.file.Trailer, bytes[at..]);
        bytes[100] ^= 0x40;
        tr.payload_hash = std.hash.Wyhash.hash(0, bytes[0..@intCast(tr.payload)]);
        @memcpy(bytes[at..], std.mem.asBytes(&tr));
        const fd = platform.c.open(p, .{ .ACCMODE = .WRONLY }, @as(platform.c.mode_t, 0));
        defer _ = platform.c.close(fd);
        try t.expectEqual(@as(isize, @intCast(bytes.len)), platform.c.pwrite(fd, bytes.ptr, bytes.len, 0));
        altered += 1;
    }
    _ = platform.c.closedir(d);
    try t.expect(altered > 0);
    var heard: note.Heard = .{};
    note.sink = &heard;
    defer note.sink = null;
    const got = try request(a, dir, key_a, true, conv[1], 1404);
    try t.expectEqual(@as(usize, 1), got.states);
    try t.expectEqual(@as(u32, 0), got.from); // prefilled from the start
    try t.expectEqual(fresh(conv[1]), got.sum);
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, heard.text(), "failed authentication"));
    try t.expect(std.mem.indexOf(u8, heard.text(), ".blk failed authentication") != null);
}

test "rows sealed: without a key the store keeps its old directory and writes plain files" {
    _ = platform.env.unsetenv(rows.seal.setting);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const conv = try turns(a);
    const dir = try root(a, "plain");
    defer rmTree(dir);
    _ = try request(a, dir, null, true, conv[0], 1400);
    const sd = try storeDir(dir, null);
    defer gpa.free(sd);
    var h = std.hash.Wyhash.init(0x726f7773);
    h.update(std.mem.asBytes(&@as(u64, 7)));
    var want: [64]u8 = undefined;
    try t.expect(std.mem.endsWith(u8, sd, try std.fmt.bufPrint(&want, "/{x:0>16}", .{h.final()})));
    const sealed_dir = try storeDir(dir, key_a);
    defer gpa.free(sealed_dir);
    try t.expect(!std.mem.eql(u8, sd, sealed_dir));
    const seen = try scan(sd, ".st", std.mem.sliceAsBytes(conv[0][0..8]));
    try t.expectEqual(@as(usize, 1), seen.files);
    try t.expectEqual(@as(usize, 1), seen.found);
    try t.expectEqual(@as(usize, 0), seen.sealed);
}

test "rows sealed: a key file that is set but missing or malformed refuses the store; a good one seals it" {
    defer _ = platform.env.unsetenv(rows.seal.setting);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try root(a, "keyfile");
    defer rmTree(dir);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const hex = std.fmt.bytesToHex(key_a, .lower);
    for ([_]struct { data: ?[]const u8, ok: bool }{
        .{ .data = null, .ok = false }, // a file that is not there
        .{ .data = "too short", .ok = false },
        .{ .data = hex[0..63] ++ "g", .ok = false },
        .{ .data = hex ++ "\n", .ok = true },
    }, 0..) |c, i| {
        const name = try std.fmt.allocPrint(a, "key{d}", .{i});
        if (c.data) |data| try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = data });
        const path = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, name }, 0);
        try t.expectEqual(@as(c_int, 0), platform.env.setenv(rows.seal.setting, path, 1));
        var f: Fake = .{ .gpa = gpa };
        const opened = rows.Rows.open(gpa, f.snapshots(), options(dir, null, true));
        if (!c.ok) {
            try t.expectError(error.RowsKeyFile, opened);
            continue;
        }
        const r = try opened;
        defer r.deinit();
        try t.expectEqualSlices(u8, &key_a, &r.key.?);
    }
}
