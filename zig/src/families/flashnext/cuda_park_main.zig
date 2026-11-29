//! flashnext-park-gpu: a pool lane parked and returned on the device (TENSORFOLD_PREEMPT_TURN), no model needed. The
//! pool carries the MTP head's rows on its pages, as a serving load with the head does, and the parked snapshot is
//! labelled with the head's format, as the disk tier's whole check wants.
//! Lane A's pages and run hold a pattern at 600 rows (its last page partial). Its paged snapshot and disk image are
//! taken as a park takes them, the lane closes and the whole arena is overwritten. The image then goes into new pages
//! and a new lane B as a return puts it, and B's image must equal A's byte for byte.
const std = @import("std");
const cuda = @import("cuda");
const fx = @import("flashnext");
const kp = @import("core").kv_prompts;

const at = 600;
const cap = 1024;
const page_tokens = 256;

fn pattern(out: []u8, seed: u64) void {
    var x = seed *% 0x9e3779b97f4a7c15 +% 1;
    for (out) |*b| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        b.* = @truncate(x);
    }
}

fn fillBuf(gpa: std.mem.Allocator, b: cuda.DeviceBuffer, seed: u64) !void {
    const host = try gpa.alloc(u8, b.len);
    defer gpa.free(host);
    pattern(host, seed);
    try b.upload(0, host);
}

fn image(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, st: *fx.snap.Snap, base: u64, ids: []u32) ![]u8 {
    var parts: std.ArrayList(@import("engine_api").prompt_cache.rows.image.Part) = .empty;
    defer parts.deinit(gpa);
    try fx.disk.partsOfKv(.bf16, at, .bf16, &parts, gpa);
    var total: u64 = 0;
    for (parts.items) |p| total += p.bytes;
    const host = try gpa.alloc(u8, @intCast(total));
    errdefer gpa.free(host);
    try fx.disk.copyPaged(d, stream, st, .{ .base = base, .tokens = page_tokens, .ids = ids, .kv = .bf16, .head_kv = .bf16 }, &.{.{ .off = 0, .len = total }}, host, true);
    return host;
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    var e: fx.prompt.Engine = undefined;
    e.gpa = gpa;
    e.driver = &driver;
    e.stream = &stream;
    e.eos = 0;
    e.kv = .bf16;
    e.heads = .full;
    e.round_graph = .{};
    const head: fx.kv_lanes.Head = .{ .draft_n = 32768, .rows = 1536, .kv = .bf16 };
    const l = fx.kv_lanes.layout(.bf16, cap, page_tokens, head, 0);
    const p = try fx.kv_lanes.Pool.init(gpa, &e, l, cap, head, 2, 2 * (l.runPages() + l.pages(cap + fx.kv_lanes.windowRows())) + 8);
    defer p.deinit();
    const n = l.pages(at);

    // lane A: every page and state buffer a pattern, its stream standing at 600 rows
    var a = try p.open(cap);
    for (a.paged.?.ids, 0..) |id, k| {
        const pb = l.pageBytes();
        const page: cuda.DeviceBuffer = .{ .d = &driver, .ptr = p.arena.buf.ptr + @as(u64, id) * pb, .len = @intCast(pb), .borrowed = true };
        try fillBuf(gpa, page, 1000 + k);
    }
    for (a.conv, 0..) |b, k| try fillBuf(gpa, b, 2000 + k);
    for (a.state, 0..) |b, k| try fillBuf(gpa, b, 3000 + k);
    try fillBuf(gpa, a.tail, 4000);
    a.fed = at;
    a.history = .{ 11, 22 };
    const snap_a = try fx.snap.saveParked(gpa, &driver, stream, &a, .bf16);
    if (!snap_a.head or snap_a.head_kv != .bf16 or !snap_a.paged) {
        std.debug.print("flashnext-park-gpu: FAIL: the parked snapshot is not labelled with the head's format\n", .{});
        return 1;
    }
    const ids_a = try gpa.dupe(u32, a.paged.?.ids[0..n]);
    defer gpa.free(ids_a);
    const before = try image(gpa, &driver, stream, snap_a, p.arena.buf.ptr, ids_a);
    defer gpa.free(before);
    fx.snap.drop(gpa, stream, snap_a);
    _ = p.close(&a);
    try p.arena.buf.fill8(0xee, stream.handle); // every page and run reused by someone else meanwhile
    try stream.synchronize();

    // the return: new pages hold the image, a lane adopts them for its full promise, its states restored
    const ids = try kp.holdBlob(p.pool.gpa, &p.pool, n);
    const snap_b = try fx.snap.prepare(gpa, &driver, at, .{ 0, 0 }, .full, .bf16, .bf16, true);
    try fx.disk.copyPaged(&driver, stream, snap_b, .{ .base = p.arena.buf.ptr, .tokens = page_tokens, .ids = ids, .kv = .bf16, .head_kv = .bf16 }, &.{.{ .off = 0, .len = before.len }}, before, false);
    var b = try p.openRun(cap);
    try p.cover(&b, cap, ids);
    p.pool.gpa.free(ids);
    try fx.snap.restore(stream, &b, null, snap_b);
    fx.snap.drop(gpa, stream, snap_b);
    if (b.fed != at or b.history[0] != 11 or b.history[1] != 22) {
        std.debug.print("flashnext-park-gpu: FAIL: the returned lane stands at {d}, history {d} {d}\n", .{ b.fed, b.history[0], b.history[1] });
        return 1;
    }
    const snap_c = try fx.snap.saveParked(gpa, &driver, stream, &b, .bf16);
    const after = try image(gpa, &driver, stream, snap_c, p.arena.buf.ptr, b.paged.?.ids[0..n]);
    defer gpa.free(after);
    fx.snap.drop(gpa, stream, snap_c);
    _ = p.close(&b);
    var ee: usize = 0;
    for (before[32..]) |x| ee += @intFromBool(x == 0xee);
    if (std.mem.indexOfDiff(u8, before, after)) |i| {
        std.debug.print("flashnext-park-gpu: FAIL: the returned image differs at byte {d} of {d}\n", .{ i, before.len });
        return 1;
    }
    if (ee * 4 > before.len) {
        std.debug.print("flashnext-park-gpu: FAIL: the parked image is mostly the overwrite's bytes\n", .{});
        return 1;
    }
    std.debug.print("flashnext-park-gpu: OK: {d} rows with the head's ({d} pages, the last partial) and {d} MiB of states parked and returned, {d} bytes identical\n", .{ at, n, (before.len - at * (l.token_bytes)) >> 20, before.len });
    return 0;
}
