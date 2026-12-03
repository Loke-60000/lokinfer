//! Ultrafast rows' shared expert set (route_rows.cu's tf_route_topk_budget) after the exact top-k, on Flash Next's
//! router (512 experts, top 10 and the shared slot): the rows it doesn't mark keep the exact bits, a marked row keeps
//! its best `keep` and takes the rest from the set, the set holds no more experts than the budget allows, and the same
//! rows give the same bytes every time.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const rig = @import("flashnext_rig.zig");

const experts = 512;
const top_k = 10;
const slots = top_k + 1;
const ld = experts + 1; // the shared expert's gate logit after the routed ones
const keep = 4;
const budget = 18;

const Mask = enum { all, none, alternate, first_half };
const row_counts = [_]usize{ 2, 7, 16, 40, 64 };

fn marked(mask: Mask, r: usize, rows: usize) bool {
    return switch (mask) {
        .all => true,
        .none => false,
        .alternate => r % 2 == 1,
        .first_half => r < rows / 2,
    };
}

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x0b0d_9e7);
    var r = try rig.Rig.init(gpu, a, prng.random());
    defer r.deinit();
    var route = try cuda.route_rows.RouteRows.load(gpu.d);
    defer route.unload();

    const most = row_counts[row_counts.len - 1];
    // router logits spread like a trained router's: a few clear winners over a wide tail
    const logits = try a.alloc(f32, most * ld);
    for (logits) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 2.5);
    const l = try r.dev(std.mem.sliceAsBytes(logits));
    const want_picks = try r.out(most * slots * 4);
    const want_wts = try r.out(most * slots * 4);
    const picks = try r.out(most * slots * 4);
    const wts = try r.out(most * slots * 4);
    const flags = try r.out(most * 4);

    var checked: usize = 0;
    for (row_counts) |rows| for (std.enums.values(Mask)) |mask| {
        const fast = try a.alloc(i32, rows);
        for (fast, 0..) |*f, i| f.* = @intFromBool(marked(mask, i, rows));
        try (cuda.DeviceBuffer{ .d = gpu.d, .ptr = flags, .len = rows * 4 }).upload(0, std.mem.sliceAsBytes(fast));
        try route.topk(r.s, l, ld, experts, top_k, want_picks, want_wts, slots, rows, true);
        const ref_picks = try r.back(i32, want_picks, rows * slots);
        const ref_wts = try r.back(u32, want_wts, rows * slots);

        var first: ?[]const u8 = null;
        for (0..3) |_| {
            try route.topk(r.s, l, ld, experts, top_k, picks, wts, slots, rows, true);
            try route.topkBudget(r.s, l, ld, experts, top_k, picks, wts, slots, rows, true, flags, keep, budget, true);
            const got_picks = try r.back(i32, picks, rows * slots);
            const got_wts = try r.back(u32, wts, rows * slots);
            const bytes = try std.mem.concat(a, u8, &.{ std.mem.sliceAsBytes(got_picks), std.mem.sliceAsBytes(got_wts) });
            if (first) |f| try check.sameBytes("the same rows' picks and weights on a rerun", bytes, f) else first = bytes;

            // the set: the unmarked rows' picks and each marked row's best `keep`, grown to the budget at most
            var must: std.StaticBitSet(experts) = .empty;
            var used: std.StaticBitSet(experts) = .empty;
            for (0..rows) |row| {
                const want = ref_picks[row * slots ..][0..slots];
                const got = got_picks[row * slots ..][0..slots];
                for (want[0..if (fast[row] != 0) keep else top_k]) |e| must.set(@intCast(e));
                for (got[0..top_k]) |e| if (e < experts) used.set(@intCast(e));
                if (fast[row] == 0) {
                    try check.sameBytes("an unmarked row's picks", std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(want));
                    try check.sameBytes("an unmarked row's weights", std.mem.sliceAsBytes(got_wts[row * slots ..][0..slots]), std.mem.sliceAsBytes(ref_wts[row * slots ..][0..slots]));
                    continue;
                }
                try check.expect(std.mem.eql(i32, got[0..keep], want[0..keep]), "rows={d} {t} row {d}: its best {d} experts {any} are not kept first: {any}", .{ rows, mask, row, keep, want[0..keep], got[0..top_k] });
                try check.expect(got[top_k] == want[top_k] and got_wts[row * slots + top_k] == ref_wts[row * slots + top_k], "rows={d} {t} row {d}: the shared slot moved", .{ rows, mask, row });
                // over its full top-10 mass, a kept expert weighs what it weighed in the exact pick (to a bf16 step)
                var mass: f64 = 0;
                for (got_wts[row * slots ..][0..top_k], 0..) |w, k| {
                    const g = rig.bf(@truncate(w >> 16));
                    mass += g;
                    if (k >= keep) continue;
                    const e = rig.bf(@truncate(ref_wts[row * slots + k] >> 16));
                    try check.expect(@abs(g - e) <= e / 128, "rows={d} {t} row {d}: kept expert {d} weighs {d}, exactly {d}", .{ rows, mask, row, k, g, e });
                }
                try check.expect(mass <= 1.0 + 1e-2, "rows={d} {t} row {d}: its weights add to {d}", .{ rows, mask, row, mass });
            }
            const most_set = @max(must.count(), budget);
            try check.expect(used.count() <= most_set, "rows={d} {t}: {d} experts used, the set holds at most {d}", .{ rows, mask, used.count(), most_set });
            if (mask == .none) try check.sameBytes("no marked row: the exact picks", std.mem.sliceAsBytes(got_picks), std.mem.sliceAsBytes(ref_picks));
        }
        checked += rows;
    };

    // what the second launch costs a 64-row verify pass
    var start = try cuda.Event.init(gpu.d, true);
    defer start.deinit();
    var stop = try cuda.Event.init(gpu.d, true);
    defer stop.deinit();
    var t: [9]f64 = undefined;
    for (&t) |*v| {
        try start.record(r.s);
        try route.topkBudget(r.s, l, ld, experts, top_k, picks, wts, slots, most, true, flags, keep, budget, true);
        try stop.record(r.s);
        try stop.synchronize();
        v.* = @as(f64, try start.elapsedMs(stop)) * 1e3;
    }
    std.mem.sort(f64, &t, {}, std.sort.asc(f64));
    check.pass("ultrafast expert set: {d} rows over {d} row counts x {d} masks, three runs each, unmarked rows exact; {d:.1} us for 64 rows", .{ checked, row_counts.len, std.enums.values(Mask).len, t[t.len / 2] });
}
