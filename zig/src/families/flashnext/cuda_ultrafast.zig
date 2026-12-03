//! Ultrafast streams: a request whose model id is in TENSORFOLD_ULTRAFAST_IDS trades exactness for speed. Its verify
//! rows share a budget of experts (route_rows.cu's tf_route_topk_budget), a draft near the top of a row is accepted
//! (cuda_mtp_draw.zig), and its chains run deeper. The other streams of the same pass keep the exact model's bits.
const std = @import("std");

/// The most rows a pass's expert set is shared by (the kernel's shared tables): a larger pass stays exact.
pub const max_rows: usize = 64;

/// TF_FLASHNEXT_ULTRAFAST_*: what an ultrafast stream gives up, read once at load.
pub const Settings = struct {
    /// Experts the verify rows of a pass share (0: every row keeps its own top 10).
    budget: usize = 18,
    /// The most the set grows to as rows are added past nine.
    budget_max: usize = 64,
    /// Each row's best experts, always in the set.
    keep: usize = 4,
    /// A row's kept experts weighed over its full top-10 mass, else over the mass it kept.
    parseval: bool = true,
    /// Greedy: a draft within the row's top `accept_topk` and `accept_margin` logits of the best is kept (1: exact).
    accept_topk: usize = 3,
    accept_margin: f64 = 2.0,
    /// Sampled: a draft is kept with e^soft times its probability (0: exact).
    accept_soft: f64 = 0.35,
    /// Chain length and stop rule (TF_FLASHNEXT_DRAFTS and _CONFIDENCE for the others).
    drafts: usize = 8,
    confidence: f64 = -0.10,

    pub fn resolve() Settings {
        const env = @import("sys").environment;
        const d: Settings = .{};
        // the startup check refused every malformed value already, so a plain default stands here
        return .{
            .budget = env.read(usize, "TF_FLASHNEXT_ULTRAFAST_MOE_BUDGET", d.budget) catch d.budget,
            .budget_max = env.read(usize, "TF_FLASHNEXT_ULTRAFAST_MOE_BUDGET_MAX", d.budget_max) catch d.budget_max,
            .keep = std.math.clamp(env.read(usize, "TF_FLASHNEXT_ULTRAFAST_MOE_KEEP", d.keep) catch d.keep, 1, 10),
            .parseval = env.read(bool, "TF_FLASHNEXT_ULTRAFAST_MOE_PARSEVAL", d.parseval) catch d.parseval,
            .accept_topk = @min(64, env.read(usize, "TF_FLASHNEXT_ULTRAFAST_ACCEPT_TOPK", d.accept_topk) catch d.accept_topk),
            .accept_margin = env.read(f64, "TF_FLASHNEXT_ULTRAFAST_ACCEPT_MARGIN", d.accept_margin) catch d.accept_margin,
            .accept_soft = env.read(f64, "TF_FLASHNEXT_ULTRAFAST_ACCEPT_SOFT", d.accept_soft) catch d.accept_soft,
            .drafts = env.read(usize, "TF_FLASHNEXT_ULTRAFAST_DRAFTS", d.drafts) catch d.drafts,
            .confidence = env.read(f64, "TF_FLASHNEXT_ULTRAFAST_CONFIDENCE", d.confidence) catch d.confidence,
        };
    }

    /// The set's size for `rows` ultrafast rows: the budget up to nine rows, then two more a row up to budget_max.
    pub fn budgetFor(s: Settings, rows: usize) usize {
        if (s.budget == 0) return 0;
        if (rows <= 9) return s.budget;
        return @min(@max(s.budget, s.budget_max), s.budget + (rows - 9) * 2);
    }

    pub fn relaxedGreedy(s: Settings) bool {
        return s.accept_topk > 1;
    }
};

/// The pass's ultrafast rows in the scratch's `fast` (1 a row, 0 the others) and their count in `fast_rows`; a pass
/// with none, a prompt pass or the draft head's leaves `fast_rows` 0 and nothing reads `fast`.
pub fn stage(pass: anytype, n: usize) !void {
    pass.fast_rows = 0;
    if (pass.hooks.prompt or n < 2 or n > max_rows or pass.m.layers.len < 2) return;
    if (pass.lanes.len == 0) {
        if (pass.hooks.keep == null or !pass.seq.ultrafast) return;
        try fill(pass, 0, n, 1);
        pass.fast_rows = n;
        return;
    }
    var fast: usize = 0;
    for (pass.lanes) |l| {
        if (l.seq.ultrafast) fast += l.rows;
    }
    if (fast == 0) return;
    var at: usize = 0;
    for (pass.lanes) |l| {
        try fill(pass, at, l.rows, @intFromBool(l.seq.ultrafast));
        at += l.rows;
    }
    pass.fast_rows = fast;
}

fn fill(pass: anytype, at: usize, rows: usize, v: u32) !void {
    const d = pass.stream.d;
    try d.check(d.api.cuMemsetD32Async(pass.s.fast + at * 4, v, rows, pass.stream.handle), "cuMemsetD32Async");
}

test "the shared set grows two experts a row past nine rows, up to its cap" {
    const s: Settings = .{};
    try std.testing.expectEqual(@as(usize, 18), s.budgetFor(2));
    try std.testing.expectEqual(@as(usize, 18), s.budgetFor(9));
    try std.testing.expectEqual(@as(usize, 20), s.budgetFor(10));
    try std.testing.expectEqual(@as(usize, 64), s.budgetFor(64));
    try std.testing.expectEqual(@as(usize, 0), (Settings{ .budget = 0 }).budgetFor(9));
}
