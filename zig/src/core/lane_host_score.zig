//! Engine.score and Engine.decide for a lanes backend that scores: a request thread asks, the engine thread answers.
const std = @import("std");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const ScoreJob = @import("lanes").backend.ScoreJob;

/// Prompt rows a round's score steps feed while other streams decode (TENSORFOLD_DECISION_ROWS); idle, a score runs whole.
pub const rows_beside_default: usize = 256;
/// The longest prompt a score takes (TENSORFOLD_DECISION_MAX_TOKENS): its cache sits outside the streams' memory plan.
pub const max_tokens_default: usize = 16384;
/// The share of the engine's time score steps may take while other streams decode (TENSORFOLD_DECISION_SHARE).
pub const share_default: f64 = 0.1;

/// One scoring question, on the asking thread's stack until `done`: a prompt's labels, or a decision's branches.
pub const Ask = struct {
    kind: enum { score, decide } = .score,
    /// The prompt scored, or the decision's trunk.
    prompt: []const u32,
    labels: []const u32,
    logits: []f64,
    mass: bool = false,
    identity: u8 = 0, // the identity its request named (scoreAs, Decision.identity), 0 the stock model
    branch_lse: []f64 = &.{}, // a decision's per-branch logsumexp, when asked
    job: ?ScoreJob = null, // a score the backend takes in steps (score_step), from its first step to its last
    branches: []const []const u32 = &.{},
    counts: []const usize = &.{},
    logsumexp: f64 = 0,
    /// A decision the backend refused, and its reason (a client's error, not the engine's).
    refused: bool = false,
    problem: []const u8 = "",
    failed: bool = false,
    done: bool = false,
};

/// Questions waiting for the engine thread (under the host's lock).
pub const Queue = struct {
    asks: std.ArrayList(*Ask) = .empty,
    answered: std.Io.Condition = .init, // askers alone wait here, untimed: the lane thread's timed waits use `wake`
    /// Scores past their first step and before their last (engine thread only), oldest first.
    running: std.ArrayList(*Ask) = .empty,
    /// While streams decode, no score steps before this awake-clock time: what the last steps owe them (engine thread).
    next_ns: i96 = 0,
};

/// How long decoding runs alone after score steps that took `step_ns`, so steps take `share` of the time at most.
pub fn owed(step_ns: i96, share: f64) i96 {
    if (share >= 1 or step_ns <= 0) return 0;
    return @intFromFloat(@as(f64, @floatFromInt(step_ns)) * (1 - share) / share);
}

/// Engine.score: queued for the engine thread, which runs it between two rounds; Failed when the host is closing.
pub fn score(ctx: *anyopaque, prompt: []const u32, labels: []const u32, logits: []f64, mass: bool) error{Failed}!f64 {
    return scoreAs(ctx, 0, prompt, labels, logits, mass);
}

/// Engine.scoreAs: `score` with identity `identity`'s rows; only a backend that scores in steps takes one past 0.
pub fn scoreAs(ctx: *anyopaque, identity: u8, prompt: []const u32, labels: []const u32, logits: []f64, mass: bool) error{Failed}!f64 {
    const h: *LaneHost = @ptrCast(@alignCast(ctx));
    var ask: Ask = .{ .prompt = prompt, .labels = labels, .logits = logits, .mass = mass, .identity = identity };
    try put(h, &ask);
    return ask.logsumexp;
}

/// Engine.decide: one queued question for every branch, answered as `score` is; text only (no pictures).
pub fn decide(ctx: *anyopaque, d: *api.Decision) error{ Failed, Refused }!void {
    const h: *LaneHost = @ptrCast(@alignCast(ctx));
    if (d.pictures.len > 0) {
        d.problem = "this engine reads text only: a decision with pictures is not supported";
        return error.Refused;
    }
    var ask: Ask = .{ .kind = .decide, .prompt = d.trunk, .labels = d.labels, .logits = d.logits, .branches = d.branches, .counts = d.counts, .identity = d.identity, .branch_lse = d.logsumexp };
    try put(h, &ask);
    if (ask.refused) {
        d.problem = ask.problem;
        return error.Refused;
    }
    var read = d.trunk.len;
    for (d.branches) |b| read += b.len;
    d.read = read;
}

/// Queues `ask` for the engine thread and waits for its answer; Failed when the host is closing or the answer failed.
fn put(h: *LaneHost, ask: *Ask) error{Failed}!void {
    h.lock();
    defer h.unlock();
    if (h.closing.load(.acquire)) return error.Failed;
    @import("lane_activity.zig").restoreWork(h) catch return error.Failed;
    h.scores.asks.append(h.gpa, ask) catch return error.Failed;
    h.wake.broadcast(h.io);
    while (!ask.done) h.scores.answered.waitUncancelable(h.io, &h.mutex);
    if (ask.failed) return error.Failed;
}

/// Queued questions answered by the backend (engine thread, between rounds). A backend that scores in steps feeds the
/// running scores, oldest first, at most TENSORFOLD_DECISION_ROWS rows a round while other streams decode, so they
/// keep decoding; with none decoding every score runs to its end now. A score not finished waits for the next round.
pub fn answer(h: *LaneHost) void {
    h.lock();
    const none = h.scores.asks.items.len == 0 and h.scores.running.items.len == 0;
    h.unlock();
    if (none) return;
    if (h.core.activeCount() == 0) return answerWith(h, null); // nothing decoding: every score to its end
    const t0 = std.Io.Clock.awake.now(h.io).toNanoseconds();
    if (t0 < h.scores.next_ns) return answerWith(h, 0); // the decoders' time: new scores queue, none steps
    answerWith(h, envSize(std.c.getenv("TENSORFOLD_DECISION_ROWS"), rows_beside_default));
    const t1 = std.Io.Clock.awake.now(h.io).toNanoseconds();
    h.scores.next_ns = t1 + owed(t1 - t0, envShare());
}

/// `answer` with this round's row budget for scores taken in steps (null: none, every score to its end).
pub fn answerWith(h: *LaneHost, rows: ?usize) void {
    h.lock();
    if (h.scores.asks.items.len == 0 and h.scores.running.items.len == 0) {
        h.unlock();
        return;
    }
    const list = h.scores.asks.toOwnedSlice(h.gpa) catch {
        h.unlock();
        return;
    };
    h.unlock();
    defer h.gpa.free(list);
    const backend = h.core.backend;
    var finished: std.ArrayList(*Ask) = .empty;
    defer finished.deinit(h.gpa);
    if (backend.vtable.score_step) |step| {
        var budget = rows;
        for (list) |a| {
            var longest: usize = 0;
            for (a.branches) |b| longest = @max(longest, b.len);
            if (a.prompt.len + longest > envSize(std.c.getenv("TENSORFOLD_DECISION_MAX_TOKENS"), max_tokens_default)) {
                std.log.warn("lane host: a decision of {d} prompt tokens passes TENSORFOLD_DECISION_MAX_TOKENS", .{a.prompt.len});
                a.failed = true;
                finished.append(h.gpa, a) catch {};
                continue;
            }
            a.job = .{ .prompt = a.prompt, .labels = a.labels, .logits = a.logits, .mass = a.mass or a.branch_lse.len > 0, .identity = a.identity, .branches = a.branches, .counts = a.counts, .branch_lse = a.branch_lse };
            h.scores.running.append(h.gpa, a) catch {
                a.failed = true;
                finished.append(h.gpa, a) catch {};
            };
        }
        var i: usize = 0;
        while (i < h.scores.running.items.len) {
            if (budget != null and budget.? == 0) break;
            const a = h.scores.running.items[i];
            const job = &a.job.?;
            const before = job.fed;
            job.rows = budget orelse 0;
            const done = step(backend.ptr, job) catch |err| blk: {
                std.log.warn("lane host: a decision score failed ({s})", .{@errorName(err)});
                a.failed = true;
                break :blk true;
            };
            if (budget) |*b| b.* -|= job.fed - before;
            if (!done) {
                i += 1;
                continue;
            }
            a.logsumexp = job.logsumexp;
            _ = h.scores.running.orderedRemove(i);
            finished.append(h.gpa, a) catch {};
        }
    }
    for (list) |a| {
        if (backend.vtable.score_step != null) continue; // taken above, decisions packed or not
        defer finished.append(h.gpa, a) catch {};
        // a drain's deadline stops the queue: the started score finishes, the rest fail without running
        h.lock();
        const closing = h.closing.load(.acquire);
        h.unlock();
        if (closing) {
            a.failed = true;
            continue;
        }
        switch (a.kind) {
            .score => {
                const run = backend.vtable.score orelse {
                    a.failed = true;
                    continue;
                };
                if (a.identity != 0) { // the one-call hook reads the stock model only
                    a.failed = true;
                    continue;
                }
                if (run(backend.ptr, a.prompt, a.labels, a.logits, a.mass)) |lse| a.logsumexp = lse else |err| {
                    std.log.warn("lane host: a decision score failed ({s})", .{@errorName(err)});
                    a.failed = true;
                }
            },
            .decide => {
                const run = backend.vtable.decide orelse {
                    a.failed = true;
                    continue;
                };
                run(backend.ptr, a.prompt, a.branches, a.counts, a.labels, a.logits, &a.problem) catch |err| {
                    if (err == error.Refused) {
                        a.refused = true;
                        continue;
                    }
                    std.log.warn("lane host: a packed decision failed ({s})", .{@errorName(err)});
                    a.failed = true;
                };
            },
        }
    }
    h.lock();
    for (finished.items) |a| a.done = true;
    h.scores.answered.broadcast(h.io);
    h.unlock();
}

/// TENSORFOLD_DECISION_SHARE, a fraction in (0, 1]; else the default (unset, empty or malformed).
fn envShare() f64 {
    const v = std.c.getenv("TENSORFOLD_DECISION_SHARE") orelse return share_default;
    const x = std.fmt.parseFloat(f64, std.mem.trim(u8, std.mem.span(v), " ")) catch return share_default;
    return if (x > 0 and x <= 1) x else share_default;
}

/// A positive whole-number setting's value, else `default` (unset, empty or malformed).
fn envSize(value: ?[*:0]const u8, default: usize) usize {
    const v = value orelse return default;
    const n = std.fmt.parseInt(usize, std.mem.trim(u8, std.mem.span(v), " "), 10) catch return default;
    return if (n == 0) default else n;
}

/// Questions left when the engine stops: each fails.
pub fn close(h: *LaneHost) void {
    const backend = h.core.backend;
    for (h.scores.running.items) |a| if (a.job) |*job| { // the engine thread's own list: their caches go first
        if (job.state != null) if (backend.vtable.score_drop) |drop| drop(backend.ptr, job);
    };
    h.lock();
    h.closing.store(true, .release);
    for (h.scores.asks.items) |a| {
        a.failed = true;
        a.done = true;
    }
    for (h.scores.running.items) |a| {
        a.failed = true;
        a.done = true;
    }
    h.scores.asks.clearAndFree(h.gpa);
    h.scores.running.clearAndFree(h.gpa);
    h.scores.answered.broadcast(h.io);
    h.wake.broadcast(h.io);
    h.unlock();
}
