//! TENSORFOLD_PREEMPT_TURN: when a request waits for a lane, a decoding stream past its turn parks on disk and later
//! comes back exact, so more conversations than fit take turns instead of queueing behind the ones that run.
const std = @import("std");
const LaneHost = @import("lane_host.zig").LaneHost;
const Job = LaneHost.Job;
const admit = @import("lane_host_admit.zig");
const pressure = @import("lane_host_pressure.zig");
const ledger = @import("lane_host_ledger.zig");

/// The host's turns: their length and the parked jobs, counted under the host lock (engine thread writes).
pub const Turns = struct {
    turn: u32 = 0, // tokens a stream decodes before a waiting request may park it (0: off)
    parked: usize = 0, // admitted jobs parked now: they hold no lane
    parks: u64 = 0,
    unparks: u64 = 0,
    refused: u64 = 0, // parks the backend refused (a full disk, a spent budget): requests queue as before meanwhile
    retry_ns: i96 = 0, // after a refused park, no park before this

    /// TENSORFOLD_PREEMPT_TURN in tokens; unset, 0 or unreadable is off.
    pub fn fromEnv() Turns {
        return .{ .turn = @import("sys").environment.read(u32, "TENSORFOLD_PREEMPT_TURN", 0) catch 0 };
    }
};

/// A job's place in the turns: parked or running, since when, and its reply's length when its turn began.
pub const Swap = struct {
    parked: bool = false,
    since: ?i96 = null, // parked: when it parked (its place among waiters); running: when its turn began (null: first token)
    from: usize = 0, // tokens emitted when its turn began
    waited: bool = false, // parked: its return waited for its record (logged once)
    waited_ns: i96 = 0, // when its return first waited, and when the watchdog last said so
    warned_ns: i96 = 0,
};

/// A return that waits this long for its record says so again, each time this long passes.
const watchdog_ns: i96 = 10 * std.time.ns_per_s;

/// After a refused park, the time requests queue as before; the next park tries the disk again.
// ponytail: a fixed back-off; read the backend's free space and budget instead if refusals come in bursts
const retry_ns: i96 = 10 * std.time.ns_per_s;

/// Whether the host takes turns: the setting is on and nothing turns parks off (`problem`).
pub fn on(h: *const LaneHost) bool {
    return h.turns.turn > 0 and problem(h) == null;
}

/// Why parks cannot work on this host, in words: a backend without park, or one whose load lacks what a park
/// writes into (its own words); null: they can. A byte ledger is no reason: a park gives its lease back.
pub fn problem(h: *const LaneHost) ?[]const u8 {
    const b = h.core.backend;
    if (b.vtable.park == null or b.vtable.unpark == null) return "the backend cannot park a stream";
    if (b.vtable.park_problem) |f| if (f(b.ptr)) |why| return why;
    return null;
}

/// At start, with the setting given: one line saying whether turns are on, and what turns them off if not.
pub fn report(h: *const LaneHost) void {
    if (h.turns.turn == 0 or @import("builtin").is_test) return;
    if (problem(h)) |why| {
        std.log.warn("turns: off although TENSORFOLD_PREEMPT_TURN={d}: {s}", .{ h.turns.turn, why });
    } else std.log.info("turns: on: a decoding stream parks on disk after {d} tokens when a request waits for a lane or pool room", .{h.turns.turn});
}

/// Parks and returns each logged at info level, the first this many of each.
const logged = 8;

/// Admitted jobs holding a lane: parked ones hold none.
pub fn running(h: *const LaneHost) usize {
    return h.admitted.items.len - h.turns.parked;
}

/// The lanes admission may fill now.
pub fn laneLimit(h: *const LaneHost) usize {
    return @min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes);
}

/// Whether `job`'s caches fit now: the host's ledger or the family's pool, when either is counted; else lanes alone.
fn fits(h: *const LaneHost, job: *const Job) bool {
    if (h.info_.admit == null and !ledger.priced(h)) return true;
    return admit.fits(h, job);
}

/// The parked job that parked first (the caller holds the lock).
fn oldestParked(h: *const LaneHost) ?*Job {
    var best: ?*Job = null;
    for (h.admitted.items) |j| if (j.swap.parked) {
        if (best == null or j.swap.since.? < best.?.swap.since.?) best = j;
    };
    return best;
}

/// The first queued request that waits on admission itself, not on another prompt's cut or its disk read.
fn queueHead(h: *const LaneHost) ?*Job {
    for (h.queued.items) |j| switch (j.wait_reason) {
        .prefix_cut, .state_read => continue,
        else => return j,
    };
    return null;
}

/// Whether the oldest parked job goes before the queue's head: it parked before the head arrived (lock held).
pub fn holdsQueue(h: *const LaneHost) bool {
    if (h.turns.parked == 0) return false;
    const p = oldestParked(h) orelse return false;
    const head = queueHead(h) orelse return true;
    return p.swap.since.? <= head.submitted;
}

/// Before admission: parked jobs come back, oldest first, while each is ahead of the queue and finds a lane and room.
pub fn resumeParked(h: *LaneHost) void {
    if (h.turns.parked == 0) return;
    while (true) {
        h.lock();
        const job = oldestParked(h);
        const go = if (job) |j| holdsQueue(h) and running(h) < laneLimit(h) and fits(h, j) else false;
        h.unlock();
        if (!go or !unpark(h, job.?)) return;
    }
}

/// After admission: a request still waits for a lane or room, so the stream whose turn began first parks, if due.
pub fn yieldTurn(h: *LaneHost) void {
    if (!on(h)) return;
    const now = std.Io.Clock.awake.now(h.io).toNanoseconds();
    if (now < h.turns.retry_ns) return;
    const b = h.core.backend;
    if (b.vtable.park_busy) |busy| if (busy(b.ptr)) return; // the last park's memory is not back yet: the waiter takes it
    h.lock();
    const waits = waiting(h);
    h.unlock();
    if (!waits) return;
    var victim: ?*Job = null;
    for (h.admitted.items) |j| if (due(h, j)) {
        if (victim == null or turnBegan(j) < turnBegan(victim.?)) victim = j;
    };
    const job = victim orelse return; // every stream is inside its turn: the request waits, as before
    if (job.stream.inflight != null) {
        job.stream.mode = .drain; // its next round lands the step it queued ahead and queues none
        return;
    }
    park(h, job, now);
}

/// Whether a request waits for capacity alone: a parked job or a foreground head that no lane or room takes (lock held).
fn waiting(h: *const LaneHost) bool {
    if (pressure.holds(h) or h.disk.holding() or h.stale.load(.acquire) or h.closing.load(.acquire)) return false;
    const full = running(h) >= laneLimit(h);
    if (oldestParked(h)) |p| if (full or !fits(h, p)) return true;
    const head = queueHead(h) orelse return false;
    if (head.request.background) return false;
    return switch (head.wait_reason) {
        .engine_busy, .pool_room, .ledger_bytes => full or !fits(h, head),
        else => false,
    };
}

/// A stream that may park: decoding in the lane core, not held for its reader, its turn's tokens emitted.
fn due(h: *const LaneHost, job: *const Job) bool {
    if (!job.started or job.prefilled == null or job.swap.parked or job.stream.finished) return false;
    if (job.stream.paused or h.lone_job == job) return false;
    return job.stream.emitted().len -| job.swap.from >= h.turns.turn;
}

fn turnBegan(job: *const Job) i96 {
    return job.swap.since orelse job.prefilled.?;
}

/// Out of the rounds and onto disk; a refusal puts it straight back and holds parks off for a while.
fn park(h: *LaneHost, job: *Job, now: i96) void {
    const s = &job.stream;
    if (!h.core.detach(s)) return;
    const b = h.core.backend;
    b.vtable.park.?(b.ptr, s) catch |e| {
        if (e == error.Pending) { // not at a point it can park yet: back in the rounds, asked again next turn
            h.core.adopt(s) catch {
                _ = h.drop(job, "out of memory");
            };
            return;
        }
        h.turns.refused += 1;
        h.turns.retry_ns = now + retry_ns;
        std.log.warn("preemption: a stream could not park ({s}): requests queue as before for {d} s", .{ @errorName(e), @divTrunc(retry_ns, std.time.ns_per_s) });
        h.core.adopt(s) catch {
            _ = h.drop(job, "out of memory");
        };
        return;
    };
    h.lock();
    job.swap = .{ .parked = true, .since = now, .from = job.swap.from };
    h.turns.parked += 1;
    h.turns.parks += 1;
    h.load.parked += 1;
    h.memory_lanes = null; // its lane freed: the next admission asks the backend for memory again
    ledger.release(h, job); // its bytes go back with its lane; it promises them again to come back
    const n = h.turns.parks;
    const parked = h.turns.parked;
    h.unlock();
    if (n <= logged) std.log.info("turns: request {d} parked after {d} tokens ({d} parked now){s}", .{ job.seq, job.stream.emitted().len, parked, tail(n) });
}

fn tail(n: u64) []const u8 {
    return if (n == logged) "; later ones are counted in requests_parked_total" else "";
}

/// Back from disk into a lane and the rounds; false when it stays parked (no room yet, its read not in).
fn unpark(h: *LaneHost, job: *Job) bool {
    const b = h.core.backend;
    if (ledger.priced(h)) { // its bytes first, as a queued request promises them when it is taken
        h.lock();
        const promised = ledger.promise(h, job);
        h.unlock();
        if (!promised) return false;
    }
    b.vtable.unpark.?(b.ptr, &job.stream) catch |e| switch (e) {
        error.LaneMemory, error.Pending => {
            if (e == error.Pending) {
                const now = std.Io.Clock.awake.now(h.io).toNanoseconds();
                if (!job.swap.waited) {
                    job.swap = .{ .parked = true, .since = job.swap.since, .from = job.swap.from, .waited = true, .waited_ns = now, .warned_ns = now };
                    std.log.info("turns: request {d} waits for its park record to be written and read before it comes back", .{job.seq});
                } else if (now - job.swap.warned_ns >= watchdog_ns) {
                    job.swap.warned_ns = now;
                    std.log.warn("turns: request {d} has waited {d} s for its park record, with a lane free for it", .{ job.seq, @divTrunc(now - job.swap.waited_ns, std.time.ns_per_s) });
                }
            }
            h.lock();
            ledger.release(h, job);
            h.unlock();
            return false;
        },
        else => {
            std.log.warn("preemption: a parked stream could not come back ({s}): its request fails", .{@errorName(e)});
            return h.drop(job, "the request's parked state could not be read back");
        },
    };
    h.core.adopt(&job.stream) catch return h.drop(job, "out of memory");
    const now = std.Io.Clock.awake.now(h.io).toNanoseconds();
    h.lock();
    job.swap = .{ .since = now, .from = job.stream.emitted().len };
    h.turns.parked -= 1;
    h.turns.unparks += 1;
    const n = h.turns.unparks;
    h.unlock();
    if (n <= logged) std.log.info("turns: request {d} came back at {d} tokens{s}", .{ job.seq, job.stream.emitted().len, if (n == logged) "; later returns are not logged" else "" });
    return true;
}

/// A job ending while parked leaves the count (finish, under the lock); its record went with its release.
pub fn ended(h: *LaneHost, job: *Job) void {
    if (!job.swap.parked) return;
    job.swap.parked = false;
    h.turns.parked -= 1;
}

test {
    _ = @import("lane_host_preempt_test.zig");
}
