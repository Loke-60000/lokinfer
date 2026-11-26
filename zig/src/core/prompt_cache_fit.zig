//! Budget admission for the ordinary endpoint and rewind marks.
const std = @import("std");
const Allocator = std.mem.Allocator;
const pc = @import("prompt_cache.zig");

/// TENSORFOLD_PROMPT_CACHE_PARTIAL=1, as the profile registry resolves it (exactly 1; unset, empty and 0 are off).
pub fn partialFromEnv() bool {
    return std.mem.eql(u8, @import("profile").get(.TENSORFOLD_PROMPT_CACHE_PARTIAL) orelse "", "1");
}

/// The marks the budget can hold (a new slice in `a`) for a pass from `from`. Refuse the rest before any pass or peer
/// copies them; when every mark is refused and `s.partial` is on, an unplanned family keeps the furthest state past
/// `from` the budget holds (it may evict every other state to make that room).
pub fn fitting(s: *pc.Store, a: Allocator, marks_: []const u32, from: u32) ![]const u32 {
    defer a.free(marks_);
    var out: std.ArrayList(u32) = .empty;
    var refused: ?u32 = null;
    var kept: u32 = from; // the furthest mark the budget holds, or where the pass starts
    var beside: u64 = 0; // the bytes of the marks kept: a pass's own states cannot evict each other
    for (marks_) |at| {
        if (s.hold) break; // memory pressure: the pass keeps nothing new, so none is planned
        const bytes = s.family.vtable.bytes(s.family.ptr, at);
        if (bytes <= s.budget) {
            try out.append(a, at);
            kept = @max(kept, at);
            beside += bytes;
        } else {
            s.counts.refused += 1;
            refused = @min(refused orelse at, at);
            pc.note("kept nothing at {d} tokens: {d} MiB passes the {d} MiB budget{s}", .{ at, bytes >> 20, s.budget >> 20, s.over });
        }
    }
    // states grow with their row, so every mark from `refused` on passes the budget and every kept one lies before it
    if (s.partial and !s.rules.planned) if (refused) |at| if (furthest(s, kept, at, s.budget -| beside)) |near| {
        try out.append(a, near);
        pc.note("kept {d} of {d} tokens instead: the furthest state past {d} the budget holds", .{ near, at, kept });
    };
    return out.toOwnedSlice(a);
}

/// The mark a guarded reservation makes room for: `endpoint`, or with `s.partial` and an endpoint past the whole
/// budget, the furthest mark `fitting` kept in its place (none past `from`: the endpoint, which keeps nothing).
pub fn primary(s: *const pc.Store, marks_: []const u32, endpoint: u32, from: u32) u32 {
    if (!s.partial or marks_.len == 0 or s.family.vtable.bytes(s.family.ptr, endpoint) <= s.budget) return endpoint;
    const last = std.mem.max(u32, marks_);
    return if (last > from and last < endpoint) last else endpoint;
}

/// The furthest row past `from` and before `at` whose state `room` bytes hold, on a disk block's edge when one is
/// past `from` (consecutive turns then share whole blocks); null when even `from + 1` passes `room`.
fn furthest(s: *const pc.Store, from: u32, at: u32, room: u64) ?u32 {
    const fits = struct {
        fn f(st: *const pc.Store, n: u32, bytes: u64) bool {
            return st.family.vtable.bytes(st.family.ptr, n) <= bytes;
        }
    }.f;
    if (at <= from + 1 or !fits(s, from + 1, room)) return null;
    var lo = from + 1; // fits
    var hi = at; // passes
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        if (fits(s, mid, room)) lo = mid else hi = mid;
    }
    const edge = lo - lo % @import("rows_store.zig").block_tokens;
    return if (edge > from) edge else lo;
}

/// Fitted marks that the budget holds together: the history's first, then the rewind, then the rest in order.
pub fn fittingRewind(s: *pc.Store, a: Allocator, marks_: []const u32, endpoint: u32, rewind: u32, endpoint_bytes: u64) ![]const u32 {
    defer a.free(marks_);
    var out: std.ArrayList(u32) = .empty;
    var used: u64 = 0;
    if (endpoint_bytes <= s.budget and endpoint_bytes > 0) {
        used = endpoint_bytes;
        if (std.mem.indexOfScalar(u32, marks_, endpoint) != null) try out.append(a, endpoint);
    }
    if (s.active_rewind_at == rewind and std.mem.indexOfScalar(u32, marks_, rewind) != null) try out.append(a, rewind);
    if (s.active_rewind_at == rewind) used += s.family.vtable.bytes(s.family.ptr, rewind);
    for (marks_) |at| {
        if (at == endpoint or at == rewind) continue;
        const bytes = s.family.vtable.bytes(s.family.ptr, at);
        if (bytes <= s.budget -| used) {
            try out.append(a, at);
            used += bytes;
        }
    }
    std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
    return out.toOwnedSlice(a);
}
