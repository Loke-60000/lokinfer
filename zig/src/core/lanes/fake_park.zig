//! The fake target's disk for parked streams (TENSORFOLD_PREEMPT_TURN): each row written once, read back alone.
const std = @import("std");
const Stream = @import("stream.zig").Stream;
const Fake = @import("fake.zig").Fake;

/// A stream's record on the fake disk: its rows, each written once, and whether it is parked now.
pub const Record = struct { rows: std.ArrayList(u32) = .empty, parked: bool = false };

/// The lane's rows past its record's go to disk (rows below never change), then the lane and its caches are freed.
pub fn park(ptr: *anyopaque, s: *Stream) anyerror!void {
    const x: *Fake = @ptrCast(@alignCast(ptr));
    if (x.fail_parks > 0) {
        x.fail_parks -= 1;
        return error.DiskFull;
    }
    const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
    if (l.history.items.len != s.cache_len) return error.PositionMismatch; // detached: every row but the pending token's
    const got = try x.records.getOrPut(x.gpa, s);
    if (!got.found_existing) got.value_ptr.* = .{};
    const r = got.value_ptr;
    const old = r.rows.items.len;
    if (old > l.history.items.len or !std.mem.eql(u32, r.rows.items, l.history.items[0..old])) return error.RowsChanged;
    try r.rows.appendSlice(x.gpa, l.history.items[old..]);
    x.park_rows += l.history.items.len - old;
    x.park_states += 1;
    x.busy_left = x.busy_parks;
    r.parked = true;
    var kv = x.lanes.fetchRemove(s).?;
    Fake.freeLane(x.gpa, &kv.value);
    if (x.reserve) |res| res.give(res.ctx, s);
}

pub fn parkProblem(ptr: *anyopaque) ?[]const u8 {
    const x: *Fake = @ptrCast(@alignCast(ptr));
    return x.park_problem;
}

pub fn parkBusy(ptr: *anyopaque) bool {
    const x: *Fake = @ptrCast(@alignCast(ptr));
    if (x.busy_left == 0) return false;
    x.busy_left -= 1;
    x.busy_asked += 1;
    return true;
}

/// A new lane whose rows are read back from the record alone (the parked lane's memory is gone).
pub fn unpark(ptr: *anyopaque, s: *Stream) anyerror!void {
    const x: *Fake = @ptrCast(@alignCast(ptr));
    if (x.pending_unparks > 0) {
        x.pending_unparks -= 1;
        return error.Pending;
    }
    const r = x.records.getPtr(s) orelse return error.UnknownStream;
    if (!r.parked) return error.UnknownStream;
    if (x.memory_lanes) |n| if (x.lanes.count() >= n) return error.LaneMemory;
    const got = try x.newLane(s);
    got.value_ptr.* = .{};
    try got.value_ptr.history.appendSlice(x.gpa, r.rows.items);
    x.unpark_rows += r.rows.items.len;
    r.parked = false;
}
