//! TENSORFOLD_PREEMPT_TURN on Flash Next: a decoding stream's lane parked on the disk tier and opened again.
//!
//! Park, between rounds: the pending DeltaNet rows go into the states, the run's states are copied into a paged
//! snapshot on the device (the rows stay on the lane's pages), and the shared store's park record takes the snapshot
//! and holds the pages the stream's rows are on until the write-behind has copied them out. The lane and its run
//! close at once, after the stream drains.
//! Return: the record is read back (ahead, on the I/O thread, while the stream waits) into pages it holds, a lane
//! opens with its run, adopts those pages and takes the rest of its promise, the snapshot is restored into the run,
//! and the head's entries are set back. The head's own rows were on the pages and came back with them.
const std = @import("std");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const snap = @import("cuda_snap.zig");
const kv_prompts = @import("core").kv_prompts;

pub fn Park(comptime N: type) type {
    return struct {
        const Cuda = N.Cuda;

        fn of(ptr: *anyopaque) *Cuda {
            return @ptrCast(@alignCast(ptr));
        }

        fn store(self: *Cuda) !kv_prompts.Prompts {
            const pr = self.kv.prompts orelse return error.ParkNeedsSharedPages; // TF_KV_SHARE with the disk tier
            if (pr.vtable.park == null) return error.ParkNeedsSharedPages;
            return pr;
        }

        /// The stream's caches to the disk tier and its lane closed; an error leaves the lane as it was, and
        /// error.Pending asks again after another round (a window still open, a late row not landed).
        pub fn park(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const self = of(ptr);
            const pr = try store(self);
            const l = try self.lane(s);
            // ponytail: no ranks, images or own-cache lanes; each needs its own record layout first
            if (self.ranks != null or l.from != .pool or l.seq.media != null) return error.CannotPark;
            if (l.filled != null) return error.Pending; // its prompt is still going in
            if (l.draft) |*d| if (d.open) return error.Pending;
            const at = l.seq.fed;
            if (at != s.cache_len or s.context.items.len != at + 1) return error.PositionMismatch;
            const pool = self.kv.pool.?;
            const n = (at + pool.layout.page_tokens - 1) / pool.layout.page_tokens;
            const ids = l.seq.paged.?.ids;
            if (ids.len < n) return error.PositionMismatch;
            try self.parked.ensureUnusedCapacity(self.gpa, 1);
            var head_len: usize = 0;
            if (l.draft) |*d| {
                try self.ops().flushLate(&l.seq, d); // pending DeltaNet rows into the states: the snapshot holds them
                head_len = @min(d.len - d.drafted, at); // its chain's entries are drafts, which a park drops
            }
            // the head's rows stay on the pages beside the model's; the snapshot takes the run's states alone, labelled
            // with the head's format as the disk tier's own states are (or the tier refuses it as not whole)
            _, const head_kv = @import("cuda_disk.zig").View(N).formats(self);
            const saved = try snap.saveParked(self.gpa, self.engine.driver, self.stream, &l.seq, head_kv);
            const serial = self.next_park;
            self.next_park += 1;
            const decoded = [_][2]u32{.{ @intCast(s.prompt_len), @intCast(at) }};
            try pr.vtable.park.?(pr.ctx, .{ .serial = serial, .tokens = s.context.items[0 .. at + 1], .spans = if (at > s.prompt_len) &decoded else &.{}, .at = @intCast(at), .saved = saved, .pages = ids[0..n] });
            const prev = l.record;
            var gone = self.lanes.fetchRemove(s).?.value;
            N.dropLane(self, &gone); // drained, its run and lease back; the record holds the pages until copied out
            self.parked.putAssumeCapacity(s, .{ .serial = serial, .prev = prev, .head_len = head_len });
        }

        /// The parked stream in a lane again, its caches as they left; error.Pending: its record is not read yet,
        /// error.LaneMemory: no lane, run or pages now. Either leaves it parked.
        pub fn unpark(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const self = of(ptr);
            const pr = try store(self);
            const p = self.parked.get(s) orelse return error.UnknownStream;
            const state = try pr.vtable.unpark.?(pr.ctx, p.serial);
            const pool = self.kv.pool.?;
            var adopt = state.pages;
            defer pool.pool.gpa.free(state.pages);
            errdefer for (adopt) |id| pool.pool.release(id);
            const kept: *snap.Snap = @ptrCast(@alignCast(state.saved));
            defer snap.drop(self.gpa, self.stream, kept);
            const drafting = self.head != null and s.drafts;
            const cap = @min(s.prompt_len + s.max_new + (if (drafting) mtp.bufferRows() else 0), prompt.max_tokens);
            if (kept.at != s.cache_len or kept.at > cap) return error.KeptStateMismatch;
            const gop = try self.lanes.getOrPut(self.gpa, s);
            if (gop.found_existing) return error.StreamNotParked;
            gop.value_ptr.* = .{ .seq = pool.openRun(cap) catch |err| {
                self.lanes.removeByPtr(gop.key_ptr);
                return err;
            }, .from = .pool, .filled = null };
            self.kv.opened(.pool);
            const l = gop.value_ptr;
            l.seq.untaught = s.untaught;
            l.seq.identity = s.identity;
            errdefer {
                N.dropLane(self, l);
                self.lanes.removeByPtr(gop.key_ptr);
            }
            if (drafting) {
                l.draft = try pool.draft(&l.seq, cap);
                l.draft.?.label = s.id;
            }
            const taken = adopt;
            adopt = &.{}; // cover holds them now, and gives them back itself on a failure
            try pool.cover(&l.seq, cap, taken);
            try snap.restore(self.stream, &l.seq, null, kept);
            if (l.draft) |*d| {
                d.reset();
                d.len = p.head_len;
            }
            if (p.prev) |old| pr.vtable.drop_park.?(pr.ctx, old);
            l.record = p.serial;
            _ = self.parked.remove(s);
        }

        /// Why a park cannot work in this load, in words; null: it can.
        pub fn problem(ptr: *anyopaque) ?[]const u8 {
            const self = of(ptr);
            if (self.ranks != null) return "two ranks: a parked lane's record holds one rank's caches only";
            const pr = store(self) catch return "TF_KV_SHARE is off: a park writes the shared prompt store's record";
            return if (pr.vtable.park_problem) |f| f(pr.ctx) else null;
        }

        /// Whether a park's pages are still held while it is copied out.
        pub fn busy(ptr: *anyopaque) bool {
            const pr = store(of(ptr)) catch return false;
            return if (pr.vtable.parking) |f| f(pr.ctx) else false;
        }

        /// The stream ended: the records it parked into, or came back from, go.
        pub fn released(self: *Cuda, s: *lanes.Stream) void {
            const parked = self.parked.fetchRemove(s);
            const lane = self.lanes.getPtr(s);
            const record = if (lane) |l| l.record else null;
            if (parked == null and record == null) return;
            const pr = store(self) catch return;
            if (parked) |kv| {
                pr.vtable.drop_park.?(pr.ctx, kv.value.serial);
                if (kv.value.prev) |old| pr.vtable.drop_park.?(pr.ctx, old);
            }
            if (record) |old| {
                pr.vtable.drop_park.?(pr.ctx, old);
                lane.?.record = null;
            }
        }
    };
}
