//! Prompt reuse as a radix tree over token pages: a request takes its longest match and resumes its deepest snapshot.

const std = @import("std");
const pc = @import("prompt_cache.zig");
const tree_mod = @import("prompt_radix_tree.zig");
const Allocator = std.mem.Allocator;

pub const Saved = tree_mod.Saved;
pub const Snapshots = tree_mod.Snapshots;
pub const Pages = tree_mod.Pages;
pub const Counts = tree_mod.Counts;
pub const Node = tree_mod.Node;
pub const Tree = tree_mod.Tree;

/// The rules of prompt_cache.zig, paged: `page` set; a planned store cuts and resumes only on `grid`, a multiple of it.
pub const Rules = pc.Rules;

/// What the tree may hold: pages, and snapshots.
pub const Limits = struct { pages: usize = 0, snaps: usize = 0 };

/// An owner's pages as the store holds them: `T` has retain, release, holders and available (kv_pool.Pool).
pub fn pagesOf(comptime T: type, owner: *T, bytes: u64) Pages {
    const V = struct {
        fn of(p: *anyopaque) *T {
            return @ptrCast(@alignCast(p));
        }
        fn retain(p: *anyopaque, id: u32) void {
            of(p).retain(id);
        }
        fn release(p: *anyopaque, id: u32) void {
            of(p).release(id);
        }
        fn holders(p: *anyopaque, id: u32) u32 {
            return of(p).holders(id);
        }
        fn available(p: *anyopaque) usize {
            return of(p).available();
        }
    };
    return .{ .ptr = owner, .bytes = bytes, .vtable = &.{ .retain = V.retain, .release = V.release, .holders = V.holders, .available = V.available } };
}

pub const Plan = pc.Plan;
pub const Spill = tree_mod.Spill;

/// TF_KV_SHARE's disk tier read back: a state reaching past `have` that pays to read, its rows in pages it holds.
pub const Recall = struct {
    ctx: *anyopaque,
    call: *const fn (ctx: *anyopaque, prompt: []const u32, have: u32) ?Recalled,
};

/// A state read from disk: the family's snapshot, `at`, and the pages holding its rows (one hold each, `gpa`'s slice).
pub const Recalled = struct { saved: Saved, at: u32, bytes: u64, pages: []u32 };
/// A paged store's `keep`: whether the mark holds a state, and how many leading pages the stream swaps for the store's.
pub const Kept = struct { held: bool, shared: usize };

/// A pass `begin` planned for `owner` (a lane): whether its conversation came back.
const Pass = struct { owner: ?*anyopaque = null, used: bool = false, returning: bool = false };

/// TENSORFOLD_ROWS_RETURNING=1, as the profile registry resolves it (exactly 1; unset, empty and 0 are off).
pub fn returningEnv() bool {
    return std.mem.eql(u8, @import("profile").get(.TENSORFOLD_ROWS_RETURNING) orelse "", "1");
}

pub const Store = struct {
    tree: Tree,
    rules: Rules,
    limits: Limits = .{},
    /// The tokens of recently planned shared cuts, hashed (at most SHARED_KEYS).
    shared_keys: std.ArrayList(u64) = .empty,
    /// The disk tier's reads, asked before a lookup settles for what RAM holds (null: none).
    recall: ?Recall = null,
    /// The disk tier those reads come from, which the host's read-ahead reads for queued requests too (null: none).
    disk: ?*pc.rows.Rows = null,
    /// The passes `begin` planned, by owner, and whether each continues a conversation that came back (`keep` marks
    /// the states it keeps so).
    passes: [32]Pass = @splat(.{}),
    next_pass: usize = 0,

    const SHARED_KEYS = 64;

    pub fn init(gpa: Allocator, family: Snapshots, pages: Pages, rules: Rules) !Store {
        if (rules.page == 0 or (rules.planned and (rules.grid == 0 or rules.grid % rules.page != 0))) return error.BadPromptRadixRules;
        return .{ .tree = try Tree.init(gpa, family, pages, rules.page, rules.lookahead), .rules = rules };
    }

    /// Where a pass may cut and resume: a page edge, or a planned store's grid.
    fn step(s: *const Store) u32 {
        return if (s.rules.planned) s.rules.grid else s.rules.page;
    }

    /// Tokens a resume leaves past its state: the lookahead it read, and at least one to prefill.
    fn past(s: *const Store) u32 {
        return @max(1, s.rules.lookahead);
    }

    pub fn deinit(s: *Store) void {
        s.shared_keys.deinit(s.tree.gpa);
        s.tree.deinit();
    }

    /// The tree may hold `limits` from now on: what passes them goes first.
    pub fn limit(s: *Store, limits: Limits) void {
        s.limits = limits;
        while (s.tree.snaps > limits.snaps) s.tree.evict(s.victim(&.{}, null) orelse break);
        while (s.tree.held_pages > limits.pages) if (!s.tree.evictLeaf()) break;
    }

    /// Whether anything can be kept.
    pub fn on(s: *const Store) bool {
        return s.limits.pages > 0 and s.limits.snaps > 0;
    }

    /// The deepest node whose state `prompt` resumes exactly: its tokens and lookahead a prefix, a token left.
    pub fn find(s: *const Store, prompt: []const u32) ?*Node {
        if (!s.on() or prompt.len < s.past() + 1) return null;
        return s.tree.deepest(prompt, (prompt.len - s.past()) / s.rules.page * s.rules.page, s.step());
    }

    /// Whether a state `kept`'s pass keeps at `at` would serve `prompt`: a cut it may resume, the same tokens through it
    /// and its lookahead, and a token of `prompt` left to prefill (the prefix wait's test, as the copy store's).
    pub fn wouldServe(s: *const Store, prompt: []const u32, kept: []const u32, at: u32) bool {
        const n = @as(usize, at) + s.rules.lookahead;
        if (at == 0 or at % s.step() != 0 or at + s.past() > prompt.len or n > kept.len) return false;
        return std.mem.eql(u32, prompt[0..n], kept[0..n]);
    }

    /// The disk state a lookup of `prompt` would read back past `have` (null: none): the longest it repeats, at a page
    /// edge, that reads faster than its tokens past `have` prefill when both rates are known.
    pub fn diskChoice(s: *const Store, prompt: []const u32, have_at: u32) ?usize {
        const r = s.disk orelse return null;
        var best: ?usize = null;
        for (r.states.items, 0..) |*st, i| {
            if (st.at <= have_at or st.at % s.rules.page != 0 or !r.matches(st, prompt, &.{}, &.{})) continue;
            if (best != null and st.at <= r.states.items[best.?].at) continue;
            if (r.prefill_rate > 0 and r.read_rate > 0 and @as(f64, @floatFromInt(st.own +| st.rows)) / r.read_rate >= @as(f64, @floatFromInt(st.at - have_at)) / r.prefill_rate) continue;
            best = i;
        }
        return best;
    }

    /// The position a lookup of `prompt` would resume at now (0: none).
    pub fn have(s: *const Store, prompt: []const u32) u32 {
        return if (s.find(prompt)) |n| n.end else 0;
    }

    /// The marks `begin` would plan for `prompt` now (a new slice in `a`), with no restore, count or eviction: what the
    /// host's prefix wait expects a fill to keep before the backend's own pass begins.
    pub fn plannedMarks(s: *const Store, a: Allocator, prompt: []const u32, history_len: u32, shared: []const u32) ![]const u32 {
        if (!s.on()) return a.alloc(u32, 0);
        const found = s.find(prompt);
        const all = try s.marks(a, prompt, if (found) |n| n.end else 0, history_len, shared, if (found) |n| n.entry.?.last else &.{});
        var n: usize = 0;
        for (all) |m| if (m / s.rules.page <= s.limits.pages) { // as `fitting` keeps them
            @constCast(all)[n] = m;
            n += 1;
        };
        return a.realloc(@constCast(all), n);
    }

    /// Restores the longest state `prompt` resumes into `owner`, its pages into `adopt` (held once more); plans marks.
    pub fn begin(s: *Store, a: Allocator, prompt: []const u32, history_len: u32, shared: []const u32, owner: ?*anyopaque, adopt: *std.ArrayList(u32)) !Plan {
        if (!s.on()) return .{ .marks = try a.alloc(u32, 0) };
        const found = s.fromDisk(prompt, s.find(prompt));
        if (found == null) s.tree.counts.misses += 1;
        const resume_at: u32 = if (found) |n| n.end else 0;
        s.notePass(owner, found != null or s.tree.gone.matches(prompt));
        const planned = try s.marks(a, prompt, resume_at, history_len, shared, if (found) |n| n.entry.?.last else &.{});
        const marks_ = try s.fitting(a, planned);
        errdefer a.free(marks_);
        for (shared) |w| { // the shared cuts this pass keeps: their states serve other conversations too
            const cut = w - w % s.step();
            if (std.mem.indexOfScalar(u32, marks_, cut) != null) s.noteShared(prompt[0 .. cut + s.rules.lookahead]);
        }
        s.reserve(prompt, found, marks_);
        var from: u32 = 0;
        if (found) |n| {
            const family = s.tree.family;
            const ok = if (family.vtable.restore(family.ptr, owner, n.entry.?.saved)) |_| true else |err| blk: {
                note("restoring {d} tokens failed ({s}); prefilling from the start", .{ n.end, @errorName(err) });
                break :blk false;
            };
            if (ok) {
                try s.tree.take(n, adopt);
                from = n.end;
            }
            s.resumed(n, prompt, ok);
        }
        return .{ .from = from, .marks = marks_ };
    }

    /// The disk tier's state for `prompt` past `ram`, made a node of the tree; else `ram`.
    fn fromDisk(s: *Store, prompt: []const u32, ram: ?*Node) ?*Node {
        const r = s.recall orelse return ram;
        const got = r.call(r.ctx, prompt, if (ram) |n| n.end else 0) orelse return ram;
        const t = &s.tree;
        defer {
            for (got.pages) |id| t.pages.vtable.release(t.pages.ptr, id); // the tree holds what it took
            t.gpa.free(got.pages);
        }
        const n = s.held(prompt, got) catch |err| {
            t.family.vtable.drop(t.family.ptr, got.saved);
            note("keeping {d} tokens read from disk failed ({s}); prefilling them", .{ got.at, @errorName(err) });
            return ram;
        };
        return n;
    }

    /// `got` put in the tree as `prompt`'s state at `got.at`: its pages where the tree holds none, a room made first.
    fn held(s: *Store, prompt: []const u32, got: Recalled) !*Node {
        const t = &s.tree;
        while (t.snaps + 1 > s.limits.snaps) t.evict(s.victim(prompt, null) orelse return error.NoRoom);
        const path = try t.gpa.alloc(u32, got.pages.len);
        defer t.gpa.free(path);
        const last = try t.gpa.dupe(u32, prompt);
        errdefer t.gpa.free(last);
        const n = try t.insert(prompt[0 .. got.at + s.rules.lookahead], got.pages, path);
        if (n.entry != null) return error.KeptAlready;
        n.entry = .{ .saved = got.saved, .bytes = got.bytes, .born = @intCast(prompt.len), .used = t.clock, .last = last, .shared = false };
        t.snaps += 1;
        return n;
    }

    /// A restored state: it is now the prompt's (a failed restore drops it).
    pub fn resumed(s: *Store, n: *Node, prompt: []const u32, ok: bool) void {
        if (!ok) {
            s.tree.counts.failed += 1;
            return s.tree.evict(n);
        }
        const e = &n.entry.?;
        s.tree.clock += 1;
        e.used = s.tree.clock;
        e.hit = true;
        e.branched = e.branched or superseded(n, e.born); // a turn several continuations share (re-sent, edited, forked)
        s.tree.counts.hits += 1;
        const last = s.tree.gpa.dupe(u32, prompt) catch return;
        s.tree.gpa.free(e.last);
        e.last = last;
    }

    /// Room for every state the pass keeps, made before it: the snapshots and the new pages of its last mark.
    fn reserve(s: *Store, prompt: []const u32, from: ?*Node, marks_: []const u32) void {
        if (marks_.len == 0) return;
        const last = marks_[marks_.len - 1];
        while (true) {
            const new = last / s.rules.page - s.tree.have(prompt[0 .. last + s.rules.lookahead]);
            if (s.tree.held_pages + new <= s.limits.pages and s.tree.snaps + marks_.len <= s.limits.snaps) return;
            s.tree.evict(s.victim(prompt, from) orelse return);
        }
    }

    /// A kept state a peer could not resume goes, so later prompts do not ask for it again.
    pub fn forget(s: *Store, prompt: []const u32, at: u32) void {
        const n = s.find(prompt[0..@min(prompt.len, at + s.past())]) orelse return;
        if (n.end != at) return;
        s.tree.counts.failed += 1;
        s.tree.evict(n);
    }

    fn sharedKey(tokens: []const u32) u64 {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(tokens));
    }

    fn noteShared(s: *Store, tokens: []const u32) void {
        const k = sharedKey(tokens);
        if (std.mem.indexOfScalar(u64, s.shared_keys.items, k) != null) return;
        if (s.shared_keys.items.len == SHARED_KEYS) _ = s.shared_keys.orderedRemove(0);
        s.shared_keys.append(s.tree.gpa, k) catch {};
    }

    /// The marks whose state the limits can hold (a new slice in `a`); the rest are refused now.
    fn fitting(s: *Store, a: Allocator, marks_: []const u32) ![]const u32 {
        defer a.free(marks_);
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        for (marks_) |m| {
            if (m / s.rules.page <= s.limits.pages and s.limits.snaps > 0) try out.append(a, m) else {
                s.tree.counts.refused += 1;
                note("kept nothing at {d} tokens: {d} pages pass the limit of {d}", .{ m, m / s.rules.page, s.limits.pages });
            }
        }
        return out.toOwnedSlice(a);
    }

    /// Where a pass from `from` keeps states: the history, then min_gap apart the stable prefix, blocks, last page.
    pub fn marks(s: *const Store, a: Allocator, prompt: []const u32, from: u32, history_len: u32, shared: []const u32, previous: []const u32) ![]const u32 {
        if (prompt.len < s.rules.min_prompt or prompt.len < 2) return a.alloc(u32, 0);
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        var want: std.ArrayList(u32) = .empty;
        defer want.deinit(a);
        try want.append(a, history_len);
        if (previous.len > 0) {
            const stable: u32 = @intCast(std.mem.indexOfDiff(u32, previous, prompt) orelse @min(previous.len, prompt.len));
            if (stable > 0 and stable < history_len and stable >= history_len / 2) try want.append(a, stable);
        }
        try want.appendSlice(a, shared);
        if (s.rules.tail and prompt.len > s.past()) try want.append(a, @intCast(prompt.len - s.past()));
        for (want.items, 0..) |w, k| {
            const m = w - w % s.step();
            if (m <= from or m >= prompt.len or m + s.rules.lookahead > prompt.len) continue;
            if (k > 0) { // the history's mark always; the others only away from it, each other and the resume point
                if (m - from < s.rules.min_gap) continue;
                const near = for (out.items) |o| {
                    if (@max(o, m) - @min(o, m) < s.rules.min_gap) break true;
                } else false;
                if (near) continue;
            }
            if (std.mem.indexOfScalar(u32, out.items, m) == null) try out.append(a, m);
        }
        std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
        return out.toOwnedSlice(a);
    }

    /// At `at` the tree takes the pages of `mine` it lacks and the snapshot, evicting to fit; `path` gets its pages.
    pub fn keep(s: *Store, prompt: []const u32, at: u32, owner: ?*anyopaque, mine: []const u32, path: []u32) Kept {
        const t = &s.tree;
        if (!s.on() or at == 0 or at % s.step() != 0 or at + s.rules.lookahead > prompt.len or mine.len != at / s.rules.page or path.len != mine.len) return .{ .held = false, .shared = 0 };
        t.clock += 1;
        const tokens = prompt[0 .. at + s.rules.lookahead]; // a page past which the lookahead differs is another page
        const flagged = std.mem.indexOfScalar(u64, s.shared_keys.items, sharedKey(tokens)) != null;
        while (true) {
            var last: ?*Node = null;
            const got = t.heldPrefix(tokens, mine.len, path, &last);
            if (got == mine.len and last != null and last.?.end == at and last.?.entry != null) {
                const e = &last.?.entry.?;
                e.used = t.clock; // the same state again: no copy
                e.shared = e.shared or flagged;
                e.returning = e.returning or s.returning(owner);
                t.touch(last.?);
                return .{ .held = true, .shared = mine.len };
            }
            if (t.held_pages + (mine.len - got) <= s.limits.pages and t.snaps + 1 <= s.limits.snaps) break;
            const v = s.victim(prompt, null) orelse {
                t.counts.refused += 1;
                note("kept nothing at {d} tokens: no room", .{at});
                return .{ .held = false, .shared = got };
            };
            t.evict(v);
        }
        const node = t.insert(tokens, mine, path) catch |err| return s.fail(at, err, 0);
        const family = t.family;
        const saved = family.vtable.save(family.ptr, owner, at) catch |err| return s.fail(at, err, mine.len);
        const last = t.gpa.dupe(u32, prompt) catch {
            family.vtable.drop(family.ptr, saved);
            return s.fail(at, error.OutOfMemory, mine.len);
        };
        node.entry = .{ .saved = saved, .bytes = family.vtable.bytes(family.ptr, at), .born = @intCast(prompt.len), .used = t.clock, .last = last, .shared = flagged, .returning = s.returning(owner) };
        t.snaps += 1;
        t.counts.kept += 1;
        return .{ .held = true, .shared = mine.len };
    }

    fn notePass(s: *Store, owner: ?*anyopaque, came_back: bool) void {
        const slot = for (&s.passes) |*p| {
            if (p.owner == owner and p.used) break p;
        } else blk: {
            const p = &s.passes[s.next_pass];
            s.next_pass = (s.next_pass + 1) % s.passes.len;
            break :blk p;
        };
        slot.* = .{ .owner = owner, .used = true, .returning = came_back };
    }

    fn returning(s: *const Store, owner: ?*anyopaque) bool {
        for (s.passes) |p| if (p.used and p.owner == owner) return p.returning;
        return false;
    }

    fn fail(s: *Store, at: u32, err: anyerror, shared: usize) Kept {
        s.tree.counts.failed += 1;
        note("keeping {d} tokens failed ({s}); a later turn prefills them", .{ at, @errorName(err) });
        return .{ .held = false, .shared = shared };
    }

    /// Whether `a` is a less valuable entry than `b`: one never resumed before one that was, then the older.
    fn worse(a: *const Node, b: *const Node) bool {
        const x = a.entry.?;
        const y = b.entry.?;
        if (x.hit != y.hit) return !x.hit;
        return x.used < y.used;
    }

    /// Whether `prompt` repeats every token `n` holds: up to its end, and its lookahead.
    fn extends(n: *const Node, prompt: []const u32) bool {
        const parent = n.parent orelse return true;
        return prompt.len >= parent.end + n.tokens.len and std.mem.eql(u32, n.tokens, prompt[parent.end..][0..n.tokens.len]) and extends(parent, prompt);
    }

    /// Whether a later prompt kept a state below `n`.
    fn superseded(n: *const Node, born: u32) bool {
        for (n.kids.items) |k| {
            if ((k.entry != null and k.entry.?.born > born) or superseded(k, born)) return true;
        }
        return false;
    }

    fn pick(n: *Node, prompt: []const u32, skip: ?*Node, moved: *?*Node, oldest: *?*Node) void {
        if (n.entry) |e| if (n != skip) {
            // a state its conversation moved past goes first; a shared cut or a branch point only as the least valuable
            const gone = !e.shared and !e.branched and ((prompt.len > e.born and prompt.len > n.end and extends(n, prompt)) or superseded(n, e.born));
            if (gone and (moved.* == null or e.used < moved.*.?.entry.?.used)) moved.* = n;
            if (oldest.* == null or worse(n, oldest.*.?)) oldest.* = n;
        };
        for (n.kids.items) |k| pick(k, prompt, skip, moved, oldest);
    }

    /// The entry to free first, never `skip`: one a later prompt extends (no branch point), oldest first; else worst.
    fn victim(s: *const Store, prompt: []const u32, skip: ?*Node) ?*Node {
        var moved: ?*Node = null;
        var oldest: ?*Node = null;
        pick(s.tree.root, prompt, skip, &moved, &oldest);
        return moved orelse oldest;
    }

    /// Evicts until `want` pool pages are free and not promised; false when the tree cannot give that many.
    pub fn reclaim(s: *Store, want: usize) bool {
        const pages = s.tree.pages;
        while (pages.vtable.available(pages.ptr) < want) if (!s.tree.evictLeaf()) return false;
        return true;
    }

    /// One log line after a prompt pass: where it resumed, how many states it kept, and what the tree holds.
    pub fn report(s: *const Store, prompt: usize, from: u32, kept: u64) void {
        if (@import("builtin").is_test) return;
        const t = &s.tree;
        std.log.info("prompt cache: {d} tokens, resumed at {d}, kept {d}; {d} states and {d} pages ({d} MiB) of {d} states and {d} pages (hits {d}, misses {d}, evicted {d}, refused {d}, failed {d})", .{ prompt, from, kept, t.snaps, t.held_pages, t.held() >> 20, s.limits.snaps, s.limits.pages, t.counts.hits, t.counts.misses, t.counts.evicted, t.counts.refused, t.counts.failed });
    }
};

/// A line on the engine's log; tests stay quiet.
fn note(comptime fmt: []const u8, args: anytype) void {
    if (@import("builtin").is_test) return;
    std.log.warn("prompt cache: " ++ fmt, args);
}

test {
    _ = @import("prompt_radix_test.zig");
}
