//! TF_KV_SHARE=n: a CUDA family on the core pool keeps prompts as its pool's pages in one prompt_radix store.
const std = @import("std");
const api = @import("engine_api");
const core = @import("core");
const snaps = @import("cuda_snaps.zig");
const radix = api.prompt_radix;
const kv = core.kv_pool;
const hooks = core.kv_prompts;
const pc = api.prompt_cache;
const rows = pc.rows;
const Allocator = std.mem.Allocator;

/// Whether the family keeps prompts this way: it declares the hooks, its streams are on pages and TF_KV_SHARE is set.
pub fn wanted(comptime F: type, loaded: anytype) !bool {
    return could(F, loaded) and try hooks.sharing() > 0;
}

/// Whether TF_KV_SHARE would keep the family's prompts this way: it declares the hooks and its streams are on pages.
pub fn could(comptime F: type, loaded: anytype) bool {
    if (comptime !@hasDecl(F, "share_attach")) return false;
    return loaded.layout != null;
}

/// What the unpaged store's note on a state past its whole budget adds: the setting, where `could` holds.
pub fn hint(comptime F: type, loaded: anytype) []const u8 {
    return if (could(F, loaded)) "; TF_KV_SHARE=n keeps a prompt's rows as the pool's pages instead of copying them" else "";
}

/// The store over the family's pool: its pages in the tree, the rest of a state from the family's `snap_*` decls.
pub const Adapter = struct {
    gpa: Allocator,
    pool: *kv.Pool,
    store: radix.Store,
    detach: *const fn (*anyopaque) void,
    target: *anyopaque,
    disk: ?*rows.Rows = null, // --spill-gib: states the tree evicts, written first and read back (attachDisk)

    /// The family's store, its pool's reclaim evicting the tree's idle pages; null: the family has no pool.
    pub fn open(comptime F: type, gpa: Allocator, target: anytype, page_tokens: u32, snap_limit: usize) !?*Adapter {
        const pool = F.share_pool(target) orelse return null;
        const x = try gpa.create(Adapter);
        errdefer gpa.destroy(x);
        var rules = snaps.cacheRules(F);
        rules.page = page_tokens;
        if (comptime @hasDecl(F, "share_grid")) {
            rules.planned = true;
            rules.grid = F.share_grid;
        }
        rules.min_gap = 256;
        rules.tail = true;
        if (comptime @hasDecl(F, "share_below_page")) rules.below_page = F.share_below_page;
        const copies: radix.Snapshots = .{ .ptr = target, .vtable = &snaps.Snaps(F, null).vtable };
        x.* = .{ .gpa = gpa, .pool = pool, .store = try radix.Store.init(gpa, copies, radix.pagesOf(kv.Pool, pool, pool.page_bytes), rules), .detach = Detach(F).call, .target = target };
        errdefer x.store.deinit();
        x.store.limit(.{ .pages = pool.total(), .snaps = snap_limit });
        try pool.joinReclaim(.{ .ctx = x, .call = reclaim, .frees = frees }); // a promise or a hold evicts the tree's idle pages first
        F.share_attach(target, .{ .ctx = x, .vtable = &vtable });
        return x;
    }

    fn Detach(comptime F: type) type {
        return struct {
            fn call(target: *anyopaque) void {
                F.share_attach(target, null);
            }
        };
    }

    /// The family stops calling, the pool's reclaim goes, the tree drops its states and releases its pages; with a
    /// disk, every state is written first, so a restart reads them back.
    pub fn close(x: *Adapter) void {
        x.detach(x.target);
        x.pool.leaveReclaim(x);
        if (x.disk) |r| {
            const deadline = rows.write.nowNs() + 30 * std.time.ns_per_s;
            rows.behind.drain(r, deadline); // what is written behind first; the tree's states then, now
            rows.behind.close(r);
            if (r.spill != .off) x.store.tree.spillAll();
            rows.write.stop(r, deadline);
        }
        x.store.deinit();
        if (x.disk) |r| r.deinit();
        x.gpa.destroy(x);
    }

    /// --spill-gib with TF_KV_SHARE: the disk tier under `o` in the family's paged image (F.share_disk), each state
    /// the tree evicts written before its pages go, and a lookup reaching past what RAM holds read back.
    pub fn attachDisk(x: *Adapter, comptime F: type, o: rows.Options, prefill_rate: f64) !void {
        const r = try rows.Rows.open(x.gpa, .{ .ptr = x.target, .vtable = &F.share_disk.vtable }, o);
        errdefer r.deinit();
        if (rows.behind.fromEnv()) try rows.behind.open(r); // TENSORFOLD_ROWS_ASYNC=1
        r.prefill_rate = prefill_rate;
        x.disk = r;
        x.store.disk = r;
        x.store.tree.spill = .{ .ctx = x, .call = spill };
        x.store.recall = .{ .ctx = x, .call = recall };
    }

    /// A state leaving the tree written to disk, its rows read from the pages it still holds: now, or (written behind,
    /// TENSORFOLD_ROWS_ASYNC=1) between rounds while the pages and the snapshot stay held for it. True: taken.
    fn spill(ctx: *anyopaque, tokens: []const u32, at: u32, saved: pc.Saved, pages: []const u32, leaving: bool) bool {
        const x = of(ctx);
        const r = x.disk orelse return false;
        if (leaving and r.behind != null) if (Held.make(x, tokens, at, saved, pages)) |b| {
            rows.behind.hand(r, .{ .entry = &b.entry, .release = .{ .ctx = x, .call = Held.release }, .pages = b.state.pages });
            return true;
        };
        var state: hooks.PagedState = .{ .saved = saved, .pages = @constCast(pages) };
        var e: pc.Entry = .{ .tokens = @constCast(tokens), .at = at, .saved = &state, .bytes = 0, .born = at, .used = 0, .last = &.{} };
        rows.write.queued(r, &e, &.{});
        rows.write.evicted(r, &e); // written (or staged) before it returns: the pages may go
        rows.write.dropped(r, &e);
        return false;
    }

    /// An evicted state written behind: its tokens, page ids, page holds and snapshot, kept until copied out.
    const Held = struct {
        entry: pc.Entry,
        state: hooks.PagedState,

        fn make(x: *Adapter, tokens: []const u32, at: u32, saved: pc.Saved, pages: []const u32) ?*Held {
            const b = x.gpa.create(Held) catch return null;
            const own = x.gpa.dupe(u32, tokens) catch {
                x.gpa.destroy(b);
                return null;
            };
            const ids = x.gpa.dupe(u32, pages) catch {
                x.gpa.free(own);
                x.gpa.destroy(b);
                return null;
            };
            for (ids) |id| x.pool.retain(id); // not free, nor anyone's to evict, until it is copied out
            b.* = .{ .state = .{ .saved = saved, .pages = ids }, .entry = .{ .tokens = own, .at = at, .saved = undefined, .bytes = 0, .born = at, .used = 0, .last = &.{} } };
            b.entry.saved = &b.state;
            return b;
        }

        /// Every byte copied out (or the write given up): its pages and its snapshot go back.
        fn release(ctx: *anyopaque, e: *pc.Entry) void {
            const x = of(ctx);
            const b: *Held = @fieldParentPtr("entry", e);
            for (b.state.pages) |id| x.pool.release(id);
            x.store.tree.family.vtable.drop(x.store.tree.family.ptr, b.state.saved);
            x.gpa.free(b.state.pages);
            x.gpa.free(b.entry.tokens);
            x.gpa.free(b.entry.decode_spans);
            x.gpa.destroy(b);
        }
    };

    /// The disk state the store chooses for `prompt` past `have` (diskChoice), read into pages made free first (so
    /// holding them evicts nothing mid-read), from the host's read-ahead when it read it; null: none, or it failed.
    fn recall(ctx: *anyopaque, prompt: []const u32, have: u32) ?radix.Recalled {
        const x = of(ctx);
        const r = x.disk orelse return null;
        rows.write.reap(r);
        _ = rows.behind.settle(r, prompt); // a state it would read back, still being written: written first
        const best = x.store.diskChoice(.of(prompt), have) orelse return null;
        const name = r.states.items[best].name;
        const at = r.states.items[best].at;
        rows.behind.copyOut(r); // pages a state written behind still holds come back first, so the read has room
        if (!x.store.reclaim(at / x.store.rules.page)) return null;
        const i = r.find(name) orelse return null; // the room it made spilled past the disk's cap and took it
        if (!@import("builtin").is_test) std.log.info("prompt cache: reading {d} tokens back from disk", .{at}); // a stall shows here
        const saved = rows.read.read(r, i) catch |err| {
            if (!@import("builtin").is_test) std.log.warn("prompt cache: disk restore of {d} tokens failed ({s}); prefilling them", .{ at, @errorName(err) });
            return null;
        };
        const w: *hooks.PagedState = @ptrCast(@alignCast(saved));
        const pages = x.gpa.dupe(u32, w.pages) catch {
            r.family.vtable.drop(r.family.ptr, saved);
            return null;
        };
        x.pool.gpa.free(w.pages); // the holds are the tree's to take now; the family made `w` from the pool's gpa
        const inner = w.saved;
        x.pool.gpa.destroy(w);
        return .{ .saved = inner, .at = at, .bytes = x.store.tree.family.vtable.bytes(x.store.tree.family.ptr, at), .pages = pages };
    }

    fn of(ctx: *anyopaque) *Adapter {
        return @ptrCast(@alignCast(ctx));
    }

    fn reclaim(ctx: *anyopaque, want: usize) bool {
        return of(ctx).store.reclaim(want);
    }

    fn frees(ctx: *anyopaque, out: []bool) void {
        of(ctx).store.frees(out);
    }

    fn begin(ctx: *anyopaque, q: hooks.Query, history_len: u32, shared: []const u32, owner: *anyopaque, adopt: *std.ArrayList(u32)) anyerror!hooks.Plan {
        const x = of(ctx);
        const ids = try identities(x.gpa, q.images);
        defer x.gpa.free(ids);
        const p = try x.store.begin(x.gpa, query(q, ids), history_len, shared, owner, adopt);
        return .{ .from = p.from, .marks = p.marks };
    }

    fn keep(ctx: *anyopaque, q: hooks.Query, at: u32, owner: *anyopaque, mine: []const u32, path: []u32) usize {
        const x = of(ctx);
        const ids = identities(x.gpa, q.images) catch return 0; // nothing kept: a later turn prefills it
        defer x.gpa.free(ids);
        return x.store.keep(query(q, ids), at, owner, mine, path).shared;
    }

    /// The family's query as the store takes it, its images as `ids`.
    fn query(q: hooks.Query, ids: []const radix.Identity) radix.Query {
        return .{ .key = q.key, .prompt_len = q.prompt_len, .images = ids, .frame = q.frame, .namespace = q.namespace, .starts = q.starts, .prefilled = q.prefilled };
    }

    /// The images' identities in the store's type (none allocated for text).
    fn identities(gpa: Allocator, images: []const hooks.Image) ![]radix.Identity {
        const out = try gpa.alloc(radix.Identity, images.len);
        for (images, out) |i, *o| o.* = .{ .at = i.at, .tokens = i.tokens, .gh = i.gh, .gw = i.gw, .hash = i.hash };
        return out;
    }

    /// TENSORFOLD_PREEMPT_TURN park record, written behind (needs a disk tier and TENSORFOLD_ROWS_ASYNC=1).
    fn park(ctx: *anyopaque, p: hooks.Prompts.Park) anyerror!void {
        const x = of(ctx);
        const drop = x.store.tree.family.vtable.drop;
        const r = x.disk orelse {
            drop(x.store.tree.family.ptr, p.saved);
            return error.NoDiskTier;
        };
        if (r.behind == null) {
            drop(x.store.tree.family.ptr, p.saved);
            return error.RowsSync;
        }
        // NotWhole is refused while the stream still holds its lane, so it keeps running instead of parking for nothing
        if (r.img.whole) |whole| {
            var state: hooks.PagedState = .{ .saved = p.saved, .pages = @constCast(p.pages) };
            if (!whole(r.family.ptr, &state)) {
                drop(x.store.tree.family.ptr, p.saved);
                return error.NotWhole;
            }
        }
        const b = Held.make(x, p.tokens, p.at, p.saved, p.pages) orelse {
            drop(x.store.tree.family.ptr, p.saved);
            return error.OutOfMemory;
        };
        b.entry.decode_spans = x.gpa.dupe([2]u32, p.spans) catch |err| {
            Held.release(x, &b.entry);
            return err;
        };
        // its pages count as coming back once copied out, as an evicted state's do (the writer's one count of them)
        rows.park.hand(r, p.serial, .{ .entry = &b.entry, .release = .{ .ctx = x, .call = Held.release }, .pages = b.state.pages }) catch |err| {
            Held.release(x, &b.entry);
            return err;
        };
    }

    fn unpark(ctx: *anyopaque, serial: u64) anyerror!hooks.PagedState {
        const x = of(ctx);
        const r = x.disk orelse return error.NoDiskTier;
        if (rows.park.reading(r, serial)) return error.Pending; // its read ahead is still going
        if (rows.park.phase(r, serial) == .ready and rows.park.readAhead(r, serial)) return error.Pending; // asked now
        const saved = rows.park.read(r, serial) catch |err| return if (err == error.NoCachePages) error.LaneMemory else err;
        const w: *hooks.PagedState = @ptrCast(@alignCast(saved));
        defer x.pool.gpa.destroy(w);
        return w.*;
    }

    fn dropPark(ctx: *anyopaque, serial: u64) void {
        const r = of(ctx).disk orelse return;
        rows.park.drop(r, serial);
    }

    fn parkProblem(ctx: *anyopaque) ?[]const u8 {
        const r = of(ctx).disk orelse return "no disk tier (--spill-gib or --learn-conversations)";
        if (r.behind == null) return "the disk tier writes synchronously (set TENSORFOLD_ROWS_ASYNC=1)";
        if (r.park_daily == 0) return "TENSORFOLD_PREEMPT_DAILY_GIB is 0";
        return null;
    }

    fn parking(ctx: *anyopaque) bool {
        const r = of(ctx).disk orelse return false;
        return if (r.behind) |b| b.holds() else false;
    }

    fn report(ctx: *anyopaque, prompt: usize, from: u32, kept: u64) void {
        of(ctx).store.report(prompt, from, kept);
    }

    fn free(ctx: *anyopaque, marks: []const u32) void {
        of(ctx).gpa.free(marks);
    }

    const vtable: hooks.Prompts.VTable = .{ .begin = begin, .keep = keep, .report = report, .free = free, .park = park, .unpark = unpark, .drop_park = dropPark, .parking = parking, .park_problem = parkProblem };
};

test {
    _ = @import("cuda_prompt_pages_test.zig");
}
