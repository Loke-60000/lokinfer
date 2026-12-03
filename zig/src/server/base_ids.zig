//! `id=base` model ids (TENSORFOLD_DECISION_IDS, TENSORFOLD_ULTRAFAST_IDS): each a model id of its own that reads
//! through its base, the served name, an alias or an identity.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const BaseIds = struct {
    ids: std.ArrayList([]const u8) = .empty,
    /// Each id's base identity, at the same index (0: the stock model).
    identities: std.ArrayList(u8) = .empty,

    /// The model ids before a list: its ids must be new, and its bases among them.
    pub const Known = struct {
        /// Every model id so far, the served name and the aliases first; the list's ids join it.
        models: *std.ArrayList([]const u8),
        /// How many of `models` are the served name and the aliases: the stock model's ids.
        plain: usize,
        /// The identities' ids, identity i + 1 at index i.
        identities: []const []const u8,
    };

    /// `spec`'s entries apart by commas or newlines; a malformed entry is printed under `setting` and refused.
    pub fn parse(b: *BaseIds, a: Allocator, setting: []const u8, spec: []const u8, known: Known) error{ OutOfMemory, InvalidBaseIds }!void {
        var it = std.mem.tokenizeAny(u8, spec, ",\n");
        while (it.next()) |raw| {
            const entry = std.mem.trim(u8, raw, " \t\r");
            if (entry.len == 0) continue;
            const eq = std.mem.indexOfScalar(u8, entry, '=') orelse return refuse("{s}: '{s}' is not id=base (base: --name, an --alias or an identity)", .{ setting, entry });
            const id = std.mem.trim(u8, entry[0..eq], " \t");
            const base = std.mem.trim(u8, entry[eq + 1 ..], " \t");
            if (id.len == 0 or base.len == 0) return refuse("{s}: '{s}' is not id=base (base: --name, an --alias or an identity)", .{ setting, entry });
            for (known.models.items) |seen| if (std.mem.eql(u8, seen, id)) return refuse("{s}: {s} is already a model id; give it an id of its own", .{ setting, id });
            const identity: u8 = for (known.identities, 1..) |ident, i| {
                if (std.mem.eql(u8, ident, base)) break @intCast(i);
            } else for (known.models.items[0..known.plain]) |plain| {
                if (std.mem.eql(u8, plain, base)) break 0;
            } else return refuse("{s}: {s}'s base {s} is not --name, an --alias or an identity", .{ setting, id, base });
            try known.models.append(a, id);
            try b.ids.append(a, id);
            try b.identities.append(a, identity);
        }
    }

    fn refuse(comptime format: []const u8, args: anytype) error{InvalidBaseIds} {
        if (!@import("builtin").is_test) std.debug.print("tensorfold: " ++ format ++ "\n", args);
        return error.InvalidBaseIds;
    }
};

test "base ids: each id new and its base the stock model or an identity; an id is never another list's base" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var models: std.ArrayList([]const u8) = .empty;
    try models.appendSlice(a, &.{ "qwen", "q", "qwen-skuld" });
    const known: BaseIds.Known = .{ .models = &models, .plain = 2, .identities = &.{"qwen-skuld"} };
    var fast: BaseIds = .{};
    try fast.parse(a, "TENSORFOLD_ULTRAFAST_IDS", " qwen-ultrafast = qwen ,\nqwen-skuld-ultrafast=qwen-skuld,", known);
    try std.testing.expectEqual(@as(usize, 2), fast.ids.items.len);
    try std.testing.expectEqualStrings("qwen-ultrafast", fast.ids.items[0]);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1 }, fast.identities.items);
    try std.testing.expectEqualStrings("qwen-skuld-ultrafast", models.items[models.items.len - 1]);
    var bad: BaseIds = .{};
    const refused = [_][]const u8{ "qwen-ultrafast=qwen", "x", "x=", "=q", "x=qwen-ultrafast", "x=nobody" };
    for (refused) |spec| try std.testing.expectError(error.InvalidBaseIds, bad.parse(a, "TENSORFOLD_ULTRAFAST_IDS", spec, known));
}
