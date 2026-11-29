//! TENSORFOLD_ROWS_RETURNING=1: the disk tier writes only the states of conversations that came back. The page store
//! (prompt_radix) and the copy store (prompt_cache) both remember the states they let go unwritten here, so a later
//! prompt that begins like one is that conversation coming back.
const std = @import("std");

/// TENSORFOLD_ROWS_RETURNING=1, as the profile registry resolves it (exactly 1; unset, empty and 0 are off).
pub fn fromEnv() bool {
    return std.mem.eql(u8, @import("profile").get(.TENSORFOLD_ROWS_RETURNING) orelse "", "1");
}

/// Prompts as their length and a hash of their first tokens: states evicted without a disk write, or lookups that
/// came back. A prompt that starts like one is that conversation.
pub const Gone = struct {
    const slots = 64;
    const head = 4096; // tokens hashed: a long prompt's start tells its conversation
    at: [slots]u32 = @splat(0),
    hash: [slots]u64 = @splat(0),
    next: usize = 0,

    fn key(tokens: []const u32) u64 {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(tokens[0..@min(tokens.len, head)]));
    }

    pub fn add(g: *Gone, tokens: []const u32) void {
        g.at[g.next] = @intCast(tokens.len);
        g.hash[g.next] = key(tokens);
        g.next = (g.next + 1) % slots;
    }

    /// Whether `prompt` begins like one of them.
    pub fn matches(g: *const Gone, prompt: []const u32) bool {
        for (g.at, g.hash) |at, h| if (at > 0 and at <= prompt.len and key(prompt[0..at]) == h) return true;
        return false;
    }
};

/// The copy store's rule. It has no pass that owns its keeps, so a lookup that came back (it found a state, or began
/// like one gone unwritten) is remembered by its prompt, and a keep under that prompt (or one it starts) came back.
pub const Rule = struct {
    on: bool = false,
    gone: Gone = .{},
    back: Gone = .{},
    unwritten: u64 = 0, // states let go without a write

    /// A lookup of `prompt` ended, `found` a state to resume or not.
    pub fn looked(r: *Rule, prompt: []const u32, found: bool) void {
        if (r.on and (found or r.gone.matches(prompt))) r.back.add(prompt);
    }

    /// Whether a state kept under `prompt` is of a conversation that came back.
    pub fn cameBack(r: *const Rule, prompt: []const u32) bool {
        return r.on and r.back.matches(prompt);
    }

    /// Whether a state of `tokens` leaving the store is written; a state of a conversation that never came back (not
    /// `returning`) is remembered as gone instead.
    pub fn writes(r: *Rule, tokens: []const u32, returning: bool) bool {
        if (!r.on or returning) return true;
        r.gone.add(tokens);
        r.unwritten += 1;
        return false;
    }
};
