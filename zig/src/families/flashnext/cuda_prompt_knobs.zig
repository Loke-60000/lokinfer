//! Prompt-pass switches read once at load (environment).
const std = @import("std");

/// TF_FLASHNEXT_PROMPT_MX128=N: MXFP8 projections N columns wide or more take the relaxed 128 x 128 MXFP8 tile in prompt
/// passes (default 1024); 0 keeps the exact kernels everywhere. The tile's rows are not the exact kernels' bits.
pub fn mx128MinN() usize {
    const v = std.c.getenv("TF_FLASHNEXT_PROMPT_MX128") orelse return 1024;
    return std.fmt.parseInt(usize, std.mem.span(v), 10) catch 1024;
}

/// TF_FLASHNEXT_PROMPT_MX_EXACT=1: those projections take the exact-order tile, keeping the exact kernels' bits.
pub fn mxExact() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_PROMPT_MX_EXACT", false) catch false;
}

/// Target attention layer whose verify-time QSA key selection guides long-context MTP draft attention (layer 43 -> ai 10).
pub const qsa_guide_ai: usize = 10;

/// TF_FLASHNEXT_MTP_QSA_GUIDE=1: past mtpQsaMinContext(), MTP draft steps reuse target layer 43's verify QSA keys + 64 recent tokens.
pub fn mtpQsaGuide() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_MTP_QSA_GUIDE", false) catch false;
}

/// TF_FLASHNEXT_MTP_QSA_MIN_CONTEXT=N: context length where guided MTP draft attention activates (default 65536).
pub fn mtpQsaMinContext() usize {
    return @import("sys").environment.read(usize, "TF_FLASHNEXT_MTP_QSA_MIN_CONTEXT", 65536) catch 65536;
}

test "unset, the MXFP8 projections of 1,024 columns or more take the prompt tile" {
    if (std.c.getenv("TF_FLASHNEXT_PROMPT_MX128") == null) try std.testing.expectEqual(@as(usize, 1024), mx128MinN());
}
