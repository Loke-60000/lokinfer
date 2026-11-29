//! The Flash Next CUDA engine's refusals in words.

/// A load this engine refuses before it serves, in words (cuda.zig asks with no engine: `explains_open`).
pub fn open(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.FlashNextRanksOverTwo => "Flash Next on CUDA runs on one GPU or at --tp 2 (two ranks): serve with --tp 1 or --tp 2",
        error.FlashNextRanksNeedModelopt => "--tp 2 splits Flash Next's ModelOpt checkpoints only; serve this MLX checkpoint on one GPU, without --tp",
        error.FlashNextRanksOnCapturedGlue => "--tp 2 runs Flash Next's own glue, not a captured set: set TENSORFOLD_CUDA_KERNELS=native, or serve on one GPU",
        error.BadFlashNextKvPages, error.BadFlashNextPageTest, error.FlashNextPagesUnsupported, error.UnsupportedCheckpoint => explain(err),
        error.FlashNextShareRanks, error.FlashNextShareNeedsPages, error.BadKvShare => explain(err),
        error.UnsupportedLearningFormat, error.TrainingOnCapturedGlue, error.Fp8KvUnsupported, error.BadHeadKv, error.BadKv4 => explain(err),
        error.VisionWithoutTower => @import("engine_api").visionWords("this Flash Next checkpoint", err),
        error.IdentitiesNeedOneRank, error.IdentitiesMalformed, error.IdentitiesDuplicate, error.IdentitiesTooMany => explain(err),
        error.AblateDirectionsShape, error.AblateDirectionsNotOrthonormal => explain(err),
        error.AblateFileMissesDirections, error.AblateFileMissesLambdas, error.AblateFileMissesFirstLayer => explain(err),
        error.AblateLambdaShape, error.AblateFirstLayerShape, error.BadAblateScale => explain(err),
        error.AblateLayersShape, error.AblateRowScaleShape => explain(err),
        else => null,
    };
}

/// A request or load this engine refuses, in words; null: none of its own.
pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.PromptTooLong => "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        error.OutOfDeviceMemory => "the GPU had no memory left for this request's caches: retry once another request ends",
        error.BadFlashNextKvPages, error.BadFlashNextPageTest => "TF_FLASHNEXT_KV_PAGES and _PAGE_TEST take positions a page, a multiple of 4",
        error.FlashNextPagesUnsupported => "TF_FLASHNEXT_KV_PAGES needs one rank, our own glue and no --slide: unset it",
        error.FlashNextShareRanks => "TF_KV_SHARE keeps Flash Next's prompts as one GPU's pool pages, and --tp 2 splits each stream over two ranks: serve without --tp, or unset TF_KV_SHARE",
        error.FlashNextShareNeedsPages => "TF_KV_SHARE keeps Flash Next's prompts as the pool's pages: set TF_FLASHNEXT_KV_PAGES (256), or unset TF_KV_SHARE",
        error.BadKvShare => "TF_KV_SHARE takes a nonnegative count of kept prompt states (0 or unset: the copy cache)",
        error.UnsupportedCheckpoint => "the checkpoint differs from the supported Flash Next CUDA layout; the log names its config field",
        error.BadDenseSplit => "TF_FLASHNEXT_SPLIT_DENSE takes 1 (split the BF16 dense projections at --tp 2, the default) or 0",
        error.DecodeGraphWithDenseSplit => "TF_FLASHNEXT_DECODE_GRAPH is not qualified with the dense split: unset it or set TF_FLASHNEXT_SPLIT_DENSE=0",
        error.RankDisconnected, error.RankTimeout, error.RemoteRank, error.BadRankFrame => "a tensor-parallel rank failed; restart both ranks from the same checkpoint before retrying",
        else => @import("cuda_images.zig").Vision.explain(err),
        error.PocketOfAnotherSize => "a lesson's pocket is wider than the layer's loaded one: restart the server on the folder",
        error.UnsupportedLearningFormat => "--slide requires the affine 4-bit group-32 single-rank Flash Next checkpoint",
        error.BadHeadKv => "TF_FLASHNEXT_HEAD_KV takes bf16 (the MTP head's own cache in bf16, the default) or fp8 (in the --kv-cache format)",
        error.BadKv4 => "TF_FLASHNEXT_KV4 takes values (NVFP4 value rows) or all (NVFP4 keys too) beside --kv-cache fp8: unset it, or serve with --kv-cache fp8",
        error.Fp8KvUnsupported => "--kv-cache fp8 runs on Flash Next's own glue on one rank: serve it without --tp, --slide or TENSORFOLD_CUDA_KERNELS, or without --kv-cache fp8",
        error.TrainingOnCapturedGlue => "--slide trains on Flash Next's own glue: serve it without TENSORFOLD_CUDA_KERNELS",
        error.IdentitiesNeedOneRank => "TENSORFOLD_IDENTITIES (or TENSORFOLD_ABLATE_MODEL) applies on one rank: serve them without --tp, or unset them",
        error.IdentitiesMalformed, error.IdentitiesDuplicate, error.IdentitiesTooMany => "TENSORFOLD_IDENTITIES takes id=path entries apart by commas or newlines, each id once, at most 32",
        error.BadAblateScale => "TENSORFOLD_ABLATE_SCALE takes a finite number (1: the file's strengths)",
        error.AblateDirectionsShape, error.AblateDirectionsNotOrthonormal, error.AblateFileMissesDirections, error.AblateFileMissesLambdas, error.AblateFileMissesFirstLayer, error.AblateLambdaShape, error.AblateFirstLayerShape => "an identity's file takes `directions` [k, 2560] fp32 orthonormal rows (k <= 4), `lam_attn` and `lam_shared` [k] fp32 and `first_layer` [1] int64 under 48; the log names the file",
        error.AblateLayersShape, error.AblateRowScaleShape => "a per-layer identity's file takes `layers` [n] int64 increasing under 48, `directions` [n, 2560] fp32 unit rows, `lam` [n] fp32 and optionally `row_scale` [n, 2560] fp32 > 0; the log names the file",
    };
}

test "--tp refusals at load are worded, and a request's words stay out of a load's" {
    const t = @import("std").testing;
    for ([_]anyerror{ error.FlashNextRanksOverTwo, error.FlashNextRanksNeedModelopt, error.FlashNextRanksOnCapturedGlue, error.FlashNextShareRanks, error.FlashNextShareNeedsPages, error.BadKvShare }) |e|
        try t.expect(open(e) != null);
    try t.expectEqualStrings(explain(error.UnsupportedLearningFormat).?, open(error.UnsupportedLearningFormat).?);
    try t.expectEqualStrings(explain(error.Fp8KvUnsupported).?, open(error.Fp8KvUnsupported).?);
    try t.expectStringStartsWith(open(error.BadKv4).?, "TF_FLASHNEXT_KV4");
    try t.expectStringStartsWith(open(error.BadHeadKv).?, "TF_FLASHNEXT_HEAD_KV");
    // generic errors other load paths raise at one GPU too, and a request's out-of-memory, keep cuda.zig's own words
    for ([_]anyerror{ error.UnsupportedQuantization, error.BadRank, error.OutOfDeviceMemory, error.PromptTooLong }) |e|
        try t.expect(open(e) == null);
}
