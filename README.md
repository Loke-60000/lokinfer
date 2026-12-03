<p align="center">
  <img src="docs/images/lokinfer-banner.jpg" alt="Lokinfer" width="100%">
</p>

# Lokinfer

Lokinfer is a fork of [TensorFold](https://github.com/ashhart/TensorFold) v1.3.7 (`b3366549`) that adds a few features
and settings of its own. They cover per-request abliteration, a decision API with its own model ids, drafting per
language, and prompt states shared between requests on the KV page pool, built on TensorFold's own prompt cache and disk
tier. None of them changes the weights, and the stock model's replies stay the same token for token.

Build and run it like TensorFold. [README-upstream.md](README-upstream.md) has the build steps, serve flags and models.

## What this fork adds

| Patch | Change | Setting | By |
| --- | --- | --- | --- |
| `0002` | An image budget of 16,384 tokens (`0001`, NVIDIA's quantized FP4 vision tower, is in TensorFold since 1.3) | | MiaAI-Lab |
| `0003` | `--kv-cache fp8` for Flash Next on CUDA | `--kv-cache fp8` | MiaAI-Lab |
| `0004` | An MXFP8 prompt tile, for 7 to 9% faster prefill | | MiaAI-Lab |
| `0005` | Video input on the Flash Next CUDA engine | | chai-md, rebased by MiaAI-Lab |
| `0006` to `0008` | Per-request abliteration, and identities served from the stock weights under their own model ids | `TENSORFOLD_IDENTITIES` | Loke-60000 |
| `0009` to `0011` | fp8 and NVFP4 KV rows on the shared page pool, and the MTP head's cache on the same pages | `TF_FLASHNEXT_KV_PAGES`, `TF_FLASHNEXT_KV4` | Loke-60000 |
| `0012` | Short prompt states stay off the disk tier, because prefilling them costs less than writing them | `TENSORFOLD_ROWS_MIN_TOKENS` | Loke-60000 |
| `0013` | A conversation longer than the prompt cache keeps the furthest state that fits | `TENSORFOLD_PROMPT_CACHE_PARTIAL` | Loke-60000 |
| `0014` | A draft vocabulary per language, so French and German draft from their own tokens | `TF_FLASHNEXT_DRAFT_VOCAB` | Loke-60000 |
| `0015`, `0016` | Decisions run in steps beside decoding requests and answer under their own model ids | `TENSORFOLD_DECISION_IDS` | Loke-60000 |
| `0017` | A decision's questions read their shared input once | | Loke-60000 |
| `0018` | Kept prompt states on the shared page pool, so requests that start with one prompt share its pages, and an opt-in disk-write rule for conversations that come back | `TF_KV_SHARE`, `TENSORFOLD_ROWS_RETURNING` | Loke-60000 |

The settings are listed in [docs/environment.md](docs/environment.md) and explained in [docs/profiles.md](docs/profiles.md).

## License

TensorFold is under the Apache License 2.0 ([LICENSE](LICENSE)). MiaAI-Lab's patches are MIT
([LICENSES/MiaAI-Lab-MIT.txt](LICENSES/MiaAI-Lab-MIT.txt)), and the other licenses are in [LICENSES](LICENSES) and
[NOTICE](NOTICE).

## Credits

- **Engine:** [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart ([ashhart](https://github.com/ashhart)) and the
  TensorFold contributors, for the Flash Next CUDA engine, the prompt cache and its disk tier, the decision routes and
  MTP drafting. The Zig CUDA serving path is by Jürgen Schmied ([jschmied](https://github.com/jschmied)).
- **Patches `0001` to `0005`:** [MiaAI-Lab](https://github.com/MiaAI-Lab) (Mia's AI Lab), from their
  [DGX Spark recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold). Video input
  (`0005`) is by [chai-md](https://github.com/chai-md).
- **Patches `0006` to `0018`:** Loke-60000.
- **Long-context draft guide, expert budget and relaxed acceptance** (`TF_FLASHNEXT_MTP_QSA_GUIDE`,
  `TENSORFOLD_ULTRAFAST_IDS`): from Alexander Wennerstrøm ([AlexanderYW](https://github.com/AlexanderYW))'s
  [pull request to MiaAI-Lab's recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/96),
  after Hibana's Ultrafast recipe. Made per request by Loke-60000.
- **French and German draft lists** for `TF_FLASHNEXT_DRAFT_VOCAB`: from MiaAI-Lab's
  `lang-draft-vocabs` branch, which took them from the language draft vocabularies by Javier
  ([jvr0x](https://github.com/jvr0x)).
- **Banner:** by Loke-60000. The Earth is rendered from NASA's Apollo 17 "Blue Marble" photograph (public domain), and
  the wordmark is set in Norse by Joël Carrouché (free font licence).
