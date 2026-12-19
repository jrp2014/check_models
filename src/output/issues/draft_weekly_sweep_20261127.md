# 20261127 — 42-model cats sweep on mlx-vlm 0.8.1: Inkling Mini hits the cap; Muse-Glimmer loses its final answer

Following [last week’s report (#2779)](https://github.com/Neywa-Labs/mlx-vlm/issues/2779). All **42/42** cached checkpoints completed on the public cats photograph, with **no crash or OOM**. Four outputs warrant native isolation. The clearest change is **Muse-Glimmer**: last Saturday it finished the requested caption in 884 tokens; this time it spent 1,000 tokens echoing instructions and reasoning without delivering the three requested fields. **Inkling‑2‑Mini**, new to this roster, also used its entire budget before giving a final answer.

**Question for maintainers:** for Inkling and Muse, is a final answer expected within this budget with the native CLI and template defaults below? If not, is the intended control a lower reasoning effort? I would test that separately rather than treat visible thinking or a changed caption as a bug.

## Same-image results

27 November evidence: [run summary][sweep-summary] · [exact model outputs and image preview][gallery] · [diagnostics and reproduction settings][diagnostics] · [machine-readable results][jsonl].

Compared with the [21 November control sweep](https://github.com/jrp2014/check_models/blob/c1e9499fefa1c132bd05741f6ad13348f24f52f4/src/output/issues/run_summary.md): identical 640 × 480 JPEG, blind prompt, seed, shared settings, hardware and all 41 shared checkpoint revisions. Inkling is the only addition. One in-process generation per model, no warm-up or repeats.

| Checkpoint | 27 November observation | What it establishes |
| --- | --- | --- |
| `mlx-community/Muse-Glimmer-30B-OptiQ-4bit` | Opens with `to=self<\|message\|>`, copies the prompt, repeats text and hits the cap before completing the fields. Same checkpoint and effective sampling as last week. | Worse usable output on this input; sampled decoding and a date-dependent template. Its rendered system date changed from 21 to 27 November, so this is not a byte-identical model prompt. Related: [#2174](https://github.com/Neywa-Labs/mlx-vlm/issues/2174). |
| `thinkingmachines/Inkling-2-Mini` | Starts with `<\|message_model\|><\|content_thinking\|>`; spends 1,000 tokens discussing the caption but never delivers it. 29.7 s total, 22 GB peak. | First full-sweep result, not a regression. A separate single-model harness run on this stack also reached 1,000 tokens on the same prompt and checkpoint. Neither is native CLI confirmation. |
| `mlx-community/InternVL3_5-1B-4bit` | Same British-English keyword loop, 1,000-token cap, no guard abort. | Unchanged from last Saturday; the expanding phrases vary, even though the text loops. |
| `mlx-community/llm-jp-4-vl-9b-mlx-4bit` | Same 14-token response: visible analysis/message controls, one sentence, no labelled fields. | Recurring [#2632](https://github.com/Neywa-Labs/mlx-vlm/issues/2632). Earlier native evidence exists on another stack/input; this build was not retested natively. |

The harness labels 34 outputs free of mechanical concerns, four as format-only and four as needing native checks. Manual inspection adds one caveat: **LensVLM** again gives all three fields, emits a second `</think>`, then restarts the title and stops. Its 198-token output is unchanged. The first closed trace is legitimate; the restarted answer is the issue, and the harness misses this partial duplication. For captioning, Qwen3‑VL‑8B still identifies both cats and the nearby remotes in under two seconds; Molmo2‑8B again asserts that the cats’ tails touch, which the photograph does not show. Neither visual judgement is an upstream bug claim.

## What changed upstream

- **[mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm/compare/f1618d6d5...e8035ae3b):** 0.8.0 → 0.8.1. The Inkling attention-sink cache, fused short convolution, attention-head preparation and grouped-expert matvec landed in [#2795](https://github.com/Neywa-Labs/mlx-vlm/pull/2795), [#2796](https://github.com/Neywa-Labs/mlx-vlm/pull/2796), [#2797](https://github.com/Neywa-Labs/mlx-vlm/pull/2797) and [#2798](https://github.com/Neywa-Labs/mlx-vlm/pull/2798). This run exercises single-image generation, not the drafter, HTTP tool streaming, cluster, training or Docling speculation. [#2814](https://github.com/Neywa-Labs/mlx-vlm/pull/2814) also changes load-time handling of tied Qwen3-VL output weights; it does not explain drift across unrelated loaders.
- **[MLX](https://github.com/ml-explore/mlx/compare/8803ac3ca...266a9bd01):** 0.32.5.dev → 0.33.0.dev. **10/19 quantized greedy checkpoints** changed generated text, versus **0/5 unquantized greedy**. That is a useful A/B lead, not proof of a regression in caption quality. One candidate control is `MLX_ENABLE_INT8_QMM=0` in a fresh process on the same build: the [compiled source](https://github.com/ml-explore/mlx/blob/266a9bd0145351e3c5f95b8341a576ca1d61f1b9/mlx/backend/metal/quantized.cpp) enables an int8 activation path for eligible affine Metal matrix shapes. Dispatch was not traced; the run does not establish that an individual checkpoint used it.
- **[Transformers 5.24.0 → 5.24.1](https://github.com/huggingface/transformers/releases/tag/v5.24.1):** the patch mainly covers remote-code compatibility, distributed loading and selected model fixes (including Llama 4 and Dory). No release-note item identifies a direct change to the two highlighted captioning paths. The stack changed together, so this is not a library bisection.

Across the 41 common models, **17 generated exactly the same text**. Median generation throughput ratio was **1.018×** and median prefill throughput ratio **0.798×**. The full sweep took **6m 04s vs 5m 37s**; Inkling alone took about 30 s. With three models showing outside GPU activity at snapshot time (versus seven last time), wide per-model prefill variation, and only one timed generation per model, I would not call a speed regression from this run.

<details>
<summary>Native CLI follow-ups: exact input and sampling first, controls second</summary>

These commands have not been run natively for this report. From the mlx-vlm checkout at `e8035ae3b`, activate the environment containing the versions below. The input is [the repository’s cats.jpg](https://github.com/Neywa-Labs/mlx-vlm/blob/e8035ae3b9740d5e3fc6cb0de4894132d60c8682/examples/images/cats.jpg), not a downscaled gallery preview. Expected: a final Title, Description and Keywords; a closed thinking trace before the answer is fine.

```bash
conda activate mlx-vlm
printf '%s  %s\n' dea9e7ef97386345f7cff32f9055da4982da5471c48d575146c796ab4563b04e examples/images/cats.jpg | shasum -a 256 -c -

PROMPT='Create British-English catalogue metadata using only clearly visible facts. Omit uncertain details and unsupported identity, location, event, brand, species, period, or intent.

Write:
- a concrete 5-10-word title;
- a 1-2-sentence factual description of the main subject, setting, action, lighting, and distinctive details;
- 10-18 unique, comma-separated keywords.

Return exactly these three sections and nothing else:
Title:
Description:
Keywords:'

run_model() {
  python -m mlx_vlm.generate --image examples/images/cats.jpg --prompt "$PROMPT" \
    --seed 0 --max-tokens 1000 --prefill-step-size 2048 --trust-remote-code "$@"
}

run_model --model thinkingmachines/Inkling-2-Mini \
  --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 --temperature 1 --top-p 1 --top-k 0

run_model --model mlx-community/Muse-Glimmer-30B-OptiQ-4bit \
  --revision 865ee8de65799cc4ee406587e4b607063708f358 --temperature 1 --top-p 0.95 --top-k 64
```

For Inkling, add only `--reasoning-effort none` as a control (the [family README](https://github.com/Neywa-Labs/mlx-vlm/blob/e8035ae3b9740d5e3fc6cb0de4894132d60c8682/mlx_vlm/models/inkling2/README.md) demonstrates that effort with greedy decoding; changing both at once would confound the result). For Muse, try `--reasoning-effort low` separately; its template embeds the current date, so a later run also changes that input. For the two persistent cases, the same function accepts `mlx-community/InternVL3_5-1B-4bit` at revision `f9d179a8be8ac53e96c6ee5cce8493856d4b8f09` or `mlx-community/llm-jp-4-vl-9b-mlx-4bit` at revision `9c056d48b1e611dc586139a5deb927ae363cfe6f`, both with `--temperature 0 --top-p 1 --top-k 0`.

Environment: Apple M5 Max (40 GPU cores, 128 GB unified memory), Metal, macOS 27.2.1, Python 3.14.7; editable mlx-vlm `e8035ae3b` and MLX `266a9bd01`, Transformers wheel 5.24.1; check_models 0.17.147 @ `ec94ae2b`.

</details>

[sweep-summary]: https://github.com/jrp2014/check_models/blob/e9e228645419f9a938ad58a205852af72f8a93cc/src/output/issues/run_summary.md
[gallery]: https://github.com/jrp2014/check_models/blob/e9e228645419f9a938ad58a205852af72f8a93cc/src/output/reports/model_gallery.md
[diagnostics]: https://github.com/jrp2014/check_models/blob/e9e228645419f9a938ad58a205852af72f8a93cc/src/output/reports/diagnostics.md
[jsonl]: https://raw.githubusercontent.com/jrp2014/check_models/e9e228645419f9a938ad58a205852af72f8a93cc/src/output/results.jsonl
