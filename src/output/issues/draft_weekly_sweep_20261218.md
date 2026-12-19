### 18 December sweep: 42/42 completed on mlx-vlm 0.8.5; Inkling-2-Mini's peak memory fell from 36.9 to 29.6 GB

**No crashes or OOMs, and no new failure to report.** This week is a like-for-like rerun of [last week's sweep](https://github.com/Neywa-Labs/mlx-vlm/issues/2845#issuecomment-7628729100): the same 66 MP street photo, prompt, seed, settings and 42 checkpoint revisions. Only software changed, mainly mlx-vlm, MLX and macOS (27.2.1 → 27.3).

- **Better:** Inkling-2-Mini used 7.2 GB less memory on the same 42,092-token prompt.
- **Unchanged:** the same five checkpoints still need native checks: llm-jp, Muse-Glimmer, Inkling, LensVLM and InternVL3.5-1B.
- **To recheck:** Nemotron-3.5-Super-VL took 75 s to its first token, up from 30 s, and then wrote exactly the same answer.

[Run summary and exact prompt](https://github.com/jrp2014/check_models/blob/3010107e2a0b19456356124e67fcf3071429f749/src/output/issues/run_summary.md) · [Photo preview](https://github.com/jrp2014/check_models/blob/3010107e2a0b19456356124e67fcf3071429f749/src/output/reports/assets/source-image-dc3a0783412c902d.jpg) · [Model answers](https://github.com/jrp2014/check_models/blob/3010107e2a0b19456356124e67fcf3071429f749/src/output/reports/model_gallery.md) · [Diagnostics](https://github.com/jrp2014/check_models/blob/3010107e2a0b19456356124e67fcf3071429f749/src/output/reports/diagnostics.md) · [Per-model data](https://github.com/jrp2014/check_models/blob/3010107e2a0b19456356124e67fcf3071429f749/src/output/results.jsonl). The full-size original is not published; the preview is 1,024 × 683. The prompt supplied the date, GPS position, a description and keyword hints, so a correct place name is not evidence of visual recognition.

#### What changed upstream

| Component | Change | What this sweep shows |
| --- | --- | --- |
| [mlx-vlm 0.8.4 → 0.8.5](https://github.com/Neywa-Labs/mlx-vlm/compare/502f350f3...ec9a75428) (71 commits, tested at `ec9a75428`) | [#2941](https://github.com/Neywa-Labs/mlx-vlm/pull/2941) bounds Inkling 2 prefill memory | The Inkling drop from 36.9 to 29.6 GB is what that change aims for. I did not test the commit on its own. |
| Same range | [#2939](https://github.com/Neywa-Labs/mlx-vlm/pull/2939) and related commits change how image embeddings are inserted for the Qwen3-VL, Gemma and Inkling families | All ran. Some answers changed, but MLX changed as well, so I can't attribute them. |
| [MLX `245dac147` → `e3bfb8322`](https://github.com/ml-explore/mlx/compare/245dac147...e3bfb8322) (37 commits) | [`MLX_ENABLE_INT8_QMM` is now off by default](https://github.com/ml-explore/mlx/commit/274bf4f82) | A candidate for the greedy changes below. Last week's build had it on. |
| Transformers 5.27.1 | No change | – |

The processor and tokenizer classes, EOS IDs, thinking markers and generation settings were the same for all 42. As last week, 11 templates opened a thinking block and received the harness's 800-token thinking budget. The sweep does not exercise the server, training, audio or speculative decoding.

#### Did the answers change?

**20 of 42 were identical.** Of the 22 that changed:

| Decoding | Changed |
| --- | --- |
| Greedy, quantized | 9 of 19 |
| Greedy, not quantized | 0 of 5 |
| Sampled, same seed | 13 of 18 |

Eight of the nine greedy changes are 4-bit affine checkpoints; the ninth is diffusiongemma (MXFP8). That fits the changed MLX default, which covers affine weights, but doesn't prove it. A rerun with `MLX_ENABLE_INT8_QMM=1` would test it (commands below).

#### Outputs that still need a native check

| Checkpoint | This week | Since last week |
| --- | --- | --- |
| [llm-jp-4-vl-9b](https://github.com/jrp2014/check_models/blob/3010107e2a0b19456356124e67fcf3071429f749/src/output/reports/diagnostics.md#diagnostic-mlx-community-llm-jp-4-vl-9b-mlx-4bit) | 16 tokens: visible `<\|channel\|>` and `<\|message\|>` markers and one sentence, with no requested fields ([#2632](https://github.com/Neywa-Labs/mlx-vlm/issues/2632)) | Identical |
| [Muse-Glimmer-30B](https://github.com/jrp2014/check_models/blob/3010107e2a0b19456356124e67fcf3071429f749/src/output/reports/diagnostics.md#diagnostic-mlx-community-muse-glimmer-30b-optiq-4bit) | Starts with `to=self<\|message\|>`, repeats the prompt, then hits the 1,000-token cap just after `Return` ([#2174](https://github.com/Neywa-Labs/mlx-vlm/issues/2174)) | Same outcome. Its template includes the date, so its prompt was not identical. |
| [Inkling-2-Mini](https://github.com/jrp2014/check_models/blob/3010107e2a0b19456356124e67fcf3071429f749/src/output/reports/diagnostics.md#diagnostic-thinkingmachines-inkling-2-mini) | Still thinking at the 1,000-token cap, with no final answer | Same outcome, different text |
| [LensVLM-9B-MXFP4](https://github.com/jrp2014/check_models/blob/3010107e2a0b19456356124e67fcf3071429f749/src/output/reports/diagnostics.md#diagnostic-sahilchachra-lensvlm-9b-mxfp4) | Gives its answer, emits two more `</think>` markers, then repeats the answer without labels | Identical |
| [InternVL3.5-1B](https://github.com/jrp2014/check_models/blob/3010107e2a0b19456356124e67fcf3071429f749/src/output/reports/diagnostics.md#diagnostic-mlx-community-internvl35-1b-4bit) | Loops in the keyword list; the harness, not mlx-vlm, stopped it at 225 tokens | Identical |

ERNIE-4.5-VL-28B looped last week and finished this time. It uses sampling, so one clean run doesn't show a fix. None of these has been reproduced natively on this build.

#### Speed

The sweep took 18m 21s, against 16m 17s last week. Median generation speed was level (0.996×). Median prefill speed was lower (0.881×), and 100 s of the extra time was spent before the first token. Two checkpoints account for most of that:

| Checkpoint | Prompt tokens | Time to first token | Earlier large-photo sweeps since 28 October |
| --- | --- | --- | --- |
| Nemotron-3.5-Super-VL-120B (NVFP4) | 3,624 | 29.7 → **75.3 s** | 18–30 s |
| AREX-2 (4-bit) | 16,599 | 47.0 → **71.4 s** | 42–52 s |

Each model ran once, on a new MLX build and a new macOS version, and outside GPU activity was seen around 5 of the 42 runs. **I'm not calling this a regression unless it repeats.**

#### Caption quality (my reading, not a bug report)

- **Useful:** MiniCPM-o-4.5 returned all three fields within the limits, and noticed the silver vehicle in front, the shops and the bollards. None of those was in the hints.
- **Less so:** ERNIE described the cars as "carriages" and gave 23 keywords. MiniCPM-V-4.7-1B also gave 23, after telling itself it had 18; the limit was 18.

<details>
<summary>Follow-up for the MLX default: commands not yet run</summary>

Ministral-3-3B is small, uses greedy decoding and diverged after 29 characters, so it makes a quick test. These commands use the published preview instead of the original photo, so they may not show the same difference.

```bash
BASE=https://raw.githubusercontent.com/jrp2014/check_models/3010107e2a0b19456356124e67fcf3071429f749/src/output
curl -fsSL -o street.jpg "$BASE/reports/assets/source-image-dc3a0783412c902d.jpg"
curl -fsSL -o results.jsonl "$BASE/results.jsonl"
PROMPT=$(python -c 'import json; print(json.loads(open("results.jsonl").readline())["prompt"])')

for INT8 in 0 1; do
  MLX_ENABLE_INT8_QMM=$INT8 python -m mlx_vlm.generate \
    --model mlx-community/Ministral-3-3B-Instruct-2512-4bit \
    --revision a962dcb09eee4169c890e544c9eb938f1113fdee \
    --image street.jpg --prompt "$PROMPT" --seed 0 --max-tokens 1000 \
    --prefill-step-size 2048 --temperature 0 --top-p 1 --top-k 0
done
```

Environment: Apple M5 Max (40 GPU cores, 128 GB, AC power), macOS 27.3, Python 3.14.7, mlx-vlm `ec9a75428`, MLX `e3bfb8322`, Transformers 5.27.1, check_models 0.17.147.

</details>
