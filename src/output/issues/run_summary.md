# mlx-vlm compatibility findings across 42 cached vision-language models

**For mlx-vlm maintainers:** no crashes need action; 6 other results need
reproducing with mlx-vlm alone before anything is reported.

**Completed models:** 27 with no mechanical observations, 9 with answer-format
or hint-reuse observations only (labels or form, or text reused from the
prompt's hints, which is allowed), and 6 with observations mlx-vlm can produce
(such as repetition, missing final answers or visible control tokens); only
those 6 are candidates for native reproduction.

## Run summary

- *Run started:* 2026-12-04 14:08:28 GMT
- *Run finished:* 2026-12-04 14:23:40 GMT
- *Run duration:* 15m 12s
- *Time by phase:* generation 763s, model load 85s, prompt prep 34s, cleanup
  5s, outside the model loop 24s
- *Evaluation lane:* assisted
- *Prompt hints:* the image's description and keyword hints were included in
  the prompt, so field content may be copied from them rather than seen
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Input image:* JPEG, 9,984 x 5,616 pixels (56.1 MP), 60.4 MB
- *Models attempted:* 42
- *Sampling settings:* checkpoint generation_config.json values for 18 of 42
  completed models where the command line left them unset; harness defaults
  elsewhere
- *Completed:* 42
- *Crashed:* 0
- *Indeterminate:* 0
- *Crashes requiring action:* 0
- *Other results requiring review:* 6
- *Reached token limit:* 3 (3 with incomplete output)
- *Stopped early for repetition:* 2

**What this run measures.** This run records model responses to one shared
image and prompt (evaluation lane: assisted). Mechanical checks are not
factual-accuracy judgments; inspect the image, prompt and final answers before
choosing a model. Results do not establish fitness for other tasks. Every
locally cached MLX vision-language model got the same image and prompt
(reproduced below) through mlx-vlm's generation pipeline.

<details>
<summary>Exact prompt sent to every model</summary>

```text
Create British-English catalogue metadata from the image and supplied context.

Treat any capture date/time and GPS as authoritative facts, but do not claim they are visible. Descriptive hints may be incomplete or wrong: retain details supported by the image, correct conflicts, and add important visible details. Prefer image evidence when a hint conflicts, and omit uncertain details.

Context: Authoritative context:
- Capture date/time: 2026-11-28 18:06:38 UTC+01:00
- GPS: 50.794167°N, 1.106944°W

Descriptive hints:
- Description hint: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures.
- Keyword hints: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink

Write:
- a concrete 5-10-word title;
- a 1-2-sentence factual description combining relevant context with the main visible subject, setting, action, lighting, and distinctive details;
- 10-18 unique, comma-separated keywords covering relevant context and visible details.

Return exactly these three sections and nothing else:
Title:
Description:
Keywords:
```

</details>

## Since the baseline sweep

- *Baseline:* 66bfcbc7:src/output/results.jsonl
- *Baseline run timestamp:* 2026-11-27 13:18:03 GMT
- *Baseline check_models:* 0.17.147 @ ec94ae2b6
- *Baseline mlx:* 0.33.0.dev20261127+266a9bd01 @ 266a9bd01
- *Baseline mlx-vlm:* 0.8.1 @ e8035ae3b
- *Baseline transformers:* 5.24.1
- *Baseline python:* 3.14.7
- *Baseline hardware:* Apple M5 Max, 40 GPU cores, 128.0 GB RAM
- *Earlier retained runs on this mlx version:* none recorded on
  0.33.0.dev20261204+f581aec46

**Not directly comparable** — output, quality and performance comparisons are
withheld because the runs differ in: prompt differs; evaluation lane differs
(blind → assisted); image differs (sha256 dea9e7ef9738… → 50066338707e…). The
roster, revisions and upstream changes below are facts about the runs and are
still shown.

Run environment: baseline run detected GPU activity outside harness inference
at the checks around 3 of 42 models (up to 10%).

<details>
<summary>mlx: 43 upstream commit(s) since the baseline (266a9bd01..f581aec46)</summary>

- f581aec46 [CPU] Fix precision of Hadamard intermediates for FP16 and BF16
  (#5041)
- 5f38d04b1 python: Add mx.linalg.matrix_transpose alias (#5038)
- fdc09b262 Introduce CPU cache friendly SmallUnorderedSet (#5028)
- 1a01e4bd9 Remove lock in over_memory_limit (#5039)
- a2b3c4988 [Compile] Recompute some operations during backward (#4991)
- b16ae4452 Make config::get faster (#5024)
- 14b5db923 Fix float16 SDPA gradients for small cotangents (#5012)
- 6a4891e5b [CUDA] Add 64-column fast path for gather_qmm (#4853)
- f2a32fd9e [Metal] Bound weight columns on NAX gather_qmm K tail (#4993)
- ff64704ab [CUDA] Faster grouped mm with aligned inputs (#4954)
- c8760d2a0 [CUDA] Raise the graph op cap on DGX/RTX Spark (#5027)
- 2c4038260 Fix gradients for block scatter updates (#4997)
- 6a56af5c9 Fix CPU LU/QR data sizes and add LU VJP (#5025)
- 4abf3c55e [CUDA] Chunked prefill kernel for gated_delta_update (#5023)
- 854d7940f Implement output_shapes for RMSNormVJP and LayerNormVJP (#5010)
- ... and 28 more (see results.jsonl)

</details>

<details>
<summary>mlx-vlm: 76 upstream commit(s) since the baseline (e8035ae3b..d3effe6db)</summary>

- d3effe6d Add Amazon Ergo support (#2888)
- 10299140 Add native Molmo3 support (#2902)
- d38e47ea Bump version to 0.8.3 (#2904)
- f7fcdbe3 Fix Qwen4 checkpoint loading and n-gram memory residency (#2901)
- fe6da8b5 Fix Unlimited-SVG preprocessing and inline image prompts (#2883)
- bb224121 Add Qwen4 and Qwen4-MoE support (#2897)
- 35bdb9bc fix(server): preserve thinking response-template fields (#2896)
- 9c3f0361 fix(paddleocr_vl): honor per-request pixel limits; document 1.8
  tasks (#2894)
- 3c1d8394 Fix Cohere2 MoE context limits for compaction (#2887)
- ce13e795 Add Granite Embedding Vision R2 support (#2881)
- 6739948b Merge pull request #2787 from
  RahulGopathi/voicechat-activation-dtype
- 7150870c Add MiniCPM5-15B-A2.5B with DSpark support (#2866)
- 377432aa Merge pull request #2839 from
  sarankumar1325/fix/minimax-m3-tag-names
- 7c0955b7 Merge pull request #2877 from lucasnewman/version-082
- 2b6f35b5 Merge pull request #2868 from
  fish2lab/fix/deepseekocr-unlimited-svg
- ... and 61 more (see results.jsonl)

</details>

Mechanical diff only: one image and one generation per model in each sweep,
with no warm-up or repeats. A difference shows that outputs or timings differ,
not why, whether it affects one model or many; attributing a cause needs
matched repeats or a native reproduction.

## Mechanical checks at a glance

Every attempted model, ordered by its mechanical checks, with counted facts.
"No concerns detected" is not an accuracy verdict: read the final answers in
the gallery. "Major concerns: generation" means generation itself failed (no
text, repeated text, or no final answer); "major concerns: answer format"
means an answer was generated but missed the requested form. Tokens in count
the image's tokens too, which drive prefill time; tokens out are those
generated (limit 1,000). *Native repro* says whether a person reran an
observation outside this harness on the same model revision and builds:
confirmed, not reproduced, or not yet checked. Recurring here alone is not
native confirmation. Keywords are counted from the answer's Keywords field,
with how many appear verbatim in the prompt's keyword hints. Hint text is the
percent of the description's words lying in four-word runs copied from the
prompt's description hint (of the whole answer when no field is labelled),
rounded down; 80% or more is reported as a repeated prompt hint.

| Model | Mechanical checks | Total | Gen tok/s | Peak GB | Prompt / output tok | Keywords | Hint text | Observed | Native repro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ibm-granite/granite-vision-4.1-4b | no concerns detected | 5.46s | 64.4 tok/s | 9.8 | 1,528 / 90 | 15 (12 from hints) | 45% | none | - |
| LiquidAI/LFM2.5-VL-450M-MLX-bf16 | no concerns detected | 2.29s | 516 tok/s | 1.7 | 2,636 / 91 | 14 (10 from hints) | 23% | none | - |
| mlx-community/AREX-2-4bit | no concerns detected | 72.13s | 29.5 tok/s | 21 | 16,704 / 694 | 18 (14 from hints) | 22% | none | - |
| mlx-community/aya-vision-8b-4bit | no concerns detected | 5.35s | 100.0 tok/s | 6.5 | 2,439 / 126 | 17 (14 from hints) | 50% | none | - |
| mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit | no concerns detected | 8.36s | 136 tok/s | 19 | 1,618 / 573 | 21 (13 from hints) | 62% | none | - |
| mlx-community/gemma-4-12B-it-4bit | no concerns detected | 5.41s | 62.2 tok/s | 7.8 | 605 / 116 | 20 (20 from hints) | 50% | none | - |
| mlx-community/gemma-4-26b-a4b-it-4bit | no concerns detected | 4.92s | 124 tok/s | 16 | 605 / 97 | 16 (13 from hints) | 42% | none | - |
| mlx-community/gemma-4-e4b-it-4bit | no concerns detected | 3.84s | 122 tok/s | 5.9 | 601 / 85 | 16 (12 from hints) | 48% | none | - |
| mlx-community/GLM-4.6V-Flash-4bit | no concerns detected | 15.40s | 74.2 tok/s | 8.8 | 6,339 / 521 | 9 (9 from hints) | 38% | none | - |
| mlx-community/InternVL3-14B-4bit | no concerns detected | 6.71s | 56.5 tok/s | 10 | 2,630 / 111 | 20 (20 from hints) | 58% | none | - |
| mlx-community/LFM2.5-VL-3B-OptiQ-4bit | no concerns detected | 3.47s | 213 tok/s | 3.9 | 2,628 / 117 | 20 (19 from hints) | 68% | none | - |
| mlx-community/MiniCPM-V-4.7-35B-A3B-4bit | no concerns detected | 15.37s | 86.8 tok/s | 25 | 941 / 917 | 16 (11 from hints) | 36% | none | - |
| mlx-community/Ministral-3-14B-Instruct-2512-mxfp4 | no concerns detected | 6.01s | 67.0 tok/s | 12 | 2,593 / 114 | 16 (8 from hints) | 30% | none | - |
| mlx-community/Ministral-3-3B-Instruct-2512-4bit | no concerns detected | 3.45s | 194 tok/s | 6.4 | 2,592 / 119 | 13 (1 from hints) | 32% | none | - |
| mlx-community/Mistral-Small-4-119B-2603-4bit | no concerns detected | 17.75s | 80.1 tok/s | 71 | 2,072 / 106 | 18 (11 from hints) | 59% | none | - |
| mlx-community/Molmo2-8B-4bit | no concerns detected | 5.65s | 71.5 tok/s | 8.1 | 1,529 / 155 | 26 (20 from hints) | 56% | none | - |
| mlx-community/North-Micro-Vision-Instruct-4bit | no concerns detected | 5.53s | 214 tok/s | 3.8 | 4,065 / 163 | 20 (20 from hints) | 29% | none | - |
| mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit | no concerns detected | 26.01s | 74.4 tok/s | 26 | 12,844 / 119 | 19 (16 from hints) | 28% | none | - |
| mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit | no concerns detected | 38.13s | 92.8 tok/s | 23 | 16,648 / 134 | 20 (20 from hints) | 22% | none | - |
| mlx-community/Qwen3-VL-8B-Instruct-4bit | no concerns detected | 37.15s | 70.4 tok/s | 11 | 16,648 / 108 | 16 (15 from hints) | 12% | none | - |
| mlx-community/Qwen3.5-35B-A3B-4bit | no concerns detected | 46.63s | 116 tok/s | 25 | 16,662 / 938 | 18 (10 from hints) | 30% | none | - |
| mlx-community/Qwen3.8-27B-nvfp4 | no concerns detected | 90.59s | 27.9 tok/s | 21 | 16,704 / 958 | 17 (15 from hints) | 14% | none | - |
| nativ-community/Mage-VL-OptiQ-4bit | no concerns detected | 4.65s | 132 tok/s | 5.4 | 4,157 / 120 | 20 (20 from hints) | 75% | none | - |
| nativ-community/Mistral-Small-3.2-24B-Instruct-2506-4bit | no concerns detected | 6.62s | 35.8 tok/s | 18 | 1,123 / 94 | 19 (16 from hints) | 71% | none | - |
| nativ-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit | no concerns detected | 11.85s | 163 tok/s | 23 | 3,651 / 890 | 18 (16 from hints) | 55% | none | - |
| nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | no concerns detected | 74.52s | 30.5 tok/s | 87 | 3,650 / 919 | 15 (8 from hints) | 69% | none | - |
| TechnoBaptist/Ternary-Bonsai-2-27B-mlx-2bit | no concerns detected | 82.81s | 35.0 tok/s | 17 | 16,704 / 774 | 17 (11 from hints) | 26% | none | - |
| mlx-community/diffusiongemma-26B-A4B-it-mxfp8 | concerns detected | 7.12s | 58.1 tok/s | 28 | 601 / 83 | 14 (11 from hints) | 84% | duplicate keywords; prompt hint repeated | - |
| mlx-community/granite-4.0-3b-vision-4bit | concerns detected | 3.19s | 185 tok/s | 4.8 | 1,528 / 82 | 10 (8 from hints) | 100% | prompt hint repeated | - |
| mlx-community/MiniCPM-V-4.7-1B-4bit | concerns detected | 5.96s | 319 tok/s | 3.6 | 941 / 913 | 18 (18 from hints) | 82% | prompt hint repeated | - |
| mlx-community/Phi-3.5-vision-instruct-bf16 | concerns detected | 4.51s | 56.7 tok/s | 9.3 | 1,142 / 114 | 18 (16 from hints) | 31% | duplicate keywords | - |
| mlx-community/Qwen3.6-35B-A3B-4bit | concerns detected | 46.53s | 111 tok/s | 25 | 16,662 / 930 | 18 (10 from hints) | 23% | duplicate keywords | - |
| sahilchachra/LensVLM-9B-MXFP4 | concerns detected | 6.34s | 101 tok/s | 7.4 | 1,850 / 236 | 20 (20 from hints) | 100% | prompt hint repeated | - |
| mlx-community/FastVLM-0.5B-bf16 | major concerns: answer format | 3.58s | 381 tok/s | 2.1 | 339 / 95 | - | 36% of answer | labelled fields not detected | - |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | major concerns: answer format | 3.49s | 103 tok/s | 6.8 | 2,711 / 19 | - | 0% of answer | control tokens visible; labelled fields not detected | not yet checked (earlier check out of date) |
| mlx-community/MolmoPoint-8B-4bit | major concerns: answer format | 8.40s | 30.0 tok/s | 13 | 3,131 / 87 | - | 15% of answer | labelled fields not detected | - |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | major concerns: answer format | 52.32s | 24.7 tok/s | 25 | 4,433 / 1,000 | 1 (0 from hints) | - | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible | not yet checked |
| mlx-community/nanoLLaVA-1.5-4bit | major concerns: answer format | 1.95s | insufficient sample | 1.8 | 335 / 8 | - | - | labelled fields not detected | - |
| thinkingmachines/Inkling-2-Mini | major concerns: answer format | 118.82s | 31.8 tok/s | 35 | 35,605 / 1,000 | - | 5% of answer | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible | not yet checked |
| mlx-community/InternVL3_5-1B-4bit | major concerns: generation | 2.86s | 427 tok/s | 2.2 | 2,633 / 250 | 40 (16 from hints) | 14% | repeated text; stopped early: repeating; duplicate keywords | not yet checked |
| mlx-community/MiniCPM-o-4_5-4bit | major concerns: generation | 12.54s | 99.7 tok/s | 7.0 | 392 / 1,000 | 28 (15 from hints) | 22% | cut off at token limit; incomplete thinking block | not yet checked |
| mlx-community/SmolVLM2-2.2B-Instruct-mlx | major concerns: generation | 4.61s | 117 tok/s | 5.6 | 1,433 / 200 | 69 (12 from hints) | 0% | repeated text; stopped early: repeating; duplicate keywords | not yet checked |

## Native reproduction checks

Recorded in native_repro_notes.yaml for this run's model revisions, builds
(mlx 0.33.0.dev20261204+f581aec46 @ f581aec46; mlx-vlm 0.8.3 @ d3effe6db;
transformers 5.26.0) and experiment inputs (image, prompt, generation
settings, and each model's rendered prompt and effective generation
arguments). Earlier checks shown separately do not establish this result.

No recorded check applies to this run.

<details>
<summary>Earlier native checks (out of date)</summary>

| Model                                 | Observation            | Prior status | Prior stack                                                                                   | Checked            | Evidence                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
|---------------------------------------|------------------------|--------------|-----------------------------------------------------------------------------------------------|--------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | control tokens visible | confirmed    | mlx 0.32.5.dev20261030+1ba7f969a @ 1ba7f969a; mlx-vlm 0.7.11 @ 918763c68; transformers 5.22.1 | Claude, 2026-10-30 | python -m mlx_vlm.generate --model mlx-community/llm-jp-4-vl-9b-mlx-4bit --revision 9c056d48b --image &lt;original 63MP JPEG, sha256 ecdd79a7...&gt; --prompt &lt;recorded prompt&gt; --max-tokens 1000 --temperature 0.0 --top-p 1.0 --top-k 0 --seed 0 --prefill-step-size 2048 --trust-remote-code reproduced the harness output byte-for-byte: '<\|channel\|> analysis<\|message\|> ...' visible in decoded text, 29 tokens; <\|channel\|>(9)/<\|message\|>(12) are special:true in tokenizer.json but are not stripped, and the processor has no clean_output/Harmony channel parser. Rendered-prompt and effective-argument digests added 2026-10-30 from the harness record, not measured natively: the native flags above are the recorded effective arguments, the llm-jp template has no date or time variable, and the output matched byte-for-byte. |

</details>

## Human accuracy notes

0 of 42 outputs reviewed by a person for this exact image, model revision and
output (accuracy_notes.yaml); the others are unreviewed; 1 note for other
images or models. Each note is a person's judgement against the image, not one
of the mechanical checks.

## Observation clusters

Observation signatures shared by two or more results requiring review.

| Observed result | Models |
| --- | --- |
| Response repeats the same text; Generation was stopped early after sustained repeated output; Repeated keyword entries | [mlx-community/InternVL3_5-1B-4bit](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-internvl35-1b-4bit), [mlx-community/SmolVLM2-2.2B-Instruct-mlx](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-smolvlm2-22b-instruct-mlx) |
| Unrecognised model control tokens remain visible; Required labelled fields not detected; Response appears cut off at the token limit; Conversation-role control tokens remain visible | [mlx-community/Muse-Glimmer-30B-OptiQ-4bit](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-muse-glimmer-30b-optiq-4bit), [thinkingmachines/Inkling-2-Mini](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-thinkingmachines-inkling-2-mini) |

## Completed attempts requiring review

*History* dates each observation (a crash counts as one) over this model's
retained runs: 51 earlier retained runs from git
`HEAD:src/output/results.jsonl`, back to 2026-08-30; older runs were not read.
A run that did not attempt the model is skipped, and a report-only correction
of a run counts once. "Last N runs" and "N runs since" count consecutive runs
ending with this one; "first" is the earliest run read that showed it. The
table shows each model's longest-running observation; every observation's
dates are under *History by observation*.

| Model | Mechanical checks | History | Observed result | Evidence |
| --- | --- | --- | --- | --- |
| mlx-community/InternVL3_5-1B-4bit | major concerns: generation | duplicate keywords: 5 runs since 2026-11-16; +2 more, newest back this run | Response repeats the same text; Generation was stopped early after sustained repeated output; Duplicate keywords: lights, lights on | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-internvl35-1b-4bit) |
| mlx-community/SmolVLM2-2.2B-Instruct-mlx | major concerns: generation | all 3: back this run | Response repeats the same text; Generation was stopped early after sustained repeated output; Duplicate keywords: ferry, dock, ship, harbor, mooring, mooring post, harbor scene, nighttime, water reflection, water transport, transportation, vessel | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-smolvlm2-22b-instruct-mlx) |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | major concerns: answer format | all 2: 42+ runs since 2026-09-12 or earlier | Unrecognised model control tokens remain visible; Required labelled fields not detected: title, description, keywords | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-llm-jp-4-vl-9b-mlx-4bit) |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | major concerns: answer format | all 4: 2 runs since 2026-11-27 | Unrecognised model control tokens remain visible; Required labelled fields not detected: title, description; Response appears cut off at the token limit; Conversation-role control tokens remain visible | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-muse-glimmer-30b-optiq-4bit) |
| thinkingmachines/Inkling-2-Mini | major concerns: answer format | all 4: 2+ runs since 2026-11-27 or earlier | Unrecognised model control tokens remain visible; Required labelled fields not detected: title, description, keywords; Response appears cut off at the token limit; Conversation-role control tokens remain visible | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-thinkingmachines-inkling-2-mini) |
| mlx-community/MiniCPM-o-4_5-4bit | major concerns: generation | all 2: back this run | Response appears cut off at the token limit; Internal reasoning block appears incomplete | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-minicpm-o-45-4bit) |

<details>
<summary>History by observation</summary>

| Model | Observation | Persistence |
| --- | --- | --- |
| mlx-community/InternVL3_5-1B-4bit | duplicate keywords | last 5 runs (since 2026-11-16), first 2026-10-04 |
| mlx-community/InternVL3_5-1B-4bit | repeated text | last 3 runs (since 2026-11-21), first 2026-10-04 |
| mlx-community/InternVL3_5-1B-4bit | stopped early: repeating | back this run, first 2026-10-04 |
| mlx-community/SmolVLM2-2.2B-Instruct-mlx | duplicate keywords | back this run, first 2026-10-11 |
| mlx-community/SmolVLM2-2.2B-Instruct-mlx | repeated text | back this run, first 2026-08-30 |
| mlx-community/SmolVLM2-2.2B-Instruct-mlx | stopped early: repeating | back this run, first 2026-08-30 |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | labelled fields not detected | last 42+ runs (since 2026-09-12 or earlier) |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | control tokens visible | last 42+ runs (since 2026-09-12 or earlier) |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | labelled fields not detected | last 2 runs (since 2026-11-27), first 2026-09-06 |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | role tokens visible | last 2 runs (since 2026-11-27), first 2026-09-06 |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | cut off at token limit | last 2 runs (since 2026-11-27), first 2026-09-06 |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | control tokens visible | last 2 runs (since 2026-11-27), first 2026-09-13 |
| thinkingmachines/Inkling-2-Mini | labelled fields not detected | last 2+ runs (since 2026-11-27 or earlier) |
| thinkingmachines/Inkling-2-Mini | role tokens visible | last 2+ runs (since 2026-11-27 or earlier) |
| thinkingmachines/Inkling-2-Mini | cut off at token limit | last 2+ runs (since 2026-11-27 or earlier) |
| thinkingmachines/Inkling-2-Mini | control tokens visible | last 2+ runs (since 2026-11-27 or earlier) |
| mlx-community/MiniCPM-o-4_5-4bit | incomplete thinking block | back this run, first 2026-11-20 |
| mlx-community/MiniCPM-o-4_5-4bit | cut off at token limit | back this run, first 2026-11-20 |

</details>

## Completions without detected concerns

27 completions without detected concerns; 9 more completed with answer-format or hint-reuse observations only (not maintainer issues). See the [full model gallery](https://github.com/jrp2014/check_models/blob/main/src/output/reports/model_gallery.md).

## Run context

- *Image:* JPEG, 9,984 x 5,616 pixels, 60,414,119 bytes
- *Generation: max_tokens:* 1000
- *Generation: prefill_step_size:* 2048
- *Generation: seed:* 0
- *Trust remote code:* true
- *check_models version:* 0.17.147
- *check_models revision:* 66bfcbc700666fa079698711e96b9373ee58bfbb
- *check_models source dirty:* false
- *mlx-vlm:* 0.8.3
- *mlx-vlm source revision:* d3effe6db7dbb16747529738b985709da36b864f
- *mlx:* 0.33.0.dev20261204+f581aec46
- *mlx source revision:* f581aec46
- *transformers:* 5.26.0
- *macOS Version:* 27.2.1
- *GPU/Chip:* Apple M5 Max
- *Python Version:* 3.14.7

## Full artifacts

**Evidence links** target the repository's mutable main branch: they show this
run only once these artifacts are committed, and a later run's commit replaces
them. Before sharing upstream, pin them to the commit that published these
artifacts.

| Artifact | Link |
| --- | --- |
| Diagnostics | [diagnostics.md](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md) |
| Model gallery | [model_gallery.md](https://github.com/jrp2014/check_models/blob/main/src/output/reports/model_gallery.md) |
| Results JSONL | [results.jsonl](https://github.com/jrp2014/check_models/blob/main/src/output/results.jsonl) |
| Environment | [environment.log](https://github.com/jrp2014/check_models/blob/main/src/output/environment.log) |
| Log | [check_models.log](https://github.com/jrp2014/check_models/blob/main/src/output/check_models.log) |
