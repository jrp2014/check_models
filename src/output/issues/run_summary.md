# mlx-vlm compatibility findings across 42 cached vision-language models

**For mlx-vlm maintainers:** no crashes need action; 6 other results need
reproducing with mlx-vlm alone before anything is reported.

**Completed models:** 28 with no mechanical observations, 8 with answer-format
or hint-reuse observations only (labels or form, or text reused from the
prompt's hints, which is allowed), and 6 with observations mlx-vlm can produce
(such as repetition, missing final answers or visible control tokens); only
those 6 are candidates for native reproduction.

## Run summary

- *Run started:* 2026-12-11 16:42:28 GMT
- *Run finished:* 2026-12-11 16:58:46 GMT
- *Run duration:* 16m 17s
- *Time by phase:* generation 833s, model load 85s, prompt prep 33s, cleanup
  5s, outside the model loop 21s
- *Evaluation lane:* assisted
- *Prompt hints:* the image's description and keyword hints were included in
  the prompt, so field content may be copied from them rather than seen
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Input image:* JPEG, 9,984 x 6,656 pixels (66.5 MP), 38.9 MB
- *Models attempted:* 42
- *Sampling settings:* checkpoint generation_config.json values for 18 of 42
  completed models where the command line left them unset; harness defaults
  elsewhere
- *Completed:* 42
- *Crashed:* 0
- *Indeterminate:* 0
- *Crashes requiring action:* 0
- *Other results requiring review:* 6
- *Reached token limit:* 2 (2 with incomplete output)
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
- Capture date/time: 2026-12-05 17:11:56 UTC+01:00
- GPS: 51.613861°N, 0.640621°W

Descriptive hints:
- Description hint: Vehicles drive along a high street illuminated with Christmas lights and snowflake decorations suspended across the road at dusk in Beaconsfield, Buckinghamshire, England.
- Keyword hints: Adobe Stock, Any Vision, Car, Cars, Driving, England, Headlights, High Street, Pavement, Pedestrian, Road Sign, SUV, Street Scene, Town, Town Centre, Traffic, Traffic Light, United Kingdom, architecture, british town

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

- *Baseline:* 09a63957:src/output/results.jsonl
- *Baseline run timestamp:* 2026-12-04 14:23:40 GMT
- *Baseline check_models:* 0.17.147 @ 66bfcbc70
- *Baseline mlx:* 0.33.0.dev20261204+f581aec46 @ f581aec46
- *Baseline mlx-vlm:* 0.8.3 @ d3effe6db
- *Baseline transformers:* 5.26.0
- *Baseline python:* 3.14.7
- *Baseline hardware:* Apple M5 Max, 40 GPU cores, 128.0 GB RAM
- *Earlier retained runs on this mlx version:* none recorded on
  0.33.0.dev20261211+245dac147

**Not directly comparable** — output, quality and performance comparisons are
withheld because the runs differ in: prompt differs; image differs (sha256
50066338707e… → 01d153b51fcb…). The roster, revisions and upstream changes
below are facts about the runs and are still shown.

Model revisions changed since the baseline (their rows below reflect a
different snapshot, not only a different run):
`ibm-granite/granite-vision-4.1-4b` 12e928afb → d5c696eaa,
`thinkingmachines/Inkling-2-Mini` c9d028302 → fcd43a424

Run environment: current run detected GPU activity outside harness inference
at the checks around 9 of 42 models (up to 20%).

<details>
<summary>mlx: 43 upstream commit(s) since the baseline (f581aec46..245dac147)</summary>

- 245dac147 [Metal] Avoid qdot_safe fallback for group-aligned K in affine_qmv
  (#5100)
- b7674a686 Clean up streams if eval's final loop throws (#5114)
- 4bd10b477 Record container sizes in the compile cache key (#5113)
- c22548bf9 [jaccl] Fix MeshGroup teardown order, failed MR cleanup, and
  Config init (#5096)
- d6c8461fa Fix Metal event use-after-free when eval hits allocation failure
  (#5084)
- d7fe877d2 [Metal] Support mask in fused gated_delta_update (#5102)
- f76610aba Fix kernel key collision between constants (#5112)
- b38ebf459 [CUDA] Fall back to 2 stages when the TF32 grouped GEMM exceeds
  shared memory (#5069)
- 50453a4f7 Avoid unnecessary inf checks after softmax in SDPA fallback
  (#5101)
- a506cf66f Keep elu and selu gradients finite on positive exp overflow
  (#5104)
- 2cb6345d6 Fix Windows CI failure (#5110)
- 14e9a5650 Support sequence source and destination in moveaxis (#5085)
- d50428e49 Use the current thread's stream in import_function (#5094)
- 7b354d62c Fix ParallelFileReader crash when loading a missing file (#5091)
- 40b4d19f3 [CUDA] Add 256-wide cuDNN SDPA for forward prefill (#5083)
- ... and 28 more (see results.jsonl)

</details>

<details>
<summary>mlx-vlm: 59 upstream commit(s) since the baseline (d3effe6db..502f350f3)</summary>

- 502f350f Merge pull request #2942 from blazkepa/qsa-indexed-tail-lanes
- f100d9af Test indexed QSA attention across incomplete tail lengths
- 499b8098 Attend the whole incomplete tail in the indexed QSA kernel
- b62c1b58 Merge pull request #2890 from blazkepa/moe-offload-sorted-prefill
- 590f0d18 Merge pull request #2892 from
  charlesberret/fix/moe-offload-inkling2
- 694f3e4c Preserve resident routing and bound MoE offload temporaries
- b864df1e Fix short Inkling 2 offload prefill and respect checkpoint
  quantization
- acd49e36 Merge pull request #2875 from blazkepa/moe-offload-skip-mtp
- 86140628 Merge pull request #2919 from
  mufeng05/fix/masked-scatter-int32-followup
- e95167af Merge pull request #2903 from
  physicalfleet-dev-team/smolvla-support
- 4a3ebcc5 Merge pull request #2937 from
  RichCorbett/sandbox-chat-template-rendering
- c82c9180 Merge pull request #2915 from
  TINGyu123644/fix/dots-ocr-nonuser-string-content
- 09109cbf Guard private namespace fields in chat templates
- 26dff4d8 Merge pull request #2898 from
  nabeelbaghoor/fix/2891-v1-rerank-never-clears-the-mlx-cache
- a47b13fc Keep Responses API tool normalization model-independent
- ... and 44 more (see results.jsonl)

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
| mlx-community/AREX-2-4bit | no concerns detected | 75.05s | 30.2 tok/s | 21 | 16,599 / 751 | 18 (10 from hints) | 28% | none | - |
| mlx-community/aya-vision-8b-4bit | no concerns detected | 5.00s | 102 tok/s | 6.5 | 2,090 / 136 | 18 (10 from hints) | 24% | none | - |
| mlx-community/diffusiongemma-26B-A4B-it-mxfp8 | no concerns detected | 7.68s | 59.4 tok/s | 28 | 592 / 78 | 14 (10 from hints) | 45% | none | - |
| mlx-community/gemma-4-12B-it-4bit | no concerns detected | 5.51s | 63.3 tok/s | 7.8 | 596 / 114 | 18 (9 from hints) | 33% | none | - |
| mlx-community/gemma-4-26b-a4b-it-4bit | no concerns detected | 4.84s | 132 tok/s | 16 | 596 / 109 | 17 (10 from hints) | 37% | none | - |
| mlx-community/gemma-4-e4b-it-4bit | no concerns detected | 3.88s | 123 tok/s | 6.0 | 592 / 77 | 13 (7 from hints) | 0% | none | - |
| mlx-community/granite-4.0-3b-vision-4bit | no concerns detected | 3.18s | 184 tok/s | 4.7 | 1,374 / 105 | 20 (8 from hints) | 41% | none | - |
| mlx-community/InternVL3-14B-4bit | no concerns detected | 6.05s | 56.9 tok/s | 10 | 2,109 / 79 | 15 (8 from hints) | 31% | none | - |
| mlx-community/MiniCPM-o-4_5-4bit | no concerns detected | 12.16s | 102 tok/s | 7.0 | 383 / 982 | 18 (10 from hints) | 25% | none | - |
| mlx-community/MiniCPM-V-4.7-1B-4bit | no concerns detected | 5.14s | 313 tok/s | 3.7 | 928 / 377 | 17 (5 from hints) | 23% | none | - |
| mlx-community/MiniCPM-V-4.7-35B-A3B-4bit | no concerns detected | 15.50s | 86.9 tok/s | 25 | 928 / 925 | 18 (8 from hints) | 35% | none | - |
| mlx-community/Ministral-3-14B-Instruct-2512-mxfp4 | no concerns detected | 6.38s | 66.1 tok/s | 13 | 2,924 / 112 | 17 (7 from hints) | 0% | none | - |
| mlx-community/Ministral-3-3B-Instruct-2512-4bit | no concerns detected | 3.51s | 191 tok/s | 7.7 | 2,923 / 126 | 13 (0 from hints) | 0% | none | - |
| mlx-community/Mistral-Small-4-119B-2603-4bit | no concerns detected | 21.74s | 76.7 tok/s | 73 | 2,403 / 110 | 18 (10 from hints) | 0% | none | - |
| mlx-community/Molmo2-8B-4bit | no concerns detected | 7.12s | 71.2 tok/s | 8.1 | 1,520 / 152 | 22 (15 from hints) | 21% | none | - |
| mlx-community/North-Micro-Vision-Instruct-4bit | no concerns detected | 5.03s | 214 tok/s | 3.8 | 4,081 / 117 | 15 (7 from hints) | 48% | none | - |
| mlx-community/Phi-3.5-vision-instruct-bf16 | no concerns detected | 5.58s | 56.0 tok/s | 9.3 | 1,133 / 167 | 18 (9 from hints) | 12% | none | - |
| mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit | no concerns detected | 24.45s | 73.1 tok/s | 26 | 12,786 / 117 | 19 (11 from hints) | 15% | none | - |
| mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit | no concerns detected | 42.06s | 92.5 tok/s | 23 | 16,543 / 148 | 26 (14 from hints) | 23% | none | - |
| mlx-community/Qwen3-VL-8B-Instruct-4bit | no concerns detected | 42.58s | 69.0 tok/s | 11 | 16,543 / 106 | 21 (13 from hints) | 18% | none | - |
| mlx-community/Qwen3.5-35B-A3B-4bit | no concerns detected | 49.00s | 112 tok/s | 25 | 16,557 / 911 | 18 (6 from hints) | 12% | none | - |
| mlx-community/Qwen3.6-35B-A3B-4bit | no concerns detected | 49.03s | 115 tok/s | 25 | 16,557 / 929 | 19 (6 from hints) | 62% | none | - |
| mlx-community/Qwen3.8-27B-nvfp4 | no concerns detected | 88.29s | 28.5 tok/s | 21 | 16,599 / 834 | 17 (7 from hints) | 0% | none | - |
| nativ-community/Mage-VL-OptiQ-4bit | no concerns detected | 4.58s | 129 tok/s | 5.4 | 4,206 / 86 | 13 (7 from hints) | 71% | none | - |
| nativ-community/Mistral-Small-3.2-24B-Instruct-2506-4bit | no concerns detected | 7.12s | 35.6 tok/s | 18 | 1,270 / 108 | 19 (9 from hints) | 59% | none | - |
| nativ-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit | no concerns detected | 12.21s | 169 tok/s | 23 | 3,625 / 923 | 14 (6 from hints) | 0% | none | - |
| nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | no concerns detected | 79.16s | 30.5 tok/s | 87 | 3,624 / 922 | 18 (10 from hints) | 48% | none | - |
| TechnoBaptist/Ternary-Bonsai-2-27B-mlx-2bit | no concerns detected | 91.01s | 35.6 tok/s | 17 | 16,599 / 939 | 18 (10 from hints) | 0% | none | - |
| ibm-granite/granite-vision-4.1-4b | concerns detected | 5.40s | 63.7 tok/s | 9.7 | 1,374 / 96 | 16 (5 from hints) | 100% | prompt hint repeated | - |
| LiquidAI/LFM2.5-VL-450M-MLX-bf16 | concerns detected | 2.19s | 522 tok/s | 1.6 | 2,111 / 105 | 22 (7 from hints) | 20% | duplicate keywords | - |
| mlx-community/GLM-4.6V-Flash-4bit | concerns detected | 12.13s | 78.1 tok/s | 8.8 | 6,444 / 306 | 12 (6 from hints) | 100% | prompt hint repeated | - |
| mlx-community/LFM2.5-VL-3B-OptiQ-4bit | concerns detected | 3.23s | 213 tok/s | 3.9 | 2,103 / 90 | 17 (16 from hints) | 94% | prompt hint repeated | - |
| mlx-community/SmolVLM2-2.2B-Instruct-mlx | concerns detected | 3.98s | 120 tok/s | 5.6 | 1,423 / 140 | 19 (19 from hints) | 100% | prompt hint repeated | - |
| mlx-community/FastVLM-0.5B-bf16 | major concerns: answer format | 3.96s | 388 tok/s | 1.8 | 330 / 38 | - | 39% of answer | labelled fields not detected | - |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | major concerns: answer format | 3.07s | 109 tok/s | 6.7 | 2,197 / 16 | - | 0% of answer | control tokens visible; labelled fields not detected | not yet checked (earlier check out of date) |
| mlx-community/MolmoPoint-8B-4bit | major concerns: answer format | 9.04s | 30.1 tok/s | 13 | 3,122 / 91 | - | 8% of answer | labelled fields not detected | - |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | major concerns: answer format | 50.82s | 24.7 tok/s | 25 | 4,401 / 1,000 | 21 (0 from hints) | - | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible; duplicate keywords | not yet checked |
| mlx-community/nanoLLaVA-1.5-4bit | major concerns: answer format | 2.31s | 430 tok/s | 1.8 | 326 / 137 | - | 26% | labelled fields not detected | - |
| thinkingmachines/Inkling-2-Mini | major concerns: answer format | 160.39s | 33.2 tok/s | 37 | 42,092 / 1,000 | - | 0% | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible | not yet checked |
| mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit | major concerns: generation | 7.96s | 132 tok/s | 19 | 1,632 / 475 | 41 (7 from hints) | 28% | repeated text; stopped early: repeating; duplicate keywords | not yet checked |
| mlx-community/InternVL3_5-1B-4bit | major concerns: generation | 2.78s | 449 tok/s | 2.1 | 2,112 / 225 | 74 (12 from hints) | 15% | repeated text; stopped early: repeating; duplicate keywords | not yet checked |
| sahilchachra/LensVLM-9B-MXFP4 | major concerns: generation | 7.17s | 100 tok/s | 7.4 | 1,869 / 328 | 44 (18 from hints) | 100% | repeated text; duplicate keywords; prompt hint repeated | not yet checked |

## Native reproduction checks

Recorded in native_repro_notes.yaml for this run's model revisions, builds
(mlx 0.33.0.dev20261211+245dac147 @ 245dac147; mlx-vlm 0.8.4 @ 502f350f3;
transformers 5.27.1) and experiment inputs (image, prompt, generation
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
| Response repeats the same text; Generation was stopped early after sustained repeated output; Repeated keyword entries | [mlx-community/InternVL3_5-1B-4bit](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-internvl35-1b-4bit), [mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-ernie-45-vl-28b-a3b-thinking-4bit) |

## Completed attempts requiring review

*History* dates each observation (a crash counts as one) over this model's
retained runs: 52 earlier retained runs from git
`HEAD:src/output/results.jsonl`, back to 2026-08-30; older runs were not read.
A run that did not attempt the model is skipped, and a report-only correction
of a run counts once. "Last N runs" and "N runs since" count consecutive runs
ending with this one; "first" is the earliest run read that showed it. The
table shows each model's longest-running observation; every observation's
dates are under *History by observation*.

| Model | Mechanical checks | History | Observed result | Evidence |
| --- | --- | --- | --- | --- |
| mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit | major concerns: generation | duplicate keywords: back this run; +2 more, newest not in earlier runs read | Response repeats the same text; Generation was stopped early after sustained repeated output; Duplicate keywords: uktown, uktown centre, uk street, uk town, uk town centre | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-ernie-45-vl-28b-a3b-thinking-4bit) |
| mlx-community/InternVL3_5-1B-4bit | major concerns: generation | duplicate keywords: 6 runs since 2026-11-16; +2 more, newest 2 runs since 2026-12-04 | Response repeats the same text; Generation was stopped early after sustained repeated output; Duplicate keywords: snowflakes, evening, street scene, uk, cars, driving, traffic, town center, traffic light, suv, street, holiday, christmas, town | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-internvl35-1b-4bit) |
| sahilchachra/LensVLM-9B-MXFP4 | major concerns: generation | prompt hint repeated: 2 runs since 2026-12-04; +2 more, newest not in earlier runs read | Response repeats the same text; Duplicate keywords: adobe stock, any vision, car, cars, driving, england, headlights, high street, pavement, pedestrian, road sign, suv, street scene, town, town centre, traffic, traffic light, united kingdom, think, buckinghamshire; Repeats the prompt's hint text: description | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-sahilchachra-lensvlm-9b-mxfp4) |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | major concerns: answer format | all 2: 43+ runs since 2026-09-12 or earlier | Unrecognised model control tokens remain visible; Required labelled fields not detected: title, description, keywords | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-llm-jp-4-vl-9b-mlx-4bit) |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | major concerns: answer format | labelled fields not detected: 3 runs since 2026-11-27; +4 more, newest back this run | Unrecognised model control tokens remain visible; Required labelled fields not detected: title, description; Response appears cut off at the token limit; Conversation-role control tokens remain visible; Duplicate keywords: buckinghamshire | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-muse-glimmer-30b-optiq-4bit) |
| thinkingmachines/Inkling-2-Mini | major concerns: answer format | all 4: 3+ runs since 2026-11-27 or earlier | Unrecognised model control tokens remain visible; Required labelled fields not detected: keywords; Response appears cut off at the token limit; Conversation-role control tokens remain visible | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-thinkingmachines-inkling-2-mini) |

<details>
<summary>History by observation</summary>

| Model | Observation | Persistence |
| --- | --- | --- |
| mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit | duplicate keywords | back this run, first 2026-09-12 |
| mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit | repeated text | not in earlier runs read |
| mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit | stopped early: repeating | back this run, first 2026-09-25 |
| mlx-community/InternVL3_5-1B-4bit | duplicate keywords | last 6 runs (since 2026-11-16), first 2026-10-04 |
| mlx-community/InternVL3_5-1B-4bit | repeated text | last 4 runs (since 2026-11-21), first 2026-10-04 |
| mlx-community/InternVL3_5-1B-4bit | stopped early: repeating | last 2 runs (since 2026-12-04), first 2026-10-04 |
| sahilchachra/LensVLM-9B-MXFP4 | duplicate keywords | not in earlier runs read |
| sahilchachra/LensVLM-9B-MXFP4 | prompt hint repeated | last 2 runs (since 2026-12-04), first 2026-10-10 or earlier |
| sahilchachra/LensVLM-9B-MXFP4 | repeated text | not in earlier runs read |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | labelled fields not detected | last 43+ runs (since 2026-09-12 or earlier) |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | control tokens visible | last 43+ runs (since 2026-09-12 or earlier) |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | duplicate keywords | back this run, first 2026-09-06 |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | labelled fields not detected | last 3 runs (since 2026-11-27), first 2026-09-06 |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | role tokens visible | last 3 runs (since 2026-11-27), first 2026-09-06 |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | cut off at token limit | last 3 runs (since 2026-11-27), first 2026-09-06 |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | control tokens visible | last 3 runs (since 2026-11-27), first 2026-09-13 |
| thinkingmachines/Inkling-2-Mini | labelled fields not detected | last 3+ runs (since 2026-11-27 or earlier) |
| thinkingmachines/Inkling-2-Mini | role tokens visible | last 3+ runs (since 2026-11-27 or earlier) |
| thinkingmachines/Inkling-2-Mini | cut off at token limit | last 3+ runs (since 2026-11-27 or earlier) |
| thinkingmachines/Inkling-2-Mini | control tokens visible | last 3+ runs (since 2026-11-27 or earlier) |

</details>

## Completions without detected concerns

28 completions without detected concerns; 8 more completed with answer-format or hint-reuse observations only (not maintainer issues). See the [full model gallery](https://github.com/jrp2014/check_models/blob/main/src/output/reports/model_gallery.md).

## Run context

- *Image:* JPEG, 9,984 x 6,656 pixels, 38,919,839 bytes
- *Generation: max_tokens:* 1000
- *Generation: prefill_step_size:* 2048
- *Generation: seed:* 0
- *Trust remote code:* true
- *check_models version:* 0.17.147
- *check_models revision:* 09a639577305d5637663ec940e7f7d0e533710d9
- *check_models source dirty:* false
- *mlx-vlm:* 0.8.4
- *mlx-vlm source revision:* 502f350f3aa86d38e1bf34f2d6cc4884e432f04f
- *mlx:* 0.33.0.dev20261211+245dac147
- *mlx source revision:* 245dac147
- *transformers:* 5.27.1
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
