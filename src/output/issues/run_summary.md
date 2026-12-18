# mlx-vlm compatibility findings across 42 cached vision-language models

**For mlx-vlm maintainers:** no crashes need action; 5 other results need
reproducing with mlx-vlm alone before anything is reported (4 of 5 unchanged
since the baseline).

**Completed models:** 28 with no mechanical observations, 9 with answer-format
or hint-reuse observations only (labels or form, or text reused from the
prompt's hints, which is allowed), and 5 with observations mlx-vlm can produce
(such as repetition, missing final answers or visible control tokens); only
those 5 are candidates for native reproduction.

## Run summary

- *Run started:* 2026-12-18 15:33:18 GMT
- *Run finished:* 2026-12-18 15:51:40 GMT
- *Run duration:* 18m 21s
- *Time by phase:* generation 943s, model load 95s, prompt prep 34s, cleanup
  5s, outside the model loop 23s
- *Evaluation lane:* assisted
- *Prompt hints:* the image's description and keyword hints were included in
  the prompt, so field content may be copied from them rather than seen
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Input image:* JPEG, 9,984 x 6,656 pixels (66.5 MP), 38.9 MB
- *Provenance:* run captured by check_models 0.17.147 @ 355f460b0 (uncommitted
  changes); report rendered by 0.17.147 @ 355f460b0 (uncommitted changes);
  original assessments retained
- *Models attempted:* 42
- *Sampling settings:* checkpoint generation_config.json values for 18 of 42
  completed models where the command line left them unset; harness defaults
  elsewhere
- *Completed:* 42
- *Crashed:* 0
- *Indeterminate:* 0
- *Crashes requiring action:* 0
- *Other results requiring review:* 5
- *Reached token limit:* 2 (2 with incomplete output)
- *Stopped early for repetition:* 1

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

- *Baseline:* 355f460b:src/output/results.jsonl
- *Baseline run timestamp:* 2026-12-11 16:58:46 GMT
- *Baseline check_models:* 0.17.147 @ 09a639577
- *Baseline mlx:* 0.33.0.dev20261211+245dac147 @ 245dac147
- *Baseline mlx-vlm:* 0.8.4 @ 502f350f3
- *Baseline transformers:* 5.27.1
- *Baseline python:* 3.14.7
- *Baseline hardware:* Apple M5 Max, 40 GPU cores, 128.0 GB RAM
- *Earlier retained runs on this mlx version:* none recorded on
  0.33.0.dev20261218+e3bfb8322
- *Models compared:* 42
- *Identical generated text:* 20 of 42 completed in both
- *Generated text changed:* 22 models (listed below)
- *Text changed, by decoding:* greedy 9 of 24; sampled, same settings and seed
  13 of 18
- *Greedy text changed, by checkpoint quantization:* quantized 9 of 19; not
  quantized 0 of 5
- *Generation tok/s ratio (now/baseline):* 0.996 over 40 models; lowest 0.67
  (mlx-community/diffusiongemma-26B-A4B-it-mxfp8), highest 1.05
  (mlx-community/MolmoPoint-8B-4bit)
- *Prefill tok/s ratio (now/baseline):* 0.881 over 42 models; lowest 0.39
  (nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4), highest 1.10
  (mlx-community/LFM2.5-VL-3B-OptiQ-4bit)
- *Throughput noise band:* fixed ±15% fallback (insufficient history)

Run environment: macOS changed since the baseline: 27.2.1 → 27.3; current run
detected GPU activity outside harness inference at the checks around 5 of 42
models (up to 37%); baseline run detected GPU activity outside harness
inference at the checks around 9 of 42 models (up to 20%).

| Model | Execution | Usability | Observation delta |
| --- | --- | --- | --- |
| mlx-community/MiniCPM-V-4.7-1B-4bit | completed | no concerns detected → concerns detected | +duplicate keywords |
| mlx-community/diffusiongemma-26B-A4B-it-mxfp8 | completed | no concerns detected → concerns detected | +duplicate keywords |
| mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit | completed | major concerns → no concerns detected | -duplicate keywords; -repeated text; -stopped early: repeating |
| mlx-community/GLM-4.6V-Flash-4bit | completed | concerns detected → no concerns detected | -prompt hint repeated |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | completed | major concerns | -duplicate keywords |

<details>
<summary>Generated text changed for 22 models</summary>

| Model | Decoding | Weights | Shared prefix (chars) | Length (chars) | Output tokens | Prompt token count |
| --- | --- | --- | --- | --- | --- | --- |
| mlx-community/granite-4.0-3b-vision-4bit | greedy | 4-bit affine | 410 | 507 → 469 | 105 → 95 | same |
| mlx-community/gemma-4-26b-a4b-it-4bit | sampled | 4-bit affine | 312 | 550 → 549 | 109 → 110 | same |
| mlx-community/Ministral-3-3B-Instruct-2512-4bit | greedy | 4-bit affine | 29 | 592 → 536 | 126 → 113 | same |
| nativ-community/Mage-VL-OptiQ-4bit | greedy | 4-bit affine | 379 | 411 → 405 | 86 → 84 | same |
| mlx-community/gemma-4-12B-it-4bit | sampled | 4-bit affine | 162 | 563 → 534 | 114 → 108 | same |
| mlx-community/MiniCPM-V-4.7-1B-4bit | greedy | 4-bit affine | 263 | 1,541 → 1,749 | 377 → 422 | same |
| mlx-community/diffusiongemma-26B-A4B-it-mxfp8 | greedy | 8-bit mxfp8 | 33 | 376 → 366 | 78 → 78 | same |
| mlx-community/MiniCPM-o-4_5-4bit | sampled | 4-bit affine | 153 | 4,326 → 2,241 | 982 → 482 | same |
| mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit | sampled | 4-bit affine | 405 | 1,811 → 1,720 | 475 → 447 | same |
| mlx-community/Molmo2-8B-4bit | greedy | 4-bit affine | 394 | 727 → 729 | 152 → 151 | same |
| nativ-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit | sampled | 4-bit affine | 391 | 3,416 → 3,117 | 923 → 827 | same |
| mlx-community/MiniCPM-V-4.7-35B-A3B-4bit | sampled | 4-bit affine | 17 | 3,855 → 3,247 | 925 → 772 | same |
| mlx-community/Mistral-Small-4-119B-2603-4bit | greedy | 4-bit affine | 32 | 487 → 446 | 110 → 100 | same |
| mlx-community/GLM-4.6V-Flash-4bit | sampled | 4-bit affine | 521 | 1,363 → 1,384 | 306 → 313 | same |
| mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit | greedy | 4-bit affine | 6 | 583 → 619 | 117 → 128 | same |
| mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit | sampled | 4-bit affine | 37 | 690 → 648 | 148 → 151 | same |
| mlx-community/Qwen3-VL-8B-Instruct-4bit | sampled | 4-bit affine | 217 | 523 → 500 | 106 → 98 | same |
| mlx-community/Qwen3.6-35B-A3B-4bit | sampled | 4-bit affine | 457 | 3,683 → 3,665 | 929 → 937 | same |
| mlx-community/Qwen3.5-35B-A3B-4bit | sampled | 4-bit affine | 54 | 3,407 → 3,543 | 911 → 916 | same |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | sampled | 4-bit affine | 1,458 | 4,247 → 4,280 | 1,000 → 1,000 | same |
| mlx-community/AREX-2-4bit | greedy | 4-bit affine | 802 | 2,993 → 2,707 | 751 → 656 | same |
| thinkingmachines/Inkling-2-Mini | sampled | not quantized | 363 | 4,331 → 3,783 | 1,000 → 1,000 | same |

</details>

Generation tok/s outside the expected band for 2 models (mlx changed since the
baseline: 245dac147..e3bfb8322):

| Model | Baseline tok/s | Now tok/s | Ratio | Expected band |
| --- | --- | --- | --- | --- |
| mlx-community/diffusiongemma-26B-A4B-it-mxfp8 | 59.4 | 39.7 | 0.67 | 50.5-68.4 (fallback) |
| thinkingmachines/Inkling-2-Mini | 33.2 | 27.0 | 0.81 | 28.2-38.1 (fallback) |

Largest prefill changes outside 0.85-1.15x (prefill seconds are prompt tokens
divided by prefill tok/s; one timed generation per sweep, so observations, not
demonstrated speed changes):

| Model | Baseline prefill s | Now prefill s | Prefill tok/s ratio |
| --- | --- | --- | --- |
| nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | 27.88 | 71.87 | 0.39 |
| mlx-community/AREX-2-4bit | 46.20 | 70.47 | 0.66 |
| mlx-community/GLM-4.6V-Flash-4bit | 6.02 | 9.09 | 0.66 |
| mlx-community/InternVL3_5-1B-4bit | 0.40 | 0.55 | 0.72 |
| mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit | 1.32 | 1.81 | 0.73 |

| Model | Baseline peak GB | Now peak GB | Delta |
| --- | --- | --- | --- |
| thinkingmachines/Inkling-2-Mini | 36.9 | 29.6 | -7.2 |

<details>
<summary>mlx: 37 upstream commit(s) since the baseline (245dac147..e3bfb8322)</summary>

- e3bfb8322 Include template parameter names in custom kernel cache key
  (#5177)
- 55d38a9f5 Reorder the computation in the Huber loss function to prevent
  float16 overflow (#5179)
- 4618ec274 Fix compile_simplify merge loop when outer parent is masked
  (#5152)
- f91f0a2c6 [Metal] Fix NaN outputs in MXFP4 NAX kernels (#5176)
- c543a1aa9 python: Add matmul, tensordot and vecdot aliases to mx.linalg for
  Array API compatibility (#5159)
- 274bf4f82 Disable MLX_ENABLE_INT8_QMM by default (#5178)
- 10dadff1f Added matmul_norm python api for the Array API (#5153)
- 337169d38 docs: Fix cholesky_inv's upper arg docstring (#5172)
- 807cf1d88 Fix NaN second derivative of tanh for large inputs (#5147)
- d25d9707a [CPU] Support float64 in random.uniform (#5150)
- 61e4d2d5f Make config::update reach threads that already read a key (#5143)
- e01631ca4 [Metal] Fix Fence::wait after an allocation failure (#5162)
- 4c6d207f4 Exported TypeToDtype's conversions with MinGW (#5169)
- f150fed3a Fix flaky FP16 comparison in test_softmax (#5167)
- 3ae922c84 Allow strides inputs for some FFTs on Metal (#5156)
- ... and 22 more (see results.jsonl)

</details>

<details>
<summary>mlx-vlm: 71 upstream commit(s) since the baseline (502f350f3..ec9a75428)</summary>

- ec9a7542 Support clean and verbatim modes for audio transcription (#3002)
- 71e119d6 Reuse matching weight chunks when streaming local checkpoints
  (#3006)
- a02fed97 Cancel attached cluster loads and drain workers before shutdown
  (#3005)
- f1033c4b Merge pull request #2939 from
  mufeng05/fix/qwen3-vl-shared-masked-scatter
- cb9b4e23 Merge pull request #2951 from maxslamdunk/qat-grid-convert
- 82075e0f Merge pull request #2978 from
  mufeng05/fix/masked-scatter-remaining-families
- c8f608d1 Use MLX masked scatter for Gemma and Inkling multimodal inputs
- 17b6dd1d Merge pull request #2984 from lucasnewman/version-085
- e2e29c7a Merge pull request #2981 from
  Goekdeniz-Guelmez/add-ppo-to-VLM-training
- fb3cafd3 Bump version to 0.8.5
- cff0ba44 Expose PPO rewards and dataset support through main's training
  registry
- 3ec5cbf3 Score PPO ratios under the rollout sampler and keep reference KL
  finite
- f4cbd3eb Replay partial PPO buffers at epoch boundaries and count optimizer
  steps and completions accurately
- b2de7b7e Merge main and keep PPO alongside the registered VLM and ASR
  training tasks
- 0eb150a2 feat(ppo): integrate PPO into VLM training and update documentation
- ... and 56 more (see results.jsonl)

</details>

<details>
<summary>mlx-vlm commits touching the affected models' architectures and their imports</summary>

- `mlx-community/granite-4.0-3b-vision-4bit` (`granite4_vision`; imports
  `base.py`, `rope_utils.py`): c8f608d1 Use MLX masked scatter for Gemma and
  Inkling multimodal inputs
- `mlx-community/gemma-4-26b-a4b-it-4bit` (`gemma4`; imports `base.py`,
  `cache.py`, `qwen3_5`, `rope_utils.py`, `switch_layers.py`): f1033c4b Merge
  pull request #2939 from mufeng05/fix/qwen3-vl-shared-masked-scatter;
  c8f608d1 Use MLX masked scatter for Gemma and Inkling multimodal inputs;
  47e3df61 fix(gemma4/gemma3n/inkling): move remaining masked_scatter paths to
  row-wise scatter; a69adacf Merge pull request #2940 from
  Neywa-Labs/pc/nanbeige43; f3d36ff0 Honor Nanbeige padding and KV limits and
  verify loop normalization; 6dae90f2 Merge pull request #2938 from
  lucasnewman/expanded-affine-verify; 9845f429 fix: use the shared
  masked_scatter in the qwen3_vl family; 93c5fdff Accelerate short affine
  verify blocks and preserve Qwen4 layer captures
- `mlx-community/Ministral-3-3B-Instruct-2512-4bit` (`mistral3`; imports
  `base.py`, `cache.py`, `mistral4`, `mistral_large4`, `pixtral`,
  `rope_utils.py`, `switch_layers.py`): c8f608d1 Use MLX masked scatter for
  Gemma and Inkling multimodal inputs; f3d36ff0 Honor Nanbeige padding and KV
  limits and verify loop normalization
- `nativ-community/Mage-VL-OptiQ-4bit` (`mage_vl`; imports `base.py`, `qwen3`,
  `qwen3_vl`, `rope_utils.py`): f1033c4b Merge pull request #2939 from
  mufeng05/fix/qwen3-vl-shared-masked-scatter; c8f608d1 Use MLX masked scatter
  for Gemma and Inkling multimodal inputs; 9845f429 fix: use the shared
  masked_scatter in the qwen3_vl family
- `mlx-community/gemma-4-12B-it-4bit` (`gemma4_unified`; imports `base.py`,
  `gemma4`): c8f608d1 Use MLX masked scatter for Gemma and Inkling multimodal
  inputs; 47e3df61 fix(gemma4/gemma3n/inkling): move remaining masked_scatter
  paths to row-wise scatter
- `mlx-community/MiniCPM-V-4.7-1B-4bit` (`minicpmv4_7`; imports `base.py`,
  `minicpmv4_6`, `qwen3_5_moe`): c8f608d1 Use MLX masked scatter for Gemma and
  Inkling multimodal inputs
- `mlx-community/diffusiongemma-26B-A4B-it-mxfp8` (`diffusion_gemma`; imports
  `base.py`, `cache.py`, `diffusion_visualizer.py`, `gemma4`, `qwen3_vl`,
  `rope_utils.py`, `switch_layers.py`): f1033c4b Merge pull request #2939 from
  mufeng05/fix/qwen3-vl-shared-masked-scatter; c8f608d1 Use MLX masked scatter
  for Gemma and Inkling multimodal inputs; 47e3df61
  fix(gemma4/gemma3n/inkling): move remaining masked_scatter paths to row-wise
  scatter; f3d36ff0 Honor Nanbeige padding and KV limits and verify loop
  normalization; 9845f429 fix: use the shared masked_scatter in the qwen3_vl
  family
- `mlx-community/MiniCPM-o-4_5-4bit` (`minicpmo`; imports `base.py`,
  `cache.py`, `llama`, `qwen3_vl`): f1033c4b Merge pull request #2939 from
  mufeng05/fix/qwen3-vl-shared-masked-scatter; c8f608d1 Use MLX masked scatter
  for Gemma and Inkling multimodal inputs; f3d36ff0 Honor Nanbeige padding and
  KV limits and verify loop normalization; 9845f429 fix: use the shared
  masked_scatter in the qwen3_vl family
- `mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit` (`ernie4_5_moe_vl`;
  imports `base.py`, `cache.py`, `chat_template.py`, `rope_utils.py`,
  `switch_layers.py`): c8f608d1 Use MLX masked scatter for Gemma and Inkling
  multimodal inputs; f3d36ff0 Honor Nanbeige padding and KV limits and verify
  loop normalization
- `mlx-community/Molmo2-8B-4bit` (`molmo2`; imports `base.py`, `cache.py`,
  `chat_template.py`, `rope_utils.py`): c8f608d1 Use MLX masked scatter for
  Gemma and Inkling multimodal inputs; f3d36ff0 Honor Nanbeige padding and KV
  limits and verify loop normalization
- `nativ-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit`
  (`nemotron_h_nano_omni`; imports `base.py`, `interpolate.py`, `nemotron_h`):
  c8f608d1 Use MLX masked scatter for Gemma and Inkling multimodal inputs;
  20801f90 Match Nemotron-H speculative greedy sampling to autoregressive
  decode
- `mlx-community/MiniCPM-V-4.7-35B-A3B-4bit` (`minicpmv4_7`; imports
  `base.py`, `minicpmv4_6`, `qwen3_5_moe`): c8f608d1 Use MLX masked scatter
  for Gemma and Inkling multimodal inputs
- `mlx-community/Mistral-Small-4-119B-2603-4bit` (`mistral3`; imports
  `base.py`, `cache.py`, `mistral4`, `mistral_large4`, `pixtral`,
  `rope_utils.py`, `switch_layers.py`): c8f608d1 Use MLX masked scatter for
  Gemma and Inkling multimodal inputs; f3d36ff0 Honor Nanbeige padding and KV
  limits and verify loop normalization
- `mlx-community/GLM-4.6V-Flash-4bit` (`glm4v`; imports `base.py`,
  `kernels.py`, `mlp.py`, `rope_utils.py`): c8f608d1 Use MLX masked scatter
  for Gemma and Inkling multimodal inputs
- `mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit` (`qwen3_omni_moe`; imports
  `base.py`, `cache.py`, `mlp.py`, `qwen3_vl`, `rope_utils.py`,
  `switch_layers.py`): f1033c4b Merge pull request #2939 from
  mufeng05/fix/qwen3-vl-shared-masked-scatter; c8f608d1 Use MLX masked scatter
  for Gemma and Inkling multimodal inputs; f3d36ff0 Honor Nanbeige padding and
  KV limits and verify loop normalization; 9845f429 fix: use the shared
  masked_scatter in the qwen3_vl family
- `mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit` (`qwen3_vl_moe`; imports
  `base.py`, `cache.py`, `mlp.py`, `qwen3_vl`, `rope_utils.py`,
  `switch_layers.py`): f1033c4b Merge pull request #2939 from
  mufeng05/fix/qwen3-vl-shared-masked-scatter; c8f608d1 Use MLX masked scatter
  for Gemma and Inkling multimodal inputs; a69adacf Merge pull request #2940
  from Neywa-Labs/pc/nanbeige43; f3d36ff0 Honor Nanbeige padding and KV limits
  and verify loop normalization; 5a40ed29 Speed up the Qwen3-VL-MoE vision
  tower with a compiled rotary and a matmul patch embed; 9845f429 fix: use the
  shared masked_scatter in the qwen3_vl family
- `mlx-community/Qwen3-VL-8B-Instruct-4bit` (`qwen3_vl`; imports `base.py`,
  `cache.py`, `mlp.py`, `rope_utils.py`): f1033c4b Merge pull request #2939
  from mufeng05/fix/qwen3-vl-shared-masked-scatter; c8f608d1 Use MLX masked
  scatter for Gemma and Inkling multimodal inputs; f3d36ff0 Honor Nanbeige
  padding and KV limits and verify loop normalization; 9845f429 fix: use the
  shared masked_scatter in the qwen3_vl family
- `mlx-community/Qwen3.6-35B-A3B-4bit` (`qwen3_5_moe`; imports `base.py`,
  `qwen3_5`, `qwen3_vl`, `switch_layers.py`): f1033c4b Merge pull request
  #2939 from mufeng05/fix/qwen3-vl-shared-masked-scatter; c8f608d1 Use MLX
  masked scatter for Gemma and Inkling multimodal inputs; 6dae90f2 Merge pull
  request #2938 from lucasnewman/expanded-affine-verify; 9845f429 fix: use the
  shared masked_scatter in the qwen3_vl family; 93c5fdff Accelerate short
  affine verify blocks and preserve Qwen4 layer captures
- `mlx-community/Qwen3.5-35B-A3B-4bit` (`qwen3_5_moe`; imports `base.py`,
  `qwen3_5`, `qwen3_vl`, `switch_layers.py`): f1033c4b Merge pull request
  #2939 from mufeng05/fix/qwen3-vl-shared-masked-scatter; c8f608d1 Use MLX
  masked scatter for Gemma and Inkling multimodal inputs; 6dae90f2 Merge pull
  request #2938 from lucasnewman/expanded-affine-verify; 9845f429 fix: use the
  shared masked_scatter in the qwen3_vl family; 93c5fdff Accelerate short
  affine verify blocks and preserve Qwen4 layer captures
- `mlx-community/Muse-Glimmer-30B-OptiQ-4bit` (`muse_glimmer`; imports
  `activations.py`, `base.py`, `cache.py`, `rope_utils.py`): c8f608d1 Use MLX
  masked scatter for Gemma and Inkling multimodal inputs; f3d36ff0 Honor
  Nanbeige padding and KV limits and verify loop normalization
- `mlx-community/AREX-2-4bit` (`qwen3_5`; imports `activations.py`, `base.py`,
  `cache.py`, `quantized_verifier.py`, `qwen3_vl`, `rope_utils.py`): f1033c4b
  Merge pull request #2939 from mufeng05/fix/qwen3-vl-shared-masked-scatter;
  c8f608d1 Use MLX masked scatter for Gemma and Inkling multimodal inputs;
  a69adacf Merge pull request #2940 from Neywa-Labs/pc/nanbeige43; f3d36ff0
  Honor Nanbeige padding and KV limits and verify loop normalization; 6dae90f2
  Merge pull request #2938 from lucasnewman/expanded-affine-verify; 9845f429
  fix: use the shared masked_scatter in the qwen3_vl family; 93c5fdff
  Accelerate short affine verify blocks and preserve Qwen4 layer captures
- `thinkingmachines/Inkling-2-Mini` (`inkling2`; imports `base.py`,
  `cache.py`, `inkling`, `interpolate.py`, `masked_quantized.py`,
  `switch_layers.py`): c8f608d1 Use MLX masked scatter for Gemma and Inkling
  multimodal inputs; 47e3df61 fix(gemma4/gemma3n/inkling): move remaining
  masked_scatter paths to row-wise scatter; a2301acb Bound Inkling 2 prefill
  memory and quantize nested KV caches (#2941); f3d36ff0 Honor Nanbeige
  padding and KV limits and verify loop normalization

Context, not attribution: shared generation, sampling and processor code can
change a model without touching its own package.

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
| mlx-community/AREX-2-4bit | no concerns detected | 100.36s | 26.4 tok/s | 21 | 16,599 / 656 | 21 (11 from hints) | 24% | none | - |
| mlx-community/aya-vision-8b-4bit | no concerns detected | 4.95s | 103 tok/s | 6.5 | 2,090 / 136 | 18 (10 from hints) | 24% | none | - |
| mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit | no concerns detected | 8.15s | 135 tok/s | 19 | 1,632 / 447 | 23 (11 from hints) | 22% | none | - |
| mlx-community/gemma-4-12B-it-4bit | no concerns detected | 5.72s | 63.3 tok/s | 7.7 | 596 / 108 | 19 (10 from hints) | 33% | none | - |
| mlx-community/gemma-4-26b-a4b-it-4bit | no concerns detected | 5.04s | 133 tok/s | 16 | 596 / 110 | 18 (11 from hints) | 37% | none | - |
| mlx-community/gemma-4-e4b-it-4bit | no concerns detected | 3.95s | 125 tok/s | 6.0 | 592 / 77 | 13 (7 from hints) | 0% | none | - |
| mlx-community/GLM-4.6V-Flash-4bit | no concerns detected | 15.58s | 74.0 tok/s | 8.8 | 6,444 / 313 | 12 (3 from hints) | 31% | none | - |
| mlx-community/granite-4.0-3b-vision-4bit | no concerns detected | 3.19s | 183 tok/s | 4.7 | 1,374 / 95 | 15 (4 from hints) | 41% | none | - |
| mlx-community/InternVL3-14B-4bit | no concerns detected | 6.43s | 56.7 tok/s | 10 | 2,109 / 79 | 15 (8 from hints) | 31% | none | - |
| mlx-community/MiniCPM-o-4_5-4bit | no concerns detected | 7.46s | 102 tok/s | 6.9 | 383 / 482 | 18 (10 from hints) | 10% | none | - |
| mlx-community/MiniCPM-V-4.7-35B-A3B-4bit | no concerns detected | 15.35s | 85.9 tok/s | 25 | 928 / 772 | 18 (8 from hints) | 19% | none | - |
| mlx-community/Ministral-3-14B-Instruct-2512-mxfp4 | no concerns detected | 6.49s | 66.0 tok/s | 13 | 2,924 / 112 | 17 (7 from hints) | 0% | none | - |
| mlx-community/Ministral-3-3B-Instruct-2512-4bit | no concerns detected | 3.59s | 190 tok/s | 7.7 | 2,923 / 113 | 13 (4 from hints) | 0% | none | - |
| mlx-community/Mistral-Small-4-119B-2603-4bit | no concerns detected | 25.62s | 76.3 tok/s | 73 | 2,403 / 100 | 17 (10 from hints) | 25% | none | - |
| mlx-community/Molmo2-8B-4bit | no concerns detected | 7.59s | 71.8 tok/s | 8.1 | 1,520 / 151 | 23 (17 from hints) | 21% | none | - |
| mlx-community/North-Micro-Vision-Instruct-4bit | no concerns detected | 5.18s | 219 tok/s | 3.8 | 4,081 / 117 | 15 (7 from hints) | 48% | none | - |
| mlx-community/Phi-3.5-vision-instruct-bf16 | no concerns detected | 5.60s | 56.3 tok/s | 9.3 | 1,133 / 167 | 18 (9 from hints) | 12% | none | - |
| mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit | no concerns detected | 29.01s | 72.0 tok/s | 26 | 12,786 / 128 | 18 (9 from hints) | 10% | none | - |
| mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit | no concerns detected | 40.90s | 90.0 tok/s | 23 | 16,543 / 151 | 21 (14 from hints) | 8% | none | - |
| mlx-community/Qwen3-VL-8B-Instruct-4bit | no concerns detected | 42.61s | 69.7 tok/s | 11 | 16,543 / 98 | 18 (11 from hints) | 18% | none | - |
| mlx-community/Qwen3.5-35B-A3B-4bit | no concerns detected | 49.10s | 116 tok/s | 25 | 16,557 / 916 | 17 (5 from hints) | 0% | none | - |
| mlx-community/Qwen3.6-35B-A3B-4bit | no concerns detected | 47.35s | 114 tok/s | 25 | 16,557 / 937 | 19 (7 from hints) | 0% | none | - |
| mlx-community/Qwen3.8-27B-nvfp4 | no concerns detected | 93.62s | 26.9 tok/s | 21 | 16,599 / 834 | 17 (7 from hints) | 0% | none | - |
| nativ-community/Mage-VL-OptiQ-4bit | no concerns detected | 4.49s | 130 tok/s | 5.4 | 4,206 / 84 | 12 (6 from hints) | 71% | none | - |
| nativ-community/Mistral-Small-3.2-24B-Instruct-2506-4bit | no concerns detected | 7.41s | 35.2 tok/s | 18 | 1,270 / 108 | 19 (9 from hints) | 59% | none | - |
| nativ-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit | no concerns detected | 13.25s | 150 tok/s | 23 | 3,625 / 827 | 16 (7 from hints) | 12% | none | - |
| nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | no concerns detected | 129.22s | 29.9 tok/s | 87 | 3,624 / 922 | 18 (10 from hints) | 48% | none | - |
| TechnoBaptist/Ternary-Bonsai-2-27B-mlx-2bit | no concerns detected | 100.22s | 33.5 tok/s | 17 | 16,599 / 939 | 18 (10 from hints) | 0% | none | - |
| ibm-granite/granite-vision-4.1-4b | concerns detected | 6.23s | 59.1 tok/s | 9.7 | 1,374 / 96 | 16 (5 from hints) | 100% | prompt hint repeated | - |
| LiquidAI/LFM2.5-VL-450M-MLX-bf16 | concerns detected | 2.46s | 518 tok/s | 1.6 | 2,111 / 105 | 22 (7 from hints) | 20% | duplicate keywords | - |
| mlx-community/diffusiongemma-26B-A4B-it-mxfp8 | concerns detected | 8.65s | 39.7 tok/s | 28 | 592 / 78 | 15 (9 from hints) | 50% | duplicate keywords | - |
| mlx-community/LFM2.5-VL-3B-OptiQ-4bit | concerns detected | 3.19s | 213 tok/s | 4.0 | 2,103 / 90 | 17 (16 from hints) | 94% | prompt hint repeated | - |
| mlx-community/MiniCPM-V-4.7-1B-4bit | concerns detected | 5.71s | 314 tok/s | 3.6 | 928 / 422 | 23 (7 from hints) | 78% | duplicate keywords | - |
| mlx-community/SmolVLM2-2.2B-Instruct-mlx | concerns detected | 4.02s | 123 tok/s | 5.6 | 1,423 / 140 | 19 (19 from hints) | 100% | prompt hint repeated | - |
| mlx-community/FastVLM-0.5B-bf16 | major concerns: answer format | 4.25s | 387 tok/s | 1.8 | 330 / 38 | - | 39% of answer | labelled fields not detected | - |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | major concerns: answer format | 3.33s | 104 tok/s | 6.7 | 2,197 / 16 | - | 0% of answer | control tokens visible; labelled fields not detected | not yet checked (earlier check out of date) |
| mlx-community/MolmoPoint-8B-4bit | major concerns: answer format | 9.80s | 31.5 tok/s | 12 | 3,122 / 91 | - | 8% of answer | labelled fields not detected | - |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | major concerns: answer format | 52.78s | 24.8 tok/s | 25 | 4,401 / 1,000 | 14 (0 from hints) | - | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible | not yet checked |
| mlx-community/nanoLLaVA-1.5-4bit | major concerns: answer format | 2.57s | 422 tok/s | 1.6 | 326 / 137 | - | 26% | labelled fields not detected | - |
| thinkingmachines/Inkling-2-Mini | major concerns: answer format | 177.27s | 27.0 tok/s | 30 | 42,092 / 1,000 | - | 0% of answer | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible | not yet checked |
| mlx-community/InternVL3_5-1B-4bit | major concerns: generation | 3.06s | 424 tok/s | 2.1 | 2,112 / 225 | 74 (12 from hints) | 15% | repeated text; stopped early: repeating; duplicate keywords | not yet checked |
| sahilchachra/LensVLM-9B-MXFP4 | major concerns: generation | 7.73s | 95.5 tok/s | 7.4 | 1,869 / 328 | 44 (18 from hints) | 100% | repeated text; duplicate keywords; prompt hint repeated | not yet checked |

## Native reproduction checks

Recorded in native_repro_notes.yaml for this run's model revisions, builds
(mlx 0.33.0.dev20261218+e3bfb8322 @ e3bfb8322; mlx-vlm 0.8.5 @ ec9a75428;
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
| Unrecognised model control tokens remain visible; Required labelled fields not detected; Response appears cut off at the token limit; Conversation-role control tokens remain visible | [mlx-community/Muse-Glimmer-30B-OptiQ-4bit](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-muse-glimmer-30b-optiq-4bit), [thinkingmachines/Inkling-2-Mini](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-thinkingmachines-inkling-2-mini) |

## Completed attempts requiring review

*History* dates each observation (a crash counts as one) over this model's
retained runs: 53 earlier retained runs from git
`HEAD:src/output/results.jsonl`, back to 2026-08-30; older runs were not read.
A run that did not attempt the model is skipped, and a report-only correction
of a run counts once. "Last N runs" and "N runs since" count consecutive runs
ending with this one; "first" is the earliest run read that showed it. The
table shows each model's longest-running observation; every observation's
dates are under *History by observation*.

| Model | Mechanical checks | Since baseline | History | Observed result | Evidence |
| --- | --- | --- | --- | --- | --- |
| mlx-community/InternVL3_5-1B-4bit | major concerns: generation | unchanged | duplicate keywords: 7 runs since 2026-11-16; +2 more, newest 3 runs since 2026-12-04 | Response repeats the same text; Generation was stopped early after sustained repeated output; Duplicate keywords: snowflakes, evening, street scene, uk, cars, driving, traffic, town center, traffic light, suv, street, holiday, christmas, town | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-internvl35-1b-4bit) |
| sahilchachra/LensVLM-9B-MXFP4 | major concerns: generation | unchanged | prompt hint repeated: 3 runs since 2026-12-04; +2 more, newest 2 runs since 2026-12-11 | Response repeats the same text; Duplicate keywords: adobe stock, any vision, car, cars, driving, england, headlights, high street, pavement, pedestrian, road sign, suv, street scene, town, town centre, traffic, traffic light, united kingdom, think, buckinghamshire; Repeats the prompt's hint text: description | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-sahilchachra-lensvlm-9b-mxfp4) |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | major concerns: answer format | unchanged | all 2: 44+ runs since 2026-09-12 or earlier | Unrecognised model control tokens remain visible; Required labelled fields not detected: title, description, keywords | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-llm-jp-4-vl-9b-mlx-4bit) |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | major concerns: answer format | changed | all 4: 4 runs since 2026-11-27 | Unrecognised model control tokens remain visible; Required labelled fields not detected: title, description; Response appears cut off at the token limit; Conversation-role control tokens remain visible | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-mlx-community-muse-glimmer-30b-optiq-4bit) |
| thinkingmachines/Inkling-2-Mini | major concerns: answer format | unchanged | all 4: 4+ runs since 2026-11-27 or earlier | Unrecognised model control tokens remain visible; Required labelled fields not detected: title, description, keywords; Response appears cut off at the token limit; Conversation-role control tokens remain visible | [diagnostics](https://github.com/jrp2014/check_models/blob/main/src/output/reports/diagnostics.md#diagnostic-thinkingmachines-inkling-2-mini) |

<details>
<summary>History by observation</summary>

| Model | Observation | Persistence |
| --- | --- | --- |
| mlx-community/InternVL3_5-1B-4bit | duplicate keywords | last 7 runs (since 2026-11-16), first 2026-10-04 |
| mlx-community/InternVL3_5-1B-4bit | repeated text | last 5 runs (since 2026-11-21), first 2026-10-04 |
| mlx-community/InternVL3_5-1B-4bit | stopped early: repeating | last 3 runs (since 2026-12-04), first 2026-10-04 |
| sahilchachra/LensVLM-9B-MXFP4 | duplicate keywords | last 2 runs (since 2026-12-11) |
| sahilchachra/LensVLM-9B-MXFP4 | prompt hint repeated | last 3 runs (since 2026-12-04), first 2026-10-10 or earlier |
| sahilchachra/LensVLM-9B-MXFP4 | repeated text | last 2 runs (since 2026-12-11) |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | labelled fields not detected | last 44+ runs (since 2026-09-12 or earlier) |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit | control tokens visible | last 44+ runs (since 2026-09-12 or earlier) |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | labelled fields not detected | last 4 runs (since 2026-11-27), first 2026-09-06 |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | role tokens visible | last 4 runs (since 2026-11-27), first 2026-09-06 |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | cut off at token limit | last 4 runs (since 2026-11-27), first 2026-09-06 |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | control tokens visible | last 4 runs (since 2026-11-27), first 2026-09-13 |
| thinkingmachines/Inkling-2-Mini | labelled fields not detected | last 4+ runs (since 2026-11-27 or earlier) |
| thinkingmachines/Inkling-2-Mini | role tokens visible | last 4+ runs (since 2026-11-27 or earlier) |
| thinkingmachines/Inkling-2-Mini | cut off at token limit | last 4+ runs (since 2026-11-27 or earlier) |
| thinkingmachines/Inkling-2-Mini | control tokens visible | last 4+ runs (since 2026-11-27 or earlier) |

</details>

## Completions without detected concerns

28 completions without detected concerns; 9 more completed with answer-format or hint-reuse observations only (not maintainer issues). See the [full model gallery](https://github.com/jrp2014/check_models/blob/main/src/output/reports/model_gallery.md).

## Run context

- *Image:* JPEG, 9,984 x 6,656 pixels, 38,919,839 bytes
- *Generation: max_tokens:* 1000
- *Generation: prefill_step_size:* 2048
- *Generation: seed:* 0
- *Trust remote code:* true
- *check_models version:* 0.17.147
- *check_models revision:* 355f460b0bb95a7b91bc2c68abfb05ffc97bdfc1
- *check_models source dirty:* true
- *mlx-vlm:* 0.8.5
- *mlx-vlm source revision:* ec9a754288d3d6eeca34777c38bc918b497b513b
- *mlx:* 0.33.0.dev20261218+e3bfb8322
- *mlx source revision:* e3bfb8322
- *transformers:* 5.27.1
- *macOS Version:* 27.3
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
