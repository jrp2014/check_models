# Model Output Gallery

Generated on: 2026-12-04 14:23:40 GMT

- *Evaluation lane:* assisted
- *Prompt hints:* the image's description and keyword hints were included in the prompt, so field content may be copied from them rather than seen
- *Assessment:* General checks + metadata fields and duplicate keywords; length limits and factual accuracy not assessed
- *Input image:* JPEG, 9,984 x 5,616 pixels (56.1 MP), 60.4 MB
- *Human accuracy notes:* 0 of 42 outputs reviewed by a person for this exact image, model revision and output (accuracy_notes.yaml); the others are unreviewed; 1 note for other images or models

This run records model responses to one shared image and prompt (evaluation
lane: assisted). Mechanical checks are not factual-accuracy judgments; inspect
the image, prompt and final answers before choosing a model. Results do not
establish fitness for other tasks.

Complete per-model evidence artifact with image metadata, the source prompt, a
facts-only chooser, and full generated or crash output for every attempted
model.

## Reference Image

![Reference image](assets/source-image-5f12471ad0289aec.jpg)

## Current-run Chooser

Mechanical observations and captured resource facts for this run only. No concerns detected does not mean the response fulfilled an arbitrary prompt or described the image accurately. Consult the assessment scope above. Total time is end-to-end; throughput covers generation only and requires at least 16 generated tokens. Prefill/first is the measured time to first token (input preparation, prefill and the first decode step) when captured, else upstream's model-loop first-token time; Prompt tok is the full rendered prompt including image tokens, which drives prefill cost. For cross-attention architectures the token count reflects the tokenised text burden only, not total vision prefill compute.

<!-- markdownlint-disable MD034 MD037 MD049 -->

| Model                                                                                                                               | Mechanical checks               | Total s | Gen TPS             | Prefill/first s | Peak GB | Prompt tok | Gen tok | Keywords              | Hint text     | Observations                                                                                      |
|-------------------------------------------------------------------------------------------------------------------------------------|---------------------------------|---------|---------------------|-----------------|---------|------------|---------|-----------------------|---------------|---------------------------------------------------------------------------------------------------|
| [`ibm-granite/granite-vision-4.1-4b`](#model-ibm-granite-granite-vision-41-4b)                                                      | `no concerns detected`          | 5.46s   | 64.4 tok/s          | 1.39            | 9.8     | 1,528      | 90      | 15 (3 new / 12 hint)  | 45%           | none                                                                                              |
| [`LiquidAI/LFM2.5-VL-450M-MLX-bf16`](#model-liquidai-lfm25-vl-450m-mlx-bf16)                                                        | `no concerns detected`          | 2.29s   | 516 tok/s           | 0.77            | 1.7     | 2,636      | 91      | 14 (4 new / 10 hint)  | 23%           | none                                                                                              |
| [`mlx-community/AREX-2-4bit`](#model-mlx-community-arex-2-4bit)                                                                     | `no concerns detected`          | 72.13s  | 29.5 tok/s          | 45.35           | 21      | 16,704     | 694     | 18 (4 new / 14 hint)  | 22%           | none                                                                                              |
| [`mlx-community/aya-vision-8b-4bit`](#model-mlx-community-aya-vision-8b-4bit)                                                       | `no concerns detected`          | 5.35s   | 100.0 tok/s         | 1.71            | 6.5     | 2,439      | 126     | 17 (3 new / 14 hint)  | 50%           | none                                                                                              |
| [`mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit`](#model-mlx-community-ernie-45-vl-28b-a3b-thinking-4bit)                        | `no concerns detected`          | 8.36s   | 136 tok/s           | 1.62            | 19      | 1,618      | 573     | 21 (8 new / 13 hint)  | 62%           | none                                                                                              |
| [`mlx-community/gemma-4-12B-it-4bit`](#model-mlx-community-gemma-4-12b-it-4bit)                                                     | `no concerns detected`          | 5.41s   | 62.2 tok/s          | 1.01            | 7.8     | 605        | 116     | 20 (0 new / 20 hint)  | 50%           | none                                                                                              |
| [`mlx-community/gemma-4-26b-a4b-it-4bit`](#model-mlx-community-gemma-4-26b-a4b-it-4bit)                                             | `no concerns detected`          | 4.92s   | 124 tok/s           | 0.97            | 16      | 605        | 97      | 16 (3 new / 13 hint)  | 42%           | none                                                                                              |
| [`mlx-community/gemma-4-e4b-it-4bit`](#model-mlx-community-gemma-4-e4b-it-4bit)                                                     | `no concerns detected`          | 3.84s   | 122 tok/s           | 0.77            | 5.9     | 601        | 85      | 16 (4 new / 12 hint)  | 48%           | none                                                                                              |
| [`mlx-community/GLM-4.6V-Flash-4bit`](#model-mlx-community-glm-46v-flash-4bit)                                                      | `no concerns detected`          | 15.40s  | 74.2 tok/s          | 6.50            | 8.8     | 6,339      | 521     | 9 (0 new / 9 hint)    | 38%           | none                                                                                              |
| [`mlx-community/InternVL3-14B-4bit`](#model-mlx-community-internvl3-14b-4bit)                                                       | `no concerns detected`          | 6.71s   | 56.5 tok/s          | 2.68            | 10      | 2,630      | 111     | 20 (0 new / 20 hint)  | 58%           | none                                                                                              |
| [`mlx-community/LFM2.5-VL-3B-OptiQ-4bit`](#model-mlx-community-lfm25-vl-3b-optiq-4bit)                                              | `no concerns detected`          | 3.47s   | 213 tok/s           | 1.31            | 3.9     | 2,628      | 117     | 20 (1 new / 19 hint)  | 68%           | none                                                                                              |
| [`mlx-community/MiniCPM-V-4.7-35B-A3B-4bit`](#model-mlx-community-minicpm-v-47-35b-a3b-4bit)                                        | `no concerns detected`          | 15.37s  | 86.8 tok/s          | 1.29            | 25      | 941        | 917     | 16 (5 new / 11 hint)  | 36%           | none                                                                                              |
| [`mlx-community/Ministral-3-14B-Instruct-2512-mxfp4`](#model-mlx-community-ministral-3-14b-instruct-2512-mxfp4)                     | `no concerns detected`          | 6.01s   | 67.0 tok/s          | 2.20            | 12      | 2,593      | 114     | 16 (8 new / 8 hint)   | 30%           | none                                                                                              |
| [`mlx-community/Ministral-3-3B-Instruct-2512-4bit`](#model-mlx-community-ministral-3-3b-instruct-2512-4bit)                         | `no concerns detected`          | 3.45s   | 194 tok/s           | 1.28            | 6.4     | 2,592      | 119     | 13 (12 new / 1 hint)  | 32%           | none                                                                                              |
| [`mlx-community/Mistral-Small-4-119B-2603-4bit`](#model-mlx-community-mistral-small-4-119b-2603-4bit)                               | `no concerns detected`          | 17.75s  | 80.1 tok/s          | 6.41            | 71      | 2,072      | 106     | 18 (7 new / 11 hint)  | 59%           | none                                                                                              |
| [`mlx-community/Molmo2-8B-4bit`](#model-mlx-community-molmo2-8b-4bit)                                                               | `no concerns detected`          | 5.65s   | 71.5 tok/s          | 1.63            | 8.1     | 1,529      | 155     | 26 (6 new / 20 hint)  | 56%           | none                                                                                              |
| [`mlx-community/North-Micro-Vision-Instruct-4bit`](#model-mlx-community-north-micro-vision-instruct-4bit)                           | `no concerns detected`          | 5.53s   | 214 tok/s           | 2.79            | 3.8     | 4,065      | 163     | 20 (0 new / 20 hint)  | 29%           | none                                                                                              |
| [`mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit`](#model-mlx-community-qwen3-omni-30b-a3b-instruct-4bit)                           | `no concerns detected`          | 26.01s  | 74.4 tok/s          | 20.90           | 26      | 12,844     | 119     | 19 (3 new / 16 hint)  | 28%           | none                                                                                              |
| [`mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit`](#model-mlx-community-qwen3-vl-30b-a3b-instruct-4bit)                               | `no concerns detected`          | 38.13s  | 92.8 tok/s          | 33.62           | 23      | 16,648     | 134     | 20 (0 new / 20 hint)  | 22%           | none                                                                                              |
| [`mlx-community/Qwen3-VL-8B-Instruct-4bit`](#model-mlx-community-qwen3-vl-8b-instruct-4bit)                                         | `no concerns detected`          | 37.15s  | 70.4 tok/s          | 33.48           | 11      | 16,648     | 108     | 16 (1 new / 15 hint)  | 12%           | none                                                                                              |
| [`mlx-community/Qwen3.5-35B-A3B-4bit`](#model-mlx-community-qwen35-35b-a3b-4bit)                                                    | `no concerns detected`          | 46.63s  | 116 tok/s           | 34.86           | 25      | 16,662     | 938     | 18 (8 new / 10 hint)  | 30%           | none                                                                                              |
| [`mlx-community/Qwen3.8-27B-nvfp4`](#model-mlx-community-qwen38-27b-nvfp4)                                                          | `no concerns detected`          | 90.59s  | 27.9 tok/s          | 53.04           | 21      | 16,704     | 958     | 17 (2 new / 15 hint)  | 14%           | none                                                                                              |
| [`nativ-community/Mage-VL-OptiQ-4bit`](#model-nativ-community-mage-vl-optiq-4bit)                                                   | `no concerns detected`          | 4.65s   | 132 tok/s           | 2.10            | 5.4     | 4,157      | 120     | 20 (0 new / 20 hint)  | 75%           | none                                                                                              |
| [`nativ-community/Mistral-Small-3.2-24B-Instruct-2506-4bit`](#model-nativ-community-mistral-small-32-24b-instruct-2506-4bit)        | `no concerns detected`          | 6.62s   | 35.8 tok/s          | 1.58            | 18      | 1,123      | 94      | 19 (3 new / 16 hint)  | 71%           | none                                                                                              |
| [`nativ-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit`](#model-nativ-community-nemotron-3-nano-omni-30b-a3b-reasoning-4bit) | `no concerns detected`          | 11.85s  | 163 tok/s           | 3.40            | 23      | 3,651      | 890     | 18 (2 new / 16 hint)  | 55%           | none                                                                                              |
| [`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`](#model-nvidia-nvidia-nemotron-35-super-vl-120b-a12b-nvfp4)                  | `no concerns detected`          | 74.52s  | 30.5 tok/s          | 25.79           | 87      | 3,650      | 919     | 15 (7 new / 8 hint)   | 69%           | none                                                                                              |
| [`TechnoBaptist/Ternary-Bonsai-2-27B-mlx-2bit`](#model-technobaptist-ternary-bonsai-2-27b-mlx-2bit)                                 | `no concerns detected`          | 82.81s  | 35.0 tok/s          | 58.34           | 17      | 16,704     | 774     | 17 (6 new / 11 hint)  | 26%           | none                                                                                              |
| [`mlx-community/diffusiongemma-26B-A4B-it-mxfp8`](#model-mlx-community-diffusiongemma-26b-a4b-it-mxfp8)                             | `concerns detected`             | 7.12s   | 58.1 tok/s          | 3.09            | 28      | 601        | 83      | 14 (3 new / 11 hint)  | 84%           | duplicate keywords; prompt hint repeated                                                          |
| [`mlx-community/granite-4.0-3b-vision-4bit`](#model-mlx-community-granite-40-3b-vision-4bit)                                        | `concerns detected`             | 3.19s   | 185 tok/s           | 1.17            | 4.8     | 1,528      | 82      | 10 (2 new / 8 hint)   | 100%          | prompt hint repeated                                                                              |
| [`mlx-community/MiniCPM-V-4.7-1B-4bit`](#model-mlx-community-minicpm-v-47-1b-4bit)                                                  | `concerns detected`             | 5.96s   | 319 tok/s           | 1.21            | 3.6     | 941        | 913     | 18 (0 new / 18 hint)  | 82%           | prompt hint repeated                                                                              |
| [`mlx-community/Phi-3.5-vision-instruct-bf16`](#model-mlx-community-phi-35-vision-instruct-bf16)                                    | `concerns detected`             | 4.51s   | 56.7 tok/s          | 0.95            | 9.3     | 1,142      | 114     | 18 (2 new / 16 hint)  | 31%           | duplicate keywords                                                                                |
| [`mlx-community/Qwen3.6-35B-A3B-4bit`](#model-mlx-community-qwen36-35b-a3b-4bit)                                                    | `concerns detected`             | 46.53s  | 111 tok/s           | 34.45           | 25      | 16,662     | 930     | 18 (8 new / 10 hint)  | 23%           | duplicate keywords                                                                                |
| [`sahilchachra/LensVLM-9B-MXFP4`](#model-sahilchachra-lensvlm-9b-mxfp4)                                                             | `concerns detected`             | 6.34s   | 101 tok/s           | 1.47            | 7.4     | 1,850      | 236     | 20 (0 new / 20 hint)  | 100%          | prompt hint repeated                                                                              |
| [`mlx-community/FastVLM-0.5B-bf16`](#model-mlx-community-fastvlm-05b-bf16)                                                          | `major concerns: answer format` | 3.58s   | 381 tok/s           | 1.37            | 2.1     | 339        | 95      | -                     | 36% of answer | labelled fields not detected                                                                      |
| [`mlx-community/InternVL3_5-1B-4bit`](#model-mlx-community-internvl35-1b-4bit)                                                      | `major concerns: generation`    | 2.86s   | 427 tok/s           | 0.92            | 2.2     | 2,633      | 250     | 40 (24 new / 16 hint) | 14%           | repeated text; stopped early: repeating; duplicate keywords                                       |
| [`mlx-community/llm-jp-4-vl-9b-mlx-4bit`](#model-mlx-community-llm-jp-4-vl-9b-mlx-4bit)                                             | `major concerns: answer format` | 3.49s   | 103 tok/s           | 1.56            | 6.8     | 2,711      | 19      | -                     | 0% of answer  | control tokens visible; labelled fields not detected                                              |
| [`mlx-community/MiniCPM-o-4_5-4bit`](#model-mlx-community-minicpm-o-45-4bit)                                                        | `major concerns: generation`    | 12.54s  | 99.7 tok/s          | 0.72            | 7.0     | 392        | 1,000   | 28 (13 new / 15 hint) | 22%           | cut off at token limit; incomplete thinking block                                                 |
| [`mlx-community/MolmoPoint-8B-4bit`](#model-mlx-community-molmopoint-8b-4bit)                                                       | `major concerns: answer format` | 8.40s   | 30.0 tok/s          | 3.18            | 13      | 3,131      | 87      | -                     | 15% of answer | labelled fields not detected                                                                      |
| [`mlx-community/Muse-Glimmer-30B-OptiQ-4bit`](#model-mlx-community-muse-glimmer-30b-optiq-4bit)                                     | `major concerns: answer format` | 52.32s  | 24.7 tok/s          | 8.31            | 25      | 4,433      | 1,000   | 1 (1 new / 0 hint)    | -             | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible |
| [`mlx-community/nanoLLaVA-1.5-4bit`](#model-mlx-community-nanollava-15-4bit)                                                        | `major concerns: answer format` | 1.95s   | insufficient sample | 0.69            | 1.8     | 335        | 8       | -                     | -             | labelled fields not detected                                                                      |
| [`mlx-community/SmolVLM2-2.2B-Instruct-mlx`](#model-mlx-community-smolvlm2-22b-instruct-mlx)                                        | `major concerns: generation`    | 4.61s   | 117 tok/s           | 1.21            | 5.6     | 1,433      | 200     | 69 (57 new / 12 hint) | 0%            | repeated text; stopped early: repeating; duplicate keywords                                       |
| [`thinkingmachines/Inkling-2-Mini`](#model-thinkingmachines-inkling-2-mini)                                                         | `major concerns: answer format` | 118.82s | 31.8 tok/s          | 83.33           | 35      | 35,605     | 1,000   | -                     | 5% of answer  | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible |
<!-- markdownlint-enable MD034 MD037 MD049 -->

## Resource Highlights

Quickest completion without detected concerns (end-to-end, including model load): `LiquidAI/LFM2.5-VL-450M-MLX-bf16` at 2.29s

Lowest peak memory among completions without detected concerns: `LiquidAI/LFM2.5-VL-450M-MLX-bf16` at 1.7 GB

Decode tok/s stays per model in the chooser and is not averaged across models: tokenizers, image-token expansion and reasoning lengths differ too much for a cross-model mean to guide a choice.

## Major Mechanical Concerns in This Run

<!-- markdownlint-disable MD034 MD037 MD049 -->

| Model                                                                                           | Mechanical checks               | Observations                                                                                      |
|-------------------------------------------------------------------------------------------------|---------------------------------|---------------------------------------------------------------------------------------------------|
| [`mlx-community/FastVLM-0.5B-bf16`](#model-mlx-community-fastvlm-05b-bf16)                      | `major concerns: answer format` | labelled fields not detected                                                                      |
| [`mlx-community/InternVL3_5-1B-4bit`](#model-mlx-community-internvl35-1b-4bit)                  | `major concerns: generation`    | repeated text; stopped early: repeating; duplicate keywords                                       |
| [`mlx-community/llm-jp-4-vl-9b-mlx-4bit`](#model-mlx-community-llm-jp-4-vl-9b-mlx-4bit)         | `major concerns: answer format` | control tokens visible; labelled fields not detected                                              |
| [`mlx-community/MiniCPM-o-4_5-4bit`](#model-mlx-community-minicpm-o-45-4bit)                    | `major concerns: generation`    | cut off at token limit; incomplete thinking block                                                 |
| [`mlx-community/MolmoPoint-8B-4bit`](#model-mlx-community-molmopoint-8b-4bit)                   | `major concerns: answer format` | labelled fields not detected                                                                      |
| [`mlx-community/Muse-Glimmer-30B-OptiQ-4bit`](#model-mlx-community-muse-glimmer-30b-optiq-4bit) | `major concerns: answer format` | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible |
| [`mlx-community/nanoLLaVA-1.5-4bit`](#model-mlx-community-nanollava-15-4bit)                    | `major concerns: answer format` | labelled fields not detected                                                                      |
| [`mlx-community/SmolVLM2-2.2B-Instruct-mlx`](#model-mlx-community-smolvlm2-22b-instruct-mlx)    | `major concerns: generation`    | repeated text; stopped early: repeating; duplicate keywords                                       |
| [`thinkingmachines/Inkling-2-Mini`](#model-thinkingmachines-inkling-2-mini)                     | `major concerns: answer format` | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible |
<!-- markdownlint-enable MD034 MD037 MD049 -->

## Output at a Glance

A compact preview of each model's final answer (or failure evidence for crashes), in chooser order. Where the requested catalogue fields were detected, the preview shows a little of each: the title, the start of the description, and the first keywords with their count, so the weakest field is not hidden behind a long description. Otherwise it is the first 280 characters. A closed reasoning trace is left out of the preview and reported as an omitted-character count; the complete output, trace included, is in the model's evidence block below.

<!-- markdownlint-disable MD034 MD037 MD049 -->

| Model                                                                                                                               | Mechanical checks      | Output preview                                                                                                                                                                                                                                                                                                                                                                        |
|-------------------------------------------------------------------------------------------------------------------------------------|------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`ibm-granite/granite-vision-4.1-4b`](#model-ibm-granite-granite-vision-41-4b)                                                      | `no concerns detected` | Title: "Victoria of Wight at Portsmouth Night Port" \| Description: "The Wightlink hybrid-energy ferry Victoria of Wight is docked at Portsmouth, illuminated by l... \| Keywords (15): Ferry, Victoria of Wight, Portsmouth, Night Port, Docking, Illumination, Water Reflections, Transportation, ...                                                                               |
| [`LiquidAI/LFM2.5-VL-450M-MLX-bf16`](#model-liquidai-lfm25-vl-450m-mlx-bf16)                                                        | `no concerns detected` | Title: Wightlink Ferry Terminal at Night \| Description: A Wightlink ferry terminal at night, illuminated by dockside lights and interior fixtures, moored at a pie... \| Keywords (14): Ferry terminal, Wightlink, night, dock, ferry, Victoria of Wight, lighting, harbor, water, transportation, ...                                                                               |
| [`mlx-community/AREX-2-4bit`](#model-mlx-community-arex-2-4bit)                                                                     | `no concerns detected` | Title: Victoria of Wight Ferry Moored at Portsmouth at Night \| Description: The Wightlink hybrid-energy ferry Victoria of Wight is moored stern-on at the Portsmouth t... \| Keywords (18): Ferry, Wightlink, Victoria of Wight, Portsmouth, Harbour, Dock, Mooring, Mooring Post, Gangway, Night, ...[2,105 characters of reasoning omitted; complete output in the evidence block] |
| [`mlx-community/aya-vision-8b-4bit`](#model-mlx-community-aya-vision-8b-4bit)                                                       | `no concerns detected` | Title: Victoria of Wight at Night \| Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmou... \| Keywords (17): Ferry, Portsmouth, Wightlink, Victoria of Wight, Harbor, Mooring, Dock, Nightscape, Water Transport, Ship, ...                                                                               |
| [`mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit`](#model-mlx-community-ernie-45-vl-28b-a3b-thinking-4bit)                        | `no concerns detected` | Title: Wightlink Victoria of Wight Ferry Moored at Portsmouth \| Description: The Wightlink hybrid-energy ferry Victoria of Wight is moored at night in Portsmout... \| Keywords (21): Wightlink, Victoria of Wight, Portsmouth, Ferry, Night, Moored, Illuminated, Harbour, Ship, Seascape, Water, ...[1,575 characters of reasoning omitted; complete output in the evidence block] |
| [`mlx-community/gemma-4-12B-it-4bit`](#model-mlx-community-gemma-4-12b-it-4bit)                                                     | `no concerns detected` | Title: Victoria of Wight Ferry at Portsmouth Dock at Night \| Description: The Wightlink ferry Victoria of Wight is moored at a terminal berth in Portsmouth at night... \| Keywords (20): Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, ...                                                                               |
| [`mlx-community/gemma-4-26b-a4b-it-4bit`](#model-mlx-community-gemma-4-26b-a4b-it-4bit)                                             | `no concerns detected` | Title: Victoria of Wight ferry moored at Portsmouth terminal \| Description: The Wightlink hybrid-energy ferry Victoria of Wight is moored at a brightly illuminat... \| Keywords (16): Boat, Dock, Ferry, Harbour, Night, Nightscape, Portsmouth, Ship, Transportation, Vessel, Victoria of Wight, ...                                                                               |
| [`mlx-community/gemma-4-e4b-it-4bit`](#model-mlx-community-gemma-4-e4b-it-4bit)                                                     | `no concerns detected` | Title: Wightlink Ferry Moored at Portsmouth Docks at Night \| Description: The Wightlink ferry, Victoria of Wight, is moored at the terminal berth in Portsmouth du... \| Keywords (16): Wightlink, Victoria of Wight, ferry, ship, boat, mooring, Portsmouth, dock, harbor, night, transportation, ...                                                                               |
| [`mlx-community/GLM-4.6V-Flash-4bit`](#model-mlx-community-glm-46v-flash-4bit)                                                      | `no concerns detected` | Title: Victoria of Wight Ferry, Portsmouth \| Description: Victoria of Wight ferry moored at Portsmouth terminal berth at night, illuminated by dockside lights and interior fixtu... \| Keywords (9): Victoria of Wight, Wightlink, Portsmouth, Ferry, Harbor, Night, Dock, Mooring, Water Reflections[1,890 characters of reasoning omitted; complete output in the evidence block] |
| [`mlx-community/InternVL3-14B-4bit`](#model-mlx-community-internvl3-14b-4bit)                                                       | `no concerns detected` | Title: Night Mooring of Victoria of Wight Ferry \| Description: The Wightlink hybrid-energy ferry Victoria of Wight is moored at Portsmouth's terminal berth at night... \| Keywords (20): Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, ...                                                                               |
| [`mlx-community/LFM2.5-VL-3B-OptiQ-4bit`](#model-mlx-community-lfm25-vl-3b-optiq-4bit)                                              | `no concerns detected` | Title: Nighttime docking of Wightlink hybrid-energy ferry Victoria of Wight \| Description: A brightly illuminated Wightlink hybrid-energy car and passenger ferry Vi... \| Keywords (20): Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, ...                                                                               |
| [`mlx-community/MiniCPM-V-4.7-35B-A3B-4bit`](#model-mlx-community-minicpm-v-47-35b-a3b-4bit)                                        | `no concerns detected` | Title: Wightlink Ferry Victoria of Wight Moored at Portsmouth Terminal Night \| Description: The Wightlink ferry *Victoria of Wight* is moored at the Portsmouth ter... \| Keywords (16): Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Dock, Mooring, Terminal, Water Reflections, Ship, ...[3,104 characters of reasoning omitted; complete output in the evidence block] |
| [`mlx-community/Ministral-3-14B-Instruct-2512-mxfp4`](#model-mlx-community-ministral-3-14b-instruct-2512-mxfp4)                     | `no concerns detected` | Title: **"Victoria of Wight Ferry Moored at Portsmouth Terminal – Night"** \| Description: The Wightlink hybrid-energy ferry *Victoria of Wight* is docked at the illumi... \| Keywords (16): Ferry, Wightlink, Victoria of Wight, Portsmouth, night scene, docked vessel, terminal berth, gangway, ...                                                                               |
| [`mlx-community/Ministral-3-3B-Instruct-2512-4bit`](#model-mlx-community-ministral-3-3b-instruct-2512-4bit)                         | `no concerns detected` | Title: Night Mooring of Wightlink’s *Victoria of Wight* at Portsmouth \| Description: The hybrid-energy ferry *Victoria of Wight* is docked at Portsmouth’s night terminal, illu... \| Keywords (13): Wightlink hybrid ferry, Portsmouth night dock, Victoria of Wight* mooring, dockside lighting, ...                                                                               |
| [`mlx-community/Mistral-Small-4-119B-2603-4bit`](#model-mlx-community-mistral-small-4-119b-2603-4bit)                               | `no concerns detected` | Title: Victoria of Wight ferry moored at Portsmouth night terminal \| Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is secured alongside... \| Keywords (18): Victoria of Wight, Wightlink, ferry, Portsmouth, night, dock, moored, hybrid-energy, car ferry, ...                                                                                |
| [`mlx-community/Molmo2-8B-4bit`](#model-mlx-community-molmo2-8b-4bit)                                                               | `no concerns detected` | Title: Victoria of Wight Ferry Illuminated at Night, Portsmouth Harbor \| Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moore... \| Keywords (26): Boat, Dock, Ferry, Harbor, Mooring, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, ...                                                                               |
| [`mlx-community/North-Micro-Vision-Instruct-4bit`](#model-mlx-community-north-micro-vision-instruct-4bit)                           | `no concerns detected` | Title: Wightlink Ferry at Portsmouth Dock at Night \| Description: The Victoria of Wight, a hybrid-energy car and passenger ferry operated by Wightlink, is moored at... \| Keywords (20): Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, ...                                                                               |
| [`mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit`](#model-mlx-community-qwen3-omni-30b-a3b-instruct-4bit)                           | `no concerns detected` | Title: Victoria of Wight ferry docked at night \| Description: The Wightlink ferry Victoria of Wight is moored at a dock in Portsmouth at night, its white hull an... \| Keywords (19): Ferry, Ship, Wightlink, Victoria of Wight, Portsmouth, Dock, Mooring, Night, Nightscape, Water Reflections, ...                                                                               |
| [`mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit`](#model-mlx-community-qwen3-vl-30b-a3b-instruct-4bit)                               | `no concerns detected` | Title: Wightlink ferry Victoria of Wight at Portsmouth dock \| Description: The Wightlink ferry Victoria of Wight is moored at a terminal in Portsmouth at night, its... \| Keywords (20): Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, ...                                                                               |
| [`mlx-community/Qwen3-VL-8B-Instruct-4bit`](#model-mlx-community-qwen3-vl-8b-instruct-4bit)                                         | `no concerns detected` | Title: Victoria of Wight Moored at Portsmouth Night \| Description: The Wightlink ferry Victoria of Wight is docked at Portsmouth harbor at night, its illuminated decks and... \| Keywords (16): Ferry, Victoria of Wight, Wightlink, Portsmouth, Night, Harbor, Dock, Mooring, Water Reflections, ...                                                                               |
| [`mlx-community/Qwen3.5-35B-A3B-4bit`](#model-mlx-community-qwen35-35b-a3b-4bit)                                                    | `no concerns detected` | Title: Night view of Wightlink Victoria of Wight ferry moored at Portsmouth \| Description: The Wightlink hybrid-energy car and passenger ferry *Victoria of Wight... \| Keywords (18): Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Moored, Dock, Harbor, Water, Reflections, Shipping, ...[2,943 characters of reasoning omitted; complete output in the evidence block] |
| [`mlx-community/Qwen3.8-27B-nvfp4`](#model-mlx-community-qwen38-27b-nvfp4)                                                          | `no concerns detected` | Title: Wightlink Victoria of Wight Moored at Portsmouth Docks at Night \| Description: On the evening of 28 November 2026, the Wightlink hybrid-energy ferry Victo... \| Keywords (17): Boat, Dock, Ferry, Harbor, Mooring, Night, Nightscape, Portsmouth, Ship, Terminal Building, Transportation, ...[2,790 characters of reasoning omitted; complete output in the evidence block] |
| [`nativ-community/Mage-VL-OptiQ-4bit`](#model-nativ-community-mage-vl-optiq-4bit)                                                   | `no concerns detected` | Title: Nighttime mooring of the Wightlink ferry Victoria of Wight at Portsmouth harbor \| Description: The Wightlink hybrid-energy ferry Victoria of Wight is docked... \| Keywords (20): Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, ...                                                                                |
| [`nativ-community/Mistral-Small-3.2-24B-Instruct-2506-4bit`](#model-nativ-community-mistral-small-32-24b-instruct-2506-4bit)        | `no concerns detected` | Title: Wightlink Ferry at Night in Portsmouth \| Description: The Wightlink ferry "Victoria of Wight" is moored at the Portsmouth terminal at night, illuminated by... \| Keywords (19): Wightlink, Victoria of Wight, Portsmouth, ferry, night, harbor, dock, mooring, gangway, water reflections, ...                                                                               |
| [`nativ-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit`](#model-nativ-community-nemotron-3-nano-omni-30b-a3b-reasoning-4bit) | `no concerns detected` | Title: Nighttime Mooring of Wightlink Ferry Victoria of Wight \| Description: At 18:06:38 on 28 November 2026, the Wightlink hybrid‑energy car and passenger ferry Victoria of... \| Keywords (18): Boat, Ferry, Victoria of Wight, Wightlink, Dock, Mooring, Night, Portsmouth, Harbor, Seascape, ...[2,760 characters of reasoning omitted; complete output in the evidence block]  |
| [`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`](#model-nvidia-nvidia-nemotron-35-super-vl-120b-a12b-nvfp4)                  | `no concerns detected` | Title: Wightlink Victoria of Wight ferry moored at Portsmouth at night \| Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored... \| Keywords (15): Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Docked, Moored, Water reflections, Illuminated, ...[3,146 characters of reasoning omitted; complete output in the evidence block] |
| [`TechnoBaptist/Ternary-Bonsai-2-27B-mlx-2bit`](#model-technobaptist-ternary-bonsai-2-27b-mlx-2bit)                                 | `no concerns detected` | Title: Wightlink Victoria of Wight Ferry Moored at Portsmouth at Night \| Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight, home po... \| Keywords (17): ferry, Wightlink, Victoria of Wight, Portsmouth, night, harbour, mooring, dock, pier, water reflections, ...[2,193 characters of reasoning omitted; complete output in the evidence block] |
| [`mlx-community/diffusiongemma-26B-A4B-it-mxfp8`](#model-mlx-community-diffusiongemma-26b-a4b-it-mxfp8)                             | `concerns detected`    | Title: Wightlink ferry Victoria of Wight moored at Portsmouth at night \| Description: The hybrid-energy car and passenger ferry Victoria of Wight is moored at the termin... \| Keywords (14): Ferry, Ship, Wightlink, Victoria of Wight, Portsmouth, Harbor, Dock, Night, Vessel, Transportation, ...                                                                               |
| [`mlx-community/granite-4.0-3b-vision-4bit`](#model-mlx-community-granite-40-3b-vision-4bit)                                        | `concerns detected`    | Title: "Nighttime Mooring of Wightlink Ferry" \| Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmou... \| Keywords (10): Ferry, Dock, Mooring, Wightlink, Victoria of Wight, Portsmouth, Night, Illumination, Terminal, ...                                                                               |
| [`mlx-community/MiniCPM-V-4.7-1B-4bit`](#model-mlx-community-minicpm-v-47-1b-4bit)                                                  | `concerns detected`    | Title: Wightlink Ferry at Night in Portsmouth \| Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth i... \| Keywords (18): Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, ...[2,633 characters of reasoning omitted; complete output in the evidence block] |
| [`mlx-community/Phi-3.5-vision-instruct-bf16`](#model-mlx-community-phi-35-vision-instruct-bf16)                                    | `concerns detected`    | Title: Victoria of Wight at Portsmouth Dock \| Description: The Wightlink ferry Victoria of Wight is docked at Portsmouth, illuminated by dock lights at night. \| Keywords (18): Victoria of Wight, Wightlink, Dock, Ferry, Portsmouth, Night, Docking, Harbor, Mooring, Seascape, ...                                                                                               |
| [`mlx-community/Qwen3.6-35B-A3B-4bit`](#model-mlx-community-qwen36-35b-a3b-4bit)                                                    | `concerns detected`    | Title: Wightlink Ferry Victoria of Wight Moored at Portsmouth Night \| Description: The Wightlink car and passenger ferry Victoria of Wight is moored at the Port... \| Keywords (18): Wightlink, Victoria of Wight, Portsmouth, Ferry, Night, Harbour, Mooring, Water Reflections, Dock, Workboat, ...[3,020 characters of reasoning omitted; complete output in the evidence block] |
| [`sahilchachra/LensVLM-9B-MXFP4`](#model-sahilchachra-lensvlm-9b-mxfp4)                                                             | `concerns detected`    | Title: Victoria of Wight moored at Portsmouth terminal \| Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the termina... \| Keywords (20): Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, ...[619 characters of reasoning omitted; complete output in the evidence block]   |
| [`mlx-community/FastVLM-0.5B-bf16`](#model-mlx-community-fastvlm-05b-bf16)                                                          | `major concerns`       | A night-time photograph captures the Wightlink hybrid-energy car and passenger ferry Victoria of Wight moored at the terminal berth in Portsmouth, illuminated by dockside lights and interior fixtures, with a concrete 5-10-word title, a 1-2-sentence factual description combinin...                                                                                              |
| [`mlx-community/InternVL3_5-1B-4bit`](#model-mlx-community-internvl35-1b-4bit)                                                      | `major concerns`       | Title: Nighttime mooring of the Victoria of Wight at Portsmouth \| Description: The Victoria of Wight, a hybrid-energy ferry, is moored at Portsmouth's dock, i... \| Keywords (40): Night, Mooring, Portsmouth, Victoria of Wight, Dock, Docking, Ferry, Gangway, Harbor, Vessel, Water Transport, ...                                                                               |
| [`mlx-community/llm-jp-4-vl-9b-mlx-4bit`](#model-mlx-community-llm-jp-4-vl-9b-mlx-4bit)                                             | `major concerns`       | <\|channel\|> analysis<\|message\|> The image shows a large white ship docked at a night time port.                                                                                                                                                                                                                                                                                   |
| [`mlx-community/MiniCPM-o-4_5-4bit`](#model-mlx-community-minicpm-o-45-4bit)                                                        | `major concerns`       | Title: Victoria of Wight Ferry Moored at Night in Portsmouth \| Description: The Wightlink ferry Victoria of Wight is docked at Portsmouth's terminal at night, brightly... \| Keywords (28): Ferry, Dock, Mooring, Night, Portsmouth, Victoria of Wight, Water Reflections, Harbor, Docking, Ship, ...                                                                               |
| [`mlx-community/MolmoPoint-8B-4bit`](#model-mlx-community-molmopoint-8b-4bit)                                                       | `major concerns`       | Victoria of Wight Ferry at Portsmouth Night Berth<br><br>The Wightlink hybrid-energy ferry Victoria of Wight is docked at Portsmouth's nighttime terminal, its name clearly visible on the hull. The vessel is brightly lit against the dark sky, with reflections shimmering on the water'...                                                                                        |
| [`mlx-community/Muse-Glimmer-30B-OptiQ-4bit`](#model-mlx-community-muse-glimmer-30b-optiq-4bit)                                     | `major concerns`       | Title: (not detected) \| Description: (not detected) \| Keywords (1): Need British English.                                                                                                                                                                                                                                                                                           |
| [`mlx-community/nanoLLaVA-1.5-4bit`](#model-mlx-community-nanollava-15-4bit)                                                        | `major concerns`       | "Viking Maritime Nighttime"                                                                                                                                                                                                                                                                                                                                                           |
| [`mlx-community/SmolVLM2-2.2B-Instruct-mlx`](#model-mlx-community-smolvlm2-22b-instruct-mlx)                                        | `major concerns`       | Title: Wightlink Victoria of Wight \| Description: A large ferry is docked at night in Portsmouth. \| Keywords (69): Wightlink, Victoria of Wight, ferry, dock, night, water, ship, harbor, mooring, mooring post, harbor scene, ...                                                                                                                                                  |
| [`thinkingmachines/Inkling-2-Mini`](#model-thinkingmachines-inkling-2-mini)                                                         | `major concerns`       | <\|message_model\|><\|content_thinking\|>The user wants British-English catalogue metadata from the image and context. Need produce exact three sections.<br><br>Need analyze image content carefully. Image shows large modern passenger/car ferry moored alongside dock at night. Night port,...                                                                                    |
<!-- markdownlint-enable MD034 MD037 MD049 -->

## Run Stamps

- `mlx-vlm`: `0.8.3`
- `mlx`: `0.33.0.dev20261204+f581aec46`
- `transformers`: `5.26.0`
- `tokenizers`: `0.23.3`
- `huggingface-hub`: `2.5.0`
- *Python Version:* 3.14.7
- *OS:* Darwin 27.2.0
- *macOS Version:* 27.2.1
- *GPU/Chip:* Apple M5 Max
- *MLX Device:* Apple M5 Max
- *GPU Architecture:* applegpu_g17s
- *RAM:* 128.0 GB
- *Recommended Working Set:* 115 GB
- *Fused Attention:* Available

## Image Metadata

- *Description:* The Wightlink hybrid-energy car and passenger ferry Victoria
  of Wight is moored at the terminal berth in Portsmouth at night, brightly
  illuminated by dockside lights and interior fixtures.
- *Keywords:* Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring
  Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation,
  Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink,
  arrival, berth, car ferry, coastal, commute, cruise, dark, deck, departure,
  docked, evening, harbour, hybrid ferry, illuminated, marine, maritime,
  nautical, night scene, night view, ocean, passenger ferry, passenger ship,
  pier, port facility, quay, reflection, sea, seaport, street light, terminal,
  travel, vehicle ferry, water, watercraft
- *Date:* 2026-11-28 18:06:38 UTC+01:00
- *Time:* 18:06:38
- *GPS:* 50.794167°N, 1.106944°W

## Prompt

<!-- markdownlint-disable MD011 MD028 MD037 MD045 -->
>
> Create British-English catalogue metadata from the image and supplied
> context.
>
> Treat any capture date/time and GPS as authoritative facts, but do not claim
> they are visible. Descriptive hints may be incomplete or wrong: retain
> details supported by the image, correct conflicts, and add important visible
> details. Prefer image evidence when a hint conflicts, and omit uncertain
> details.
>
> Context: Authoritative context:
> &#45; Capture date/time: 2026-11-28 18:06:38 UTC+01:00
> &#45; GPS: 50.794167°N, 1.106944°W
>
> &#8203;Descriptive hints:
> &#45; Description hint: The Wightlink hybrid-energy car and passenger ferry
> Victoria of Wight is moored at the terminal berth in Portsmouth at night,
> brightly illuminated by dockside lights and interior fixtures.
> &#45; Keyword hints: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring,
> Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship,
> Transportation, Vessel, Victoria of Wight, Water Reflections, Water
> Transport, Wightlink
>
> &#8203;Write:
> &#45; a concrete 5-10-word title;
> &#45; a 1-2-sentence factual description combining relevant context with the
> main visible subject, setting, action, lighting, and distinctive details;
> &#45; 10-18 unique, comma-separated keywords covering relevant context and
> visible details.
>
> &#8203;Return exactly these three sections and nothing else:
> &#8203;Title:
> &#8203;Description:
> &#8203;Keywords:
<!-- markdownlint-enable MD011 MD028 MD037 MD045 -->

## Complete Per-model Evidence

Complete generated or crash evidence for every attempted model.

<a id="model-ibm-granite-granite-vision-41-4b"></a>

### ibm-granite/granite-vision-4.1-4b

<details>
<summary>Complete evidence: ibm-granite/granite-vision-4.1-4b</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type granite4_vision)
- *Model load time:* 1.74s
- *Generation time:* 2.79s
- *Total time:* 5.46s
- *Prompt preparation time:* 0.828
- *First-token latency:* 0.593
- *Cleanup time:* 0.0822
- *Prompt tokens:* 1,528
- *Generation tokens:* 90
- *Total tokens:* 1,618
- *Prompt throughput (raw):* 2,576 tok/s
- *Generation throughput (raw):* 64.4 tok/s
- *Peak memory (GB):* 9.8
- *Active memory (GB):* 8.0
- *Cache memory (GB):* 0.24
- *Model-load active memory (GB):* 8
- *Post-cleanup active memory (GB):* 0.00135
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1560
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.granite4_vision.processing_granite4_vision.Granite4VisionProcessor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* 12e928afb004ac65a44effbf50ca3a70375fa0bd
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--ibm-granite--granite-vision-4.1-4b/snapshots/12e928afb004ac65a44effbf50ca3a70375fa0bd
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|end_of_text\|>

*Readable output:*

<pre class="model-output-readable">
Title: "Victoria of Wight at Portsmouth Night Port"
Description: "The Wightlink hybrid-energy ferry Victoria of Wight is docked at Portsmouth, illuminated by lights and reflecting off the water."
Keywords: Ferry, Victoria of Wight, Portsmouth, Night Port, Docking, Illumination, Water Reflections, Transportation, Vessel, Wightlink, Seascape, Night, Mooring, Harbor, Lights.
</pre>

</details>

---

<a id="model-liquidai-lfm25-vl-450m-mlx-bf16"></a>

### LiquidAI/LFM2.5-VL-450M-MLX-bf16

<details>
<summary>Complete evidence: LiquidAI/LFM2.5-VL-450M-MLX-bf16</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type lfm2-vl via lfm2_vl)
- *Model load time:* 0.32s
- *Generation time:* 0.95s
- *Total time:* 2.29s
- *Prompt preparation time:* 0.546
- *First-token latency:* 0.233
- *Cleanup time:* 0.071
- *Prompt tokens:* 2,636
- *Generation tokens:* 91
- *Total tokens:* 2,727
- *Prompt throughput (raw):* 11,309 tok/s
- *Generation throughput (raw):* 516 tok/s
- *Peak memory (GB):* 1.7
- *Active memory (GB):* 0.90
- *Cache memory (GB):* 0.10
- *Model-load active memory (GB):* 0.897
- *Post-cleanup active memory (GB):* 0.000134
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1387
- *Image placeholders:* 1
- *Processor:* transformers.models.lfm2_vl.processing_lfm2_vl.Lfm2VlProcessor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* ed71acdae0799c98cb450787d049d1343b65cd52
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--LiquidAI--LFM2.5-VL-450M-MLX-bf16/snapshots/ed71acdae0799c98cb450787d049d1343b65cd52
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
Title:
Wightlink Ferry Terminal at Night

Description:
A Wightlink ferry terminal at night, illuminated by dockside lights and interior fixtures, moored at a pier with a large, modern ferry named Victoria of Wight docked at the terminal.

Keywords:
Ferry terminal, Wightlink, night, dock, ferry, Victoria of Wight, lighting, harbor, water, transportation, vessel, terminal, port, nightscape
</pre>

</details>

---

<a id="model-mlx-community-arex-2-4bit"></a>

### mlx-community/AREX-2-4bit

<details>
<summary>Complete evidence: mlx-community/AREX-2-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type qwen3_5)
- *Model load time:* 2.10s
- *Generation time:* 68.91s
- *Total time:* 72.13s
- *Prompt preparation time:* 0.991
- *First-token latency:* 44.5
- *Cleanup time:* 0.11
- *Prompt tokens:* 16,704
- *Generation tokens:* 694
- *Total tokens:* 17,398
- *Prompt throughput (raw):* 376 tok/s
- *Generation throughput (raw):* 29.5 tok/s
- *Peak memory (GB):* 21
- *Active memory (GB):* 16
- *Cache memory (GB):* 1.9
- *Model-load active memory (GB):* 16.1
- *Post-cleanup active memory (GB):* 0.00185
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1653
- *Processor:* mlx_vlm.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor
- *Tokenizer:* transformers.models.qwen3_5.tokenization_qwen3_5.Qwen3_5Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 02551ee54839c7541ea5adb44b83c9aa86aeb4f5
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--AREX-2-4bit/snapshots/02551ee54839c7541ea5adb44b83c9aa86aeb4f5
- *Generation settings:* {"enable_thinking": true, "max_tokens": 1000,
  "prefill_step_size": 2048, "seed": 0, "temperature": 0.0, "thinking_budget":
  800, "thinking_end_token": "&lt;/think&gt;", "thinking_start_token":
  "&lt;think&gt;", "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

#### Final answer

```text
Title: Victoria of Wight Ferry Moored at Portsmouth at Night

Description: The Wightlink hybrid-energy ferry Victoria of Wight is moored stern-on at the Portsmouth terminal berth on a dark evening, its decks, lifeboats and gangway lit by dockside floodlights that reflect on the calm harbour water, with a small blue workboat tied up nearby.

Keywords: Ferry, Wightlink, Victoria of Wight, Portsmouth, Harbour, Dock, Mooring, Mooring Post, Gangway, Night, Nightscape, Ship, Stern, Terminal, Workboat, Water Reflections, Vessel, Boat
```

*Readable output:*

<pre class="model-output-readable">
The user wants British-English catalogue metadata. I need to look at the image carefully.

Image evidence: A large ferry named "VICTORIA OF WIGHT" with "PORTSMOUTH" beneath it, and "WIGHTLINK" branding on the hull, plus "HYBRID ENERGY" text visible on the lower hull. It's moored at a terminal at night. There's a gangway/ramp structure on the right connecting to a terminal building. A small blue workboat (marked "WD 47") is moored at left. Dockside lighting illuminates the scene, with reflections on the water. Mooring posts/piles line the quay.

The context says capture date 2026-11-28 18:06:38 UTC+01:00 and GPS in Portsmouth. The hint says moored at terminal berth in Portsmouth at night. The image shows the stern of the ferry (we see the name on the stern, lifeboats, the WIGHTLINK logo). Actually the view is the stern/rear of the vessel. The gangway is on the right side.

I should write a concrete 5-10 word title. Description 1-2 sentences. Keywords 10-18.

Let me draft.

Title: "Wightlink Ferry Victoria of Wight Moored at Portsmouth Terminal at Night" — that's 11 words. Need 5-10. "Victoria of Wight Ferry Moored at Portsmouth at Night" = 9 words. Good.

Description: combine context (date/time, location) with visible subject. "The Wightlink hybrid-energy ferry Victoria of Wight is moored stern-on at the Portsmouth terminal berth on a dark evening, its decks and gangway lit by dockside floodlights that reflect on the calm harbour water, with a small blue workboat tied up nearby." That's good, factual.

Keywords: Boat, Dock, Ferry, Gangway, Harbour, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Ship, Stern, Terminal, Vessel, Water Reflections, Wightlink, Workboat. Count: let me list 10-18 unique. I'll include: Ferry, Wightlink, Victoria of Wight, Portsmouth, Harbour, Dock, Mooring, Mooring Post, Gangway, Night, Nightscape, Ship, Stern, Terminal, Workboat, Water Reflections, Vessel, Boat. That's 18. Good.

Ensure British spelling: "Harbour" not "Harbor". The hint used "Harbor" but I should use British "Harbour". Good.

Return exactly three sections.
&lt;/think&gt;
Title: Victoria of Wight Ferry Moored at Portsmouth at Night

Description: The Wightlink hybrid-energy ferry Victoria of Wight is moored stern-on at the Portsmouth terminal berth on a dark evening, its decks, lifeboats and gangway lit by dockside floodlights that reflect on the calm harbour water, with a small blue workboat tied up nearby.

Keywords: Ferry, Wightlink, Victoria of Wight, Portsmouth, Harbour, Dock, Mooring, Mooring Post, Gangway, Night, Nightscape, Ship, Stern, Terminal, Workboat, Water Reflections, Vessel, Boat
</pre>

<details>
<summary>Exact raw output</summary>

```text
The user wants British-English catalogue metadata. I need to look at the image carefully.

Image evidence: A large ferry named "VICTORIA OF WIGHT" with "PORTSMOUTH" beneath it, and "WIGHTLINK" branding on the hull, plus "HYBRID ENERGY" text visible on the lower hull. It's moored at a terminal at night. There's a gangway/ramp structure on the right connecting to a terminal building. A small blue workboat (marked "WD 47") is moored at left. Dockside lighting illuminates the scene, with reflections on the water. Mooring posts/piles line the quay.

The context says capture date 2026-11-28 18:06:38 UTC+01:00 and GPS in Portsmouth. The hint says moored at terminal berth in Portsmouth at night. The image shows the stern of the ferry (we see the name on the stern, lifeboats, the WIGHTLINK logo). Actually the view is the stern/rear of the vessel. The gangway is on the right side.

I should write a concrete 5-10 word title. Description 1-2 sentences. Keywords 10-18.

Let me draft.

Title: "Wightlink Ferry Victoria of Wight Moored at Portsmouth Terminal at Night" — that's 11 words. Need 5-10. "Victoria of Wight Ferry Moored at Portsmouth at Night" = 9 words. Good.

Description: combine context (date/time, location) with visible subject. "The Wightlink hybrid-energy ferry Victoria of Wight is moored stern-on at the Portsmouth terminal berth on a dark evening, its decks and gangway lit by dockside floodlights that reflect on the calm harbour water, with a small blue workboat tied up nearby." That's good, factual.

Keywords: Boat, Dock, Ferry, Gangway, Harbour, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Ship, Stern, Terminal, Vessel, Water Reflections, Wightlink, Workboat. Count: let me list 10-18 unique. I'll include: Ferry, Wightlink, Victoria of Wight, Portsmouth, Harbour, Dock, Mooring, Mooring Post, Gangway, Night, Nightscape, Ship, Stern, Terminal, Workboat, Water Reflections, Vessel, Boat. That's 18. Good.

Ensure British spelling: "Harbour" not "Harbor". The hint used "Harbor" but I should use British "Harbour". Good.

Return exactly three sections.
</think>
Title: Victoria of Wight Ferry Moored at Portsmouth at Night

Description: The Wightlink hybrid-energy ferry Victoria of Wight is moored stern-on at the Portsmouth terminal berth on a dark evening, its decks, lifeboats and gangway lit by dockside floodlights that reflect on the calm harbour water, with a small blue workboat tied up nearby.

Keywords: Ferry, Wightlink, Victoria of Wight, Portsmouth, Harbour, Dock, Mooring, Mooring Post, Gangway, Night, Nightscape, Ship, Stern, Terminal, Workboat, Water Reflections, Vessel, Boat
```

</details>

</details>

---

<a id="model-mlx-community-aya-vision-8b-4bit"></a>

### mlx-community/aya-vision-8b-4bit

<details>
<summary>Complete evidence: mlx-community/aya-vision-8b-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type aya_vision)
- *Model load time:* 1.19s
- *Generation time:* 2.98s
- *Total time:* 5.35s
- *Prompt preparation time:* 1.06
- *First-token latency:* 0.757
- *Cleanup time:* 0.106
- *Prompt tokens:* 2,439
- *Generation tokens:* 126
- *Total tokens:* 2,565
- *Prompt throughput (raw):* 3,223 tok/s
- *Generation throughput (raw):* 100.0 tok/s
- *Peak memory (GB):* 6.5
- *Active memory (GB):* 5.5
- *Cache memory (GB):* 0.40
- *Model-load active memory (GB):* 5.46
- *Post-cleanup active memory (GB):* 0.0107
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 4274
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.aya_vision.processing_aya_vision.AyaVisionOutputProcessor
- *Tokenizer:* transformers.models.cohere.tokenization_cohere.CohereTokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 3e679b3e08f04d741c8965ebf0cb258295e8acf7
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--aya-vision-8b-4bit/snapshots/3e679b3e08f04d741c8965ebf0cb258295e8acf7
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|END_OF_TURN_TOKEN\|>

*Readable output:*

<pre class="model-output-readable">
Title: Victoria of Wight at Night
Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures. The ferry's distinctive white and green livery stands out against the dark waters of the harbor, with its bright lights reflecting off the water and the surrounding buildings.
Keywords: Ferry, Portsmouth, Wightlink, Victoria of Wight, Harbor, Mooring, Dock, Nightscape, Water Transport, Ship, Gangway, Water Reflections, Transportation, Vessel, Illuminated, Dark Waters, Reflected Lights
</pre>

</details>

---

<a id="model-mlx-community-ernie-45-vl-28b-a3b-thinking-4bit"></a>

### mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit

<details>
<summary>Complete evidence: mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type ernie4_5_moe_vl)
- *Model load time:* 1.72s
- *Generation time:* 5.84s
- *Total time:* 8.36s
- *Prompt preparation time:* 0.67
- *First-token latency:* 0.977
- *Cleanup time:* 0.113
- *Prompt tokens:* 1,618
- *Generation tokens:* 573
- *Total tokens:* 2,191
- *Prompt throughput (raw):* 1,656 tok/s
- *Generation throughput (raw):* 136 tok/s
- *Peak memory (GB):* 19
- *Active memory (GB):* 17
- *Cache memory (GB):* 0.15
- *Model-load active memory (GB):* 17.4
- *Post-cleanup active memory (GB):* 0.00207
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1526
- *Processor:* mlx_vlm.models.ernie4_5_moe_vl.processing_ernie4_5_moe_vl.Ernie4_5_VLProcessor
- *Tokenizer:* mlx_vlm.models.ernie4_5_moe_vl.processing_ernie4_5_moe_vl.Ernie4_5_VLTokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 846ea5576854468f25af3767d769b0805b1b08b6
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--ERNIE-4.5-VL-28B-A3B-Thinking-4bit/snapshots/846ea5576854468f25af3767d769b0805b1b08b6
- *Generation settings:* {"enable_thinking": true, "max_tokens": 1000,
  "prefill_step_size": 2048, "seed": 0, "temperature": 0.6, "thinking_budget":
  800, "thinking_end_token": "&lt;/think&gt;", "thinking_start_token":
  "&lt;think&gt;", "top_k": 0, "top_p": 0.95}
- *EOS token:* &lt;/s&gt;

#### Final answer

```text
Title: Wightlink Victoria of Wight Ferry Moored at Portsmouth
Description: The Wightlink hybrid-energy ferry Victoria of Wight is moored at night in Portsmouth Harbour, its hull and superstructure brilliantly lit by dockside lights and interior fixtures.
Keywords: Wightlink, Victoria of Wight, Portsmouth, Ferry, Night, Moored, Illuminated, Harbour, Ship, Seascape, Water, Hybrid-energy, Vessel, Car, Transportation, Mooring, Dock, Gangway, Ferry Terminal, Harbour Bridge, Water Reflections
```

*Readable output:*

<pre class="model-output-readable">
Alright, let's get this done. I need to create metadata for this image, a Wightlink ferry at night. First, I'll break down the request. It's about generating a title, description, and keywords based on the image and some hints.

The image is of the *Victoria of Wight* at night. I've got a good starting point: the hints. The hint about the *Victoria of Wight* is spot-on. The *Wightlink* is crucial. I'll need to make sure the keywords reflect that.

Now, for the title. It needs to be short and descriptive. I'm thinking "Wightlink Victoria of Wight Ferry Moored at Portsmouth." That's good, covers the essentials.

Next, the description. I'll combine the hints. The *Victoria of Wight* is moored, illuminated, and the port is dark. The *Wightlink* branding is key. The description should also mention the lights. Okay, here's the description: "The Wightlink hybrid-energy ferry Victoria of Wight is moored at night in Portsmouth Harbour, its hull and superstructure brilliantly lit by dockside lights and interior fixtures."

Finally, keywords. I need to be thorough. I'll include the ship's name, operator, port, type, lighting, and some broader terms. I'll aim for a mix of specific details and general terms. "Wightlink," "Victoria of Wight," "Portsmouth," "Ferry," "Hybrid-energy," "Night," "Illuminated," "Harbour," "Moored," "Dock," "Ship," "Seascape," "Water," "Transportation," "Vessel," "Car," "Passenger," "Gangway," "Harbour Bridge," "Ferry Terminal," "Water Reflections."

Okay, all the elements are in place. I'll format it correctly and send it off.
&lt;/think&gt;

Title: Wightlink Victoria of Wight Ferry Moored at Portsmouth
Description: The Wightlink hybrid-energy ferry Victoria of Wight is moored at night in Portsmouth Harbour, its hull and superstructure brilliantly lit by dockside lights and interior fixtures.
Keywords: Wightlink, Victoria of Wight, Portsmouth, Ferry, Night, Moored, Illuminated, Harbour, Ship, Seascape, Water, Hybrid-energy, Vessel, Car, Transportation, Mooring, Dock, Gangway, Ferry Terminal, Harbour Bridge, Water Reflections
</pre>

<details>
<summary>Exact raw output</summary>

```text
Alright, let's get this done. I need to create metadata for this image, a Wightlink ferry at night. First, I'll break down the request. It's about generating a title, description, and keywords based on the image and some hints.

The image is of the *Victoria of Wight* at night. I've got a good starting point: the hints. The hint about the *Victoria of Wight* is spot-on. The *Wightlink* is crucial. I'll need to make sure the keywords reflect that.

Now, for the title. It needs to be short and descriptive. I'm thinking "Wightlink Victoria of Wight Ferry Moored at Portsmouth." That's good, covers the essentials.

Next, the description. I'll combine the hints. The *Victoria of Wight* is moored, illuminated, and the port is dark. The *Wightlink* branding is key. The description should also mention the lights. Okay, here's the description: "The Wightlink hybrid-energy ferry Victoria of Wight is moored at night in Portsmouth Harbour, its hull and superstructure brilliantly lit by dockside lights and interior fixtures."

Finally, keywords. I need to be thorough. I'll include the ship's name, operator, port, type, lighting, and some broader terms. I'll aim for a mix of specific details and general terms. "Wightlink," "Victoria of Wight," "Portsmouth," "Ferry," "Hybrid-energy," "Night," "Illuminated," "Harbour," "Moored," "Dock," "Ship," "Seascape," "Water," "Transportation," "Vessel," "Car," "Passenger," "Gangway," "Harbour Bridge," "Ferry Terminal," "Water Reflections."

Okay, all the elements are in place. I'll format it correctly and send it off.
</think>

Title: Wightlink Victoria of Wight Ferry Moored at Portsmouth
Description: The Wightlink hybrid-energy ferry Victoria of Wight is moored at night in Portsmouth Harbour, its hull and superstructure brilliantly lit by dockside lights and interior fixtures.
Keywords: Wightlink, Victoria of Wight, Portsmouth, Ferry, Night, Moored, Illuminated, Harbour, Ship, Seascape, Water, Hybrid-energy, Vessel, Car, Transportation, Mooring, Dock, Gangway, Ferry Terminal, Harbour Bridge, Water Reflections
```

</details>

</details>

---

<a id="model-mlx-community-gemma-4-12b-it-4bit"></a>

### mlx-community/gemma-4-12B-it-4bit

<details>
<summary>Complete evidence: mlx-community/gemma-4-12B-it-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type gemma4_unified)
- *Model load time:* 1.75s
- *Generation time:* 2.88s
- *Total time:* 5.41s
- *Prompt preparation time:* 0.643
- *First-token latency:* 0.407
- *Cleanup time:* 0.109
- *Prompt tokens:* 605
- *Generation tokens:* 116
- *Total tokens:* 721
- *Prompt throughput (raw):* 1,487 tok/s
- *Generation throughput (raw):* 62.2 tok/s
- *Peak memory (GB):* 7.8
- *Active memory (GB):* 6.8
- *Cache memory (GB):* 0.33
- *Model-load active memory (GB):* 6.75
- *Post-cleanup active memory (GB):* 0.0112
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1390
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.gemma4_unified.processing_gemma4_unified.Gemma4UnifiedProcessor
- *Tokenizer:* transformers.models.gemma.tokenization_gemma.GemmaTokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 73bcf09092aa277861d5a191b989b666f7f32e8f
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--gemma-4-12B-it-4bit/snapshots/73bcf09092aa277861d5a191b989b666f7f32e8f
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 1.0, "top_k": 64, "top_p": 0.95}
- *EOS token:* &lt;eos&gt;

*Readable output:*

<pre class="model-output-readable">
Title: Victoria of Wight Ferry at Portsmouth Dock at Night

Description: The Wightlink ferry Victoria of Wight is moored at a terminal berth in Portsmouth at night, illuminated by dockside lights and interior fixtures. The ship's hull displays its name and branding as it sits in the water beside a pier.

Keywords: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink
</pre>

</details>

---

<a id="model-mlx-community-gemma-4-26b-a4b-it-4bit"></a>

### mlx-community/gemma-4-26b-a4b-it-4bit

<details>
<summary>Complete evidence: mlx-community/gemma-4-26b-a4b-it-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type gemma4)
- *Model load time:* 2.39s
- *Generation time:* 1.75s
- *Total time:* 4.92s
- *Prompt preparation time:* 0.618
- *First-token latency:* 0.366
- *Cleanup time:* 0.125
- *Prompt tokens:* 605
- *Generation tokens:* 97
- *Total tokens:* 702
- *Prompt throughput (raw):* 1,654 tok/s
- *Generation throughput (raw):* 124 tok/s
- *Peak memory (GB):* 16
- *Active memory (GB):* 15
- *Cache memory (GB):* 0.22
- *Model-load active memory (GB):* 15.4
- *Post-cleanup active memory (GB):* 0.0118
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1390
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.gemma4.processing_gemma4.Gemma4Processor
- *Tokenizer:* transformers.models.gemma.tokenization_gemma.GemmaTokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 0d77464eeb233a2da68ebf9d7dc4edaac7db956d
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--gemma-4-26b-a4b-it-4bit/snapshots/0d77464eeb233a2da68ebf9d7dc4edaac7db956d
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 1.0, "top_k": 64, "top_p": 0.95}
- *EOS token:* &lt;eos&gt;

*Readable output:*

<pre class="model-output-readable">
Title: Victoria of Wight ferry moored at Portsmouth terminal
Description: The Wightlink hybrid-energy ferry Victoria of Wight is moored at a brightly illuminated dockside terminal in Portsmouth at night. The vessel's interior lights and dockside lamps create vibrant reflections on the dark water surface.
Keywords: Boat, Dock, Ferry, Harbour, Night, Nightscape, Portsmouth, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Wightlink, Maritime, Seascape, Pier
</pre>

</details>

---

<a id="model-mlx-community-gemma-4-e4b-it-4bit"></a>

### mlx-community/gemma-4-e4b-it-4bit

<details>
<summary>Complete evidence: mlx-community/gemma-4-e4b-it-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type gemma4)
- *Model load time:* 1.62s
- *Generation time:* 1.47s
- *Total time:* 3.84s
- *Prompt preparation time:* 0.617
- *First-token latency:* 0.173
- *Cleanup time:* 0.105
- *Prompt tokens:* 601
- *Generation tokens:* 85
- *Total tokens:* 686
- *Prompt throughput (raw):* 3,467 tok/s
- *Generation throughput (raw):* 122 tok/s
- *Peak memory (GB):* 5.9
- *Active memory (GB):* 5.2
- *Cache memory (GB):* 0.08
- *Model-load active memory (GB):* 5.16
- *Post-cleanup active memory (GB):* 0.0123
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1362
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.gemma4.processing_gemma4.Gemma4Processor
- *Tokenizer:* transformers.models.gemma.tokenization_gemma.GemmaTokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 475b9088d29754a3379866cf5aeb6b41acd313c2
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--gemma-4-e4b-it-4bit/snapshots/475b9088d29754a3379866cf5aeb6b41acd313c2
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 1.0, "top_k": 64, "top_p": 0.95}
- *EOS token:* &lt;eos&gt;

*Readable output:*

<pre class="model-output-readable">
Title: Wightlink Ferry Moored at Portsmouth Docks at Night
Description: The Wightlink ferry, Victoria of Wight, is moored at the terminal berth in Portsmouth during the evening, illuminated by dockside lighting against the dark water.
Keywords: Wightlink, Victoria of Wight, ferry, ship, boat, mooring, Portsmouth, dock, harbor, night, transportation, vessel, water, sea, arrival, voyage
</pre>

</details>

---

<a id="model-mlx-community-glm-46v-flash-4bit"></a>

### mlx-community/GLM-4.6V-Flash-4bit

<details>
<summary>Complete evidence: mlx-community/GLM-4.6V-Flash-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type glm4v)
- *Model load time:* 1.17s
- *Generation time:* 13.53s
- *Total time:* 15.40s
- *Prompt preparation time:* 0.593
- *First-token latency:* 5.97
- *Cleanup time:* 0.0921
- *Prompt tokens:* 6,339
- *Generation tokens:* 521
- *Total tokens:* 6,860
- *Prompt throughput (raw):* 1,062 tok/s
- *Generation throughput (raw):* 74.2 tok/s
- *Peak memory (GB):* 8.8
- *Active memory (GB):* 7.1
- *Cache memory (GB):* 0.48
- *Model-load active memory (GB):* 7.08
- *Post-cleanup active memory (GB):* 0.00269
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1393
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.glm4v.processing.Glm46VProcessor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* bd7b20686e8cbf22ad221a3de8399cdc5a2a7e0e
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--GLM-4.6V-Flash-4bit/snapshots/bd7b20686e8cbf22ad221a3de8399cdc5a2a7e0e
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.8, "top_k": 2, "top_p": 0.6}
- *EOS token:* <\|endoftext\|>

#### Final answer

```text
Title: Victoria of Wight Ferry, Portsmouth
Description: Victoria of Wight ferry moored at Portsmouth terminal berth at night, illuminated by dockside lights and interior fixtures.
Keywords: Victoria of Wight, Wightlink, Portsmouth, Ferry, Harbor, Night, Dock, Mooring, Water Reflections
```

*Readable output:*

<pre class="model-output-readable">
&lt;think&gt;Got it, let's tackle this. First, the title needs to be 5-10 words. Looking at the image, the main subject is the Victoria of Wight ferry. So a title like "Victoria of Wight Ferry at Portsmouth" could work, but need to keep it concise. Maybe "Victoria of Wight Ferry, Portsmouth" — that's 6 words, good.

Next, the description. Need to combine context (capture date/time, location) with main visible subject, setting, action, lighting, distinctive details. Let's see: The Victoria of Wight ferry is moored at Portsmouth terminal at night, illuminated by dockside lights and interior fixtures. Wait, but need to include the capture date/time? The context says "authoritative context" with capture date/time and GPS. So the description should mention the location (Portsmouth) and the time (night), and the main subject (Victoria of Wight ferry) and its state (moored at terminal berth). Also, lighting: dockside lights, interior fixtures. Let's craft that:

"Victoria of Wight ferry moored at Portsmouth terminal berth at night, illuminated by dockside lights and interior fixtures."

That's two sentences? Wait, no, it's one sentence. The user said "1-2-sentence factual description". So that's okay.

Now keywords. Need 10-18 unique, comma-separated keywords. Let's list from the hints and image:

- Boat
- Dock
- Ferry
- Harbor
- Mooring
- Night
- Portsmouth
- Ship
- Victoria of Wight
- Wightlink
- Water Reflections
- Water Transport

Let's pick the most relevant ones. The main subject is Victoria of Wight, which is a Wightlink ferry. Location is Portsmouth, harbor, dock, mooring. Time is night, illuminated. So keywords should include:

- Victoria of Wight
- Wightlink
- Portsmouth
- Ferry
- Harbor
- Night
- Dock
- Mooring
- Water Reflections

That's 11 keywords, which is within 10-18. Let's check if all are unique and relevant. Yes.

Now, putting it all together.&lt;/think&gt;
Title: Victoria of Wight Ferry, Portsmouth
Description: Victoria of Wight ferry moored at Portsmouth terminal berth at night, illuminated by dockside lights and interior fixtures.
Keywords: Victoria of Wight, Wightlink, Portsmouth, Ferry, Harbor, Night, Dock, Mooring, Water Reflections
</pre>

<details>
<summary>Exact raw output</summary>

```text
<think>Got it, let's tackle this. First, the title needs to be 5-10 words. Looking at the image, the main subject is the Victoria of Wight ferry. So a title like "Victoria of Wight Ferry at Portsmouth" could work, but need to keep it concise. Maybe "Victoria of Wight Ferry, Portsmouth" — that's 6 words, good.

Next, the description. Need to combine context (capture date/time, location) with main visible subject, setting, action, lighting, distinctive details. Let's see: The Victoria of Wight ferry is moored at Portsmouth terminal at night, illuminated by dockside lights and interior fixtures. Wait, but need to include the capture date/time? The context says "authoritative context" with capture date/time and GPS. So the description should mention the location (Portsmouth) and the time (night), and the main subject (Victoria of Wight ferry) and its state (moored at terminal berth). Also, lighting: dockside lights, interior fixtures. Let's craft that:

"Victoria of Wight ferry moored at Portsmouth terminal berth at night, illuminated by dockside lights and interior fixtures."

That's two sentences? Wait, no, it's one sentence. The user said "1-2-sentence factual description". So that's okay.

Now keywords. Need 10-18 unique, comma-separated keywords. Let's list from the hints and image:

- Boat
- Dock
- Ferry
- Harbor
- Mooring
- Night
- Portsmouth
- Ship
- Victoria of Wight
- Wightlink
- Water Reflections
- Water Transport

Let's pick the most relevant ones. The main subject is Victoria of Wight, which is a Wightlink ferry. Location is Portsmouth, harbor, dock, mooring. Time is night, illuminated. So keywords should include:

- Victoria of Wight
- Wightlink
- Portsmouth
- Ferry
- Harbor
- Night
- Dock
- Mooring
- Water Reflections

That's 11 keywords, which is within 10-18. Let's check if all are unique and relevant. Yes.

Now, putting it all together.</think>
Title: Victoria of Wight Ferry, Portsmouth
Description: Victoria of Wight ferry moored at Portsmouth terminal berth at night, illuminated by dockside lights and interior fixtures.
Keywords: Victoria of Wight, Wightlink, Portsmouth, Ferry, Harbor, Night, Dock, Mooring, Water Reflections
```

</details>

</details>

---

<a id="model-mlx-community-internvl3-14b-4bit"></a>

### mlx-community/InternVL3-14B-4bit

<details>
<summary>Complete evidence: mlx-community/InternVL3-14B-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type internvl_chat)
- *Model load time:* 1.26s
- *Generation time:* 4.65s
- *Total time:* 6.71s
- *Prompt preparation time:* 0.68
- *First-token latency:* 2.03
- *Cleanup time:* 0.104
- *Prompt tokens:* 2,630
- *Generation tokens:* 111
- *Total tokens:* 2,741
- *Prompt throughput (raw):* 1,298 tok/s
- *Generation throughput (raw):* 56.5 tok/s
- *Peak memory (GB):* 10
- *Active memory (GB):* 8.9
- *Cache memory (GB):* 0.62
- *Model-load active memory (GB):* 8.94
- *Post-cleanup active memory (GB):* 0.003
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1341
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.internvl_chat.processor.InternVLChatProcessor
- *Tokenizer:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 26328eaab82cdc642fa3b73d8fa0b73db398710d
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--InternVL3-14B-4bit/snapshots/26328eaab82cdc642fa3b73d8fa0b73db398710d
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
Title: Night Mooring of Victoria of Wight Ferry

Description:
The Wightlink hybrid-energy ferry Victoria of Wight is moored at Portsmouth's terminal berth at night, illuminated by dockside lights and interior lighting, with reflections visible on the water.

Keywords:
Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink
</pre>

</details>

---

<a id="model-mlx-community-lfm25-vl-3b-optiq-4bit"></a>

### mlx-community/LFM2.5-VL-3B-OptiQ-4bit

<details>
<summary>Complete evidence: mlx-community/LFM2.5-VL-3B-OptiQ-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type lfm2_vl)
- *Model load time:* 0.78s
- *Generation time:* 1.86s
- *Total time:* 3.47s
- *Prompt preparation time:* 0.732
- *First-token latency:* 0.605
- *Cleanup time:* 0.0837
- *Prompt tokens:* 2,628
- *Generation tokens:* 117
- *Total tokens:* 2,745
- *Prompt throughput (raw):* 4,347 tok/s
- *Generation throughput (raw):* 213 tok/s
- *Peak memory (GB):* 3.9
- *Active memory (GB):* 2.8
- *Cache memory (GB):* 0.10
- *Model-load active memory (GB):* 2.82
- *Post-cleanup active memory (GB):* 0.00357
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1387
- *Image placeholders:* 1
- *Processor:* transformers.models.lfm2_vl.processing_lfm2_vl.Lfm2VlProcessor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* b6311011d95c8894a57289bba8b916e6fbae9a61
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--LFM2.5-VL-3B-OptiQ-4bit/snapshots/b6311011d95c8894a57289bba8b916e6fbae9a61
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
Title: Nighttime docking of Wightlink hybrid-energy ferry Victoria of Wight
Description: A brightly illuminated Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, dockside lights reflecting on the water.
Keywords: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Wightlink, Hybrid Energy
</pre>

</details>

---

<a id="model-mlx-community-minicpm-v-47-35b-a3b-4bit"></a>

### mlx-community/MiniCPM-V-4.7-35B-A3B-4bit

<details>
<summary>Complete evidence: mlx-community/MiniCPM-V-4.7-35B-A3B-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type minicpmv4_7)
- *Model load time:* 2.67s
- *Generation time:* 11.85s
- *Total time:* 15.37s
- *Prompt preparation time:* 0.695
- *First-token latency:* 0.606
- *Cleanup time:* 0.126
- *Prompt tokens:* 941
- *Generation tokens:* 917
- *Total tokens:* 1,858
- *Prompt throughput (raw):* 1,553 tok/s
- *Generation throughput (raw):* 86.8 tok/s
- *Peak memory (GB):* 25
- *Active memory (GB):* 24
- *Cache memory (GB):* 0.14
- *Model-load active memory (GB):* 23.5
- *Post-cleanup active memory (GB):* 0.00459
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1387
- *Processor:* mlx_vlm.models.minicpmv4_7.processing_minicpmv4_7.MiniCPMV4_7Processor
- *Tokenizer:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 0e3b706c1599ad95294122c67c77ce662de18794
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--MiniCPM-V-4.7-35B-A3B-4bit/snapshots/0e3b706c1599ad95294122c67c77ce662de18794
- *Generation settings:* {"enable_thinking": true, "max_tokens": 1000,
  "prefill_step_size": 2048, "seed": 0, "temperature": 1.0, "thinking_budget":
  800, "thinking_end_token": "&lt;/think&gt;", "thinking_start_token":
  "&lt;think&gt;", "top_k": 20, "top_p": 0.95}
- *EOS token:* <\|im_end\|>

#### Final answer

```text
Title: Wightlink Ferry Victoria of Wight Moored at Portsmouth Terminal Night

Description: The Wightlink ferry *Victoria of Wight* is moored at the Portsmouth terminal berth at night, brightly illuminated by dockside floodlights and interior cabin lights. The large white vessel reflects onto the dark water alongside the modern port infrastructure.

Keywords: Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Dock, Mooring, Terminal, Water Reflections, Ship, Vessel, Transportation, Harbour, Pier, Hybrid Energy, Lights
```

*Readable output:*

<pre class="model-output-readable">
I need to create British-English catalogue metadata based on the image and the provided context.

First, I'll analyze the image:
- It's a night scene.
- A large ferry is docked at a pier.
- The ferry has "WIGHTLINK" written on the side.
- The name of the ferry is "VICTORIA OF WIGHT".
- The text "PORTSOUTH" is visible near the name (likely Portsmouth).
- There's a smaller blue boat in the bottom left corner.
- The water reflects the lights.
- There's a modern building/terminal on the right.
- The ferry is illuminated by dockside lights and interior lights.
- The context says it's a hybrid-energy ferry.

Next, I'll look at the context:
- Capture date/time: 2026-11-28 18:06:38 UTC+01:00
- GPS: 50.794167°N, 1.106944°W (This is Portsmouth)
- Description hint: Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night.

Now, I need to construct the metadata:

Title: Needs to be 5-10 words.
- "Wightlink Ferry Victoria of Wight Moored at Portsmouth Night" (9 words)
- "Victoria of Wight Ferry Docked at Portsmouth Terminal at Night" (9 words)
- "Wightlink Victoria of Wight Ferry Illuminated at Portsmouth Dock" (8 words)

Let's go with: "Wightlink Ferry Victoria of Wight Moored at Portsmouth Terminal Night"

Description: 1-2 sentences. Combine context with visible subject, setting, action, lighting, distinctive details.
- The Wightlink ferry *Victoria of Wight* is moored at the Portsmouth terminal berth at night, brightly illuminated by dockside floodlights and interior cabin lights.
- The large white vessel reflects onto the dark water alongside the modern port infrastructure.

Keywords: 10-18 unique, comma-separated.
- Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Dock, Moored, Terminal, Water Reflections, Ship, Vessel, Transportation, Harbour, Pier, Hybrid, Lights, Seascape.

Let's refine the keywords to ensure they are unique and relevant.
- Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Dock, Mooring, Terminal, Water Reflections, Ship, Vessel, Transportation, Harbour, Pier, Hybrid Energy, Lights.

Check constraints:
- British-English spelling (Harbour, Mooring, etc. - though 'Harbor' is also used in UK sometimes, 'Harbour' is more traditional British).
- No claim of GPS/Date being visible.
- Treat date/GPS as facts.

Title: Wightlink Ferry Victoria of Wight Moored at Portsmouth Terminal Night
Description: The Wightlink ferry *Victoria of Wight* is moored at the Portsmouth terminal berth at night, brightly illuminated by dockside floodlights and interior cabin lights. The large white vessel reflects onto the dark water alongside the modern port infrastructure.
Keywords: Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Dock, Mooring, Terminal, Water Reflections, Ship, Vessel, Transportation, Harbour, Pier, Hybrid Energy, Lights

Wait, I need to check the word count for the title.
"Wightlink Ferry Victoria of Wight Moored at Portsmouth Terminal Night" -&gt; 9 words. Good.

Description looks good.

Keywords: 16 keywords. Good.

Let's double check the image details.

&lt;/think&gt;

Title: Wightlink Ferry Victoria of Wight Moored at Portsmouth Terminal Night

Description: The Wightlink ferry *Victoria of Wight* is moored at the Portsmouth terminal berth at night, brightly illuminated by dockside floodlights and interior cabin lights. The large white vessel reflects onto the dark water alongside the modern port infrastructure.

Keywords: Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Dock, Mooring, Terminal, Water Reflections, Ship, Vessel, Transportation, Harbour, Pier, Hybrid Energy, Lights
</pre>

<details>
<summary>Exact raw output</summary>

```text
I need to create British-English catalogue metadata based on the image and the provided context.

First, I'll analyze the image:
- It's a night scene.
- A large ferry is docked at a pier.
- The ferry has "WIGHTLINK" written on the side.
- The name of the ferry is "VICTORIA OF WIGHT".
- The text "PORTSOUTH" is visible near the name (likely Portsmouth).
- There's a smaller blue boat in the bottom left corner.
- The water reflects the lights.
- There's a modern building/terminal on the right.
- The ferry is illuminated by dockside lights and interior lights.
- The context says it's a hybrid-energy ferry.

Next, I'll look at the context:
- Capture date/time: 2026-11-28 18:06:38 UTC+01:00
- GPS: 50.794167°N, 1.106944°W (This is Portsmouth)
- Description hint: Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night.

Now, I need to construct the metadata:

Title: Needs to be 5-10 words.
- "Wightlink Ferry Victoria of Wight Moored at Portsmouth Night" (9 words)
- "Victoria of Wight Ferry Docked at Portsmouth Terminal at Night" (9 words)
- "Wightlink Victoria of Wight Ferry Illuminated at Portsmouth Dock" (8 words)

Let's go with: "Wightlink Ferry Victoria of Wight Moored at Portsmouth Terminal Night"

Description: 1-2 sentences. Combine context with visible subject, setting, action, lighting, distinctive details.
- The Wightlink ferry *Victoria of Wight* is moored at the Portsmouth terminal berth at night, brightly illuminated by dockside floodlights and interior cabin lights.
- The large white vessel reflects onto the dark water alongside the modern port infrastructure.

Keywords: 10-18 unique, comma-separated.
- Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Dock, Moored, Terminal, Water Reflections, Ship, Vessel, Transportation, Harbour, Pier, Hybrid, Lights, Seascape.

Let's refine the keywords to ensure they are unique and relevant.
- Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Dock, Mooring, Terminal, Water Reflections, Ship, Vessel, Transportation, Harbour, Pier, Hybrid Energy, Lights.

Check constraints:
- British-English spelling (Harbour, Mooring, etc. - though 'Harbor' is also used in UK sometimes, 'Harbour' is more traditional British).
- No claim of GPS/Date being visible.
- Treat date/GPS as facts.

Title: Wightlink Ferry Victoria of Wight Moored at Portsmouth Terminal Night
Description: The Wightlink ferry *Victoria of Wight* is moored at the Portsmouth terminal berth at night, brightly illuminated by dockside floodlights and interior cabin lights. The large white vessel reflects onto the dark water alongside the modern port infrastructure.
Keywords: Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Dock, Mooring, Terminal, Water Reflections, Ship, Vessel, Transportation, Harbour, Pier, Hybrid Energy, Lights

Wait, I need to check the word count for the title.
"Wightlink Ferry Victoria of Wight Moored at Portsmouth Terminal Night" -> 9 words. Good.

Description looks good.

Keywords: 16 keywords. Good.

Let's double check the image details.

</think>

Title: Wightlink Ferry Victoria of Wight Moored at Portsmouth Terminal Night

Description: The Wightlink ferry *Victoria of Wight* is moored at the Portsmouth terminal berth at night, brightly illuminated by dockside floodlights and interior cabin lights. The large white vessel reflects onto the dark water alongside the modern port infrastructure.

Keywords: Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Dock, Mooring, Terminal, Water Reflections, Ship, Vessel, Transportation, Harbour, Pier, Hybrid Energy, Lights
```

</details>

</details>

---

<a id="model-mlx-community-ministral-3-14b-instruct-2512-mxfp4"></a>

### mlx-community/Ministral-3-14B-Instruct-2512-mxfp4

<details>
<summary>Complete evidence: mlx-community/Ministral-3-14B-Instruct-2512-mxfp4</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type mistral3)
- *Model load time:* 1.41s
- *Generation time:* 3.91s
- *Total time:* 6.01s
- *Prompt preparation time:* 0.584
- *First-token latency:* 1.64
- *Cleanup time:* 0.092
- *Prompt tokens:* 2,593
- *Generation tokens:* 114
- *Total tokens:* 2,707
- *Prompt throughput (raw):* 1,576 tok/s
- *Generation throughput (raw):* 67.0 tok/s
- *Peak memory (GB):* 12
- *Active memory (GB):* 8.0
- *Cache memory (GB):* 0.51
- *Model-load active memory (GB):* 8.01
- *Post-cleanup active memory (GB):* 0.00516
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 3774
- *Processor:* mlx_vlm.models.mistral3.processing_mistral3.Mistral3Processor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* 7c992876448fc5426841a85c6eb951b056fe38d2
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--Ministral-3-14B-Instruct-2512-mxfp4/snapshots/7c992876448fc5426841a85c6eb951b056fe38d2
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* &lt;/s&gt;

*Readable output:*

<pre class="model-output-readable">
Title:
**"Victoria of Wight Ferry Moored at Portsmouth Terminal – Night"**

Description:
The Wightlink hybrid-energy ferry *Victoria of Wight* is docked at the illuminated Portsmouth terminal at night, with its gangway extended and interior lights visible, reflecting on the calm water.

Keywords:
Ferry, Wightlink, Victoria of Wight, Portsmouth, night scene, docked vessel, terminal berth, gangway, illuminated ship, water reflections, harbor lights, maritime transport, hybrid-energy ferry, mooring post, seascape, transportation infrastructure
</pre>

</details>

---

<a id="model-mlx-community-ministral-3-3b-instruct-2512-4bit"></a>

### mlx-community/Ministral-3-3B-Instruct-2512-4bit

<details>
<summary>Complete evidence: mlx-community/Ministral-3-3B-Instruct-2512-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type mistral3)
- *Model load time:* 0.87s
- *Generation time:* 1.90s
- *Total time:* 3.45s
- *Prompt preparation time:* 0.585
- *First-token latency:* 0.719
- *Cleanup time:* 0.0843
- *Prompt tokens:* 2,592
- *Generation tokens:* 119
- *Total tokens:* 2,711
- *Prompt throughput (raw):* 3,607 tok/s
- *Generation throughput (raw):* 194 tok/s
- *Peak memory (GB):* 6.4
- *Active memory (GB):* 2.8
- *Cache memory (GB):* 0.35
- *Model-load active memory (GB):* 2.75
- *Post-cleanup active memory (GB):* 0.00543
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 3773
- *Processor:* mlx_vlm.models.mistral3.processing_mistral3.Mistral3Processor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* a962dcb09eee4169c890e544c9eb938f1113fdee
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--Ministral-3-3B-Instruct-2512-4bit/snapshots/a962dcb09eee4169c890e544c9eb938f1113fdee
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* &lt;/s&gt;

*Readable output:*

<pre class="model-output-readable">
Title:
Night Mooring of Wightlink’s *Victoria of Wight* at Portsmouth

Description:
The hybrid-energy ferry *Victoria of Wight* is docked at Portsmouth’s night terminal, illuminated by dockside lights and internal lighting, reflecting on calm waters while a small tugboat waits nearby.

Keywords:
Wightlink hybrid ferry, Portsmouth night dock, *Victoria of Wight* mooring, dockside lighting, water reflections, hybrid energy vessel, night seascape, Wightlink terminal, hybrid propulsion, small tugboat, illuminated vessel, Portsmouth harbor, water transport scene
</pre>

</details>

---

<a id="model-mlx-community-mistral-small-4-119b-2603-4bit"></a>

### mlx-community/Mistral-Small-4-119B-2603-4bit

<details>
<summary>Complete evidence: mlx-community/Mistral-Small-4-119B-2603-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type mistral3)
- *Model load time:* 9.13s
- *Generation time:* 7.74s
- *Total time:* 17.75s
- *Prompt preparation time:* 0.595
- *First-token latency:* 4.63
- *Cleanup time:* 0.269
- *Prompt tokens:* 2,072
- *Generation tokens:* 106
- *Total tokens:* 2,178
- *Prompt throughput (raw):* 447 tok/s
- *Generation throughput (raw):* 80.1 tok/s
- *Peak memory (GB):* 71
- *Active memory (GB):* 68
- *Cache memory (GB):* 1.4
- *Model-load active memory (GB):* 67.8
- *Post-cleanup active memory (GB):* 0.00569
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1397
- *Processor:* mlx_vlm.models.mistral3.processing_mistral3.Mistral3Processor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* 87b1249207734f029ec9dcefab80eabedfa6b812
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--Mistral-Small-4-119B-2603-4bit/snapshots/87b1249207734f029ec9dcefab80eabedfa6b812
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* &lt;/s&gt;

*Readable output:*

<pre class="model-output-readable">
Title:
Victoria of Wight ferry moored at Portsmouth night terminal

Description:
The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is secured alongside the terminal berth in Portsmouth at night, illuminated by dockside and interior lights with reflections on calm water.

Keywords:
Victoria of Wight, Wightlink, ferry, Portsmouth, night, dock, moored, hybrid-energy, car ferry, passenger ferry, terminal berth, dockside lights, interior lights, water reflections, port, ship, vessel, transportation
</pre>

</details>

---

<a id="model-mlx-community-molmo2-8b-4bit"></a>

### mlx-community/Molmo2-8B-4bit

<details>
<summary>Complete evidence: mlx-community/Molmo2-8B-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type molmo2)
- *Model load time:* 1.04s
- *Generation time:* 3.81s
- *Total time:* 5.65s
- *Prompt preparation time:* 0.695
- *First-token latency:* 0.98
- *Cleanup time:* 0.0915
- *Prompt tokens:* 1,529
- *Generation tokens:* 155
- *Total tokens:* 1,684
- *Prompt throughput (raw):* 1,561 tok/s
- *Generation throughput (raw):* 71.5 tok/s
- *Peak memory (GB):* 8.1
- *Active memory (GB):* 6.5
- *Cache memory (GB):* 0.31
- *Model-load active memory (GB):* 6.45
- *Post-cleanup active memory (GB):* 0.006
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1374
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.molmo2.processing.Molmo2Processor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* 4fcbe926577641af12aa5086cf5c292db9dd9730
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--Molmo2-8B-4bit/snapshots/4fcbe926577641af12aa5086cf5c292db9dd9730
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
Title: Victoria of Wight Ferry Illuminated at Night, Portsmouth Harbor

Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures. The vessel's name is clearly visible on its side, and the scene captures the vibrant nightscape of the harbor with water reflections.

Keywords: Boat, Dock, Ferry, Harbor, Mooring, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink, Docking, Gangway, Mooring Post, Illumination, Harbor Lights, Ferry Lights, Night Harbor, Maritime Scene, Coastal Transportation
</pre>

</details>

---

<a id="model-mlx-community-north-micro-vision-instruct-4bit"></a>

### mlx-community/North-Micro-Vision-Instruct-4bit

<details>
<summary>Complete evidence: mlx-community/North-Micro-Vision-Instruct-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type cohere_compass)
- *Model load time:* 1.09s
- *Generation time:* 3.55s
- *Total time:* 5.53s
- *Prompt preparation time:* 0.784
- *First-token latency:* 2.05
- *Cleanup time:* 0.0916
- *Prompt tokens:* 4,065
- *Generation tokens:* 163
- *Total tokens:* 4,228
- *Prompt throughput (raw):* 1,986 tok/s
- *Generation throughput (raw):* 214 tok/s
- *Peak memory (GB):* 3.8
- *Active memory (GB):* 2.2
- *Cache memory (GB):* 0.65
- *Model-load active memory (GB):* 2.18
- *Post-cleanup active memory (GB):* 0.00756
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1467
- *Processor:* mlx_vlm.models.cohere_compass.processing_cohere_compass.CohereCompassProcessor
- *Tokenizer:* transformers.models.cohere.tokenization_cohere.CohereTokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 87466363e6c5f57adf91c18c3a62c3c74765f8df
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--North-Micro-Vision-Instruct-4bit/snapshots/87466363e6c5f57adf91c18c3a62c3c74765f8df
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.7, "top_k": 20, "top_p": 0.8}
- *EOS token:* <\|END_OF_TURN_TOKEN\|>

*Readable output:*

<pre class="model-output-readable">
Title: Wightlink Ferry at Portsmouth Dock at Night

Description: The Victoria of Wight, a hybrid-energy car and passenger ferry operated by Wightlink, is moored at the terminal berth in Portsmouth at night. The scene is brightly illuminated by dockside lights and the ferry's interior fixtures, creating a vivid nightscape. The ferry's name and "WIGHTLINK" branding are prominently displayed, along with the distinctive gangway and mooring post visible in the image. The calm waters reflect the ferry's lights, enhancing the serene port atmosphere.

Keywords: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink
</pre>

</details>

---

<a id="model-mlx-community-qwen3-omni-30b-a3b-instruct-4bit"></a>

### mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit

<details>
<summary>Complete evidence: mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type qwen3_omni_moe)
- *Model load time:* 2.41s
- *Generation time:* 22.50s
- *Total time:* 26.01s
- *Prompt preparation time:* 0.94
- *First-token latency:* 20.1
- *Cleanup time:* 0.138
- *Prompt tokens:* 12,844
- *Generation tokens:* 119
- *Total tokens:* 12,963
- *Prompt throughput (raw):* 640 tok/s
- *Generation throughput (raw):* 74.4 tok/s
- *Peak memory (GB):* 26
- *Active memory (GB):* 22
- *Cache memory (GB):* 1.8
- *Model-load active memory (GB):* 21.8
- *Post-cleanup active memory (GB):* 0.00793
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1408
- *Processor:* mlx_vlm.models.qwen3_omni_moe.processing_qwen3_omni_moe.Qwen3OmniMoeProcessor
- *Tokenizer:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 93b3cbddd65ed4babff8f22fba491cdba7a21778
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--Qwen3-Omni-30B-A3B-Instruct-4bit/snapshots/93b3cbddd65ed4babff8f22fba491cdba7a21778
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
Title:
Victoria of Wight ferry docked at night

Description:
The Wightlink ferry Victoria of Wight is moored at a dock in Portsmouth at night, its white hull and multiple decks brightly lit by both interior lights and a large overhead streetlamp, with the dark water reflecting the illumination.

Keywords:
Ferry, Ship, Wightlink, Victoria of Wight, Portsmouth, Dock, Mooring, Night, Nightscape, Water Reflections, Harbor, Transportation, Vessel, Car Ferry, Passenger Ferry, Hybrid Energy, Mooring Post, Gangway, Water Transport
</pre>

</details>

---

<a id="model-mlx-community-qwen3-vl-30b-a3b-instruct-4bit"></a>

### mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit

<details>
<summary>Complete evidence: mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type qwen3_vl_moe)
- *Model load time:* 1.93s
- *Generation time:* 35.06s
- *Total time:* 38.13s
- *Prompt preparation time:* 0.992
- *First-token latency:* 32.7
- *Cleanup time:* 0.131
- *Prompt tokens:* 16,648
- *Generation tokens:* 134
- *Total tokens:* 16,782
- *Prompt throughput (raw):* 509 tok/s
- *Generation throughput (raw):* 92.8 tok/s
- *Peak memory (GB):* 23
- *Active memory (GB):* 18
- *Cache memory (GB):* 2.4
- *Model-load active memory (GB):* 18.3
- *Post-cleanup active memory (GB):* 0.00824
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1408
- *Processor:* mlx_vlm.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor
- *Tokenizer:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 0555d34cb1ed80c0e61a5635194c70027b4c2ff3
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--Qwen3-VL-30B-A3B-Instruct-4bit/snapshots/0555d34cb1ed80c0e61a5635194c70027b4c2ff3
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.7, "top_k": 20, "top_p": 0.8}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
Title: Wightlink ferry Victoria of Wight at Portsmouth dock
Description: The Wightlink ferry Victoria of Wight is moored at a terminal in Portsmouth at night, its white hull illuminated by bright dockside lights that reflect on the water. The large vessel, featuring a green and blue stripe and visible hybrid energy branding, is docked alongside a modern terminal building.
Keywords: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink
</pre>

</details>

---

<a id="model-mlx-community-qwen3-vl-8b-instruct-4bit"></a>

### mlx-community/Qwen3-VL-8B-Instruct-4bit

<details>
<summary>Complete evidence: mlx-community/Qwen3-VL-8B-Instruct-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type qwen3_vl)
- *Model load time:* 1.02s
- *Generation time:* 35.02s
- *Total time:* 37.15s
- *Prompt preparation time:* 0.977
- *First-token latency:* 32.6
- *Cleanup time:* 0.118
- *Prompt tokens:* 16,648
- *Generation tokens:* 108
- *Total tokens:* 16,756
- *Prompt throughput (raw):* 511 tok/s
- *Generation throughput (raw):* 70.4 tok/s
- *Peak memory (GB):* 11
- *Active memory (GB):* 5.8
- *Cache memory (GB):* 3.4
- *Model-load active memory (GB):* 5.77
- *Post-cleanup active memory (GB):* 0.00856
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1408
- *Processor:* mlx_vlm.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor
- *Tokenizer:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* defcdea7cc7a4b0858fea563cbbce171d328e457
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--Qwen3-VL-8B-Instruct-4bit/snapshots/defcdea7cc7a4b0858fea563cbbce171d328e457
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.7, "top_k": 20, "top_p": 0.8}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
Title: Victoria of Wight Moored at Portsmouth Night

Description: The Wightlink ferry Victoria of Wight is docked at Portsmouth harbor at night, its illuminated decks and hybrid-energy branding visible against the dark water reflecting dock lights. The vessel rests securely alongside concrete mooring posts under artificial lighting.

Keywords: Ferry, Victoria of Wight, Wightlink, Portsmouth, Night, Harbor, Dock, Mooring, Water Reflections, Hybrid Energy, Gangway, Docking, Port, Seascape, Vessel, Transportation
</pre>

</details>

---

<a id="model-mlx-community-qwen35-35b-a3b-4bit"></a>

### mlx-community/Qwen3.5-35B-A3B-4bit

<details>
<summary>Complete evidence: mlx-community/Qwen3.5-35B-A3B-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type qwen3_5_moe)
- *Model load time:* 2.50s
- *Generation time:* 42.95s
- *Total time:* 46.63s
- *Prompt preparation time:* 1.04
- *First-token latency:* 34
- *Cleanup time:* 0.127
- *Prompt tokens:* 16,662
- *Generation tokens:* 938
- *Total tokens:* 17,600
- *Prompt throughput (raw):* 491 tok/s
- *Generation throughput (raw):* 116 tok/s
- *Peak memory (GB):* 25
- *Active memory (GB):* 20
- *Cache memory (GB):* 0.92
- *Model-load active memory (GB):* 20.4
- *Post-cleanup active memory (GB):* 0.00906
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1416
- *Processor:* mlx_vlm.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor
- *Tokenizer:* transformers.models.qwen3_5.tokenization_qwen3_5.Qwen3_5Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 1e20fd8d42056f870933bf98ca6211024744f7ec
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-35B-A3B-4bit/snapshots/1e20fd8d42056f870933bf98ca6211024744f7ec
- *Generation settings:* {"enable_thinking": true, "max_tokens": 1000,
  "prefill_step_size": 2048, "seed": 0, "temperature": 1.0, "thinking_budget":
  800, "thinking_end_token": "&lt;/think&gt;", "thinking_start_token":
  "&lt;think&gt;", "top_k": 20, "top_p": 0.95}
- *EOS token:* <\|im_end\|>

#### Final answer

```text
Title: Night view of Wightlink Victoria of Wight ferry moored at Portsmouth

Description: The Wightlink hybrid-energy car and passenger ferry *Victoria of Wight* is moored at the Portsmouth terminal berth at night, illuminated by bright interior and dockside lights. The vessel's hull reflects strongly in the dark water, while a smaller blue boat is visible in the foreground to the left.

Keywords: Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Moored, Dock, Harbor, Water, Reflections, Shipping, Vessel, Hybrid Energy, Lights, Dockside, Gangway, Boat, WD 47
```

*Readable output:*

<pre class="model-output-readable">
The user wants metadata for an image of a ferry.

**1. Analyze the Image:**
*   **Subject:** A large white and blue ferry named "VICTORIA OF WIGHT" with "WIGHTLINK" branding.
*   **Location:** Moored at a dock. The text "PORTSMOUTH" is visible on the hull.
*   **Time/Setting:** Nighttime. The sky is dark. The scene is lit by strong artificial lights (streetlamps, interior cabin lights, deck lights).
*   **Details:**
    *   The ferry is a "HYBRID ENERGY" vessel (text visible on the hull, though partially obscured by water stains/reflection).
    *   There is a smaller blue boat ("WD 47") to the left foreground.
    *   The water is dark but reflects the bright lights from the ferry and the dock.
    *   There are wooden pilings/posts along the dock.
    *   A modern building (customer building) is visible on the right.
    *   The ship has multiple decks with illuminated windows.
    *   There is a gangway connecting the ship to the dock.

**2. Analyze the Context:**
*   **Date/Time:** 2026-11-28 18:06:38 UTC+01:00 (Winter evening/night).
*   **GPS:** 50.794167°N, 1.106944°W (This corresponds to Portsmouth Harbour).
*   **Hints:** "Wightlink hybrid-energy car and passenger ferry", "moored at the terminal berth in Portsmouth", "night". These align perfectly with the visual evidence.

**3. Draft the Content:**

*   **Title:** Needs to be 5-10 words.
    *   *Draft 1:* Wightlink Victoria of Wight ferry moored at night. (8 words) - Good.
    *   *Draft 2:* Night view of Wightlink Victoria of Wight ferry in Portsmouth. (9 words) - Good.
    *   *Draft 3:* Wightlink Hybrid Energy Victoria of Wight moored at Portsmouth dock. (9 words) - Good.
    *   *Selection:* Night view of Wightlink Victoria of Wight ferry moored at Portsmouth. (9 words) - captures the main elements well. Or perhaps simpler: Wightlink Hybrid Energy Victoria of Wight moored at Portsmouth at night. (9 words). Let's go with a clear, descriptive one.

*   **Description:** Needs to be 1-2 sentences. Combine context (date/time/location implied by context, though not strictly visible as numbers) and visual facts.
    *   *Draft 1:* The Wightlink hybrid-energy ferry Victoria of Wight is moored at the Portsmouth terminal at night. It is brightly lit from within and by dockside lights, reflecting off the water.
    *   *Refining:* The Wightlink hybrid-energy car and passenger ferry *Victoria of Wight* is moored at the Portsmouth terminal berth at night. Strong artificial lighting illuminates the vessel's decks and hull, casting bright reflections on the water while a smaller blue boat sits nearby.

*   **Keywords:** 10-18 unique, comma-separated.
    *   *List:* Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Moored, Dock, Harbor, Water, Reflections, Shipping, Vessel, Hybrid Energy, Lights, Dockside, Gangway, Boat, WD 47.
    *   *Refining for quantity/quality:* Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Mo
&lt;/think&gt;

Title: Night view of Wightlink Victoria of Wight ferry moored at Portsmouth

Description: The Wightlink hybrid-energy car and passenger ferry *Victoria of Wight* is moored at the Portsmouth terminal berth at night, illuminated by bright interior and dockside lights. The vessel's hull reflects strongly in the dark water, while a smaller blue boat is visible in the foreground to the left.

Keywords: Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Moored, Dock, Harbor, Water, Reflections, Shipping, Vessel, Hybrid Energy, Lights, Dockside, Gangway, Boat, WD 47
</pre>

<details>
<summary>Exact raw output</summary>

```text
The user wants metadata for an image of a ferry.

**1. Analyze the Image:**
*   **Subject:** A large white and blue ferry named "VICTORIA OF WIGHT" with "WIGHTLINK" branding.
*   **Location:** Moored at a dock. The text "PORTSMOUTH" is visible on the hull.
*   **Time/Setting:** Nighttime. The sky is dark. The scene is lit by strong artificial lights (streetlamps, interior cabin lights, deck lights).
*   **Details:**
    *   The ferry is a "HYBRID ENERGY" vessel (text visible on the hull, though partially obscured by water stains/reflection).
    *   There is a smaller blue boat ("WD 47") to the left foreground.
    *   The water is dark but reflects the bright lights from the ferry and the dock.
    *   There are wooden pilings/posts along the dock.
    *   A modern building (customer building) is visible on the right.
    *   The ship has multiple decks with illuminated windows.
    *   There is a gangway connecting the ship to the dock.

**2. Analyze the Context:**
*   **Date/Time:** 2026-11-28 18:06:38 UTC+01:00 (Winter evening/night).
*   **GPS:** 50.794167°N, 1.106944°W (This corresponds to Portsmouth Harbour).
*   **Hints:** "Wightlink hybrid-energy car and passenger ferry", "moored at the terminal berth in Portsmouth", "night". These align perfectly with the visual evidence.

**3. Draft the Content:**

*   **Title:** Needs to be 5-10 words.
    *   *Draft 1:* Wightlink Victoria of Wight ferry moored at night. (8 words) - Good.
    *   *Draft 2:* Night view of Wightlink Victoria of Wight ferry in Portsmouth. (9 words) - Good.
    *   *Draft 3:* Wightlink Hybrid Energy Victoria of Wight moored at Portsmouth dock. (9 words) - Good.
    *   *Selection:* Night view of Wightlink Victoria of Wight ferry moored at Portsmouth. (9 words) - captures the main elements well. Or perhaps simpler: Wightlink Hybrid Energy Victoria of Wight moored at Portsmouth at night. (9 words). Let's go with a clear, descriptive one.

*   **Description:** Needs to be 1-2 sentences. Combine context (date/time/location implied by context, though not strictly visible as numbers) and visual facts.
    *   *Draft 1:* The Wightlink hybrid-energy ferry Victoria of Wight is moored at the Portsmouth terminal at night. It is brightly lit from within and by dockside lights, reflecting off the water.
    *   *Refining:* The Wightlink hybrid-energy car and passenger ferry *Victoria of Wight* is moored at the Portsmouth terminal berth at night. Strong artificial lighting illuminates the vessel's decks and hull, casting bright reflections on the water while a smaller blue boat sits nearby.

*   **Keywords:** 10-18 unique, comma-separated.
    *   *List:* Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Moored, Dock, Harbor, Water, Reflections, Shipping, Vessel, Hybrid Energy, Lights, Dockside, Gangway, Boat, WD 47.
    *   *Refining for quantity/quality:* Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Mo
</think>

Title: Night view of Wightlink Victoria of Wight ferry moored at Portsmouth

Description: The Wightlink hybrid-energy car and passenger ferry *Victoria of Wight* is moored at the Portsmouth terminal berth at night, illuminated by bright interior and dockside lights. The vessel's hull reflects strongly in the dark water, while a smaller blue boat is visible in the foreground to the left.

Keywords: Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Moored, Dock, Harbor, Water, Reflections, Shipping, Vessel, Hybrid Energy, Lights, Dockside, Gangway, Boat, WD 47
```

</details>

</details>

---

<a id="model-mlx-community-qwen38-27b-nvfp4"></a>

### mlx-community/Qwen3.8-27B-nvfp4

<details>
<summary>Complete evidence: mlx-community/Qwen3.8-27B-nvfp4</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type qwen3_5)
- *Model load time:* 2.01s
- *Generation time:* 87.32s
- *Total time:* 90.59s
- *Prompt preparation time:* 1.03
- *First-token latency:* 52.1
- *Cleanup time:* 0.203
- *Prompt tokens:* 16,704
- *Generation tokens:* 958
- *Total tokens:* 17,662
- *Prompt throughput (raw):* 320 tok/s
- *Generation throughput (raw):* 27.9 tok/s
- *Peak memory (GB):* 21
- *Active memory (GB):* 16
- *Cache memory (GB):* 1.9
- *Model-load active memory (GB):* 16.1
- *Post-cleanup active memory (GB):* 0.0101
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1653
- *Processor:* mlx_vlm.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor
- *Tokenizer:* transformers.models.qwen3_5.tokenization_qwen3_5.Qwen3_5Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* f9cb6495054684578f19bf751882716f87542a96
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--Qwen3.8-27B-nvfp4/snapshots/f9cb6495054684578f19bf751882716f87542a96
- *Generation settings:* {"enable_thinking": true, "max_tokens": 1000,
  "prefill_step_size": 2048, "seed": 0, "temperature": 1.0, "thinking_budget":
  800, "thinking_end_token": "&lt;/think&gt;", "thinking_start_token":
  "&lt;think&gt;", "top_k": 20, "top_p": 0.95}
- *EOS token:* <\|im_end\|>

#### Final answer

```text
Title:
Wightlink Victoria of Wight Moored at Portsmouth Docks at Night

Description:
On the evening of 28 November 2026, the Wightlink hybrid-energy ferry Victoria of Wight, registered to Portsmouth, lies moored alongside a terminal berth in darkness. A tall dockside floodlight and glowing cabin windows illuminate the grey hull, while a small workboat marked WD 47 sits moored nearby and bright lights reflect across the rippling harbour water.

Keywords:
Boat, Dock, Ferry, Harbor, Mooring, Night, Nightscape, Portsmouth, Ship, Terminal Building, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink, Workboat
```

*Readable output:*

<pre class="model-output-readable">
The user wants British-English catalogue metadata. Let me examine the image carefully.

The image shows a large ferry at night. The hull clearly reads "WIGHTLINK" and the stern name reads "VICTORIA OF WIGHT" with "PORTSMOUTH" beneath it. There's also "HYBRID EN..." visible (hybrid energy). The vessel is moored at a berth/dock. On the right there's a terminal building with a "CUSTOMER BUILDING" sign. A tall floodlight illuminates the scene. The water reflects the lights. On the left, a small workboat marked "WD 47" is moored. There are mooring posts/piles along the dock edge on the right.

Capture date/time: 2026-11-28 18:06:38 UTC+01:00. This is evening/night in late November, consistent with dark sky.

GPS: 50.794167°N, 1.106944°W — this is near Portsmouth, England. Consistent.

Now I need to write:
- Title: 5-10 words, concrete.
- Description: 1-2 sentences factual, combining context with visible subject, setting, action, lighting, distinctive details.
- Keywords: 10-18 unique, comma-separated.

Let me draft the title. "Wightlink Ferry Victoria of Wight Moored at Portsmouth Docks at Night" — count words: Wightlink(1) Ferry(2) Victoria(3) of(4) Wight(5) Moored(6) at(7) Portsmouth(8) Docks(9) at(10) Night(11) — too many. Let me trim. "Victoria of Wight Ferry Moored at Portsmouth Docks at Night" = Victoria(1) of(2) Wight(3) Ferry(4) Moored(5) at(6) Portsmouth(7) Docks(8) at(9) Night(10) = 10 words. Good. Or include Wightlink. "Wightlink Victoria of Wight Moored at Portsmouth Docks at Night" = Wightlink(1) Victoria(2) of(3) Wight(4) Moored(5) at(6) Portsmouth(7) Docks(8) at(9) Night(10) = 10 words. Good.

Description: combine. "The Wightlink hybrid-energy ferry Victoria of Wight, named for its Portsmouth home port, is moored alongside a terminal berth at night. Bright dockside floodlights and lit cabin windows illuminate the vessel's hull, with reflections shimmering on the dark water and a small workboat moored nearby." That's two sentences. Good. Mention capture date? The instruction says treat date as authoritative but don't claim visible. I can mention "on the evening of 28 November 2026" perhaps. The hint says combine relevant context. Let me include date subtly. Actually it's optional. I'll add it to be safe but phrased as time. "Moored at night on 28 November 2026." Let me incorporate.

Let me write: "On the evening of 28 November 2026, the Wightlink hybrid-energy ferry Victoria of Wight, registered to Portsmouth, lies moored alongside a terminal berth in darkness. A tall dockside floodlight and glowing cabin windows illuminate the grey hull, while the small workboat WD 47 sits moored nearby and lights reflect across the rippling harbour water." Two sentences. Good.

Keywords: need 10-18 unique. From hints plus visible. Let me
&lt;/think&gt;

Title:
Wightlink Victoria of Wight Moored at Portsmouth Docks at Night

Description:
On the evening of 28 November 2026, the Wightlink hybrid-energy ferry Victoria of Wight, registered to Portsmouth, lies moored alongside a terminal berth in darkness. A tall dockside floodlight and glowing cabin windows illuminate the grey hull, while a small workboat marked WD 47 sits moored nearby and bright lights reflect across the rippling harbour water.

Keywords:
Boat, Dock, Ferry, Harbor, Mooring, Night, Nightscape, Portsmouth, Ship, Terminal Building, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink, Workboat
</pre>

<details>
<summary>Exact raw output</summary>

```text
The user wants British-English catalogue metadata. Let me examine the image carefully.

The image shows a large ferry at night. The hull clearly reads "WIGHTLINK" and the stern name reads "VICTORIA OF WIGHT" with "PORTSMOUTH" beneath it. There's also "HYBRID EN..." visible (hybrid energy). The vessel is moored at a berth/dock. On the right there's a terminal building with a "CUSTOMER BUILDING" sign. A tall floodlight illuminates the scene. The water reflects the lights. On the left, a small workboat marked "WD 47" is moored. There are mooring posts/piles along the dock edge on the right.

Capture date/time: 2026-11-28 18:06:38 UTC+01:00. This is evening/night in late November, consistent with dark sky.

GPS: 50.794167°N, 1.106944°W — this is near Portsmouth, England. Consistent.

Now I need to write:
- Title: 5-10 words, concrete.
- Description: 1-2 sentences factual, combining context with visible subject, setting, action, lighting, distinctive details.
- Keywords: 10-18 unique, comma-separated.

Let me draft the title. "Wightlink Ferry Victoria of Wight Moored at Portsmouth Docks at Night" — count words: Wightlink(1) Ferry(2) Victoria(3) of(4) Wight(5) Moored(6) at(7) Portsmouth(8) Docks(9) at(10) Night(11) — too many. Let me trim. "Victoria of Wight Ferry Moored at Portsmouth Docks at Night" = Victoria(1) of(2) Wight(3) Ferry(4) Moored(5) at(6) Portsmouth(7) Docks(8) at(9) Night(10) = 10 words. Good. Or include Wightlink. "Wightlink Victoria of Wight Moored at Portsmouth Docks at Night" = Wightlink(1) Victoria(2) of(3) Wight(4) Moored(5) at(6) Portsmouth(7) Docks(8) at(9) Night(10) = 10 words. Good.

Description: combine. "The Wightlink hybrid-energy ferry Victoria of Wight, named for its Portsmouth home port, is moored alongside a terminal berth at night. Bright dockside floodlights and lit cabin windows illuminate the vessel's hull, with reflections shimmering on the dark water and a small workboat moored nearby." That's two sentences. Good. Mention capture date? The instruction says treat date as authoritative but don't claim visible. I can mention "on the evening of 28 November 2026" perhaps. The hint says combine relevant context. Let me include date subtly. Actually it's optional. I'll add it to be safe but phrased as time. "Moored at night on 28 November 2026." Let me incorporate.

Let me write: "On the evening of 28 November 2026, the Wightlink hybrid-energy ferry Victoria of Wight, registered to Portsmouth, lies moored alongside a terminal berth in darkness. A tall dockside floodlight and glowing cabin windows illuminate the grey hull, while the small workboat WD 47 sits moored nearby and lights reflect across the rippling harbour water." Two sentences. Good.

Keywords: need 10-18 unique. From hints plus visible. Let me
</think>

Title:
Wightlink Victoria of Wight Moored at Portsmouth Docks at Night

Description:
On the evening of 28 November 2026, the Wightlink hybrid-energy ferry Victoria of Wight, registered to Portsmouth, lies moored alongside a terminal berth in darkness. A tall dockside floodlight and glowing cabin windows illuminate the grey hull, while a small workboat marked WD 47 sits moored nearby and bright lights reflect across the rippling harbour water.

Keywords:
Boat, Dock, Ferry, Harbor, Mooring, Night, Nightscape, Portsmouth, Ship, Terminal Building, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink, Workboat
```

</details>

</details>

---

<a id="model-nativ-community-mage-vl-optiq-4bit"></a>

### nativ-community/Mage-VL-OptiQ-4bit

<details>
<summary>Complete evidence: nativ-community/Mage-VL-OptiQ-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type mage_vl)
- *Model load time:* 0.81s
- *Generation time:* 3.01s
- *Total time:* 4.65s
- *Prompt preparation time:* 0.709
- *First-token latency:* 1.38
- *Cleanup time:* 0.1
- *Prompt tokens:* 4,157
- *Generation tokens:* 120
- *Total tokens:* 4,277
- *Prompt throughput (raw):* 3,002 tok/s
- *Generation throughput (raw):* 132 tok/s
- *Peak memory (GB):* 5.4
- *Active memory (GB):* 3.9
- *Cache memory (GB):* 0.72
- *Model-load active memory (GB):* 3.93
- *Post-cleanup active memory (GB):* 0.0138
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1466
- *Processor:* mlx_vlm.models.mage_vl.processing_mage_vl.MageVLProcessor
- *Tokenizer:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 4f0a424370e54984ed783db8f8633a219c72db78
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--nativ-community--Mage-VL-OptiQ-4bit/snapshots/4f0a424370e54984ed783db8f8633a219c72db78
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
Title: Nighttime mooring of the Wightlink ferry Victoria of Wight at Portsmouth harbor
Description: The Wightlink hybrid-energy ferry Victoria of Wight is docked at the terminal berth in Portsmouth at night, illuminated by dockside lights and interior fixtures, with water reflections visible on the surface.
Keywords: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink
</pre>

</details>

---

<a id="model-nativ-community-mistral-small-32-24b-instruct-2506-4bit"></a>

### nativ-community/Mistral-Small-3.2-24B-Instruct-2506-4bit

<details>
<summary>Complete evidence: nativ-community/Mistral-Small-3.2-24B-Instruct-2506-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type mistral3)
- *Model load time:* 1.73s
- *Generation time:* 4.21s
- *Total time:* 6.62s
- *Prompt preparation time:* 0.559
- *First-token latency:* 1.04
- *Cleanup time:* 0.11
- *Prompt tokens:* 1,123
- *Generation tokens:* 94
- *Total tokens:* 1,217
- *Prompt throughput (raw):* 1,085 tok/s
- *Generation throughput (raw):* 35.8 tok/s
- *Peak memory (GB):* 18
- *Active memory (GB):* 15
- *Cache memory (GB):* 0.23
- *Model-load active memory (GB):* 15.1
- *Post-cleanup active memory (GB):* 0.0141
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1336
- *Processor:* mlx_vlm.models.mistral3.processing_mistral3.Mistral3Processor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* bdbeb0d8c89eb01efd49b01139eaa9f5fa3fe19b
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--nativ-community--Mistral-Small-3.2-24B-Instruct-2506-4bit/snapshots/bdbeb0d8c89eb01efd49b01139eaa9f5fa3fe19b
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.15, "top_k": 0, "top_p": 1.0}
- *EOS token:* &lt;/s&gt;

*Readable output:*

<pre class="model-output-readable">
Title:
Wightlink Ferry at Night in Portsmouth

Description:
The Wightlink ferry "Victoria of Wight" is moored at the Portsmouth terminal at night, illuminated by dockside lights and interior fixtures.

Keywords:
Wightlink, Victoria of Wight, Portsmouth, ferry, night, harbor, dock, mooring, gangway, water reflections, transportation, vessel, hybrid-energy, terminal, seascape, nightscape, illuminated, boat, port
</pre>

</details>

---

<a id="model-nativ-community-nemotron-3-nano-omni-30b-a3b-reasoning-4bit"></a>

### nativ-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit

<details>
<summary>Complete evidence: nativ-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type
  nemotronh_nano_omni_reasoning_v3 via nemotron_h_nano_omni)
- *Model load time:* 2.17s
- *Generation time:* 8.86s
- *Total time:* 11.85s
- *Prompt preparation time:* 0.675
- *First-token latency:* 2.67
- *Cleanup time:* 0.124
- *Prompt tokens:* 3,651
- *Generation tokens:* 890
- *Total tokens:* 4,541
- *Prompt throughput (raw):* 1,366 tok/s
- *Generation throughput (raw):* 163 tok/s
- *Peak memory (GB):* 23
- *Active memory (GB):* 20
- *Cache memory (GB):* 0.15
- *Model-load active memory (GB):* 19.7
- *Post-cleanup active memory (GB):* 0.015
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1411
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.nemotron_h_nano_omni.processing_nemotron_h_nano_omni.NemotronHNanoOmniProcessor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* 75c89904e1c2a045098d9111e7cb250a4d8adcec
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--nativ-community--Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit/snapshots/75c89904e1c2a045098d9111e7cb250a4d8adcec
- *Generation settings:* {"enable_thinking": true, "max_tokens": 1000,
  "prefill_step_size": 2048, "seed": 0, "temperature": 0.6, "thinking_budget":
  800, "thinking_end_token": "&lt;/think&gt;", "thinking_start_token":
  "&lt;think&gt;", "top_k": 0, "top_p": 0.95}
- *EOS token:* <\|im_end\|>

#### Final answer

```text
Title:
Nighttime Mooring of Wightlink Ferry Victoria of Wight

Description:
At 18:06:38 on 28 November 2026, the Wightlink hybrid‑energy car and passenger ferry Victoria of Wight is moored at the illuminated terminal berth in Portsmouth, its lights reflecting on the water.

Keywords:
Boat, Ferry, Victoria of Wight, Wightlink, Dock, Mooring, Night, Portsmouth, Harbor, Seascape, Water Reflections, Dockside Lights, Hybrid Energy, Transportation, Ship, Vessel, Gangway, Port
```

*Readable output:*

<pre class="model-output-readable">
We need to produce title (5-10 words), description (1-2 sentences factual, combine context with main visible subject, setting, action, lighting, distinctive details), and keywords (10-18 unique, comma-separated). Must use British English (so "favourite" etc, but not needed). Use provided context: capture date/time 2026-11-28 18:06:38 UTC+01:00, GPS 50.794167°N, 1.106944°W. Also description hint: Wightlink hybrid-energy car and passenger ferry Victoria of Wight moored at terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures. Keywords hints: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink.

We need to produce exactly three sections: Title, Description, Keywords.

Title: 5-10 words. Something like "Nighttime Mooring of Wightlink Ferry Victoria of Wight". Count words: Nighttime(1) Mooring(2) of(3) Wightlink(4) Ferry(5) Victoria(6) of(7) Wight(8). That's 8 words, okay.

Description: 1-2 sentences factual, combine context with main visible subject, setting, action, lighting, distinctive details. Must include date/time maybe? Not required but can incorporate. Should be British English. Let's craft: "At 18:06:38 on 28 November 2026, the Wightlink hybrid‑energy car and passenger ferry Victoria of Wight is moored at the illuminated terminal berth in Portsmouth, its lights reflecting on the water." That's one sentence. Might be okay.

Check length: It's factual, includes date/time, subject, setting, action (moored), lighting (illuminated), distinctive details (hybrid-energy, lights reflecting). Good.

Keywords: need 10-18 unique, comma-separated. Let's list: Boat, Ferry, Victoria of Wight, Wightlink, Dock, Mooring, Night, Portsmouth, Harbor, Seascape, Water Reflections, Dockside Lights, Hybrid Energy, Transportation, Ship, Vessel, Gangway, Port. Count: 18? Let's count: Boat(1), Ferry(2), Victoria(3) of(4) Wight(5) maybe treat as one phrase? But keywords need unique items; we can separate with commas. Let's make each phrase distinct: "Boat", "Ferry", "Victoria of Wight", "Wightlink", "Dock", "Mooring", "Night", "Portsmouth", "Harbor", "Seascape", "Water Reflections", "Dockside Lights", "Hybrid Energy", "Transportation", "Ship", "Vessel", "Gangway", "Port". That's 18 items. Ensure uniqueness: "Victoria of Wight" is phrase; "Wightlink" distinct; "Dockside Lights" distinct. Good.

Now ensure title length 5-10 words. Our title "Nighttime Mooring of Wightlink Ferry Victoria of Wight" is 8 words. Good.

Check description: 1-2 sentences. We have one sentence. It's okay.

Now produce final answer exactly as required.
&lt;/think&gt;
Title:
Nighttime Mooring of Wightlink Ferry Victoria of Wight

Description:
At 18:06:38 on 28 November 2026, the Wightlink hybrid‑energy car and passenger ferry Victoria of Wight is moored at the illuminated terminal berth in Portsmouth, its lights reflecting on the water.

Keywords:
Boat, Ferry, Victoria of Wight, Wightlink, Dock, Mooring, Night, Portsmouth, Harbor, Seascape, Water Reflections, Dockside Lights, Hybrid Energy, Transportation, Ship, Vessel, Gangway, Port
</pre>

<details>
<summary>Exact raw output</summary>

```text
We need to produce title (5-10 words), description (1-2 sentences factual, combine context with main visible subject, setting, action, lighting, distinctive details), and keywords (10-18 unique, comma-separated). Must use British English (so "favourite" etc, but not needed). Use provided context: capture date/time 2026-11-28 18:06:38 UTC+01:00, GPS 50.794167°N, 1.106944°W. Also description hint: Wightlink hybrid-energy car and passenger ferry Victoria of Wight moored at terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures. Keywords hints: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink.

We need to produce exactly three sections: Title, Description, Keywords.

Title: 5-10 words. Something like "Nighttime Mooring of Wightlink Ferry Victoria of Wight". Count words: Nighttime(1) Mooring(2) of(3) Wightlink(4) Ferry(5) Victoria(6) of(7) Wight(8). That's 8 words, okay.

Description: 1-2 sentences factual, combine context with main visible subject, setting, action, lighting, distinctive details. Must include date/time maybe? Not required but can incorporate. Should be British English. Let's craft: "At 18:06:38 on 28 November 2026, the Wightlink hybrid‑energy car and passenger ferry Victoria of Wight is moored at the illuminated terminal berth in Portsmouth, its lights reflecting on the water." That's one sentence. Might be okay.

Check length: It's factual, includes date/time, subject, setting, action (moored), lighting (illuminated), distinctive details (hybrid-energy, lights reflecting). Good.

Keywords: need 10-18 unique, comma-separated. Let's list: Boat, Ferry, Victoria of Wight, Wightlink, Dock, Mooring, Night, Portsmouth, Harbor, Seascape, Water Reflections, Dockside Lights, Hybrid Energy, Transportation, Ship, Vessel, Gangway, Port. Count: 18? Let's count: Boat(1), Ferry(2), Victoria(3) of(4) Wight(5) maybe treat as one phrase? But keywords need unique items; we can separate with commas. Let's make each phrase distinct: "Boat", "Ferry", "Victoria of Wight", "Wightlink", "Dock", "Mooring", "Night", "Portsmouth", "Harbor", "Seascape", "Water Reflections", "Dockside Lights", "Hybrid Energy", "Transportation", "Ship", "Vessel", "Gangway", "Port". That's 18 items. Ensure uniqueness: "Victoria of Wight" is phrase; "Wightlink" distinct; "Dockside Lights" distinct. Good.

Now ensure title length 5-10 words. Our title "Nighttime Mooring of Wightlink Ferry Victoria of Wight" is 8 words. Good.

Check description: 1-2 sentences. We have one sentence. It's okay.

Now produce final answer exactly as required.
</think>
Title:
Nighttime Mooring of Wightlink Ferry Victoria of Wight

Description:
At 18:06:38 on 28 November 2026, the Wightlink hybrid‑energy car and passenger ferry Victoria of Wight is moored at the illuminated terminal berth in Portsmouth, its lights reflecting on the water.

Keywords:
Boat, Ferry, Victoria of Wight, Wightlink, Dock, Mooring, Night, Portsmouth, Harbor, Seascape, Water Reflections, Dockside Lights, Hybrid Energy, Transportation, Ship, Vessel, Gangway, Port
```

</details>

</details>

---

<a id="model-nvidia-nvidia-nemotron-35-super-vl-120b-a12b-nvfp4"></a>

### nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4

<details>
<summary>Complete evidence: nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type nemotron_h_omni via
  nemotron_h_nano_omni)
- *Model load time:* 15.88s
- *Generation time:* 55.94s
- *Total time:* 74.52s
- *Prompt preparation time:* 2.39
- *First-token latency:* 23.7
- *Cleanup time:* 0.263
- *Prompt tokens:* 3,650
- *Generation tokens:* 919
- *Total tokens:* 4,569
- *Prompt throughput (raw):* 154 tok/s
- *Generation throughput (raw):* 30.5 tok/s
- *Peak memory (GB):* 87
- *Active memory (GB):* 78
- *Cache memory (GB):* 0.30
- *Model-load active memory (GB):* 78.4
- *Post-cleanup active memory (GB):* 0.0153
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1410
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.nemotron_h_nano_omni.processing_nemotron_h_nano_omni.NemotronHNanoOmniProcessor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* ae1368329b1fc76b71534c5d04b87b35d9cc6e15
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4/snapshots/ae1368329b1fc76b71534c5d04b87b35d9cc6e15
- *Generation settings:* {"enable_thinking": true, "max_tokens": 1000,
  "prefill_step_size": 2048, "seed": 0, "temperature": 1.0, "thinking_budget":
  800, "thinking_end_token": "&lt;/think&gt;", "thinking_start_token":
  "&lt;think&gt;", "top_k": 0, "top_p": 0.95}
- *EOS token:* <\|im_end\|>

#### Final answer

```text
Title:
Wightlink Victoria of Wight ferry moored at Portsmouth at night

Description:
The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures. Reflections shimmer on the water as the vessel rests alongside the dock infrastructure.

Keywords:
Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Docked, Moored, Water reflections, Illuminated, Hybrid energy, Vessel, Terminal, Gangway, Maritime, Harbour
```

*Readable output:*

<pre class="model-output-readable">
The user wants me to generate British-English catalogue metadata based on an image and provided context.

**1. Analyze the Input:**
*   **Image:** A large ferry docked at night. The ship is lit up. Text on the side says "WIGHTLINK" and "VICTORIA OF WIGHT" and "PORTSMOUTH". There's a smaller boat to the left. Dockside lights reflect on the water.
*   **Context:**
    *   Capture date/time: 2026-11-28 18:06:38 UTC+01:00 (Authoritative).
    *   GPS: 50.794167°N, 1.106944°W (Authoritative).
    *   Description hint: Mentions "Wightlink hybrid-energy car and passenger ferry Victoria of Wight", "moored at the terminal berth in Portsmouth at night", "brightly illuminated".
    *   Keyword hints: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink.

**2. Draft the Title:**
*   Needs to be 5-10 words.
*   Concrete.
*   Ideas: "Wightlink Victoria of Wight ferry docked at Portsmouth at night", "Victoria of Wight ferry moored in Portsmouth harbour at night".
*   Selection: "Wightlink Victoria of Wight ferry moored at Portsmouth at night" (9 words).

**3. Draft the Description:**
*   Needs to be 1-2 sentences.
*   Factual.
*   Combine context (date/time, GPS - though I shouldn't explicitly state GPS unless it adds value, but the prompt says treat as authoritative facts, not necessarily visible. I will focus on the visual description supported by context).
*   Main subject: Wightlink ferry Victoria of Wight.
*   Setting: Portsmouth terminal berth.
*   Action: Moored/docked.
*   Lighting: Night, illuminated by dockside lights and interior fixtures.
*   Distinctive details: "Hybrid energy" text visible on hull? Yes, faintly visible in the image ("HYBRID EN...").
*   Draft: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures. The vessel's name and operator branding are clearly visible on its white hull against the dark water.
*   Refining for flow and constraints: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures. Reflections shimmer on the water as the vessel rests alongside the dock infrastructure.

**4. Draft the Keywords:**
*   Needs to be 10-18 unique, comma-separated keywords.
*   Cover context and visible details.
*   British English spelling (e.g., Harbour vs Harbor). The hint used "Harbor", but I should prefer British English as per instruction "Create British-English catalogue metadata".
*   List: Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Docked, Moored, Water reflections, Illuminated, Hybrid energy, Vessel, Terminal, Gangway, Maritime, Harbour.
*   Count: 15 keywords.

**5. Final Review:**
*   Title length: 9 words. Good.
*   Description length: 2 sentences. Good.
*   Keywords count: 15. Good.
*   Format: Exactly three sections.

**Let's refine the
&lt;/think&gt;Title:
Wightlink Victoria of Wight ferry moored at Portsmouth at night

Description:
The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures. Reflections shimmer on the water as the vessel rests alongside the dock infrastructure.

Keywords:
Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Docked, Moored, Water reflections, Illuminated, Hybrid energy, Vessel, Terminal, Gangway, Maritime, Harbour
</pre>

<details>
<summary>Exact raw output</summary>

```text
The user wants me to generate British-English catalogue metadata based on an image and provided context.

**1. Analyze the Input:**
*   **Image:** A large ferry docked at night. The ship is lit up. Text on the side says "WIGHTLINK" and "VICTORIA OF WIGHT" and "PORTSMOUTH". There's a smaller boat to the left. Dockside lights reflect on the water.
*   **Context:**
    *   Capture date/time: 2026-11-28 18:06:38 UTC+01:00 (Authoritative).
    *   GPS: 50.794167°N, 1.106944°W (Authoritative).
    *   Description hint: Mentions "Wightlink hybrid-energy car and passenger ferry Victoria of Wight", "moored at the terminal berth in Portsmouth at night", "brightly illuminated".
    *   Keyword hints: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink.

**2. Draft the Title:**
*   Needs to be 5-10 words.
*   Concrete.
*   Ideas: "Wightlink Victoria of Wight ferry docked at Portsmouth at night", "Victoria of Wight ferry moored in Portsmouth harbour at night".
*   Selection: "Wightlink Victoria of Wight ferry moored at Portsmouth at night" (9 words).

**3. Draft the Description:**
*   Needs to be 1-2 sentences.
*   Factual.
*   Combine context (date/time, GPS - though I shouldn't explicitly state GPS unless it adds value, but the prompt says treat as authoritative facts, not necessarily visible. I will focus on the visual description supported by context).
*   Main subject: Wightlink ferry Victoria of Wight.
*   Setting: Portsmouth terminal berth.
*   Action: Moored/docked.
*   Lighting: Night, illuminated by dockside lights and interior fixtures.
*   Distinctive details: "Hybrid energy" text visible on hull? Yes, faintly visible in the image ("HYBRID EN...").
*   Draft: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures. The vessel's name and operator branding are clearly visible on its white hull against the dark water.
*   Refining for flow and constraints: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures. Reflections shimmer on the water as the vessel rests alongside the dock infrastructure.

**4. Draft the Keywords:**
*   Needs to be 10-18 unique, comma-separated keywords.
*   Cover context and visible details.
*   British English spelling (e.g., Harbour vs Harbor). The hint used "Harbor", but I should prefer British English as per instruction "Create British-English catalogue metadata".
*   List: Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Docked, Moored, Water reflections, Illuminated, Hybrid energy, Vessel, Terminal, Gangway, Maritime, Harbour.
*   Count: 15 keywords.

**5. Final Review:**
*   Title length: 9 words. Good.
*   Description length: 2 sentences. Good.
*   Keywords count: 15. Good.
*   Format: Exactly three sections.

**Let's refine the
</think>Title:
Wightlink Victoria of Wight ferry moored at Portsmouth at night

Description:
The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures. Reflections shimmer on the water as the vessel rests alongside the dock infrastructure.

Keywords:
Wightlink, Victoria of Wight, Ferry, Portsmouth, Night, Docked, Moored, Water reflections, Illuminated, Hybrid energy, Vessel, Terminal, Gangway, Maritime, Harbour
```

</details>

</details>

---

<a id="model-technobaptist-ternary-bonsai-2-27b-mlx-2bit"></a>

### TechnoBaptist/Ternary-Bonsai-2-27B-mlx-2bit

<details>
<summary>Complete evidence: TechnoBaptist/Ternary-Bonsai-2-27B-mlx-2bit</summary>

- *Execution:* completed
- *Mechanical checks:* no concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* none
- *Arch supported by installed mlx-vlm:* yes (model_type
  prism_hadamard_qwen35)
- *Model load time:* 1.28s
- *Generation time:* 80.45s
- *Total time:* 82.81s
- *Prompt preparation time:* 0.945
- *First-token latency:* 57.5
- *Cleanup time:* 0.117
- *Prompt tokens:* 16,704
- *Generation tokens:* 774
- *Total tokens:* 17,478
- *Prompt throughput (raw):* 291 tok/s
- *Generation throughput (raw):* 35.0 tok/s
- *Peak memory (GB):* 17
- *Active memory (GB):* 8.6
- *Cache memory (GB):* 3.4
- *Model-load active memory (GB):* 8.6
- *Post-cleanup active memory (GB):* 0.00113
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1653
- *Processor:* mlx_vlm.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor
- *Tokenizer:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 498775b03b55d038f716fea2568bf6ae6b8e0b5e
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--TechnoBaptist--Ternary-Bonsai-2-27B-mlx-2bit/snapshots/498775b03b55d038f716fea2568bf6ae6b8e0b5e
- *Generation settings:* {"enable_thinking": true, "max_tokens": 1000,
  "prefill_step_size": 2048, "seed": 0, "temperature": 0.0, "thinking_budget":
  800, "thinking_end_token": "&lt;/think&gt;", "thinking_start_token":
  "&lt;think&gt;", "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

#### Final answer

```text
Title: Wightlink Victoria of Wight Ferry Moored at Portsmouth at Night

Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight, home port Portsmouth, is moored at a terminal berth at night, brightly illuminated by a tall dockside lamp and the warm light of its cabin windows. A small workboat marked WD 47 floats in the foreground water, with the pier, mooring posts and lit terminal buildings to the right.

Keywords: ferry, Wightlink, Victoria of Wight, Portsmouth, night, harbour, mooring, dock, pier, water reflections, vessel, transportation, hybrid energy, boat, dockside lighting, passenger ferry, car ferry
```

*Readable output:*

<pre class="model-output-readable">
The user wants British-English catalogue metadata from the image. I need to produce three sections: Title (5-10 words), Description (1-2 sentences), Keywords (10-18 unique comma-separated).

Let me look at the image carefully. There's a large ferry named "VICTORIA OF WIGHT" with "PORTSMOUTH" below it, and "WIGHTLINK" branding on the hull. There's also "HYBRID EN..." (hybrid energy) text on the lower hull. It's at night, moored at a terminal berth. There's a bright dockside lamp on the right. There's a smaller boat on the left with "WD 47" on it. Water in foreground with reflections. A pier/dock with mooring posts on the right. Buildings on the right with lit windows.

Capture date/time: 2026-11-28 18:06:38 UTC+01:00. GPS: 50.794167°N, 1.106944°W (Portsmouth area).

I should treat date/time and GPS as authoritative but not claim they're visible. The description should combine context with visible subject.

Title: 5-10 words. Something like "Wightlink Victoria of Wight Ferry Moored at Portsmouth at Night" — count: Wightlink(1) Victoria(2) of(3) Wight(4) Ferry(5) Moored(6) at(7) Portsmouth(8) at(9) Night(10). That's 10 words. Good.

Description: 1-2 sentences factual. Combine context (date/time, location) with visible subject. E.g., "The Wightlink hybrid-energy car and passenger ferry Victoria of Wight, home port Portsmouth, is moored at a terminal berth at night, brightly lit by a dockside lamp and interior cabin lights. A small workboat marked WD 47 sits in the foreground water, with the pier and mooring posts to the right."

Keywords: 10-18 unique. Use British English. Include: ferry, Wightlink, Victoria of Wight, Portsmouth, night, harbour, mooring, dock, pier, water reflections, vessel, transportation, hybrid energy, boat, dockside lighting, passenger ferry, car ferry.

Let me ensure British spelling: harbour, mooring, etc.

Count keywords: ferry(1), Wightlink(2), Victoria of Wight(3), Portsmouth(4), night(5), harbour(6), mooring(7), dock(8), pier(9), water reflections(10), vessel(11), transportation(12), hybrid energy(13), boat(14), dockside lighting(15), passenger ferry(16), car ferry(17). That's 17. Good.

Now produce exactly three sections.
&lt;/think&gt;

Title: Wightlink Victoria of Wight Ferry Moored at Portsmouth at Night

Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight, home port Portsmouth, is moored at a terminal berth at night, brightly illuminated by a tall dockside lamp and the warm light of its cabin windows. A small workboat marked WD 47 floats in the foreground water, with the pier, mooring posts and lit terminal buildings to the right.

Keywords: ferry, Wightlink, Victoria of Wight, Portsmouth, night, harbour, mooring, dock, pier, water reflections, vessel, transportation, hybrid energy, boat, dockside lighting, passenger ferry, car ferry
</pre>

<details>
<summary>Exact raw output</summary>

```text
The user wants British-English catalogue metadata from the image. I need to produce three sections: Title (5-10 words), Description (1-2 sentences), Keywords (10-18 unique comma-separated).

Let me look at the image carefully. There's a large ferry named "VICTORIA OF WIGHT" with "PORTSMOUTH" below it, and "WIGHTLINK" branding on the hull. There's also "HYBRID EN..." (hybrid energy) text on the lower hull. It's at night, moored at a terminal berth. There's a bright dockside lamp on the right. There's a smaller boat on the left with "WD 47" on it. Water in foreground with reflections. A pier/dock with mooring posts on the right. Buildings on the right with lit windows.

Capture date/time: 2026-11-28 18:06:38 UTC+01:00. GPS: 50.794167°N, 1.106944°W (Portsmouth area).

I should treat date/time and GPS as authoritative but not claim they're visible. The description should combine context with visible subject.

Title: 5-10 words. Something like "Wightlink Victoria of Wight Ferry Moored at Portsmouth at Night" — count: Wightlink(1) Victoria(2) of(3) Wight(4) Ferry(5) Moored(6) at(7) Portsmouth(8) at(9) Night(10). That's 10 words. Good.

Description: 1-2 sentences factual. Combine context (date/time, location) with visible subject. E.g., "The Wightlink hybrid-energy car and passenger ferry Victoria of Wight, home port Portsmouth, is moored at a terminal berth at night, brightly lit by a dockside lamp and interior cabin lights. A small workboat marked WD 47 sits in the foreground water, with the pier and mooring posts to the right."

Keywords: 10-18 unique. Use British English. Include: ferry, Wightlink, Victoria of Wight, Portsmouth, night, harbour, mooring, dock, pier, water reflections, vessel, transportation, hybrid energy, boat, dockside lighting, passenger ferry, car ferry.

Let me ensure British spelling: harbour, mooring, etc.

Count keywords: ferry(1), Wightlink(2), Victoria of Wight(3), Portsmouth(4), night(5), harbour(6), mooring(7), dock(8), pier(9), water reflections(10), vessel(11), transportation(12), hybrid energy(13), boat(14), dockside lighting(15), passenger ferry(16), car ferry(17). That's 17. Good.

Now produce exactly three sections.
</think>

Title: Wightlink Victoria of Wight Ferry Moored at Portsmouth at Night

Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight, home port Portsmouth, is moored at a terminal berth at night, brightly illuminated by a tall dockside lamp and the warm light of its cabin windows. A small workboat marked WD 47 floats in the foreground water, with the pier, mooring posts and lit terminal buildings to the right.

Keywords: ferry, Wightlink, Victoria of Wight, Portsmouth, night, harbour, mooring, dock, pier, water reflections, vessel, transportation, hybrid energy, boat, dockside lighting, passenger ferry, car ferry
```

</details>

</details>

---

<a id="model-mlx-community-diffusiongemma-26b-a4b-it-mxfp8"></a>

### mlx-community/diffusiongemma-26B-A4B-it-mxfp8

<details>
<summary>Complete evidence: mlx-community/diffusiongemma-26B-A4B-it-mxfp8</summary>

- *Execution:* completed
- *Mechanical checks:* concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* Duplicate keywords: transportation; Repeats the prompt's
  hint text: description
- *Arch supported by installed mlx-vlm:* yes (model_type diffusion_gemma)
- *Model load time:* 3.23s
- *Generation time:* 3.11s
- *Total time:* 7.12s
- *Prompt preparation time:* 0.635
- *First-token latency:* 0.865
- *Cleanup time:* 0.123
- *Prompt tokens:* 601
- *Generation tokens:* 83
- *Total tokens:* 684
- *Prompt throughput (raw):* 695 tok/s
- *Generation throughput (raw):* 58.1 tok/s
- *Peak memory (GB):* 28
- *Active memory (GB):* 27
- *Cache memory (GB):* 0.01
- *Model-load active memory (GB):* 27.2
- *Post-cleanup active memory (GB):* 0.0107
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1362
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.diffusion_gemma.processing_diffusion_gemma.DiffusionGemma4Processor
- *Tokenizer:* transformers.models.gemma.tokenization_gemma.GemmaTokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* ded389e478f86d498ad9e7f47666e83b166a28f1
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--diffusiongemma-26B-A4B-it-mxfp8/snapshots/ded389e478f86d498ad9e7f47666e83b166a28f1
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* &lt;eos&gt;

*Readable output:*

<pre class="model-output-readable">
Title: Wightlink ferry Victoria of Wight moored at Portsmouth at night
Description: The hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth, brightly illuminated by dockside and interior lights.
Keywords: Ferry, Ship, Wightlink, Victoria of Wight, Portsmouth, Harbor, Dock, Night, Vessel, Transportation, Transportation, Water, Reflections, Port
</pre>

</details>

---

<a id="model-mlx-community-granite-40-3b-vision-4bit"></a>

### mlx-community/granite-4.0-3b-vision-4bit

<details>
<summary>Complete evidence: mlx-community/granite-4.0-3b-vision-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* Repeats the prompt's hint text: description
- *Arch supported by installed mlx-vlm:* yes (model_type granite4_vision)
- *Model load time:* 0.65s
- *Generation time:* 1.62s
- *Total time:* 3.19s
- *Prompt preparation time:* 0.816
- *First-token latency:* 0.402
- *Cleanup time:* 0.0922
- *Prompt tokens:* 1,528
- *Generation tokens:* 82
- *Total tokens:* 1,610
- *Prompt throughput (raw):* 3,801 tok/s
- *Generation throughput (raw):* 185 tok/s
- *Peak memory (GB):* 4.8
- *Active memory (GB):* 3.0
- *Cache memory (GB):* 0.25
- *Model-load active memory (GB):* 3.03
- *Post-cleanup active memory (GB):* 0.0125
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1560
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.granite4_vision.processing_granite4_vision.Granite4VisionProcessor
- *Tokenizer:* transformers.models.gpt2.tokenization_gpt2.GPT2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 70fe1d89f42c71b5635cd945ed304bed438fa1e3
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--granite-4.0-3b-vision-4bit/snapshots/70fe1d89f42c71b5635cd945ed304bed438fa1e3
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|end_of_text\|>

*Readable output:*

<pre class="model-output-readable">
Title: "Nighttime Mooring of Wightlink Ferry"
Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth, illuminated by dockside lights and interior fixtures.
Keywords: Ferry, Dock, Mooring, Wightlink, Victoria of Wight, Portsmouth, Night, Illumination, Terminal, Water Reflections
</pre>

</details>

---

<a id="model-mlx-community-minicpm-v-47-1b-4bit"></a>

### mlx-community/MiniCPM-V-4.7-1B-4bit

<details>
<summary>Complete evidence: mlx-community/MiniCPM-V-4.7-1B-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* Repeats the prompt's hint text: description
- *Arch supported by installed mlx-vlm:* yes (model_type minicpmv4_7)
- *Model load time:* 1.06s
- *Generation time:* 4.08s
- *Total time:* 5.96s
- *Prompt preparation time:* 0.706
- *First-token latency:* 0.533
- *Cleanup time:* 0.0964
- *Prompt tokens:* 941
- *Generation tokens:* 913
- *Total tokens:* 1,854
- *Prompt throughput (raw):* 1,765 tok/s
- *Generation throughput (raw):* 319 tok/s
- *Peak memory (GB):* 3.6
- *Active memory (GB):* 2.7
- *Cache memory (GB):* 0.07
- *Model-load active memory (GB):* 2.67
- *Post-cleanup active memory (GB):* 0.00408
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1387
- *Processor:* mlx_vlm.models.minicpmv4_7.processing_minicpmv4_7.MiniCPMV4_7Processor
- *Tokenizer:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 13caa569f70e4b68b0ad7dd9574f15a241b34a7d
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--MiniCPM-V-4.7-1B-4bit/snapshots/13caa569f70e4b68b0ad7dd9574f15a241b34a7d
- *Generation settings:* {"enable_thinking": true, "max_tokens": 1000,
  "prefill_step_size": 2048, "seed": 0, "temperature": 0.0, "thinking_budget":
  800, "thinking_end_token": "&lt;/think&gt;", "thinking_start_token":
  "&lt;think&gt;", "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

#### Final answer

```text
Title: Wightlink Ferry at Night in Portsmouth  

Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures, with water reflections enhancing the nightscape.  

Keywords: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections
```

*Readable output:*

<pre class="model-output-readable">
Okay, so I need to create the metadata based on the image. Let me start by extracting the details. The title should be concise. The main subject is the Wightlink hybrid-energy car and passenger ferry Victoria of Wight. It’s moored at the terminal berth in Portsmouth at night, illuminated by dockside lights and interior fixtures.

Now, the description needs to combine relevant context. The setting is Portsmouth at night, with the ferry lit up. Details like the bright lighting, interior fixtures, and the water reflections. The action is mooring, so the boat is docked.

For the keywords, I need to list 10-18 unique terms. Let’s think: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink. Wait, let’s count them to make sure it’s 10-18. Let’s list them:

- Boat
- Dock
- Docking
- Ferry
- Gangway
- Harbor
- Mooring
- Mooring Post
- Night
- Nightscape
- Port
- Portsmouth
- Seascape
- Ship
- Transportation
- Vessel
- Victoria of Wight
- Water Reflections
- Water Transport
- Wightlink

Wait, let’s count the keywords to ensure they’re unique and cover the context. Let’s go through the description: the ferry (Victoria of Wight), moored at dock (Dock, Docking), night scene (Night, Nightscape), Portsmouth port (Port, Portsmouth), water reflections (Water Reflections), ship (Ship), transportation (Transportation), vessel (Vessel), Wightlink (Wightlink). That’s a few. Let’s make sure it’s 10-18. Let’s list:

1. Boat
2. Dock
3. Docking
4. Ferry
5. Gangway
6. Harbor
7. Mooring
8. Mooring Post
9. Night
10. Nightscape
11. Port
12. Portsmouth
13. Seascape
14. Ship
15. Transportation
16. Vessel
17. Victoria of Wight
18. Water Reflections
18. Water Transport? Wait, wait, the keywords should be unique. Let’s check the context again. The description has "night," "nightscape," "port," " Portsmouth," "seascape," "ship," "transportation," "vessel," "Wightlink," "water reflections," etc. Let’s count the keywords:

- Boat (1)
- Dock (2)
- Docking (3)
- Ferry (4)
- Gangway (5)
- Harbor (6)
- Mooring (7)
- Mooring Post (8)
- Night (9)
- Nightscape (10)
- Port (11)
- Portsmouth (12)
- Seascape (13)
- Ship (14)
- Transportation (15)
- Vessel (16)
- Victoria of Wight (17)
- Water Reflections (18)
- Water Transport (19? Wait, maybe the last one is redundant. Wait, the keywords should be 10-18, so let’s adjust. Let’s list the relevant ones:

1. Boat
2. Dock
3. Docking
4. Ferry
5. Gangway
6. Harbor
7. Mooring
8. Mooring Post
9. Night
10. Nightscape
11. Port
12
&lt;/think&gt;

Title: Wightlink Ferry at Night in Portsmouth

Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures, with water reflections enhancing the nightscape.

Keywords: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections
</pre>

<details>
<summary>Exact raw output</summary>

```text
Okay, so I need to create the metadata based on the image. Let me start by extracting the details. The title should be concise. The main subject is the Wightlink hybrid-energy car and passenger ferry Victoria of Wight. It’s moored at the terminal berth in Portsmouth at night, illuminated by dockside lights and interior fixtures.

Now, the description needs to combine relevant context. The setting is Portsmouth at night, with the ferry lit up. Details like the bright lighting, interior fixtures, and the water reflections. The action is mooring, so the boat is docked.

For the keywords, I need to list 10-18 unique terms. Let’s think: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink. Wait, let’s count them to make sure it’s 10-18. Let’s list them:

- Boat
- Dock
- Docking
- Ferry
- Gangway
- Harbor
- Mooring
- Mooring Post
- Night
- Nightscape
- Port
- Portsmouth
- Seascape
- Ship
- Transportation
- Vessel
- Victoria of Wight
- Water Reflections
- Water Transport
- Wightlink

Wait, let’s count the keywords to ensure they’re unique and cover the context. Let’s go through the description: the ferry (Victoria of Wight), moored at dock (Dock, Docking), night scene (Night, Nightscape), Portsmouth port (Port, Portsmouth), water reflections (Water Reflections), ship (Ship), transportation (Transportation), vessel (Vessel), Wightlink (Wightlink). That’s a few. Let’s make sure it’s 10-18. Let’s list:

1. Boat
2. Dock
3. Docking
4. Ferry
5. Gangway
6. Harbor
7. Mooring
8. Mooring Post
9. Night
10. Nightscape
11. Port
12. Portsmouth
13. Seascape
14. Ship
15. Transportation
16. Vessel
17. Victoria of Wight
18. Water Reflections
18. Water Transport? Wait, wait, the keywords should be unique. Let’s check the context again. The description has "night," "nightscape," "port," " Portsmouth," "seascape," "ship," "transportation," "vessel," "Wightlink," "water reflections," etc. Let’s count the keywords:

- Boat (1)
- Dock (2)
- Docking (3)
- Ferry (4)
- Gangway (5)
- Harbor (6)
- Mooring (7)
- Mooring Post (8)
- Night (9)
- Nightscape (10)
- Port (11)
- Portsmouth (12)
- Seascape (13)
- Ship (14)
- Transportation (15)
- Vessel (16)
- Victoria of Wight (17)
- Water Reflections (18)
- Water Transport (19? Wait, maybe the last one is redundant. Wait, the keywords should be 10-18, so let’s adjust. Let’s list the relevant ones:

1. Boat
2. Dock
3. Docking
4. Ferry
5. Gangway
6. Harbor
7. Mooring
8. Mooring Post
9. Night
10. Nightscape
11. Port
12
</think>

Title: Wightlink Ferry at Night in Portsmouth  

Description: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures, with water reflections enhancing the nightscape.  

Keywords: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections
```

</details>

</details>

---

<a id="model-mlx-community-phi-35-vision-instruct-bf16"></a>

### mlx-community/Phi-3.5-vision-instruct-bf16

<details>
<summary>Complete evidence: mlx-community/Phi-3.5-vision-instruct-bf16</summary>

- *Execution:* completed
- *Mechanical checks:* concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* Duplicate keywords: dock
- *Arch supported by installed mlx-vlm:* yes (model_type phi3_v)
- *Model load time:* 0.91s
- *Generation time:* 2.96s
- *Total time:* 4.51s
- *Prompt preparation time:* 0.542
- *First-token latency:* 0.418
- *Cleanup time:* 0.0877
- *Prompt tokens:* 1,142
- *Generation tokens:* 114
- *Total tokens:* 1,256
- *Prompt throughput (raw):* 2,731 tok/s
- *Generation throughput (raw):* 56.7 tok/s
- *Peak memory (GB):* 9.3
- *Active memory (GB):* 8.3
- *Cache memory (GB):* 0.52
- *Model-load active memory (GB):* 8.3
- *Post-cleanup active memory (GB):* 0.00762
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1357
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.phi3_v.processing_phi3_v.Phi3VProcessor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* d8da684308c275a86659e2b36a9189b2f4aec8ea
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--Phi-3.5-vision-instruct-bf16/snapshots/d8da684308c275a86659e2b36a9189b2f4aec8ea
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|endoftext\|>

*Readable output:*

<pre class="model-output-readable">
Title: Victoria of Wight at Portsmouth Dock

Description: The Wightlink ferry Victoria of Wight is docked at Portsmouth, illuminated by dock lights at night.

Keywords: Victoria of Wight, Wightlink, Dock, Ferry, Portsmouth, Night, Docking, Harbor, Mooring, Seascape, Water Transport, Hybrid-Energy, Nightscape, Transportation, Vessel, Water Reflections, Dock, Mooring Post
</pre>

</details>

---

<a id="model-mlx-community-qwen36-35b-a3b-4bit"></a>

### mlx-community/Qwen3.6-35B-A3B-4bit

<details>
<summary>Complete evidence: mlx-community/Qwen3.6-35B-A3B-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* Duplicate keywords: portsmouth
- *Arch supported by installed mlx-vlm:* yes (model_type qwen3_5_moe)
- *Model load time:* 2.53s
- *Generation time:* 42.81s
- *Total time:* 46.53s
- *Prompt preparation time:* 1.04
- *First-token latency:* 33.5
- *Cleanup time:* 0.124
- *Prompt tokens:* 16,662
- *Generation tokens:* 930
- *Total tokens:* 17,592
- *Prompt throughput (raw):* 497 tok/s
- *Generation throughput (raw):* 111 tok/s
- *Peak memory (GB):* 25
- *Active memory (GB):* 20
- *Cache memory (GB):* 0.92
- *Model-load active memory (GB):* 20.4
- *Post-cleanup active memory (GB):* 0.00957
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1416
- *Processor:* mlx_vlm.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor
- *Tokenizer:* transformers.models.qwen3_5.tokenization_qwen3_5.Qwen3_5Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 38740b847e4cb78f352aba30aa41c76e08e6eb46
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit/snapshots/38740b847e4cb78f352aba30aa41c76e08e6eb46
- *Generation settings:* {"enable_thinking": true, "max_tokens": 1000,
  "prefill_step_size": 2048, "seed": 0, "temperature": 1.0, "thinking_budget":
  800, "thinking_end_token": "&lt;/think&gt;", "thinking_start_token":
  "&lt;think&gt;", "top_k": 20, "top_p": 0.95}
- *EOS token:* <\|im_end\|>

#### Final answer

```text
Title: Wightlink Ferry Victoria of Wight Moored at Portsmouth Night
Description: The Wightlink car and passenger ferry Victoria of Wight is moored at the Portsmouth harbour terminal at night, illuminated by bright interior cabin lights and a tall dockside lamp. A smaller blue and yellow workboat rests nearby on the dark, rippling water reflecting the artificial glow.
Keywords: Wightlink, Victoria of Wight, Portsmouth, Ferry, Night, Harbour, Mooring, Water Reflections, Dock, Workboat, Vessel, Light, Pier, Transport, Hull, Portsmouth, Nighttime, Seascape
```

*Readable output:*

<pre class="model-output-readable">
The user wants metadata based on the provided image and context.

**1. Analyze the Image:**
- **Subject:** A large white ferry with green hull markings. The text "WIGHTLINK" is clearly visible on the side. Further down, "VICTORIA OF WIGHT" and "PORTSMOUTH" are visible.
- **Time of day:** Night. It's dark, streetlights are on.
- **Setting:** A harbor or dock. There's a pier/dock structure on the right with bollards. There's water in the foreground with reflections.
- **Lighting:** Bright artificial lights from the ferry (interior lights visible through windows) and a strong street lamp illuminating the dock area.
- **Details:**
    - The ferry name: "VICTORIA OF WIGHT".
    - The operator: "WIGHTLINK".
    - Hull markings: "HYBRID ENERGY" is partially visible on the lower hull (green text).
    - Smaller boat: A blue and yellow boat (looks like a workboat or tug) is visible on the far left, labeled "WD 47".
    - Dock infrastructure: Wooden bollards, gangway/ramp structure connecting to the ship, a building on the right (modern architecture, glass/metal cladding).
    - Water: Rippled surface reflecting the lights.

**2. Analyze the Context:**
- **Capture Date/Time:** 2026-11-28 18:06:38 UTC+01:00. (Note: This is in the future relative to now, but I must treat it as a fact).
- **GPS:** 50.794167°N, 1.106944°W. (This corresponds to Portsmouth Harbor, specifically near the Wightlink terminal).
- **Hint:** "The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures." -&gt; This aligns perfectly with the visual evidence.

**3. Draft the Title:**
- Needs to be concrete, 5-10 words.
- "Wightlink Ferry Victoria of Wight Moored at Portsmouth Night" (8 words) - Good.
- "Wightlink Victoria of Wight Ferry Illuminated at Night in Portsmouth" (9 words) - Good.
- "Moored Wightlink Ferry Victoria of Wight at Portsmouth Harbour Night" (9 words) - Good.

**4. Draft the Description:**
- Needs to be 1-2 sentences.
- Combine context + visible details.
- "The Wightlink car and passenger ferry Victoria of Wight is moored at the Portsmouth harbour terminal at night, illuminated by bright deck lights and a tall dockside lamp."
- Add detail about the smaller boat? "A smaller blue and yellow workboat is visible to the left."
- Add detail about the hull? "Its hull displays 'Hybrid Energy' lettering."
- Refined: "The Wightlink car and passenger ferry Victoria of Wight is moored at the Portsmouth harbour terminal at night, illuminated by bright interior cabin lights and a tall dockside lamp. A smaller blue and yellow workboat rests nearby on the dark, rippling water."

**5. Draft the Keywords:**
- Need 10-18 unique, comma-separated keywords.
- From hints: Boat, Dock, Ferry, Night, Portsmouth, Water Reflections, Wightlink, Victoria of Wight.
- From image: Workboat, Harbour, Pier, Hull, Lights, Reflections, Mooring, Vessel.
- Selection: Wightlink, Victoria of Wight
&lt;/think&gt;

Title: Wightlink Ferry Victoria of Wight Moored at Portsmouth Night
Description: The Wightlink car and passenger ferry Victoria of Wight is moored at the Portsmouth harbour terminal at night, illuminated by bright interior cabin lights and a tall dockside lamp. A smaller blue and yellow workboat rests nearby on the dark, rippling water reflecting the artificial glow.
Keywords: Wightlink, Victoria of Wight, Portsmouth, Ferry, Night, Harbour, Mooring, Water Reflections, Dock, Workboat, Vessel, Light, Pier, Transport, Hull, Portsmouth, Nighttime, Seascape
</pre>

<details>
<summary>Exact raw output</summary>

```text
The user wants metadata based on the provided image and context.

**1. Analyze the Image:**
- **Subject:** A large white ferry with green hull markings. The text "WIGHTLINK" is clearly visible on the side. Further down, "VICTORIA OF WIGHT" and "PORTSMOUTH" are visible.
- **Time of day:** Night. It's dark, streetlights are on.
- **Setting:** A harbor or dock. There's a pier/dock structure on the right with bollards. There's water in the foreground with reflections.
- **Lighting:** Bright artificial lights from the ferry (interior lights visible through windows) and a strong street lamp illuminating the dock area.
- **Details:**
    - The ferry name: "VICTORIA OF WIGHT".
    - The operator: "WIGHTLINK".
    - Hull markings: "HYBRID ENERGY" is partially visible on the lower hull (green text).
    - Smaller boat: A blue and yellow boat (looks like a workboat or tug) is visible on the far left, labeled "WD 47".
    - Dock infrastructure: Wooden bollards, gangway/ramp structure connecting to the ship, a building on the right (modern architecture, glass/metal cladding).
    - Water: Rippled surface reflecting the lights.

**2. Analyze the Context:**
- **Capture Date/Time:** 2026-11-28 18:06:38 UTC+01:00. (Note: This is in the future relative to now, but I must treat it as a fact).
- **GPS:** 50.794167°N, 1.106944°W. (This corresponds to Portsmouth Harbor, specifically near the Wightlink terminal).
- **Hint:** "The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures." -> This aligns perfectly with the visual evidence.

**3. Draft the Title:**
- Needs to be concrete, 5-10 words.
- "Wightlink Ferry Victoria of Wight Moored at Portsmouth Night" (8 words) - Good.
- "Wightlink Victoria of Wight Ferry Illuminated at Night in Portsmouth" (9 words) - Good.
- "Moored Wightlink Ferry Victoria of Wight at Portsmouth Harbour Night" (9 words) - Good.

**4. Draft the Description:**
- Needs to be 1-2 sentences.
- Combine context + visible details.
- "The Wightlink car and passenger ferry Victoria of Wight is moored at the Portsmouth harbour terminal at night, illuminated by bright deck lights and a tall dockside lamp."
- Add detail about the smaller boat? "A smaller blue and yellow workboat is visible to the left."
- Add detail about the hull? "Its hull displays 'Hybrid Energy' lettering."
- Refined: "The Wightlink car and passenger ferry Victoria of Wight is moored at the Portsmouth harbour terminal at night, illuminated by bright interior cabin lights and a tall dockside lamp. A smaller blue and yellow workboat rests nearby on the dark, rippling water."

**5. Draft the Keywords:**
- Need 10-18 unique, comma-separated keywords.
- From hints: Boat, Dock, Ferry, Night, Portsmouth, Water Reflections, Wightlink, Victoria of Wight.
- From image: Workboat, Harbour, Pier, Hull, Lights, Reflections, Mooring, Vessel.
- Selection: Wightlink, Victoria of Wight
</think>

Title: Wightlink Ferry Victoria of Wight Moored at Portsmouth Night
Description: The Wightlink car and passenger ferry Victoria of Wight is moored at the Portsmouth harbour terminal at night, illuminated by bright interior cabin lights and a tall dockside lamp. A smaller blue and yellow workboat rests nearby on the dark, rippling water reflecting the artificial glow.
Keywords: Wightlink, Victoria of Wight, Portsmouth, Ferry, Night, Harbour, Mooring, Water Reflections, Dock, Workboat, Vessel, Light, Pier, Transport, Hull, Portsmouth, Nighttime, Seascape
```

</details>

</details>

---

<a id="model-sahilchachra-lensvlm-9b-mxfp4"></a>

### sahilchachra/LensVLM-9B-MXFP4

<details>
<summary>Complete evidence: sahilchachra/LensVLM-9B-MXFP4</summary>

- *Execution:* completed
- *Mechanical checks:* concerns detected
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* Repeats the prompt's hint text: description
- *Arch supported by installed mlx-vlm:* yes (model_type qwen3_5)
- *Model load time:* 1.24s
- *Generation time:* 3.81s
- *Total time:* 6.34s
- *Prompt preparation time:* 1.17
- *First-token latency:* 0.84
- *Cleanup time:* 0.105
- *Prompt tokens:* 1,850
- *Generation tokens:* 236
- *Total tokens:* 2,086
- *Prompt throughput (raw):* 2,203 tok/s
- *Generation throughput (raw):* 101 tok/s
- *Peak memory (GB):* 7.4
- *Active memory (GB):* 5.7
- *Cache memory (GB):* 0.21
- *Model-load active memory (GB):* 5.69
- *Post-cleanup active memory (GB):* 0.0158
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1416
- *Processor:* mlx_vlm.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor
- *Tokenizer:* transformers.models.qwen3_5.tokenization_qwen3_5.Qwen3_5Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 23ae80ae9a7d0b8ce975f5a409ba6f017699af6c
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--sahilchachra--LensVLM-9B-MXFP4/snapshots/23ae80ae9a7d0b8ce975f5a409ba6f017699af6c
- *Generation settings:* {"enable_thinking": true, "max_tokens": 1000,
  "prefill_step_size": 2048, "seed": 0, "temperature": 0.0, "thinking_budget":
  800, "thinking_end_token": "&lt;/think&gt;", "thinking_start_token":
  "&lt;think&gt;", "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

#### Final answer

```text
Title:
Victoria of Wight moored at Portsmouth terminal

Description:
The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures.

Keywords:
Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink
```

*Readable output:*

<pre class="model-output-readable">
The image shows a large ferry named "VICTORIA OF WIGHT" with "WIGHTLINK" branding, moored at a terminal in Portsmouth at night. The scene is brightly illuminated by dockside lights and interior fixtures, with reflections visible on the water surface. A smaller boat is present in the foreground to the left, and the background includes multi-story buildings associated with the port. The capture date and GPS coordinates provided in the context confirm the location and time, but the metadata should focus on the visual content. I will create a title, description, and keyword list based on these observations.
&lt;/think&gt;
Title:
Victoria of Wight moored at Portsmouth terminal

Description:
The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures.

Keywords:
Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink
</pre>

<details>
<summary>Exact raw output</summary>

```text
The image shows a large ferry named "VICTORIA OF WIGHT" with "WIGHTLINK" branding, moored at a terminal in Portsmouth at night. The scene is brightly illuminated by dockside lights and interior fixtures, with reflections visible on the water surface. A smaller boat is present in the foreground to the left, and the background includes multi-story buildings associated with the port. The capture date and GPS coordinates provided in the context confirm the location and time, but the metadata should focus on the visual content. I will create a title, description, and keyword list based on these observations.
</think>
Title:
Victoria of Wight moored at Portsmouth terminal

Description:
The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at the terminal berth in Portsmouth at night, brightly illuminated by dockside lights and interior fixtures.

Keywords:
Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink
```

</details>

</details>

---

<a id="model-mlx-community-fastvlm-05b-bf16"></a>

### mlx-community/FastVLM-0.5B-bf16

<details>
<summary>Complete evidence: mlx-community/FastVLM-0.5B-bf16</summary>

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* Required labelled fields not detected: title, description,
  keywords
- *Arch supported by installed mlx-vlm:* yes (model_type llava_qwen2 via
  fastvlm)
- *Model load time:* 0.69s
- *Generation time:* 1.62s
- *Total time:* 3.58s
- *Prompt preparation time:* 1.18
- *First-token latency:* 0.237
- *Cleanup time:* 0.0835
- *Prompt tokens:* 339
- *Generation tokens:* 95
- *Total tokens:* 434
- *Prompt throughput (raw):* 1,431 tok/s
- *Generation throughput (raw):* 381 tok/s
- *Peak memory (GB):* 2.1
- *Active memory (GB):* 1.2
- *Cache memory (GB):* 0.03
- *Model-load active memory (GB):* 1.25
- *Post-cleanup active memory (GB):* 0.00238
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1431
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.fastvlm.processing.FastVLMProcessor
- *Tokenizer:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 81ffe929046666c43de53691147b1669ba0f3a4c
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--FastVLM-0.5B-bf16/snapshots/81ffe929046666c43de53691147b1669ba0f3a4c
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
A night-time photograph captures the Wightlink hybrid-energy car and passenger ferry Victoria of Wight moored at the terminal berth in Portsmouth, illuminated by dockside lights and interior fixtures, with a concrete 5-10-word title, a 1-2-sentence factual description combining relevant context with the main visible subject, setting, action, lighting, and distinctive details, 10-18 unique, comma-separated keywords covering relevant context and visible details.
</pre>

</details>

---

<a id="model-mlx-community-internvl35-1b-4bit"></a>

### mlx-community/InternVL3_5-1B-4bit

<details>
<summary>Complete evidence: mlx-community/InternVL3_5-1B-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* Response repeats the same text; Generation was stopped early
  after sustained repeated output; Duplicate keywords: lights, lights on
- *Arch supported by installed mlx-vlm:* yes (model_type internvl)
- *Model load time:* 0.58s
- *Generation time:* 1.51s
- *Total time:* 2.86s
- *Prompt preparation time:* 0.674
- *First-token latency:* 0.261
- *Cleanup time:* 0.0874
- *Prompt tokens:* 2,633
- *Generation tokens:* 250
- *Total tokens:* 2,883
- *Prompt throughput (raw):* 10,087 tok/s
- *Generation throughput (raw):* 427 tok/s
- *Peak memory (GB):* 2.2
- *Active memory (GB):* 1.1
- *Cache memory (GB):* 0.72
- *Model-load active memory (GB):* 1.08
- *Post-cleanup active memory (GB):* 0.00331
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* repetition_abort
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1379
- *Processor:* mlx_vlm.models.internvl.processing_internvl.InternVLProcessor
- *Tokenizer:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* f9d179a8be8ac53e96c6ee5cce8493856d4b8f09
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--InternVL3_5-1B-4bit/snapshots/f9d179a8be8ac53e96c6ee5cce8493856d4b8f09
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
Title: Nighttime mooring of the Victoria of Wight at Portsmouth

Description: The Victoria of Wight, a hybrid-energy ferry, is moored at Portsmouth's dock, illuminated by bright lights and interior fixtures, with water reflections visible in the foreground.

Keywords: Night, Mooring, Portsmouth, Victoria of Wight, Dock, Docking, Ferry, Gangway, Harbor, Vessel, Water Transport, Hybrid Energy, GPS, 50.794167°N, 1.106944°W, Wightlink, Interior Lighting, Seascapes, Transportation, Port, Lights, Mooring Post, Water Reflections, Nighttime, Vessel Mooring, Signage, Lights, Lights on, Lights Off, Lights On, Lights Off Off, Lights On Off, Lights On Off Off, Lights On Off Off Off, Lights On Off Off Off Off, Lights On Off Off Off Off Off, Lights On Off Off Off Off Off Off, Lights On Off Off Off Off Off Off Off, Lights On Off Off Off Off Off Off Off Off, Lights On Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off
</pre>

</details>

---

<a id="model-mlx-community-llm-jp-4-vl-9b-mlx-4bit"></a>

### mlx-community/llm-jp-4-vl-9b-mlx-4bit

<details>
<summary>Complete evidence: mlx-community/llm-jp-4-vl-9b-mlx-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* Unrecognised model control tokens remain visible; Required
  labelled fields not detected: title, description, keywords
- *Arch supported by installed mlx-vlm:* yes (model_type llmjpvl)
- *Model load time:* 0.87s
- *Generation time:* 1.75s
- *Total time:* 3.49s
- *Prompt preparation time:* 0.713
- *First-token latency:* 0.881
- *Cleanup time:* 0.148
- *Prompt tokens:* 2,711
- *Generation tokens:* 19
- *Total tokens:* 2,730
- *Prompt throughput (raw):* 3,077 tok/s
- *Generation throughput (raw):* 103 tok/s
- *Peak memory (GB):* 6.8
- *Active memory (GB):* 5.7
- *Cache memory (GB):* 0.43
- *Model-load active memory (GB):* 5.69
- *Post-cleanup active memory (GB):* 0.0129
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1595
- *Image placeholders:* 1
- *Processor:* transformers_modules._9c056d48b1e611dc586139a5deb927ae363cfe6f.0e62407644efd7c3.processing_llmjpvl.LLMjpVLProcessor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* 9c056d48b1e611dc586139a5deb927ae363cfe6f
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--llm-jp-4-vl-9b-mlx-4bit/snapshots/9c056d48b1e611dc586139a5deb927ae363cfe6f
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|return\|>

*Readable output:*

<pre class="model-output-readable">
&lt;|channel|&gt; analysis&lt;|message|&gt; The image shows a large white ship docked at a night time port.
</pre>

<details>
<summary>Exact raw output</summary>

```text
<|channel|> analysis<|message|> The image shows a large white ship docked at a night time port.
```

</details>

</details>

---

<a id="model-mlx-community-minicpm-o-45-4bit"></a>

### mlx-community/MiniCPM-o-4_5-4bit

<details>
<summary>Complete evidence: mlx-community/MiniCPM-o-4_5-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* Response appears cut off at the token limit; Internal
  reasoning block appears incomplete
- *Arch supported by installed mlx-vlm:* yes (model_type minicpmo)
- *Model load time:* 1.12s
- *Generation time:* 10.75s
- *Total time:* 12.54s
- *Prompt preparation time:* 0.543
- *First-token latency:* 0.202
- *Cleanup time:* 0.106
- *Prompt tokens:* 392
- *Generation tokens:* 1,000
- *Total tokens:* 1,392
- *Prompt throughput (raw):* 1,944 tok/s
- *Generation throughput (raw):* 99.7 tok/s
- *Peak memory (GB):* 7.0
- *Active memory (GB):* 6.1
- *Cache memory (GB):* 0.23
- *Model-load active memory (GB):* 6.15
- *Post-cleanup active memory (GB):* 0.0049
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* max_tokens
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1372
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.minicpmo.processing_minicpmo.MiniCPMOProcessor
- *Tokenizer:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 592c09d85e7bffbc8f8e45a417aa8e9a96119814
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--MiniCPM-o-4_5-4bit/snapshots/592c09d85e7bffbc8f8e45a417aa8e9a96119814
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.6, "top_k": 20, "top_p": 0.95}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
&lt;think&gt;
User is asking to create British-English catalogue metadata from an image and some context. The goal is to follow a specific format with a title, description, and keywords.

First, I need to look at the image. It shows a large ferry, the Victoria of Wight, docked at night. The ferry is illuminated, with lights on both the vessel and the dock. There's a reflection in the water. The setting is a port, likely Portsmouth, as per the context. The ferry is moored, and there are structures around it, like gangways or terminal buildings.

Now, the context provides capture date/time (2026-11-28 18:06:38 UTC+01:00) and GPS coordinates (50.794167°N, 1.106944°W). The descriptive hint mentions it's the Wightlink hybrid-energy ferry moored at Portsmouth at night, illuminated.

For the title, it should be concise, 5-10 words. Maybe something like "Victoria of Wight Ferry Moored at Night in Portsmouth."

The description should be factual, combining context and visible details. The ferry is the main subject, docked at night, illuminated, with water reflections. Mention the Wightlink, hybrid-energy, but only if visible or implied. Since the context says it's hybrid-energy, but does the image show that? The image might not explicitly state it, but the context is authoritative, so I can include it if it's part of the supplied context. Wait, the instructions say: "Treat any capture date/time and GPS as authoritative facts, but do not claim they are visible." So I shouldn't say "as seen in the image" for those, but other details like the ferry's name and appearance should be based on visible evidence.

Looking at the image: the ferry is clearly the Victoria of Wight, as written on its side. It's docked, night scene, lights on, water reflection. So the description should state that the Victoria of Wight is moored at the terminal, illuminated at night, with reflections.

Keywords should be 10-18 unique, comma-separated. From the hints and image: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections.

Wait, the keyword hints include those. Also, "Wightlink" is mentioned in the context and might be visible? The ferry name is Victoria of Wight, and Wightlink is the operator. The context says "Wightlink hybrid-energy car and passenger ferry", so maybe include Wightlink as a keyword if it's relevant. But does the image show Wightlink? The side of the ferry has "WIGHTLINK" written, so yes. So that's visible.

Also, "hybrid-energy" is in the context, but is it visible? Probably not, but since the context is authoritative, maybe include it as a keyword if it's part of the supplied context. Wait, the instruction says: "descriptive hints may be incomplete or wrong; retain details supported by the image, correct conflicts, and add important visible details. Omit uncertain details." So if the hybrid-energy is part of the context, but not visible, maybe not include it as a keyword unless the image supports it. But the context says it's hybrid-energy, and the descriptive hint mentions it. However, the user's instruction is to use image evidence when hints conflict. Since the image might not show the hybrid aspect, perhaps omit that unless visible. But the ferry's name and operator are visible.

So compiling:

Title: Victoria of Wight Ferry Moored at Night in Portsmouth

Description: The Wightlink ferry Victoria of Wight is docked at Portsmouth's terminal at night, brightly lit with reflections shimmering on the water's surface.

Keywords: Ferry, Dock, Mooring, Night, Portsmouth, Victoria of Wight, Water Reflections, Harbor, Docking, Ship, Wightlink, Illuminated, Terminal, Nighttime, Seascape, Transportation, Vessel, Gangway

Wait, let me count: that's 17, which is within 10-18. Also, check for uniqueness. All seem distinct based on the image and context.

Make sure not to include anything not visible or not in context. For example, "hybrid-energy" isn't visible, so omit unless the image has a sign or something. Since the context says it's hybrid-energy, but the instruction says to rely on image evidence when hints conflict, and since it's not visible, I should omit it from keywords unless the image shows it. The image might
</pre>

<details>
<summary>Exact raw output</summary>

```text
<think>
User is asking to create British-English catalogue metadata from an image and some context. The goal is to follow a specific format with a title, description, and keywords.

First, I need to look at the image. It shows a large ferry, the Victoria of Wight, docked at night. The ferry is illuminated, with lights on both the vessel and the dock. There's a reflection in the water. The setting is a port, likely Portsmouth, as per the context. The ferry is moored, and there are structures around it, like gangways or terminal buildings.

Now, the context provides capture date/time (2026-11-28 18:06:38 UTC+01:00) and GPS coordinates (50.794167°N, 1.106944°W). The descriptive hint mentions it's the Wightlink hybrid-energy ferry moored at Portsmouth at night, illuminated.

For the title, it should be concise, 5-10 words. Maybe something like "Victoria of Wight Ferry Moored at Night in Portsmouth."

The description should be factual, combining context and visible details. The ferry is the main subject, docked at night, illuminated, with water reflections. Mention the Wightlink, hybrid-energy, but only if visible or implied. Since the context says it's hybrid-energy, but does the image show that? The image might not explicitly state it, but the context is authoritative, so I can include it if it's part of the supplied context. Wait, the instructions say: "Treat any capture date/time and GPS as authoritative facts, but do not claim they are visible." So I shouldn't say "as seen in the image" for those, but other details like the ferry's name and appearance should be based on visible evidence.

Looking at the image: the ferry is clearly the Victoria of Wight, as written on its side. It's docked, night scene, lights on, water reflection. So the description should state that the Victoria of Wight is moored at the terminal, illuminated at night, with reflections.

Keywords should be 10-18 unique, comma-separated. From the hints and image: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections.

Wait, the keyword hints include those. Also, "Wightlink" is mentioned in the context and might be visible? The ferry name is Victoria of Wight, and Wightlink is the operator. The context says "Wightlink hybrid-energy car and passenger ferry", so maybe include Wightlink as a keyword if it's relevant. But does the image show Wightlink? The side of the ferry has "WIGHTLINK" written, so yes. So that's visible.

Also, "hybrid-energy" is in the context, but is it visible? Probably not, but since the context is authoritative, maybe include it as a keyword if it's part of the supplied context. Wait, the instruction says: "descriptive hints may be incomplete or wrong; retain details supported by the image, correct conflicts, and add important visible details. Omit uncertain details." So if the hybrid-energy is part of the context, but not visible, maybe not include it as a keyword unless the image supports it. But the context says it's hybrid-energy, and the descriptive hint mentions it. However, the user's instruction is to use image evidence when hints conflict. Since the image might not show the hybrid aspect, perhaps omit that unless visible. But the ferry's name and operator are visible.

So compiling:

Title: Victoria of Wight Ferry Moored at Night in Portsmouth

Description: The Wightlink ferry Victoria of Wight is docked at Portsmouth's terminal at night, brightly lit with reflections shimmering on the water's surface.

Keywords: Ferry, Dock, Mooring, Night, Portsmouth, Victoria of Wight, Water Reflections, Harbor, Docking, Ship, Wightlink, Illuminated, Terminal, Nighttime, Seascape, Transportation, Vessel, Gangway

Wait, let me count: that's 17, which is within 10-18. Also, check for uniqueness. All seem distinct based on the image and context.

Make sure not to include anything not visible or not in context. For example, "hybrid-energy" isn't visible, so omit unless the image has a sign or something. Since the context says it's hybrid-energy, but the instruction says to rely on image evidence when hints conflict, and since it's not visible, I should omit it from keywords unless the image shows it. The image might
```

</details>

</details>

---

<a id="model-mlx-community-molmopoint-8b-4bit"></a>

### mlx-community/MolmoPoint-8B-4bit

<details>
<summary>Complete evidence: mlx-community/MolmoPoint-8B-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* Required labelled fields not detected: title, description,
  keywords
- *Arch supported by installed mlx-vlm:* yes (model_type molmo_point)
- *Model load time:* 1.38s
- *Generation time:* 6.10s
- *Total time:* 8.40s
- *Prompt preparation time:* 0.801
- *First-token latency:* 2.38
- *Cleanup time:* 0.103
- *Prompt tokens:* 3,131
- *Generation tokens:* 87
- *Total tokens:* 3,218
- *Prompt throughput (raw):* 1,313 tok/s
- *Generation throughput (raw):* 30.0 tok/s
- *Peak memory (GB):* 13
- *Active memory (GB):* 8.6
- *Cache memory (GB):* 3.9
- *Model-load active memory (GB):* 7.23
- *Post-cleanup active memory (GB):* 0.00662
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1374
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.molmo_point.processing_molmo_point.MolmoPointProcessor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* 9bab196f867ceedecdb1eab071395bfedcd62538
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--MolmoPoint-8B-4bit/snapshots/9bab196f867ceedecdb1eab071395bfedcd62538
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
Victoria of Wight Ferry at Portsmouth Night Berth

The Wightlink hybrid-energy ferry Victoria of Wight is docked at Portsmouth's nighttime terminal, its name clearly visible on the hull. The vessel is brightly lit against the dark sky, with reflections shimmering on the water's surface.

Boat, Dock, Ferry, Harbor, Night, Portsmouth, Ship, Victoria of Wight, Water Reflections, Wightlink
</pre>

</details>

---

<a id="model-mlx-community-muse-glimmer-30b-optiq-4bit"></a>

### mlx-community/Muse-Glimmer-30B-OptiQ-4bit

<details>
<summary>Complete evidence: mlx-community/Muse-Glimmer-30B-OptiQ-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* Unrecognised model control tokens remain visible; Required
  labelled fields not detected: title, description; Response appears cut off
  at the token limit; Conversation-role control tokens remain visible
- *Arch supported by installed mlx-vlm:* yes (model_type muse_glimmer)
- *Model load time:* 2.70s
- *Generation time:* 48.78s
- *Total time:* 52.32s
- *Prompt preparation time:* 0.703
- *First-token latency:* 7.64
- *Cleanup time:* 0.121
- *Prompt tokens:* 4,433
- *Generation tokens:* 1,000
- *Total tokens:* 5,433
- *Prompt throughput (raw):* 580 tok/s
- *Generation throughput (raw):* 24.7 tok/s
- *Peak memory (GB):* 25
- *Active memory (GB):* 24
- *Cache memory (GB):* 0.23
- *Model-load active memory (GB):* 23.9
- *Post-cleanup active memory (GB):* 0.00703
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* max_tokens
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1574
- *Processor:* mlx_vlm.models.muse_glimmer.processing_muse_glimmer.MuseGlimmerProcessor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* 865ee8de65799cc4ee406587e4b607063708f358
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--Muse-Glimmer-30B-OptiQ-4bit/snapshots/865ee8de65799cc4ee406587e4b607063708f358
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 1.0, "top_k": 64, "top_p": 0.95}
- *EOS token:* <\|end_of_text\|>

*Readable output:*

<pre class="model-output-readable">
 to=self&lt;|message|&gt;Create British-English catalogue metadata from the image and supplied context.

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

Need British English.

Title: 5-10 words. Concrete. Maybe "Victoria of Wight Ferry Moored at Portsmouth at Night". That's 8 words? Victoria(1) of(2) Wight(3) Ferry(4) Moored(5) at(6) Portsmouth(7) at(8) Night(9). OK.

Description: 1-2 sentences factual description combining relevant context with main visible subject, setting, action, lighting, distinctive details.

We have capture date/time: 2026-11-28 18:06:38 UTC+01:00. GPS: 50.794167°N, 1.106944°W. Should not claim they are visible. So we can say captured on... or mention? Probably incorporate date/time as authoritative fact. "The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored..." The hint says hybrid-energy car and passenger ferry. Image shows WIGHTLINK logo, VICTORIA OF WIGHT PORTSMOUTH. Yes. Moored at terminal berth in Portsmouth at night, brightly illuminated. Visible details: dockside lights, interior fixtures lit, gangway (?) there is a gangway structure, mooring posts, water reflections, another vessel WD 47 on left, building on right, street lamp. Also "HYBRID ENERGY" visible on hull. Distinctive details: illuminated windows, lifeboat on deck, tall mast.

We must prefer image evidence when hint conflicts. Hint says brightly illuminated by dockside lights and interior fixtures. True.

Make description 1-2 sentences.

Maybe: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at a Portsmouth terminal berth at night on 28 November 2026, its white superstructure and illuminated passenger decks lit by dockside lighting and interior lights with reflections on the water. The ferry is alongside a pier with mooring posts and a passenger gangway, with a smaller vessel moored nearby and waterfront buildings in the background.

That's two sentences. Could include GPS? Might be too much. Could mention location coordinates? Probably not necessary but could be part of description? The instruction: combining relevant context with main visible subject, setting, action, lighting, and distinctive details. Relevant context includes capture date/time and GPS. Maybe include date. GPS maybe not needed in description but can be implied by Portsmouth. Might be okay to omit GPS from description, but it's authoritative fact. Might be okay to just use date. Might include location. Probably safe to mention captured at Portsmouth, which matches GPS.

Better to keep one sentence? 1-2 sentences.

Keywords: 10-18 unique comma-separated keywords covering relevant context and visible details.

Keyword hints list: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink

We need 10-18 unique. Use some. Also add hybrid ferry? maybe Hybrid energy. Add illuminated windows? Add dockside lights? Add water reflections etc.

Let's create keywords: Wightlink, Victoria of Wight, ferry, Portsmouth, dock, mooring, night, nightscape, harbour, vessel, ship, water reflections, gangway, mooring posts, hybrid ferry

That's 14. Ensure comma
</pre>

<details>
<summary>Exact raw output</summary>

```text
 to=self<|message|>Create British-English catalogue metadata from the image and supplied context.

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

Need British English.

Title: 5-10 words. Concrete. Maybe "Victoria of Wight Ferry Moored at Portsmouth at Night". That's 8 words? Victoria(1) of(2) Wight(3) Ferry(4) Moored(5) at(6) Portsmouth(7) at(8) Night(9). OK.

Description: 1-2 sentences factual description combining relevant context with main visible subject, setting, action, lighting, distinctive details.

We have capture date/time: 2026-11-28 18:06:38 UTC+01:00. GPS: 50.794167°N, 1.106944°W. Should not claim they are visible. So we can say captured on... or mention? Probably incorporate date/time as authoritative fact. "The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored..." The hint says hybrid-energy car and passenger ferry. Image shows WIGHTLINK logo, VICTORIA OF WIGHT PORTSMOUTH. Yes. Moored at terminal berth in Portsmouth at night, brightly illuminated. Visible details: dockside lights, interior fixtures lit, gangway (?) there is a gangway structure, mooring posts, water reflections, another vessel WD 47 on left, building on right, street lamp. Also "HYBRID ENERGY" visible on hull. Distinctive details: illuminated windows, lifeboat on deck, tall mast.

We must prefer image evidence when hint conflicts. Hint says brightly illuminated by dockside lights and interior fixtures. True.

Make description 1-2 sentences.

Maybe: The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored at a Portsmouth terminal berth at night on 28 November 2026, its white superstructure and illuminated passenger decks lit by dockside lighting and interior lights with reflections on the water. The ferry is alongside a pier with mooring posts and a passenger gangway, with a smaller vessel moored nearby and waterfront buildings in the background.

That's two sentences. Could include GPS? Might be too much. Could mention location coordinates? Probably not necessary but could be part of description? The instruction: combining relevant context with main visible subject, setting, action, lighting, and distinctive details. Relevant context includes capture date/time and GPS. Maybe include date. GPS maybe not needed in description but can be implied by Portsmouth. Might be okay to omit GPS from description, but it's authoritative fact. Might be okay to just use date. Might include location. Probably safe to mention captured at Portsmouth, which matches GPS.

Better to keep one sentence? 1-2 sentences.

Keywords: 10-18 unique comma-separated keywords covering relevant context and visible details.

Keyword hints list: Boat, Dock, Docking, Ferry, Gangway, Harbor, Mooring, Mooring Post, Night, Nightscape, Port, Portsmouth, Seascape, Ship, Transportation, Vessel, Victoria of Wight, Water Reflections, Water Transport, Wightlink

We need 10-18 unique. Use some. Also add hybrid ferry? maybe Hybrid energy. Add illuminated windows? Add dockside lights? Add water reflections etc.

Let's create keywords: Wightlink, Victoria of Wight, ferry, Portsmouth, dock, mooring, night, nightscape, harbour, vessel, ship, water reflections, gangway, mooring posts, hybrid ferry

That's 14. Ensure comma
```

</details>

</details>

---

<a id="model-mlx-community-nanollava-15-4bit"></a>

### mlx-community/nanoLLaVA-1.5-4bit

<details>
<summary>Complete evidence: mlx-community/nanoLLaVA-1.5-4bit</summary>

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* none
- *Observations:* Required labelled fields not detected: title, description,
  keywords
- *Arch supported by installed mlx-vlm:* yes (model_type llava-qwen2 via
  llava_bunny)
- *Model load time:* 0.51s
- *Generation time:* 0.71s
- *Total time:* 1.95s
- *Prompt preparation time:* 0.626
- *First-token latency:* 0.0804
- *Cleanup time:* 0.102
- *Prompt tokens:* 335
- *Generation tokens:* 8
- *Total tokens:* 343
- *Prompt throughput (raw):* 4,166 tok/s
- *Generation throughput (raw):* 506 tok/s
- *Peak memory (GB):* 1.8
- *Active memory (GB):* 0.61
- *Cache memory (GB):* 0.29
- *Model-load active memory (GB):* 0.612
- *Post-cleanup active memory (GB):* 0.0135
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* completed
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1422
- *Image placeholders:* 1
- *Processor:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Tokenizer:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* 5240204744963d72823e5de933c528c4aa82dfca
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--nanoLLaVA-1.5-4bit/snapshots/5240204744963d72823e5de933c528c4aa82dfca
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|im_end\|>

*Readable output:*

<pre class="model-output-readable">
"Viking Maritime Nighttime"
</pre>

</details>

---

<a id="model-mlx-community-smolvlm2-22b-instruct-mlx"></a>

### mlx-community/SmolVLM2-2.2B-Instruct-mlx

<details>
<summary>Complete evidence: mlx-community/SmolVLM2-2.2B-Instruct-mlx</summary>

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* Response repeats the same text; Generation was stopped early
  after sustained repeated output; Duplicate keywords: ferry, dock, ship,
  harbor, mooring, mooring post, harbor scene, nighttime, water reflection,
  water transport, transportation, vessel
- *Arch supported by installed mlx-vlm:* yes (model_type smolvlm)
- *Model load time:* 0.69s
- *Generation time:* 2.92s
- *Total time:* 4.61s
- *Prompt preparation time:* 0.888
- *First-token latency:* 0.396
- *Cleanup time:* 0.0989
- *Prompt tokens:* 1,433
- *Generation tokens:* 200
- *Total tokens:* 1,633
- *Prompt throughput (raw):* 3,620 tok/s
- *Generation throughput (raw):* 117 tok/s
- *Peak memory (GB):* 5.6
- *Active memory (GB):* 4.5
- *Cache memory (GB):* 0.72
- *Model-load active memory (GB):* 4.5
- *Post-cleanup active memory (GB):* 0.0102
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* repetition_abort
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1368
- *Image placeholders:* 1
- *Processor:* mlx_vlm.models.smolvlm.processing_smolvlm.SmolVLMProcessor
- *Tokenizer:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Requested model revision:* not requested
- *Resolved model revision:* 844516024a1c4400d34489b89ee067d794e432ed
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--mlx-community--SmolVLM2-2.2B-Instruct-mlx/snapshots/844516024a1c4400d34489b89ee067d794e432ed
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <end_of_utterance>

*Readable output:*

<pre class="model-output-readable">
 Title: Wightlink Victoria of Wight
Description: A large ferry is docked at night in Portsmouth.
Keywords: Wightlink, Victoria of Wight, ferry, dock, night, water, ship, harbor, mooring, mooring post, harbor scene, nighttime, water reflection, water transport, ship, transportation, vessel, ferry, harbor, dock, mooring, mooring post, harbor scene, nighttime, water reflection, water transport, ship, transportation, vessel, ferry, harbor, dock, mooring, mooring post, harbor scene, nighttime, water reflection, water transport, ship, transportation, vessel, ferry, harbor, dock, mooring, mooring post, harbor scene, nighttime, water reflection, water transport, ship, transportation, vessel, ferry, harbor, dock, mooring, mooring post, harbor scene, nighttime, water reflection, water transport, ship, transportation, vessel, ferry, harbor, dock, mooring,
</pre>

</details>

---

<a id="model-thinkingmachines-inkling-2-mini"></a>

### thinkingmachines/Inkling-2-Mini

<details>
<summary>Complete evidence: thinkingmachines/Inkling-2-Mini</summary>

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* Unrecognised model control tokens remain visible; Required
  labelled fields not detected: title, description, keywords; Response appears
  cut off at the token limit; Conversation-role control tokens remain visible
- *Arch supported by installed mlx-vlm:* yes (model_type inkling2_loop via
  inkling2)
- *Model load time:* 2.76s
- *Generation time:* 114.76s
- *Total time:* 118.82s
- *Prompt preparation time:* 1.16
- *First-token latency:* 82.2
- *Cleanup time:* 0.123
- *Prompt tokens:* 35,605
- *Generation tokens:* 1,000
- *Total tokens:* 36,605
- *Prompt throughput (raw):* 433 tok/s
- *Generation throughput (raw):* 31.8 tok/s
- *Peak memory (GB):* 35
- *Active memory (GB):* 21
- *Cache memory (GB):* 2.1
- *Model-load active memory (GB):* 19.5
- *Post-cleanup active memory (GB):* 0.0166
- *Post-cleanup cache memory (GB):* 0.0
- *Stop reason:* max_tokens
- *Requested maximum tokens:* 1000
- *Rendered prompt characters:* 1502
- *Processor:* mlx_vlm.models.inkling2.processing_inkling2.Inkling2Processor
- *Tokenizer:* mlx_vlm.models.inkling2.processing_inkling2._Inkling2Tokenizer
- *Requested model revision:* not requested
- *Resolved model revision:* c9d028302cd0f035fdf8e7e91f089a4ce94d2195
- *Resolved snapshot path:* ~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195
- *Generation settings:* {"max_tokens": 1000, "prefill_step_size": 2048,
  "seed": 0, "temperature": 1.0, "top_k": 0, "top_p": 1.0}
- *EOS token:* <\|content_model_end_sampling\|>

*Readable output:*

<pre class="model-output-readable">
&lt;|message_model|&gt;&lt;|content_thinking|&gt;The user wants British-English catalogue metadata from the image and context. Need produce exact three sections.

Need analyze image content carefully. Image shows large modern passenger/car ferry moored alongside dock at night. Night port, illuminated. Visible text on hull: "VIC... ?" Actually image includes mirrored/duplicated? Let's inspect visually.

Image: night scene, large ferry docked, with white/grey hull, multiple decks with lit windows/balconies, orange/wood slatted superstructure, glass accommodation. On right side hull text "VICTORIA OF WIGHT" and "PORTSMOUTH". Dock/pier with mooring posts, gangways/jet-ski? There is a small boat lower-left with yellow fenders, left edge. Water with reflections. Helicopter? top left? Let's focus.

The image appears to have a mirror effect / glass reflection overlay with a vertical pole on right, maybe shot through a glass façade. There is bright lamp glare upper right. Text may be mirrored/doubled. But authoritative context says Victoria of Wight moored at terminal berth in Portsmouth at night. Keyword hints include British keywords. Need generate metadata.

Need title 5-10 words concrete British English. Something like "Victoria of Wight ferry moored at Portsmouth terminal at night". Count: Victoria(1) of2 Wight3 ferry4 moored5 at6 Portsmouth7 terminal8 at9 night10. Good.

Description 1-2 sentences factual. Combine context with main visible subject, setting, action, lighting, distinctive details. Need not claim capture date/time or GPS visible. Could say: "The Wightlink hybrid-energy passenger ferry Victoria of Wight is moored alongside the Portsmouth terminal berth at night, lit by warm cabin and dockside lights, with illuminated decks, slatted superstructure and bright reflections on the rippled water." Need maybe mention " hybrid-energy" from context (hint says hybrid-energy) supported by description hint and context? The authoritative context only gives date/time/GPS, descriptive hint says hybrid-energy. It is acceptable to use context? User says supplied context and image; descriptive hints may be incomplete/wrong. Description hint: "The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored..." That's a hint, not authoritative? It says Treat any capture date/time and GPS as authoritative facts, but do not claim they are visible. Descriptive hints may be incomplete or wrong: retain details supported by image, correct conflicts, and add important visible details. So "hybrid-energy car and passenger ferry" comes from hint; image supports ferry/car? It shows ferry with car deck? We can retain as context but maybe avoid overclaim? Since description hint is supplied context and likely true (Wightlink Victoria of Wight). We can say "passenger ferry" rather than hybrid-energy car if uncertain, but hint explicitly says it. Image shows car/passenger? There is text on hull maybe "Deck 1" etc, large hull, class? It is a ro-pax ferry. Use "Wightlink passenger ferry" safe. Could include hybrid-energy as context? Better not claim hybrid if image doesn't show. But user likely expects metadata from hint. The context only lists date/GPS; hints list description/keywords. Need create British-English catalogue metadata; can use hints.retain details supported by image. "hybrid-energy" not visible; omit or say "Wightlink" maybe visible via name? "Wightlink" is in hint not image? There is text Wightlink on hull? Actually image large hull characters appear mirrored/reversed? I see on hull center maybe "WIGHT LINK" large letters? Looking at image, along grey hull there are large dark capitals "WIGHT LINK" but reversed/mirrored? Let's parse: left-center hull has orange-ish wall with vertical slits; behind/under it large black letters maybe "WIGTLINK"? On right glass/mirror there is "VICTORIA OF WIGHT" and "PORTSMOUTH" clear but right side perhaps mirrored reflection. It likely shows both names: on hull "VICTORIA OF WIGHT" and "PORTSMOUTH". The left side of ship hull has big letters "WIGHT LINK" maybe. So Wightlink supported.

Need keywords 10-18 unique comma-separated. Must cover context
</pre>

<details>
<summary>Exact raw output</summary>

```text
<|message_model|><|content_thinking|>The user wants British-English catalogue metadata from the image and context. Need produce exact three sections.

Need analyze image content carefully. Image shows large modern passenger/car ferry moored alongside dock at night. Night port, illuminated. Visible text on hull: "VIC... ?" Actually image includes mirrored/duplicated? Let's inspect visually.

Image: night scene, large ferry docked, with white/grey hull, multiple decks with lit windows/balconies, orange/wood slatted superstructure, glass accommodation. On right side hull text "VICTORIA OF WIGHT" and "PORTSMOUTH". Dock/pier with mooring posts, gangways/jet-ski? There is a small boat lower-left with yellow fenders, left edge. Water with reflections. Helicopter? top left? Let's focus.

The image appears to have a mirror effect / glass reflection overlay with a vertical pole on right, maybe shot through a glass façade. There is bright lamp glare upper right. Text may be mirrored/doubled. But authoritative context says Victoria of Wight moored at terminal berth in Portsmouth at night. Keyword hints include British keywords. Need generate metadata.

Need title 5-10 words concrete British English. Something like "Victoria of Wight ferry moored at Portsmouth terminal at night". Count: Victoria(1) of2 Wight3 ferry4 moored5 at6 Portsmouth7 terminal8 at9 night10. Good.

Description 1-2 sentences factual. Combine context with main visible subject, setting, action, lighting, distinctive details. Need not claim capture date/time or GPS visible. Could say: "The Wightlink hybrid-energy passenger ferry Victoria of Wight is moored alongside the Portsmouth terminal berth at night, lit by warm cabin and dockside lights, with illuminated decks, slatted superstructure and bright reflections on the rippled water." Need maybe mention " hybrid-energy" from context (hint says hybrid-energy) supported by description hint and context? The authoritative context only gives date/time/GPS, descriptive hint says hybrid-energy. It is acceptable to use context? User says supplied context and image; descriptive hints may be incomplete/wrong. Description hint: "The Wightlink hybrid-energy car and passenger ferry Victoria of Wight is moored..." That's a hint, not authoritative? It says Treat any capture date/time and GPS as authoritative facts, but do not claim they are visible. Descriptive hints may be incomplete or wrong: retain details supported by image, correct conflicts, and add important visible details. So "hybrid-energy car and passenger ferry" comes from hint; image supports ferry/car? It shows ferry with car deck? We can retain as context but maybe avoid overclaim? Since description hint is supplied context and likely true (Wightlink Victoria of Wight). We can say "passenger ferry" rather than hybrid-energy car if uncertain, but hint explicitly says it. Image shows car/passenger? There is text on hull maybe "Deck 1" etc, large hull, class? It is a ro-pax ferry. Use "Wightlink passenger ferry" safe. Could include hybrid-energy as context? Better not claim hybrid if image doesn't show. But user likely expects metadata from hint. The context only lists date/GPS; hints list description/keywords. Need create British-English catalogue metadata; can use hints.retain details supported by image. "hybrid-energy" not visible; omit or say "Wightlink" maybe visible via name? "Wightlink" is in hint not image? There is text Wightlink on hull? Actually image large hull characters appear mirrored/reversed? I see on hull center maybe "WIGHT LINK" large letters? Looking at image, along grey hull there are large dark capitals "WIGHT LINK" but reversed/mirrored? Let's parse: left-center hull has orange-ish wall with vertical slits; behind/under it large black letters maybe "WIGTLINK"? On right glass/mirror there is "VICTORIA OF WIGHT" and "PORTSMOUTH" clear but right side perhaps mirrored reflection. It likely shows both names: on hull "VICTORIA OF WIGHT" and "PORTSMOUTH". The left side of ship hull has big letters "WIGHT LINK" maybe. So Wightlink supported.

Need keywords 10-18 unique comma-separated. Must cover context
```

</details>

</details>

---
