# Diagnostics

<!-- markdownlint-disable MD004 MD037 -->

This run records model responses to one shared image and prompt (evaluation
lane: assisted). Mechanical checks are not factual-accuracy judgments; inspect
the image, prompt and final answers before choosing a model. Results do not
establish fitness for other tasks.

## Run Summary

- *Evaluation lane:* assisted
- *Prompt hints:* the image's description and keyword hints were included in
  the prompt, so field content may be copied from them rather than seen
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Input image:* JPEG, 9,984 x 6,656 pixels (66.5 MP), 38.9 MB
- *Human accuracy notes:* 0 of 42 outputs reviewed by a person for this exact
  image, model revision and output (accuracy_notes.yaml); the others are
  unreviewed; 1 note for other images or models

Outcome counts

| Outcome             | Count |
|---------------------|-------|
| Attempted           | 42    |
| Conclusive outcomes | 42    |
| Completed           | 42    |
| Crashed             | 0     |
| Indeterminate       | 0     |

Maintainer status counts

| Maintainer status              | Count |
|--------------------------------|-------|
| none                           | 36    |
| observation needs reproduction | 6     |

Mechanical-check counts

| Mechanical checks    | Count |
|----------------------|-------|
| major concerns       | 9     |
| no concerns detected | 28    |
| concerns detected    | 5     |

Observation counts

| Observation                                                  | Count |
|--------------------------------------------------------------|-------|
| Response repeats the same text                               | 3     |
| Generation was stopped early after sustained repeated output | 2     |
| Unrecognised model control tokens remain visible             | 3     |
| Required labelled fields not detected                        | 6     |
| Response appears cut off at the token limit                  | 2     |
| Conversation-role control tokens remain visible              | 2     |
| Repeated keyword entries                                     | 5     |
| Output repeats the prompt's own hint text                    | 5     |

## Triage

| Model                                                                                                           | Execution | Mechanical checks | Maintainer status              | Observations                                                                                                          |
|-----------------------------------------------------------------------------------------------------------------|-----------|-------------------|--------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| [mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit](#diagnostic-mlx-community-ernie-45-vl-28b-a3b-thinking-4bit) | completed | major concerns    | observation needs reproduction | repeated text; stopped early: repeating; duplicate keywords                                                           |
| [mlx-community/InternVL3_5-1B-4bit](#diagnostic-mlx-community-internvl35-1b-4bit)                               | completed | major concerns    | observation needs reproduction | repeated text; stopped early: repeating; duplicate keywords                                                           |
| [sahilchachra/LensVLM-9B-MXFP4](#diagnostic-sahilchachra-lensvlm-9b-mxfp4)                                      | completed | major concerns    | observation needs reproduction | repeated text; duplicate keywords; prompt hint repeated                                                               |
| [mlx-community/llm-jp-4-vl-9b-mlx-4bit](#diagnostic-mlx-community-llm-jp-4-vl-9b-mlx-4bit)                      | completed | major concerns    | observation needs reproduction | control tokens visible; labelled fields not detected                                                                  |
| [mlx-community/Muse-Glimmer-30B-OptiQ-4bit](#diagnostic-mlx-community-muse-glimmer-30b-optiq-4bit)              | completed | major concerns    | observation needs reproduction | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible; duplicate keywords |
| [thinkingmachines/Inkling-2-Mini](#diagnostic-thinkingmachines-inkling-2-mini)                                  | completed | major concerns    | observation needs reproduction | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible                     |

## Crashes requiring action

None.

## Completed Runs with Observations

<a id="diagnostic-mlx-community-ernie-45-vl-28b-a3b-thinking-4bit"></a>

<details>
<summary>mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit — major concerns — repeated text; stopped early: repeating; duplicate keywords</summary>

### mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit

#### Execution and provenance

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* repeated_output, repetition_abort, duplicate_keywords
- *Arch supported by installed mlx-vlm:* yes (model_type ernie4_5_moe_vl)
- *Family README in installed mlx-vlm:* mlx_vlm/models/ernie4_5_moe_vl/README.md
  (read before filing)
- *Repeated fragment:* keyword: "uktown"
- *Declared generation wrappers in output:* ["&lt;/think&gt;"]
- *Thinking trace markers:* ["&lt;think&gt;", "&lt;/think&gt;"]
- *Title word count:* 6
- *Keyword count:* 41
- *Keywords taken verbatim from the prompt's keyword hints:* 7
- *Percent of words in four-word runs copied from the description hint:* 28
- *Text compared with the description hint:* description
- *Duplicate keywords:* ["uktown", "uktown centre", "uk street", "uk town",
  "uk town centre"]
- *Resolved model revision:* 846ea5576854468f25af3767d769b0805b1b08b6
- *Processor class:* mlx_vlm.models.ernie4_5_moe_vl.processing_ernie4_5_moe_vl.Ernie4_5_VLProcessor
- *Tokenizer class:* mlx_vlm.models.ernie4_5_moe_vl.processing_ernie4_5_moe_vl.Ernie4_5_VLTokenizer
- *Image processor class:* mlx_vlm.models.ernie4_5_moe_vl.processing_ernie4_5_moe_vl.ImageProcessor
- *Image processor settings:* size=[224, 224], min_pixels=3136,
  max_pixels=1003520, patch_size=14, merge_size=2, temporal_patch_size=2
  (processor_config.json image_processor)
- *Stop reason:* repetition_abort
- *Time to first token (s; measured: input preparation, prefill, first decode step):* 1.899
- *Peak memory at first token (GB):* 18.787
- *Tail generated tokens (id: text):* 11498: ' UK', 14901: ' street', 93938:
  ',', 11498: ' UK', 8472: ' town', 93938: ',', 11498: ' UK', 8472: ' town',
  16912: ' centre', 93938: ','
- *Checkpoint-declared sampling (generation_config.json):* temperature 0.6;
  top_p 0.95; repetition_penalty 1.0
- *Sampling settings source:* temperature: generation_config; top_p:
  generation_config; top_k: default; min_p: default; repetition_penalty:
  default
- *generation_config.json settings not applied (by mlx-vlm or the harness):* {"frequency_penalty":
  0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
- *EOS ids declared, by file:* {"config.json": 2, "generation_config.json": 2}
- *Chat template found in (the first is the one the processor uses):* chat_template.jinja
- *Post-cleanup active memory (GB):* 0.002
- *Post-cleanup cache memory (GB):* 0.0
- *Prompt tokens:* 1632
- *Prompt composition:* 1,632 = 385 text/template + 1,247 image tokens (76%;
  exact, counted by token id in the prepared input)
- *Checkpoint weights (GB):* 17.44
- *Parameter count:* 28.00B total, 3.00B active (name-estimate)
- *Quantization:* 4-bit, group 64, affine (config.json)
- *Declared context length:* 131,072 (config.json max_position_embeddings)
- *Load active memory vs checkpoint:* 1.00x (17.45 GB vs 17.44 GB on disk)
- *Loaded weights in memory (mx.get_array_buffer_size):* 17.45 GB; other
  load-time allocations 0.00 GB
- *Generation tokens:* 475
- *Configured EOS token ID:* 2
- *Configured EOS token:* &lt;/s&gt;
- *Configured thinking start token:* &lt;think&gt;
- *Configured thinking end token:* &lt;/think&gt;
- *Configured thinking budget:* 800
- *Auto thinking budget:* applied (800 tokens; prompt pre-opened
  &lt;think&gt;)
- *Model reproduction flags:* --model
  mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit --max-tokens 1000
  --temperature 0.6 --revision 846ea5576854468f25af3767d769b0805b1b08b6
  --trust-remote-code --seed 0 --prefill-step-size 2048 --thinking-budget 800
  --thinking-start-token '&lt;think&gt;' --top-p 0.95 --top-k 0
  --enable-thinking
- *System pressure snapshots (before/after; cannot rule out transient pressure during inference):* CPU
  speed limit min 100% over 2 sample(s); memory pressure max level 1 over 2
  sample(s); power: AC over 2 sample(s); thermal state max fair over 2
  sample(s); GPU activity outside harness inference: max 0% at 2 instantaneous
  check(s); activity between checks is not observed; mode snapshot

#### Complete output

```text
Alright, let's get this done. I need to create some metadata for this image, and it's got to be spot-on.

First, the title. It needs to be short, catchy, and relevant. "Christmas lights in Beaconsfield High Street" sounds good. Concise and descriptive.

Now for the description. I'll start with the core: a high street in Beaconsfield, Buckinghamshire. Then, add the key elements: dusk, Christmas lights, snowflake decorations, headlights, and the general scene. The context is crucial here, so I'll include the date, time, and GPS coordinates. That's what the user wants.

Finally, the keywords. This is where I need to be comprehensive. I'll pull from the hints provided, making sure to include everything relevant. The location, the time of day, the lighting, the vehicles, the decorations, and the general feel. I'll make sure to include "UK," "UKtown," and "UKtown centre" as they were suggested.

Let's review. The title's good. The description accurately reflects the image and the provided context. The keywords cover all the bases. Perfect.
</think>

Title: Christmas lights in Beaconsfield High Street

Description: A dusk scene on a high street in Beaconsfield, Buckinghamshire, England, on December 5th, 2026. The road is illuminated with festive Christmas lights and snowflake decorations, with traffic navigating the illuminated street.

Keywords: Beaconsfield, Buckinghamshire, Christmas, high street, dusk, lights, car, headlights, UK, England, UKtown, town centre, pavement, traffic, decorated, festive, snowflake, December, UKtown centre, UKtown, UK street, UKtown centre, UKtown, UK street, UK town, UK town centre, UKtown centre, UKtown, UK street, UK town, UK town centre, UKtown centre, UKtown, UK street, UK town, UK town centre, UKtown centre, UKtown, UK street, UK town, UK town centre,
```

</details>

<a id="diagnostic-mlx-community-internvl35-1b-4bit"></a>

<details>
<summary>mlx-community/InternVL3_5-1B-4bit — major concerns — repeated text; stopped early: repeating; duplicate keywords</summary>

### mlx-community/InternVL3_5-1B-4bit

#### Execution and provenance

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* repeated_output, repetition_abort, duplicate_keywords
- *Arch supported by installed mlx-vlm:* yes (model_type internvl)
- *Family README in installed mlx-vlm:* none
- *Repeated fragment:* keyword: "street"
- *Title word count:* 11
- *Keyword count:* 74
- *Keywords taken verbatim from the prompt's keyword hints:* 12
- *Percent of words in four-word runs copied from the description hint:* 15
- *Text compared with the description hint:* description
- *Duplicate keywords:* ["snowflakes", "evening", "street scene", "uk",
  "cars", "driving", "traffic", "town center", "traffic light", "suv",
  "street", "holiday", "christmas", "town"]
- *Resolved model revision:* f9d179a8be8ac53e96c6ee5cce8493856d4b8f09
- *Processor class:* mlx_vlm.models.internvl.processing_internvl.InternVLProcessor
- *Tokenizer class:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Image processor class:* mlx_vlm.models.internvl_chat.processor.InternVLImageProcessor
- *Image processor settings:* do_resize=true, size=448, do_center_crop=false
  (preprocessor_config.json)
- *Stop reason:* repetition_abort
- *Time to first token (s; measured: input preparation, prefill, first decode step):* 0.98
- *Peak memory at first token (GB):* 2.146
- *Tail generated tokens (id: text):* 6290: ' town', 11: ',', 9331: ' cars',
  11: ',', 9842: ' driving', 11: ',', 9442: ' traffic', 11: ',', 8592: '
  street', 11: ','
- *Sampling settings source:* temperature: default; top_p: default; top_k:
  default; min_p: default; repetition_penalty: default
- *EOS ids declared, by file:* {"config.json text_config": 151645,
  "generation_config.json": 151645}
- *Chat template found in (the first is the one the processor uses):* chat_template.jinja
- *Post-cleanup active memory (GB):* 0.003
- *Post-cleanup cache memory (GB):* 0.0
- *Prompt tokens:* 2112
- *Prompt composition:* 2,112 = 320 text/template + 1,792 image tokens (85%;
  exact, counted by token id in the prepared input)
- *Checkpoint weights (GB):* 1.08
- *Parameter count:* 1.00B (name-estimate)
- *Quantization:* 4-bit, group 32, affine (config.json)
- *Declared context length:* 40,960 (config.json
  text_config.max_position_embeddings)
- *Load active memory vs checkpoint:* 1.00x (1.08 GB vs 1.08 GB on disk)
- *Loaded weights in memory (mx.get_array_buffer_size):* 1.08 GB; other
  load-time allocations 0.00 GB
- *Generation tokens:* 225
- *Configured EOS token ID:* 151645
- *Configured EOS token:* &lt;|im_end|&gt;
- *Model reproduction flags:* --model mlx-community/InternVL3_5-1B-4bit
  --max-tokens 1000 --temperature 0.0 --revision
  f9d179a8be8ac53e96c6ee5cce8493856d4b8f09 --trust-remote-code --seed 0
  --prefill-step-size 2048
- *System pressure snapshots (before/after; cannot rule out transient pressure during inference):* CPU
  speed limit min 100% over 2 sample(s); memory pressure max level 1 over 2
  sample(s); power: AC over 2 sample(s); thermal state max fair over 2
  sample(s); GPU activity outside harness inference: max 0% at 2 instantaneous
  check(s); activity between checks is not observed; mode snapshot

#### Complete output

```text
Title: Evening street scene with Christmas lights and snowflakes in Beaconsfield, UK

Description: The image captures a bustling street illuminated with festive Christmas lights and snowflake decorations, featuring a mix of cars and pedestrians, with a focus on a high street in a British town.

Keywords: Christmas lights, snowflakes, evening, street scene, Beaconsfield, UK, cars, driving, traffic, high street, town center, traffic light, architecture, British town, SUV, SUV, street, road sign, pedestrian, open, cars, vehicles, traffic light, town center, holiday, street lighting, UK, cars, driving, traffic, street scene, holiday, Christmas, snowflakes, festive, evening, street, town, cars, driving, traffic, street scene, holiday, Christmas, street, town, cars, driving, traffic, street, holiday, Christmas, street, town, cars, driving, traffic, street, holiday, Christmas, street, town, cars, driving, traffic, street, holiday, Christmas, street, town, cars, driving, traffic, street,
```

</details>

<a id="diagnostic-sahilchachra-lensvlm-9b-mxfp4"></a>

<details>
<summary>sahilchachra/LensVLM-9B-MXFP4 — major concerns — repeated text; duplicate keywords; prompt hint repeated</summary>

### sahilchachra/LensVLM-9B-MXFP4

#### Execution and provenance

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* repeated_output, duplicate_keywords, prompt_hint_echoed
- *Arch supported by installed mlx-vlm:* yes (model_type qwen3_5)
- *Family README in installed mlx-vlm:* mlx_vlm/models/qwen3_5/README.md (read
  before filing)
- *Repeated fragment:* keyword: "england"
- *Declared generation wrappers in output:* ["&lt;/think&gt;"]
- *Thinking trace markers:* ["&lt;think&gt;", "&lt;/think&gt;"]
- *Fields repeating the prompt's hint:* ["description"]
- *Title word count:* 19
- *Keyword count:* 44
- *Keywords taken verbatim from the prompt's keyword hints:* 18
- *Percent of words in four-word runs copied from the description hint:* 100
- *Text compared with the description hint:* description
- *Duplicate keywords:* ["adobe stock", "any vision", "car", "cars",
  "driving", "england", "headlights", "high street", "pavement", "pedestrian",
  "road sign", "suv", "street scene", "town", "town centre", "traffic",
  "traffic light", "united kingdom", "think", "buckinghamshire"]
- *Resolved model revision:* 23ae80ae9a7d0b8ce975f5a409ba6f017699af6c
- *Processor class:* mlx_vlm.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor
- *Tokenizer class:* transformers.models.qwen3_5.tokenization_qwen3_5.Qwen3_5Tokenizer
- *Image processor class:* mlx_vlm.models.qwen3_vl.processing_qwen3_vl.Qwen3VLImageProcessor
- *Image processor settings:* size={"longest_edge": 1572864, "shortest_edge":
  1}, min_pixels=1, max_pixels=1572864, patch_size=16, merge_size=2,
  temporal_patch_size=2 (processor_config.json image_processor)
- *Stop reason:* completed
- *Time to first token (s; measured: input preparation, prefill, first decode step):* 1.432
- *Peak memory at first token (GB):* 7.445
- *Tail generated tokens (id: text):* 14066: ' Centre', 11: ',', 35755: '
  Traffic', 11: ',', 35755: ' Traffic', 8394: ' Light', 11: ',', 3516: '
  United', 14634: ' Kingdom', 248046: ''
- *Sampling settings source:* temperature: default; top_p: default; top_k:
  default; min_p: default; repetition_penalty: default
- *generation_config.json settings not applied (by mlx-vlm or the harness):* {"use_cache":
  true}
- *EOS ids declared, by file:* {"config.json": [248046, 248044], "config.json
  text_config": 248044, "generation_config.json": [248046, 248044]}
- *Chat template found in (the first is the one the processor uses):* chat_template.jinja
- *Post-cleanup active memory (GB):* 0.016
- *Post-cleanup cache memory (GB):* 0.0
- *Prompt tokens:* 1869
- *Prompt composition:* 1,869 = 333 text/template + 1,536 image tokens (82%;
  exact, counted by token id in the prepared input)
- *Checkpoint weights (GB):* 5.67
- *Parameter count:* 9.00B (name-estimate)
- *Quantization:* 4-bit, group 32, mxfp4 (config.json)
- *Declared context length:* 262,144 (config.json
  text_config.max_position_embeddings)
- *Load active memory vs checkpoint:* 1.00x (5.69 GB vs 5.67 GB on disk)
- *Loaded weights in memory (mx.get_array_buffer_size):* 5.67 GB; other
  load-time allocations 0.02 GB
- *Generation tokens:* 328
- *Configured EOS token ID:* 248046
- *Configured EOS token:* &lt;|im_end|&gt;
- *Configured thinking start token:* &lt;think&gt;
- *Configured thinking end token:* &lt;/think&gt;
- *Configured thinking budget:* 800
- *Auto thinking budget:* applied (800 tokens; prompt pre-opened
  &lt;think&gt;)
- *Model reproduction flags:* --model sahilchachra/LensVLM-9B-MXFP4
  --max-tokens 1000 --temperature 0.0 --revision
  23ae80ae9a7d0b8ce975f5a409ba6f017699af6c --trust-remote-code --seed 0
  --prefill-step-size 2048 --thinking-budget 800 --thinking-start-token
  '&lt;think&gt;' --enable-thinking
- *System pressure snapshots (before/after; cannot rule out transient pressure during inference):* CPU
  speed limit min 100% over 2 sample(s); memory pressure max level 1 over 2
  sample(s); power: AC over 2 sample(s); thermal state max nominal over 2
  sample(s); GPU activity outside harness inference: max 0% at 2 instantaneous
  check(s); activity between checks is not observed; mode snapshot

#### Complete output

```text
The image depicts a high street scene at dusk, illuminated by extensive Christmas lights and snowflake decorations suspended across the road. Vehicles are visible driving along the street, with headlights on, suggesting evening traffic in a town setting. The descriptive hint mentions Beaconsfield, Buckinghamshire, which aligns with the UK location implied by the architecture and vehicle licenses. I will craft a title and description that capture the essence of the illuminated high street and the specific holiday decorations.
</think>
Title:
High Street Illuminated with Christmas Lights and Snowflake Decorations Suspended Across the Road at Dusk in Beaconsfield, Buckinghamshire, England

Description:
Vehicles drive along a high street illuminated with Christmas lights and snowflake decorations suspended across the road at dusk in Beaconsfield, Buckinghamshire, England.

Keywords:
Adobe Stock, Any Vision, Car, Cars, Driving, England, Headlights, High Street, Pavement, Pedestrian, Road Sign, SUV, Street Scene, Town, Town Centre, Traffic, Traffic Light, United Kingdom
</think>
</think>
High Street Illuminated with Christmas Lights and Snowflake Decorations Suspended Across the Road at Dusk in Beaconsfield, Buckinghamshire, England
Vehicles drive along a high street illuminated with Christmas lights and snowflake decorations suspended across the road at dusk in Beaconsfield, Buckinghamshire, England.
Adobe Stock, Any Vision, Car, Cars, Driving, England, Headlights, High Street, Pavement, Pedestrian, Road Sign, SUV, Street Scene, Town, Town Centre, Traffic, Traffic Light, United Kingdom
```

</details>

<a id="diagnostic-mlx-community-llm-jp-4-vl-9b-mlx-4bit"></a>

<details>
<summary>mlx-community/llm-jp-4-vl-9b-mlx-4bit — major concerns — control tokens visible; labelled fields not detected</summary>

### mlx-community/llm-jp-4-vl-9b-mlx-4bit

#### Execution and provenance

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* missing_requested_sections, unexpected_special_token
- *Arch supported by installed mlx-vlm:* yes (model_type llmjpvl)
- *Family README in installed mlx-vlm:* none
- *Labelled fields not detected:* ["title", "description", "keywords"]
- *Unexpected special tokens:* ["&lt;|channel|&gt;", "&lt;|message|&gt;"]
- *Percent of words in four-word runs copied from the description hint:* 0
- *Text compared with the description hint:* answer
- *Resolved model revision:* 9c056d48b1e611dc586139a5deb927ae363cfe6f
- *Processor class:* transformers_modules._9c056d48b1e611dc586139a5deb927ae363cfe6f.0e62407644efd7c3.processing_llmjpvl.LLMjpVLProcessor
- *Tokenizer class:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Image processor class:* transformers.models.siglip.image_processing_siglip.SiglipImageProcessor
- *Image processor settings:* do_resize=true, size={"height": 512, "width":
  512} (processor_config.json image_processor)
- *Stop reason:* completed
- *Time to first token (s; measured: input preparation, prefill, first decode step):* 1.273
- *Peak memory at first token (GB):* 6.726
- *Tail generated tokens (id: text):* 616: ' a', 2447: ' street', 637: '
  with', 8306: ' cars', 5425: ' driving', 858: ' under', 5498: ' Christmas',
  6057: ' lights', 611: '.', 2: ''
- *Sampling settings source:* temperature: default; top_p: default; top_k:
  default; min_p: default; repetition_penalty: default
- *generation_config.json settings not applied (by mlx-vlm or the harness):* {"max_new_tokens":
  256}
- *EOS ids declared, by file:* {"config.json": [2, 2],
  "generation_config.json": [2, 2]}
- *Chat template found in (the first is the one the processor uses):* chat_template.jinja
- *Post-cleanup active memory (GB):* 0.013
- *Post-cleanup cache memory (GB):* 0.0
- *Prompt tokens:* 2197
- *Prompt composition:* 2,197 = 405 text/template + 1,792 image tokens (82%;
  exact, counted by token id in the prepared input)
- *Checkpoint weights (GB):* 5.68
- *Parameter count:* 9.00B (name-estimate)
- *Quantization:* 4-bit, group 64, affine (config.json)
- *Load active memory vs checkpoint:* 1.00x (5.69 GB vs 5.68 GB on disk)
- *Loaded weights in memory (mx.get_array_buffer_size):* 5.68 GB; other
  load-time allocations 0.01 GB
- *Generation tokens:* 16
- *Configured EOS token ID:* 2
- *Configured EOS token:* &lt;|return|&gt;
- *Model reproduction flags:* --model mlx-community/llm-jp-4-vl-9b-mlx-4bit
  --max-tokens 1000 --temperature 0.0 --revision
  9c056d48b1e611dc586139a5deb927ae363cfe6f --trust-remote-code --seed 0
  --prefill-step-size 2048
- *System pressure snapshots (before/after; cannot rule out transient pressure during inference):* CPU
  speed limit min 100% over 2 sample(s); memory pressure max level 1 over 2
  sample(s); power: AC over 2 sample(s); thermal state max fair over 2
  sample(s); GPU activity outside harness inference: max 8% at 2 instantaneous
  check(s); activity between checks is not observed; mode snapshot

#### Complete output

```text
<|channel|> analysis<|message|> The image shows a street with cars driving under Christmas lights.
```

</details>

<a id="diagnostic-mlx-community-muse-glimmer-30b-optiq-4bit"></a>

<details>
<summary>mlx-community/Muse-Glimmer-30B-OptiQ-4bit — major concerns — control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible; duplicate keywords</summary>

### mlx-community/Muse-Glimmer-30B-OptiQ-4bit

#### Execution and provenance

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* missing_requested_sections, token_cap_truncation,
  unexpected_special_token, role_boundary_token_present, duplicate_keywords
- *Arch supported by installed mlx-vlm:* yes (model_type muse_glimmer)
- *Family README in installed mlx-vlm:* none
- *Labelled fields not detected:* ["title", "description"]
- *Unexpected special tokens:* ["&lt;|message|&gt;"]
- *Role-boundary tokens in output:* ["&lt;|message|&gt;"]
- *Title word count:* 0
- *Keyword count:* 21
- *Keywords taken verbatim from the prompt's keyword hints:* 0
- *Duplicate keywords:* ["buckinghamshire"]
- *Token-cap degradation evidence:* ["missing_sections", "unfinished_list"]
- *Special tokens emitted (by token id):* ["&lt;|message|&gt;"]
- *Resolved model revision:* 865ee8de65799cc4ee406587e4b607063708f358
- *Processor class:* mlx_vlm.models.muse_glimmer.processing_muse_glimmer.MuseGlimmerProcessor
- *Tokenizer class:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Image processor class:* mlx_vlm.models.muse_glimmer.processing_muse_glimmer.MuseGlimmerImageProcessor
- *Image processor settings:* patch_size=14, merge_size=2,
  temporal_patch_size=2 (processor default)
- *Stop reason:* max_tokens
- *Time to first token (s; measured: input preparation, prefill, first decode step):* 6.872
- *Peak memory at first token (GB):* 25.458
- *Tail generated tokens (id: text):* 830: 'ung', 1867: ' between', 27281: '
  buildings', 24: ',', 517: ' with', 11418: ' lit', 18302: ' shop', 12543:
  'front', 95: 's', 24: ','
- *Checkpoint-declared sampling (generation_config.json):* do_sample True;
  temperature 1.0; top_p 0.95; top_k 64
- *Sampling settings source:* temperature: generation_config; top_p:
  generation_config; top_k: generation_config; min_p: default;
  repetition_penalty: default
- *generation_config.json settings not applied (by mlx-vlm or the harness):* {"max_length":
  131072}
- *EOS ids declared, by file:* {"config.json": [200001, 200008], "config.json
  text_config": 200001, "generation_config.json": [200001, 200008]}
- *Chat template found in (the first is the one the processor uses):* chat_template.jinja
- *Post-cleanup active memory (GB):* 0.007
- *Post-cleanup cache memory (GB):* 0.0
- *Prompt tokens:* 4401
- *Prompt composition:* 4,401 = 345 text/template + 4,056 image tokens (92%;
  exact, counted by token id in the prepared input)
- *Checkpoint weights (GB):* 23.85
- *Parameter count:* 30.00B (name-estimate)
- *Quantization:* 4-bit, group 64, affine (config.json)
- *Declared context length:* 131,072 (config.json
  text_config.max_position_embeddings)
- *Load active memory vs checkpoint:* 1.00x (23.86 GB vs 23.85 GB on disk)
- *Loaded weights in memory (mx.get_array_buffer_size):* 23.85 GB; other
  load-time allocations 0.01 GB
- *Generation tokens:* 1000
- *Configured EOS token ID:* 200001
- *Configured EOS token:* &lt;|end_of_text|&gt;
- *Auto thinking budget:* not applied: rendered prompt did not pre-open a
  thinking block
- *Model reproduction flags:* --model
  mlx-community/Muse-Glimmer-30B-OptiQ-4bit --max-tokens 1000 --temperature
  1.0 --revision 865ee8de65799cc4ee406587e4b607063708f358 --trust-remote-code
  --seed 0 --prefill-step-size 2048 --top-p 0.95 --top-k 64
- *Snapshot notes (neutral):* processor config missing from snapshot
  (preprocessor_config.json, processor_config.json)
- *System pressure snapshots (before/after; cannot rule out transient pressure during inference):* CPU
  speed limit min 100% over 2 sample(s); memory pressure max level 1 over 2
  sample(s); power: AC over 2 sample(s); thermal state max nominal over 2
  sample(s); GPU activity outside harness inference: max 0% at 2 instantaneous
  check(s); activity between checks is not observed; mode snapshot

#### Complete output

```text
 to=self<|message|>Create British-English catalogue metadata from the image and supplied context.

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

We need title 5-10 words. Concrete.

Image shows high street at dusk with Christmas lights and snowflake decorations. Cars driving. Shops on both sides. Street in Beaconsfield? GPS 51.613861°N, 0.640621°W. Let's check: Beaconsfield is around 51.613... 0.64... Yes. So location is Beaconsfield, Buckinghamshire, England. Time 2026-12-05 17:11:56 UTC+01:00. That's 16:11 UTC? Actually UTC+1. So dusk.

Descriptive hint says vehicles drive along a high street illuminated with Christmas lights and snowflake decorations suspended across the road at dusk in Beaconsfield, Buckinghamshire, England. That's consistent.

We need description 1-2 sentences factual description combining relevant context with main visible subject, setting, action, lighting, distinctive details.

Don't claim capture date/time and GPS are visible. So we can say captured on 2026-12-05... maybe mention? It says treat any capture date/time and GPS as authoritative facts, but do not claim they are visible. So we can include in description? It says combining relevant context with main visible subject... The context includes date/time and GPS. Possibly mention location. Probably okay to say in Beaconsfield... The GPS is authoritative. Might not need to mention exact coordinates. Could mention location.

Probably description: At dusk on 5 December 2026, a busy high street in Beaconsfield, Buckinghamshire, England is strung with warm fairy lights and illuminated snowflake decorations, with vehicles with headlights on moving along the road past lit shopfronts. Or similar.

Make sure not claim date/time visible. So say "Captured on..." or "On 2026-12-05..." That's okay as metadata.

Keywords: 10-18 unique comma-separated.

Include: Beaconsfield, Buckinghamshire, England, United Kingdom, high street, Christmas lights, snowflake decorations, street scene, traffic, cars, SUV, headlights, shops, pavement, pedestrians, traffic light, road sign, dusk, evening, town centre.

Need 10-18 unique.

Let's produce title: 5-10 words. Eg "High Street at Dusk with Christmas Lights Beaconsfield". That's 7 words? High(1) Street(2) at(3) Dusk(4) with(5) Christmas(6) Lights(7) Beaconsfield(8). Good.

Maybe "Vehicles on Illuminated High Street at Dusk Beaconsfield". Count.

Let's craft final output exactly sections.

Title:
Description:
Keywords:

Ensure no extra text.

Let's produce.

Title: Evening High Street Traffic Under Christmas Lights Beaconsfield

Count words: Evening(1) High(2) Street(3) Traffic(4) Under(5) Christmas(6) Lights(7) Beaconsfield(8). Good.

Description: One to two sentences. Let's do one sentence.

Captured on 2026-12-05 at 17:11:56 UTC+01:00 at GPS 51.613861°N, 0.640621°W, the scene shows a busy high street in Beaconsfield, Buckinghamshire, England at dusk with vehicles with headlights on driving beneath warm festive fairy lights and illuminated snowflake decorations strung between buildings, with lit shopfronts,
```

</details>

<a id="diagnostic-thinkingmachines-inkling-2-mini"></a>

<details>
<summary>thinkingmachines/Inkling-2-Mini — major concerns — control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible</summary>

### thinkingmachines/Inkling-2-Mini

#### Execution and provenance

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* missing_requested_sections, token_cap_truncation,
  unexpected_special_token, role_boundary_token_present
- *Arch supported by installed mlx-vlm:* yes (model_type inkling2_loop via
  inkling2)
- *Family README in installed mlx-vlm:* mlx_vlm/models/inkling2/README.md
  (read before filing)
- *Labelled fields not detected:* ["keywords"]
- *Unexpected special tokens:* ["&lt;|message_model|&gt;",
  "&lt;|content_thinking|&gt;"]
- *Role-boundary tokens in output:* ["&lt;|message_model|&gt;"]
- *Title word count:* 28
- *Percent of words in four-word runs copied from the description hint:* 0
- *Text compared with the description hint:* description
- *Token-cap degradation evidence:* ["missing_sections"]
- *Special tokens emitted (by token id):* ["&lt;|message_model|&gt;",
  "&lt;|content_thinking|&gt;"]
- *Resolved model revision:* fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
- *Processor class:* mlx_vlm.models.inkling2.processing_inkling2.Inkling2Processor
- *Tokenizer class:* mlx_vlm.models.inkling2.processing_inkling2._Inkling2Tokenizer
- *Image processor class:* mlx_vlm.models.inkling2.processing_inkling2.Inkling2ImageProcessor
- *Image processor settings:* size={"height": 40, "width": 40}
  (processor_config.json image_processor)
- *Stop reason:* max_tokens
- *Time to first token (s; measured: input preparation, prefill, first decode step):* 126.569
- *Peak memory at first token (GB):* 36.852
- *Tail generated tokens (id: text):* 157269: ' town', 12: '-', 4440:
  'centre', 160841: ' scene', 13: '.', 1: '"', 151787: ' That', 6: "'", 82:
  's', 150011: ' one'
- *Checkpoint-declared sampling (generation_config.json):* do_sample True;
  temperature 1.0
- *Sampling settings source:* temperature: generation_config; top_p: default;
  top_k: default; min_p: default; repetition_penalty: default
- *EOS ids declared, by file:* {"config.json": 200006,
  "generation_config.json": 200006}
- *Chat template found in (the first is the one the processor uses):* chat_template.jinja
- *Post-cleanup active memory (GB):* 0.017
- *Post-cleanup cache memory (GB):* 0.0
- *Prompt tokens:* 42092
- *Prompt composition:* 42,092 = 342 text/template + 41,750 image tokens (99%;
  exact, counted by token id in the prepared input)
- *Checkpoint weights (GB):* 19.53
- *Load active memory vs checkpoint:* 1.00x (19.54 GB vs 19.53 GB on disk)
- *Loaded weights in memory (mx.get_array_buffer_size):* 19.53 GB; other
  load-time allocations 0.02 GB
- *Generation tokens:* 1000
- *Configured EOS token ID:* 200006
- *Configured EOS token:* &lt;|content_model_end_sampling|&gt;
- *Auto thinking budget:* not applied: rendered prompt did not pre-open a
  thinking block
- *Model reproduction flags:* --model thinkingmachines/Inkling-2-Mini
  --max-tokens 1000 --temperature 1.0 --revision
  fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 --trust-remote-code --seed 0
  --prefill-step-size 2048 --top-p 1.0 --top-k 0
- *System pressure snapshots (before/after; cannot rule out transient pressure during inference):* CPU
  speed limit min 100% over 2 sample(s); memory pressure max level 1 over 2
  sample(s); power: AC over 2 sample(s); thermal state max fair over 2
  sample(s); GPU activity outside harness inference: max 0% at 2 instantaneous
  check(s); activity between checks is not observed; mode snapshot

#### Complete output

```text
<|message_model|><|content_thinking|>The user wants British-English catalogue metadata from the image and context. Need produce exact three sections. Need inspect image. We can reason here.

Image shows urban high street at dusk/night, chain/snowflake lights strung across road, brick shopping parade, shops with illuminated signs (Savills, Cheltenham, WHISTLES? Spencer? etc), cars/SUVs on road, pedestrians, cyclists, traffic signs and traffic lights, lamp posts. The context says Beaconsfield, Buckinghamshire, England; capture date/time 2026-12-05 17:11:56 UTC+01:00; GPS 51.613861 N, 0.640621 W. Need not claim visible capture date/time/GPS. Title 5-10 words concrete. Description 1-2 sentences factual combining relevant context with main visible subject, setting, action, lighting, distinctive details. British spelling. Keywords 10-18 unique comma-separated.

Need ensure not overclaim exact town? It says context authoritative, description hint says Beaconsfield Buckinghamshire England. GPS 51.61386, -0.64062 likely Beaconsfield. We can include British town/high street. Mention dusk, Christmas lights, snowflakes across road. Avoid claiming capture date/time visible. The description can mention "at dusk" not date. Could mention "on a high street in Beaconsfield, Buckinghamshire, England" as context. British English: illuminated, decorations, pedestrians, tyres? no.

Title: "Christmas-lit high street traffic at dusk in Beaconsfield" count Christmas-lit(1) high2 street3 traffic4 at5 dusk6 in7 Beaconsfield8 = 8 words. Good. British English? Christmas lit maybe hyphenated okay.

Description: "Cars and SUVs queue and pass along a pedestrianised high street at dusk, beneath strings of warm fairy lights and illuminated snowflake and foil-foil? Actually decorations: warm-white/gold bokeh? White snowflakes and gold foil ribbon/serpentine ornaments suspended across the road." Need be factual: image has strings of golden lights and white snowflakes across road, some foil-style gold shaped decorations. Brick shopfronts with illuminated signs, pavement pedestrians and cyclists, traffic lights and road signs. Capture date/time/GPS not visible. Mention Beaconsfield, Buckinghamshire? Yes context.

Need 10-18 unique keywords covering relevant context and visible details. Include Adobe Stock, Any Vision? The context keyword hints include Adobe Stock, Any Vision (likely stock provider). Should we include "Adobe Stock" and "Any Vision"? Catalogue metadata maybe include source? The user says supplied context keyword hints; likely generate keywords. But "Adobe Stock" and "Any Vision" are not necessarily visible; can include if hint? They say treat capture date/time and GPS authoritative but do not claim visible; descriptive hints may be incomplete or wrong, retain supported details, correct conflicts, add important visible details. Keyword hints include Adobe Stock, Any Vision. Should these be included as keywords? They are context from catalogue maybe provider. Could include in keywords? It says keywords covering relevant context and visible details. Adobe Stock/Any Vision are catalogue sources not image content; however hint explicitly lists them. Need decide. Usually tasks in this benchmark expect to use hints but correct conflicts. Keyword hints are not authoritative context? They are given under context. We can include provider? The output should be catalogue metadata; including Adobe Stock/Any Vision is okay if supplied. But they asked unique comma-separated keywords relevant context and visible details. Adobe Stock and Any Vision are publisher/provider, maybe should include exactly? Hmm.

Need be careful with "British-English catalogue metadata". Keywords should be lower? fine. Avoid duplicates.

Need final only three sections and nothing else. Ensure exactly three sections.

Need not state date/time in description? Could say "At dusk" only. GPS not visible. Description not claim date. 

Need include "Christmas" since lights/snowflakes. Could say "At dusk on a Beaconsfield high street, cars and SUVs move along the road while pedestrians and cyclists occupy the pavements beneath suspended Christmas fairy lights, white snowflake ornaments and gold foil decorations, with glowing brick shopfronts, road signs and traffic signals forming a festive town-centre scene." That's one
```

</details>

## Indeterminate Attempts

None.

## Model Answer-Format and Hint-Reuse Notes (not maintainer issues)

Answer-format observations (missing fields, constraint counts, instruction
echo, cap hits) and hint reuse (text or keywords repeated from the prompt's
hints, which is allowed and not in itself a fault) inform model selection;
complete evidence is in the model gallery.

| Model                                    | Mechanical checks | Observations                 |
|------------------------------------------|-------------------|------------------------------|
| mlx-community/FastVLM-0.5B-bf16          | major concerns    | labelled fields not detected |
| mlx-community/MolmoPoint-8B-4bit         | major concerns    | labelled fields not detected |
| mlx-community/nanoLLaVA-1.5-4bit         | major concerns    | labelled fields not detected |
| LiquidAI/LFM2.5-VL-450M-MLX-bf16         | concerns detected | duplicate keywords           |
| ibm-granite/granite-vision-4.1-4b        | concerns detected | prompt hint repeated         |
| mlx-community/GLM-4.6V-Flash-4bit        | concerns detected | prompt hint repeated         |
| mlx-community/LFM2.5-VL-3B-OptiQ-4bit    | concerns detected | prompt hint repeated         |
| mlx-community/SmolVLM2-2.2B-Instruct-mlx | concerns detected | prompt hint repeated         |

## Context for completions without detected concerns

<details>
<summary>Completions without detected concerns</summary>

| Model                                                       | Runtime identity                                             | Performance                                          |
|-------------------------------------------------------------|--------------------------------------------------------------|------------------------------------------------------|
| mlx-community/AREX-2-4bit                                   | rev 02551ee54839; Qwen3VLProcessor; stop completed           | 16599 prompt / 751 generated; 30.2 tok/s; 21 GB peak |
| mlx-community/aya-vision-8b-4bit                            | rev 3e679b3e08f0; AyaVisionOutputProcessor; stop completed   | 2090 prompt / 136 generated; 102 tok/s; 6.5 GB peak  |
| mlx-community/diffusiongemma-26B-A4B-it-mxfp8               | rev ded389e478f8; DiffusionGemma4Processor; stop completed   | 592 prompt / 78 generated; 59.4 tok/s; 28 GB peak    |
| mlx-community/gemma-4-12B-it-4bit                           | rev 73bcf09092aa; Gemma4UnifiedProcessor; stop completed     | 596 prompt / 114 generated; 63.3 tok/s; 7.8 GB peak  |
| mlx-community/gemma-4-26b-a4b-it-4bit                       | rev 0d77464eeb23; Gemma4Processor; stop completed            | 596 prompt / 109 generated; 132 tok/s; 16 GB peak    |
| mlx-community/gemma-4-e4b-it-4bit                           | rev 475b9088d297; Gemma4Processor; stop completed            | 592 prompt / 77 generated; 123 tok/s; 6.0 GB peak    |
| mlx-community/granite-4.0-3b-vision-4bit                    | rev 70fe1d89f42c; Granite4VisionProcessor; stop completed    | 1374 prompt / 105 generated; 184 tok/s; 4.7 GB peak  |
| mlx-community/InternVL3-14B-4bit                            | rev 26328eaab82c; InternVLChatProcessor; stop completed      | 2109 prompt / 79 generated; 56.9 tok/s; 10 GB peak   |
| mlx-community/MiniCPM-o-4_5-4bit                            | rev 592c09d85e7b; MiniCPMOProcessor; stop completed          | 383 prompt / 982 generated; 102 tok/s; 7.0 GB peak   |
| mlx-community/MiniCPM-V-4.7-1B-4bit                         | rev 13caa569f70e; MiniCPMV4_7Processor; stop completed       | 928 prompt / 377 generated; 313 tok/s; 3.7 GB peak   |
| mlx-community/MiniCPM-V-4.7-35B-A3B-4bit                    | rev 0e3b706c1599; MiniCPMV4_7Processor; stop completed       | 928 prompt / 925 generated; 86.9 tok/s; 25 GB peak   |
| mlx-community/Ministral-3-14B-Instruct-2512-mxfp4           | rev 7c992876448f; Mistral3Processor; stop completed          | 2924 prompt / 112 generated; 66.1 tok/s; 13 GB peak  |
| mlx-community/Ministral-3-3B-Instruct-2512-4bit             | rev a962dcb09eee; Mistral3Processor; stop completed          | 2923 prompt / 126 generated; 191 tok/s; 7.7 GB peak  |
| mlx-community/Mistral-Small-4-119B-2603-4bit                | rev 87b124920773; Mistral3Processor; stop completed          | 2403 prompt / 110 generated; 76.7 tok/s; 73 GB peak  |
| mlx-community/Molmo2-8B-4bit                                | rev 4fcbe9265776; Molmo2Processor; stop completed            | 1520 prompt / 152 generated; 71.2 tok/s; 8.1 GB peak |
| mlx-community/North-Micro-Vision-Instruct-4bit              | rev 87466363e6c5; CohereCompassProcessor; stop completed     | 4081 prompt / 117 generated; 214 tok/s; 3.8 GB peak  |
| mlx-community/Phi-3.5-vision-instruct-bf16                  | rev d8da684308c2; Phi3VProcessor; stop completed             | 1133 prompt / 167 generated; 56.0 tok/s; 9.3 GB peak |
| mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit              | rev 93b3cbddd65e; Qwen3OmniMoeProcessor; stop completed      | 12786 prompt / 117 generated; 73.1 tok/s; 26 GB peak |
| mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit                | rev 0555d34cb1ed; Qwen3VLProcessor; stop completed           | 16543 prompt / 148 generated; 92.5 tok/s; 23 GB peak |
| mlx-community/Qwen3-VL-8B-Instruct-4bit                     | rev defcdea7cc7a; Qwen3VLProcessor; stop completed           | 16543 prompt / 106 generated; 69.0 tok/s; 11 GB peak |
| mlx-community/Qwen3.5-35B-A3B-4bit                          | rev 1e20fd8d4205; Qwen3VLProcessor; stop completed           | 16557 prompt / 911 generated; 112 tok/s; 25 GB peak  |
| mlx-community/Qwen3.6-35B-A3B-4bit                          | rev 38740b847e4c; Qwen3VLProcessor; stop completed           | 16557 prompt / 929 generated; 115 tok/s; 25 GB peak  |
| mlx-community/Qwen3.8-27B-nvfp4                             | rev f9cb64950546; Qwen3VLProcessor; stop completed           | 16599 prompt / 834 generated; 28.5 tok/s; 21 GB peak |
| nativ-community/Mage-VL-OptiQ-4bit                          | rev 4f0a424370e5; MageVLProcessor; stop completed            | 4206 prompt / 86 generated; 129 tok/s; 5.4 GB peak   |
| nativ-community/Mistral-Small-3.2-24B-Instruct-2506-4bit    | rev bdbeb0d8c89e; Mistral3Processor; stop completed          | 1270 prompt / 108 generated; 35.6 tok/s; 18 GB peak  |
| nativ-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit | rev 75c89904e1c2; NemotronHNanoOmniProcessor; stop completed | 3625 prompt / 923 generated; 169 tok/s; 23 GB peak   |
| nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4         | rev ae1368329b1f; NemotronHNanoOmniProcessor; stop completed | 3624 prompt / 922 generated; 30.5 tok/s; 87 GB peak  |
| TechnoBaptist/Ternary-Bonsai-2-27B-mlx-2bit                 | rev 498775b03b55; Qwen3VLProcessor; stop completed           | 16599 prompt / 939 generated; 35.6 tok/s; 17 GB peak |

</details>

## Shared Reproduction and Provenance

### Reproduction inputs

- *Image format:* JPEG
- *Image dimensions:* 9,984 x 6,656 pixels
- *Image size:* 38,919,839 bytes
- *Image SHA-256:* 01d153b51fcb7350e56e4948642ed5fffcc9922bc740e6f923305daa26989a6d

<details>
<summary>Exact prompt</summary>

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

The original local input is not published, so this report does not claim a
complete reproduction command. Use a shareable equivalent image or add the
original image before filing.

- *Retained preview:* <https://raw.githubusercontent.com/jrp2014/check_models/main/src/output/reports/assets/source-image-dc3a0783412c902d.jpg>
- *Preview dimensions:* 1,024 x 683 pixels
- *Preview size:* 95,792 bytes
- *Preview SHA-256:* dc3a0783412c902d41cf650c0688d7c0a94672b9a0a559200eade5330b6deb47

Shareable stand-in: the retained gallery preview is a downscaled re-encoding
of the original, so an observation reproduced on it must be reported as
reproduced on the preview, not on the exact inference input. The asset is
named by its digest, so later sweeps never replace it; the URL resolves once
this run's artifacts are committed. Download and verify it, then run one
native mlx-vlm process.

```bash
set -euo pipefail
curl --fail --location --output repro-image.jpg https://raw.githubusercontent.com/jrp2014/check_models/main/src/output/reports/assets/source-image-dc3a0783412c902d.jpg
printf '%s\n' 'dc3a0783412c902d41cf650c0688d7c0a94672b9a0a559200eade5330b6deb47  repro-image.jpg' | shasum -a 256 --check
python -m mlx_vlm.generate --verbose --model MODEL_ID --image repro-image.jpg --prompt 'Create British-English catalogue metadata from the image and supplied context.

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
Keywords:' --max-tokens 1000 --temperature 0.0 --revision RESOLVED_REVISION --trust-remote-code --seed 0 --prefill-step-size 2048
```

The shared command omits per-model thinking and reasoning-effort flags. When
substituting these models, append the flags recorded in their diagnostics
blocks: `mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit` (--enable-thinking
--thinking-budget 800); `sahilchachra/LensVLM-9B-MXFP4` (--enable-thinking
--thinking-budget 800).

To use a model's reproduction flags, keep the shared command's --verbose,
--image and --prompt arguments and replace all its other arguments with those
flags.

### Highlighted model revisions

| Model                                            | Resolved revision                        |
|--------------------------------------------------|------------------------------------------|
| mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit | 846ea5576854468f25af3767d769b0805b1b08b6 |
| mlx-community/InternVL3_5-1B-4bit                | f9d179a8be8ac53e96c6ee5cce8493856d4b8f09 |
| sahilchachra/LensVLM-9B-MXFP4                    | 23ae80ae9a7d0b8ce975f5a409ba6f017699af6c |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit            | 9c056d48b1e611dc586139a5deb927ae363cfe6f |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit        | 865ee8de65799cc4ee406587e4b607063708f358 |
| thinkingmachines/Inkling-2-Mini                  | fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 |

### Components and system

| Component                  | Value                                                                                                                                           |
|----------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| mlx-vlm                    | 0.8.4                                                                                                                                           |
| mlx-vlm source revision    | 502f350f3aa86d38e1bf34f2d6cc4884e432f04f                                                                                                        |
| mlx                        | 0.33.0.dev20261211+245dac147                                                                                                                    |
| mlx source revision        | 245dac147                                                                                                                                       |
| mlx-audio                  | 0.6.10                                                                                                                                          |
| transformers               | 5.27.1                                                                                                                                          |
| tokenizers                 | 0.23.3                                                                                                                                          |
| huggingface-hub            | 2.7.0                                                                                                                                           |
| Python Version             | 3.14.7                                                                                                                                          |
| OS                         | Darwin 27.2.0                                                                                                                                   |
| macOS Version              | 27.2.1                                                                                                                                          |
| SDK Version                | 27.2                                                                                                                                            |
| SDK Path                   | /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.2.sdk                                              |
| Xcode Version              | 27.2                                                                                                                                            |
| Xcode Build                | 27B52                                                                                                                                           |
| Active Developer Directory | /Applications/Xcode.app/Contents/Developer                                                                                                      |
| Metal SDK                  | MacOSX27.2.sdk                                                                                                                                  |
| Metal Compiler Version     | Apple metal version 32023.922 (metalfe-32023.922.4)                                                                                             |
| Metallib Linker Version    | AIR-LLD 32023.922 (metalfe-32023.922.4) (compatible with legacy metallib linker)                                                                |
| Apple Clang Version        | Apple clang version 21.0.0 (clang-2100.4.1.1)                                                                                                   |
| GPU/Chip                   | Apple M5 Max                                                                                                                                    |
| GPU Cores                  | 40                                                                                                                                              |
| MLX Device                 | Apple M5 Max                                                                                                                                    |
| GPU Architecture           | applegpu_g17s                                                                                                                                   |
| Recommended Working Set    | 115 GB                                                                                                                                          |
| Fused Attention            | Available                                                                                                                                       |
| Metal Support              | Metal 4                                                                                                                                         |
| MLX Install Type           | editable local source                                                                                                                           |
| MLX Distribution Root      | ~/miniconda3/envs/mlx-vlm/lib/python3.14/site-packages                                                                                          |
| mlx-metal Distribution     | not installed; local editable mlx supplies backend                                                                                              |
| MLX Core Extension         | ~/Documents/AI/mlx/mlx/python/mlx/core.cpython-314-darwin.so                                                                                    |
| MLX Metallib               | ~/Documents/AI/mlx/mlx/python/mlx/lib/mlx.metallib (229,570,640 bytes, sha256=8c335c04bed918bf4338bcbd6a097c11c5c369a326443753ec79fba72f765159) |
| MLX libmlx.dylib           | ~/Documents/AI/mlx/mlx/python/mlx/lib/libmlx.dylib (22,620,320 bytes, sha256=9054cf12c1130a707c393ac62591facfb2bf63068f76ef96ec5eb47a0c1ea5fe)  |
| RAM                        | 128.0 GB                                                                                                                                        |
<!-- markdownlint-enable MD004 MD037 -->
