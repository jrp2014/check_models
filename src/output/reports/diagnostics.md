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
- *Input image:* JPEG, 9,984 x 5,616 pixels (56.1 MP), 60.4 MB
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
| no concerns detected | 27    |
| concerns detected    | 6     |

Observation counts

| Observation                                                  | Count |
|--------------------------------------------------------------|-------|
| Response repeats the same text                               | 2     |
| Generation was stopped early after sustained repeated output | 2     |
| Unrecognised model control tokens remain visible             | 3     |
| Required labelled fields not detected                        | 6     |
| Response appears cut off at the token limit                  | 3     |
| Internal reasoning block appears incomplete                  | 1     |
| Conversation-role control tokens remain visible              | 2     |
| Repeated keyword entries                                     | 5     |
| Output repeats the prompt's own hint text                    | 4     |

## Triage

| Model                                                                                              | Execution | Mechanical checks | Maintainer status              | Observations                                                                                      |
|----------------------------------------------------------------------------------------------------|-----------|-------------------|--------------------------------|---------------------------------------------------------------------------------------------------|
| [mlx-community/InternVL3_5-1B-4bit](#diagnostic-mlx-community-internvl35-1b-4bit)                  | completed | major concerns    | observation needs reproduction | repeated text; stopped early: repeating; duplicate keywords                                       |
| [mlx-community/SmolVLM2-2.2B-Instruct-mlx](#diagnostic-mlx-community-smolvlm2-22b-instruct-mlx)    | completed | major concerns    | observation needs reproduction | repeated text; stopped early: repeating; duplicate keywords                                       |
| [mlx-community/llm-jp-4-vl-9b-mlx-4bit](#diagnostic-mlx-community-llm-jp-4-vl-9b-mlx-4bit)         | completed | major concerns    | observation needs reproduction | control tokens visible; labelled fields not detected                                              |
| [mlx-community/Muse-Glimmer-30B-OptiQ-4bit](#diagnostic-mlx-community-muse-glimmer-30b-optiq-4bit) | completed | major concerns    | observation needs reproduction | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible |
| [thinkingmachines/Inkling-2-Mini](#diagnostic-thinkingmachines-inkling-2-mini)                     | completed | major concerns    | observation needs reproduction | control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible |
| [mlx-community/MiniCPM-o-4_5-4bit](#diagnostic-mlx-community-minicpm-o-45-4bit)                    | completed | major concerns    | observation needs reproduction | cut off at token limit; incomplete thinking block                                                 |

## Crashes requiring action

None.

## Completed Runs with Observations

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
- *Repeated fragment:* phrase: "off off off off..."
- *Title word count:* 9
- *Keyword count:* 40
- *Keywords taken verbatim from the prompt's keyword hints:* 16
- *Percent of words in four-word runs copied from the description hint:* 14
- *Text compared with the description hint:* description
- *Duplicate keywords:* ["lights", "lights on"]
- *Resolved model revision:* f9d179a8be8ac53e96c6ee5cce8493856d4b8f09
- *Processor class:* mlx_vlm.models.internvl.processing_internvl.InternVLProcessor
- *Tokenizer class:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Image processor class:* mlx_vlm.models.internvl_chat.processor.InternVLImageProcessor
- *Image processor settings:* do_resize=true, size=448, do_center_crop=false
  (preprocessor_config.json)
- *Stop reason:* repetition_abort
- *Time to first token (s; measured: input preparation, prefill, first decode step):* 0.92
- *Peak memory at first token (GB):* 2.152
- *Tail generated tokens (id: text):* 4114: ' Off', 4114: ' Off', 4114: '
  Off', 4114: ' Off', 4114: ' Off', 4114: ' Off', 4114: ' Off', 4114: ' Off',
  4114: ' Off', 4114: ' Off'
- *Sampling settings source:* temperature: default; top_p: default; top_k:
  default; min_p: default; repetition_penalty: default
- *EOS ids declared, by file:* {"config.json text_config": 151645,
  "generation_config.json": 151645}
- *Chat template found in (the first is the one the processor uses):* chat_template.jinja
- *Post-cleanup active memory (GB):* 0.003
- *Post-cleanup cache memory (GB):* 0.0
- *Prompt tokens:* 2633
- *Prompt composition:* 2,633 = 329 text/template + 2,304 image tokens (88%;
  exact, counted by token id in the prepared input)
- *Checkpoint weights (GB):* 1.08
- *Parameter count:* 1.00B (name-estimate)
- *Quantization:* 4-bit, group 32, affine (config.json)
- *Declared context length:* 40,960 (config.json
  text_config.max_position_embeddings)
- *Load active memory vs checkpoint:* 1.00x (1.08 GB vs 1.08 GB on disk)
- *Loaded weights in memory (mx.get_array_buffer_size):* 1.08 GB; other
  load-time allocations 0.00 GB
- *Generation tokens:* 250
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
Title: Nighttime mooring of the Victoria of Wight at Portsmouth

Description: The Victoria of Wight, a hybrid-energy ferry, is moored at Portsmouth's dock, illuminated by bright lights and interior fixtures, with water reflections visible in the foreground.

Keywords: Night, Mooring, Portsmouth, Victoria of Wight, Dock, Docking, Ferry, Gangway, Harbor, Vessel, Water Transport, Hybrid Energy, GPS, 50.794167°N, 1.106944°W, Wightlink, Interior Lighting, Seascapes, Transportation, Port, Lights, Mooring Post, Water Reflections, Nighttime, Vessel Mooring, Signage, Lights, Lights on, Lights Off, Lights On, Lights Off Off, Lights On Off, Lights On Off Off, Lights On Off Off Off, Lights On Off Off Off Off, Lights On Off Off Off Off Off, Lights On Off Off Off Off Off Off, Lights On Off Off Off Off Off Off Off, Lights On Off Off Off Off Off Off Off Off, Lights On Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off Off
```

</details>

<a id="diagnostic-mlx-community-smolvlm2-22b-instruct-mlx"></a>

<details>
<summary>mlx-community/SmolVLM2-2.2B-Instruct-mlx — major concerns — repeated text; stopped early: repeating; duplicate keywords</summary>

### mlx-community/SmolVLM2-2.2B-Instruct-mlx

#### Execution and provenance

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* repeated_output, repetition_abort, duplicate_keywords
- *Arch supported by installed mlx-vlm:* yes (model_type smolvlm)
- *Family README in installed mlx-vlm:* none
- *Repeated fragment:* keyword: "ferry"
- *Title word count:* 4
- *Keyword count:* 69
- *Keywords taken verbatim from the prompt's keyword hints:* 12
- *Percent of words in four-word runs copied from the description hint:* 0
- *Text compared with the description hint:* description
- *Duplicate keywords:* ["ferry", "dock", "ship", "harbor", "mooring",
  "mooring post", "harbor scene", "nighttime", "water reflection", "water
  transport", "transportation", "vessel"]
- *Resolved model revision:* 844516024a1c4400d34489b89ee067d794e432ed
- *Processor class:* mlx_vlm.models.smolvlm.processing_smolvlm.SmolVLMProcessor
- *Tokenizer class:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Image processor class:* transformers.models.smolvlm.image_processing_pil_smolvlm.SmolVLMImageProcessorPil
- *Image processor settings:* do_resize=true, size={"longest_edge": 1536}
  (preprocessor_config.json)
- *Stop reason:* repetition_abort
- *Time to first token (s; measured: input preparation, prefill, first decode step):* 1.206
- *Peak memory at first token (GB):* 5.623
- *Tail generated tokens (id: text):* 28: ',', 31936: ' ferry', 28: ',',
  19890: ' harbor', 28: ',', 26415: ' dock', 28: ',', 4752: ' mo', 1522:
  'oring', 28: ','
- *Sampling settings source:* temperature: default; top_p: default; top_k:
  default; min_p: default; repetition_penalty: default
- *EOS ids declared, by file:* {"config.json text_config": 2}
- *Chat template found in (the first is the one the processor uses):* chat_template.json,
  tokenizer_config.json
- *Post-cleanup active memory (GB):* 0.01
- *Post-cleanup cache memory (GB):* 0.0
- *Prompt tokens:* 1433
- *Prompt composition:* 1,433 = 380 text/template + 1,053 image tokens (73%;
  exact, counted by token id in the prepared input)
- *Checkpoint weights (GB):* 4.49
- *Parameter count:* 2.20B (name-estimate)
- *Declared context length:* 8,192 (config.json
  text_config.max_position_embeddings)
- *Load active memory vs checkpoint:* 1.00x (4.50 GB vs 4.49 GB on disk)
- *Loaded weights in memory (mx.get_array_buffer_size):* 4.49 GB; other
  load-time allocations 0.01 GB
- *Generation tokens:* 200
- *Configured EOS token ID:* 49279
- *Configured EOS token:* &lt;end_of_utterance&gt;
- *Model reproduction flags:* --model mlx-community/SmolVLM2-2.2B-Instruct-mlx
  --max-tokens 1000 --temperature 0.0 --revision
  844516024a1c4400d34489b89ee067d794e432ed --trust-remote-code --seed 0
  --prefill-step-size 2048
- *System pressure snapshots (before/after; cannot rule out transient pressure during inference):* CPU
  speed limit min 100% over 2 sample(s); memory pressure max level 1 over 2
  sample(s); power: AC over 2 sample(s); thermal state max fair over 2
  sample(s); GPU activity outside harness inference: max 0% at 2 instantaneous
  check(s); activity between checks is not observed; mode snapshot

#### Complete output

```text
 Title: Wightlink Victoria of Wight
Description: A large ferry is docked at night in Portsmouth.
Keywords: Wightlink, Victoria of Wight, ferry, dock, night, water, ship, harbor, mooring, mooring post, harbor scene, nighttime, water reflection, water transport, ship, transportation, vessel, ferry, harbor, dock, mooring, mooring post, harbor scene, nighttime, water reflection, water transport, ship, transportation, vessel, ferry, harbor, dock, mooring, mooring post, harbor scene, nighttime, water reflection, water transport, ship, transportation, vessel, ferry, harbor, dock, mooring, mooring post, harbor scene, nighttime, water reflection, water transport, ship, transportation, vessel, ferry, harbor, dock, mooring, mooring post, harbor scene, nighttime, water reflection, water transport, ship, transportation, vessel, ferry, harbor, dock, mooring,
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
- *Time to first token (s; measured: input preparation, prefill, first decode step):* 1.562
- *Peak memory at first token (GB):* 6.793
- *Tail generated tokens (id: text):* 1958: ' ship', 24629: ' dock', 883:
  'ed', 657: ' at', 616: ' a', 1043: ' night', 736: ' time', 4804: ' port',
  611: '.', 2: ''
- *Sampling settings source:* temperature: default; top_p: default; top_k:
  default; min_p: default; repetition_penalty: default
- *generation_config.json settings not applied (by mlx-vlm or the harness):* {"max_new_tokens":
  256}
- *EOS ids declared, by file:* {"config.json": [2, 2],
  "generation_config.json": [2, 2]}
- *Chat template found in (the first is the one the processor uses):* chat_template.jinja
- *Post-cleanup active memory (GB):* 0.013
- *Post-cleanup cache memory (GB):* 0.0
- *Prompt tokens:* 2711
- *Prompt composition:* 2,711 = 407 text/template + 2,304 image tokens (85%;
  exact, counted by token id in the prepared input)
- *Checkpoint weights (GB):* 5.68
- *Parameter count:* 9.00B (name-estimate)
- *Quantization:* 4-bit, group 64, affine (config.json)
- *Load active memory vs checkpoint:* 1.00x (5.69 GB vs 5.68 GB on disk)
- *Loaded weights in memory (mx.get_array_buffer_size):* 5.68 GB; other
  load-time allocations 0.01 GB
- *Generation tokens:* 19
- *Configured EOS token ID:* 2
- *Configured EOS token:* &lt;|return|&gt;
- *Model reproduction flags:* --model mlx-community/llm-jp-4-vl-9b-mlx-4bit
  --max-tokens 1000 --temperature 0.0 --revision
  9c056d48b1e611dc586139a5deb927ae363cfe6f --trust-remote-code --seed 0
  --prefill-step-size 2048
- *System pressure snapshots (before/after; cannot rule out transient pressure during inference):* CPU
  speed limit min 100% over 2 sample(s); memory pressure max level 1 over 2
  sample(s); power: AC over 2 sample(s); thermal state max fair over 2
  sample(s); GPU activity outside harness inference: max 0% at 2 instantaneous
  check(s); activity between checks is not observed; mode snapshot

#### Complete output

```text
<|channel|> analysis<|message|> The image shows a large white ship docked at a night time port.
```

</details>

<a id="diagnostic-mlx-community-muse-glimmer-30b-optiq-4bit"></a>

<details>
<summary>mlx-community/Muse-Glimmer-30B-OptiQ-4bit — major concerns — control tokens visible; labelled fields not detected; cut off at token limit; role tokens visible</summary>

### mlx-community/Muse-Glimmer-30B-OptiQ-4bit

#### Execution and provenance

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* missing_requested_sections, token_cap_truncation,
  unexpected_special_token, role_boundary_token_present
- *Arch supported by installed mlx-vlm:* yes (model_type muse_glimmer)
- *Family README in installed mlx-vlm:* none
- *Labelled fields not detected:* ["title", "description"]
- *Unexpected special tokens:* ["&lt;|message|&gt;"]
- *Role-boundary tokens in output:* ["&lt;|message|&gt;"]
- *Title word count:* 0
- *Keyword count:* 1
- *Keywords taken verbatim from the prompt's keyword hints:* 0
- *Token-cap degradation evidence:* ["missing_sections"]
- *Special tokens emitted (by token id):* ["&lt;|message|&gt;"]
- *Resolved model revision:* 865ee8de65799cc4ee406587e4b607063708f358
- *Processor class:* mlx_vlm.models.muse_glimmer.processing_muse_glimmer.MuseGlimmerProcessor
- *Tokenizer class:* transformers.tokenization_utils_tokenizers.TokenizersBackend
- *Image processor class:* mlx_vlm.models.muse_glimmer.processing_muse_glimmer.MuseGlimmerImageProcessor
- *Image processor settings:* patch_size=14, merge_size=2,
  temporal_patch_size=2 (processor default)
- *Stop reason:* max_tokens
- *Time to first token (s; measured: input preparation, prefill, first decode step):* 8.308
- *Peak memory at first token (GB):* 25.459
- *Tail generated tokens (id: text):* 24: ',', 23347: ' hybrid', 98556: '
  ferry', 368: '\n\n', 57051: "That's", 220: ' ', 981: '14', 26: '.', 47855: '
  Ensure', 31575: ' comma'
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
- *Prompt tokens:* 4433
- *Prompt composition:* 4,433 = 353 text/template + 4,080 image tokens (92%;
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
  sample(s); power: AC over 2 sample(s); thermal state max fair over 2
  sample(s); GPU activity outside harness inference: max 0% at 2 instantaneous
  check(s); activity between checks is not observed; mode snapshot

#### Complete output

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
- *Labelled fields not detected:* ["title", "description", "keywords"]
- *Unexpected special tokens:* ["&lt;|message_model|&gt;",
  "&lt;|content_thinking|&gt;"]
- *Role-boundary tokens in output:* ["&lt;|message_model|&gt;"]
- *Percent of words in four-word runs copied from the description hint:* 5
- *Text compared with the description hint:* answer
- *Token-cap degradation evidence:* ["missing_sections"]
- *Special tokens emitted (by token id):* ["&lt;|message_model|&gt;",
  "&lt;|content_thinking|&gt;"]
- *Resolved model revision:* c9d028302cd0f035fdf8e7e91f089a4ce94d2195
- *Processor class:* mlx_vlm.models.inkling2.processing_inkling2.Inkling2Processor
- *Tokenizer class:* mlx_vlm.models.inkling2.processing_inkling2._Inkling2Tokenizer
- *Image processor class:* mlx_vlm.models.inkling2.processing_inkling2.Inkling2ImageProcessor
- *Image processor settings:* size={"height": 40, "width": 40}
  (processor_config.json image_processor)
- *Stop reason:* max_tokens
- *Time to first token (s; measured: input preparation, prefill, first decode step):* 83.332
- *Peak memory at first token (GB):* 35.263
- *Tail generated tokens (id: text):* 12: '-', 68073: '18', 151405: ' unique',
  157245: ' comma', 12: '-', 101417: 'separated', 13: '.', 179196: ' Must',
  154154: ' cover', 151004: ' context'
- *Checkpoint-declared sampling (generation_config.json):* do_sample True;
  temperature 1.0
- *Sampling settings source:* temperature: generation_config; top_p: default;
  top_k: default; min_p: default; repetition_penalty: default
- *EOS ids declared, by file:* {"config.json": 200006,
  "generation_config.json": 200006}
- *Chat template found in (the first is the one the processor uses):* chat_template.jinja
- *Post-cleanup active memory (GB):* 0.017
- *Post-cleanup cache memory (GB):* 0.0
- *Prompt tokens:* 35605
- *Prompt composition:* 35,605 = 355 text/template + 35,250 image tokens (99%;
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
  c9d028302cd0f035fdf8e7e91f089a4ce94d2195 --trust-remote-code --seed 0
  --prefill-step-size 2048 --top-p 1.0 --top-k 0
- *System pressure snapshots (before/after; cannot rule out transient pressure during inference):* CPU
  speed limit min 100% over 2 sample(s); memory pressure max level 1 over 2
  sample(s); power: AC over 2 sample(s); thermal state max fair over 2
  sample(s); GPU activity outside harness inference: max 0% at 2 instantaneous
  check(s); activity between checks is not observed; mode snapshot

#### Complete output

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

<a id="diagnostic-mlx-community-minicpm-o-45-4bit"></a>

<details>
<summary>mlx-community/MiniCPM-o-4_5-4bit — major concerns — cut off at token limit; incomplete thinking block</summary>

### mlx-community/MiniCPM-o-4_5-4bit

#### Execution and provenance

- *Execution:* completed
- *Mechanical checks:* major concerns
- *Assessment:* General checks + metadata fields and duplicate keywords;
  length limits and factual accuracy not assessed
- *Maintainer status:* observation needs reproduction
- *Observations:* token_cap_truncation, thinking_trace_incomplete
- *Arch supported by installed mlx-vlm:* yes (model_type minicpmo)
- *Family README in installed mlx-vlm:* mlx_vlm/models/minicpmo/README.md
  (read before filing)
- *Thinking trace markers:* ["&lt;think&gt;"]
- *Title word count:* 9
- *Keyword count:* 28
- *Keywords taken verbatim from the prompt's keyword hints:* 15
- *Percent of words in four-word runs copied from the description hint:* 22
- *Text compared with the description hint:* description
- *Token-cap degradation evidence:* ["incomplete_thinking_trace"]
- *Resolved model revision:* 592c09d85e7bffbc8f8e45a417aa8e9a96119814
- *Processor class:* mlx_vlm.models.minicpmo.processing_minicpmo.MiniCPMOProcessor
- *Tokenizer class:* transformers.models.qwen2.tokenization_qwen2.Qwen2Tokenizer
- *Image processor class:* mlx_vlm.models.minicpmo.processing_minicpmo.MiniCPMOImageProcessor
- *Image processor settings:* patch_size=14 (processor_config.json
  image_processor)
- *Stop reason:* max_tokens
- *Time to first token (s; measured: input preparation, prefill, first decode step):* 0.723
- *Peak memory at first token (GB):* 6.974
- *Tail generated tokens (id: text):* 20844: ' keywords', 7241: ' unless',
  279: ' the', 2168: ' image', 4933: ' shows', 432: ' it', 13: '.', 576: '
  The', 2168: ' image', 2578: ' might'
- *Checkpoint-declared sampling (generation_config.json):* do_sample True;
  temperature 0.6; top_p 0.95; top_k 20
- *Sampling settings source:* temperature: generation_config; top_p:
  generation_config; top_k: generation_config; min_p: default;
  repetition_penalty: default
- *EOS ids declared, by file:* {"config.json": [151645, 151643],
  "generation_config.json": [151645, 151643]}
- *Chat template found in (the first is the one the processor uses):* chat_template.jinja
- *Post-cleanup active memory (GB):* 0.005
- *Post-cleanup cache memory (GB):* 0.0
- *Prompt tokens:* 392
- *Prompt composition:* 392 = 327 text/template (tokenizer-exact) + 65
  non-text (17%, image/audio expansion)
- *Checkpoint weights (GB):* 6.14
- *Quantization:* 4-bit, group 64, affine (config.json)
- *Declared context length:* 40,960 (config.json max_position_embeddings)
- *Load active memory vs checkpoint:* 1.00x (6.15 GB vs 6.14 GB on disk)
- *Loaded weights in memory (mx.get_array_buffer_size):* 6.14 GB; other
  load-time allocations 0.00 GB
- *Generation tokens:* 1000
- *Configured EOS token ID:* 151645
- *Configured EOS token:* &lt;|im_end|&gt;
- *Auto thinking budget:* not applied: rendered prompt did not pre-open a
  thinking block
- *Model reproduction flags:* --model mlx-community/MiniCPM-o-4_5-4bit
  --max-tokens 1000 --temperature 0.6 --revision
  592c09d85e7bffbc8f8e45a417aa8e9a96119814 --trust-remote-code --seed 0
  --prefill-step-size 2048 --top-p 0.95 --top-k 20
- *System pressure snapshots (before/after; cannot rule out transient pressure during inference):* CPU
  speed limit min 100% over 2 sample(s); memory pressure max level 1 over 2
  sample(s); power: AC over 2 sample(s); thermal state max fair over 2
  sample(s); GPU activity outside harness inference: max 0% at 2 instantaneous
  check(s); activity between checks is not observed; mode snapshot

#### Complete output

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

## Indeterminate Attempts

None.

## Model Answer-Format and Hint-Reuse Notes (not maintainer issues)

Answer-format observations (missing fields, constraint counts, instruction
echo, cap hits) and hint reuse (text or keywords repeated from the prompt's
hints, which is allowed and not in itself a fault) inform model selection;
complete evidence is in the model gallery.

| Model                                         | Mechanical checks | Observations                             |
|-----------------------------------------------|-------------------|------------------------------------------|
| mlx-community/FastVLM-0.5B-bf16               | major concerns    | labelled fields not detected             |
| mlx-community/MolmoPoint-8B-4bit              | major concerns    | labelled fields not detected             |
| mlx-community/nanoLLaVA-1.5-4bit              | major concerns    | labelled fields not detected             |
| mlx-community/diffusiongemma-26B-A4B-it-mxfp8 | concerns detected | duplicate keywords; prompt hint repeated |
| mlx-community/Phi-3.5-vision-instruct-bf16    | concerns detected | duplicate keywords                       |
| mlx-community/Qwen3.6-35B-A3B-4bit            | concerns detected | duplicate keywords                       |
| mlx-community/granite-4.0-3b-vision-4bit      | concerns detected | prompt hint repeated                     |
| mlx-community/MiniCPM-V-4.7-1B-4bit           | concerns detected | prompt hint repeated                     |
| sahilchachra/LensVLM-9B-MXFP4                 | concerns detected | prompt hint repeated                     |

## Context for completions without detected concerns

<details>
<summary>Completions without detected concerns</summary>

| Model                                                       | Runtime identity                                             | Performance                                           |
|-------------------------------------------------------------|--------------------------------------------------------------|-------------------------------------------------------|
| ibm-granite/granite-vision-4.1-4b                           | rev 12e928afb004; Granite4VisionProcessor; stop completed    | 1528 prompt / 90 generated; 64.4 tok/s; 9.8 GB peak   |
| LiquidAI/LFM2.5-VL-450M-MLX-bf16                            | rev ed71acdae079; Lfm2VlProcessor; stop completed            | 2636 prompt / 91 generated; 516 tok/s; 1.7 GB peak    |
| mlx-community/AREX-2-4bit                                   | rev 02551ee54839; Qwen3VLProcessor; stop completed           | 16704 prompt / 694 generated; 29.5 tok/s; 21 GB peak  |
| mlx-community/aya-vision-8b-4bit                            | rev 3e679b3e08f0; AyaVisionOutputProcessor; stop completed   | 2439 prompt / 126 generated; 100.0 tok/s; 6.5 GB peak |
| mlx-community/ERNIE-4.5-VL-28B-A3B-Thinking-4bit            | rev 846ea5576854; Ernie4_5_VLProcessor; stop completed       | 1618 prompt / 573 generated; 136 tok/s; 19 GB peak    |
| mlx-community/gemma-4-12B-it-4bit                           | rev 73bcf09092aa; Gemma4UnifiedProcessor; stop completed     | 605 prompt / 116 generated; 62.2 tok/s; 7.8 GB peak   |
| mlx-community/gemma-4-26b-a4b-it-4bit                       | rev 0d77464eeb23; Gemma4Processor; stop completed            | 605 prompt / 97 generated; 124 tok/s; 16 GB peak      |
| mlx-community/gemma-4-e4b-it-4bit                           | rev 475b9088d297; Gemma4Processor; stop completed            | 601 prompt / 85 generated; 122 tok/s; 5.9 GB peak     |
| mlx-community/GLM-4.6V-Flash-4bit                           | rev bd7b20686e8c; Glm46VProcessor; stop completed            | 6339 prompt / 521 generated; 74.2 tok/s; 8.8 GB peak  |
| mlx-community/InternVL3-14B-4bit                            | rev 26328eaab82c; InternVLChatProcessor; stop completed      | 2630 prompt / 111 generated; 56.5 tok/s; 10 GB peak   |
| mlx-community/LFM2.5-VL-3B-OptiQ-4bit                       | rev b6311011d95c; Lfm2VlProcessor; stop completed            | 2628 prompt / 117 generated; 213 tok/s; 3.9 GB peak   |
| mlx-community/MiniCPM-V-4.7-35B-A3B-4bit                    | rev 0e3b706c1599; MiniCPMV4_7Processor; stop completed       | 941 prompt / 917 generated; 86.8 tok/s; 25 GB peak    |
| mlx-community/Ministral-3-14B-Instruct-2512-mxfp4           | rev 7c992876448f; Mistral3Processor; stop completed          | 2593 prompt / 114 generated; 67.0 tok/s; 12 GB peak   |
| mlx-community/Ministral-3-3B-Instruct-2512-4bit             | rev a962dcb09eee; Mistral3Processor; stop completed          | 2592 prompt / 119 generated; 194 tok/s; 6.4 GB peak   |
| mlx-community/Mistral-Small-4-119B-2603-4bit                | rev 87b124920773; Mistral3Processor; stop completed          | 2072 prompt / 106 generated; 80.1 tok/s; 71 GB peak   |
| mlx-community/Molmo2-8B-4bit                                | rev 4fcbe9265776; Molmo2Processor; stop completed            | 1529 prompt / 155 generated; 71.5 tok/s; 8.1 GB peak  |
| mlx-community/North-Micro-Vision-Instruct-4bit              | rev 87466363e6c5; CohereCompassProcessor; stop completed     | 4065 prompt / 163 generated; 214 tok/s; 3.8 GB peak   |
| mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit              | rev 93b3cbddd65e; Qwen3OmniMoeProcessor; stop completed      | 12844 prompt / 119 generated; 74.4 tok/s; 26 GB peak  |
| mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit                | rev 0555d34cb1ed; Qwen3VLProcessor; stop completed           | 16648 prompt / 134 generated; 92.8 tok/s; 23 GB peak  |
| mlx-community/Qwen3-VL-8B-Instruct-4bit                     | rev defcdea7cc7a; Qwen3VLProcessor; stop completed           | 16648 prompt / 108 generated; 70.4 tok/s; 11 GB peak  |
| mlx-community/Qwen3.5-35B-A3B-4bit                          | rev 1e20fd8d4205; Qwen3VLProcessor; stop completed           | 16662 prompt / 938 generated; 116 tok/s; 25 GB peak   |
| mlx-community/Qwen3.8-27B-nvfp4                             | rev f9cb64950546; Qwen3VLProcessor; stop completed           | 16704 prompt / 958 generated; 27.9 tok/s; 21 GB peak  |
| nativ-community/Mage-VL-OptiQ-4bit                          | rev 4f0a424370e5; MageVLProcessor; stop completed            | 4157 prompt / 120 generated; 132 tok/s; 5.4 GB peak   |
| nativ-community/Mistral-Small-3.2-24B-Instruct-2506-4bit    | rev bdbeb0d8c89e; Mistral3Processor; stop completed          | 1123 prompt / 94 generated; 35.8 tok/s; 18 GB peak    |
| nativ-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit | rev 75c89904e1c2; NemotronHNanoOmniProcessor; stop completed | 3651 prompt / 890 generated; 163 tok/s; 23 GB peak    |
| nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4         | rev ae1368329b1f; NemotronHNanoOmniProcessor; stop completed | 3650 prompt / 919 generated; 30.5 tok/s; 87 GB peak   |
| TechnoBaptist/Ternary-Bonsai-2-27B-mlx-2bit                 | rev 498775b03b55; Qwen3VLProcessor; stop completed           | 16704 prompt / 774 generated; 35.0 tok/s; 17 GB peak  |

</details>

## Shared Reproduction and Provenance

### Reproduction inputs

- *Image format:* JPEG
- *Image dimensions:* 9,984 x 5,616 pixels
- *Image size:* 60,414,119 bytes
- *Image SHA-256:* 50066338707e261bec4fa191aadec08be68b15c0b6e77c5e0b75d2225f06c00a

<details>
<summary>Exact prompt</summary>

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

The original local input is not published, so this report does not claim a
complete reproduction command. Use a shareable equivalent image or add the
original image before filing.

- *Retained preview:* <https://raw.githubusercontent.com/jrp2014/check_models/main/src/output/reports/assets/source-image-5f12471ad0289aec.jpg>
- *Preview dimensions:* 1,024 x 576 pixels
- *Preview size:* 109,156 bytes
- *Preview SHA-256:* 5f12471ad0289aec014c2f883b22a211222a6d5ed26e003d1cbfb5289d5642ed

Shareable stand-in: the retained gallery preview is a downscaled re-encoding
of the original, so an observation reproduced on it must be reported as
reproduced on the preview, not on the exact inference input. The asset is
named by its digest, so later sweeps never replace it; the URL resolves once
this run's artifacts are committed. Download and verify it, then run one
native mlx-vlm process.

```bash
set -euo pipefail
curl --fail --location --output repro-image.jpg https://raw.githubusercontent.com/jrp2014/check_models/main/src/output/reports/assets/source-image-5f12471ad0289aec.jpg
printf '%s\n' '5f12471ad0289aec014c2f883b22a211222a6d5ed26e003d1cbfb5289d5642ed  repro-image.jpg' | shasum -a 256 --check
python -m mlx_vlm.generate --verbose --model MODEL_ID --image repro-image.jpg --prompt 'Create British-English catalogue metadata from the image and supplied context.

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
Keywords:' --max-tokens 1000 --temperature 0.0 --revision RESOLVED_REVISION --trust-remote-code --seed 0 --prefill-step-size 2048
```

To use a model's reproduction flags, keep the shared command's --verbose,
--image and --prompt arguments and replace all its other arguments with those
flags.

### Highlighted model revisions

| Model                                     | Resolved revision                        |
|-------------------------------------------|------------------------------------------|
| mlx-community/InternVL3_5-1B-4bit         | f9d179a8be8ac53e96c6ee5cce8493856d4b8f09 |
| mlx-community/SmolVLM2-2.2B-Instruct-mlx  | 844516024a1c4400d34489b89ee067d794e432ed |
| mlx-community/llm-jp-4-vl-9b-mlx-4bit     | 9c056d48b1e611dc586139a5deb927ae363cfe6f |
| mlx-community/Muse-Glimmer-30B-OptiQ-4bit | 865ee8de65799cc4ee406587e4b607063708f358 |
| thinkingmachines/Inkling-2-Mini           | c9d028302cd0f035fdf8e7e91f089a4ce94d2195 |
| mlx-community/MiniCPM-o-4_5-4bit          | 592c09d85e7bffbc8f8e45a417aa8e9a96119814 |

### Components and system

| Component                  | Value                                                                                                                                           |
|----------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| mlx-vlm                    | 0.8.3                                                                                                                                           |
| mlx-vlm source revision    | d3effe6db7dbb16747529738b985709da36b864f                                                                                                        |
| mlx                        | 0.33.0.dev20261204+f581aec46                                                                                                                    |
| mlx source revision        | f581aec46                                                                                                                                       |
| mlx-audio                  | 0.6.9                                                                                                                                           |
| transformers               | 5.26.0                                                                                                                                          |
| tokenizers                 | 0.23.3                                                                                                                                          |
| huggingface-hub            | 2.5.0                                                                                                                                           |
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
| MLX Metallib               | ~/Documents/AI/mlx/mlx/python/mlx/lib/mlx.metallib (228,057,088 bytes, sha256=170d044d285a1bfec6317b74bd0f3f21ef912ee5f9e773711367403d2c94eb1c) |
| MLX libmlx.dylib           | ~/Documents/AI/mlx/mlx/python/mlx/lib/libmlx.dylib (22,392,368 bytes, sha256=76035211f370bf224cfe4e7648835795a27a20a9179db664168898a3031bc8f1)  |
| RAM                        | 128.0 GB                                                                                                                                        |
<!-- markdownlint-enable MD004 MD037 -->
