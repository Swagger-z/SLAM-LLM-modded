# Pinyin-ASR Migration Plan

## Scope

Migrate the custom Pinyin-guided ASR work from `SLAM-LLM-elder_modified/examples/asr_librispeech` into the newer `SLAM-LLM_latest/examples/aispeech_asr` example while preserving the newer large-scale training architecture.

This first pass is inspection and planning only. No source code changes are included in this step.

## Repositories Inspected

- Old modified repo: `SLAM-LLM-elder_modified`
- New repo: `SLAM-LLM_latest`
- Old example: `examples/asr_librispeech`
- New example: `examples/aispeech_asr`
- Relevant shared modules:
  - `src/slam_llm/datasets/speech_dataset.py`
  - `src/slam_llm/datasets/speech_dataset_large.py`
  - `src/slam_llm/models/encoder.py`
  - `src/slam_llm/models/slam_model.py`
  - `src/slam_llm/utils/deepspeed_utils.py`

## Old Features Discovered

### Pinyin-Guided Supervision

Old dataset variants under `examples/asr_librispeech/datasets` build Qwen-style conversations around audio placeholders and train the target as both Pinyin and text:

- `predict_pinyin_dataset.py`
  - Requires a `pinyin` field in each JSONL sample.
  - Builds Qwen chat pieces with `<|im_start|>system`, `<|im_start|>user`, audio, and `<|im_start|>assistant`.
  - Supports target formats such as:
    - `pinyin <|txt|> text`
    - `Pinyin:{pinyin} Text:{target}`
    - phonetic-symbol variants.
  - Contains a `prompt_template_path` debug/export hook.

- `pinyin_fuzz_dataset.py`
  - Adds training-time Pinyin corruption.
  - Uses `local/pinyin_fuzz.py::PinyinConfusionSet`.
  - Applies configurable confusion, deletion, and insertion probabilities:
    - `pinyin_confusion_prob`
    - `pinyin_delete_prob`
    - `pinyin_insert_prob`
  - Uses filler syllables for insertion.
  - Only fuzzes during non-inference mode.

- `wo_qwen_template.py`
  - Similar Pinyin supervision, but bypasses the explicit Qwen conversion helper.
  - Still relies on `pinyin` sample fields and Pinyin+text targets.

### Hotword / Contextual ASR

Old hotword datasets implement contextual prompting:

- `hotwords_dataset.py`
  - Selects hotwords from the ground-truth label.
  - Supports Chinese tokenization with `jieba`.
  - Supports English n-gram selection.
  - Uses prompt text like "hotwords list might include distractors".
  - Has `infer_type=nobias` to disable biasing.

- `hotwords_more_dataset.py`
  - Extends hotword prompting with distractor vocabulary loading.
  - Config knobs include:
    - `language`
    - `num_hotwords_per_sample`
    - `distractor_path`
    - `num_distractors`
  - Randomly mixes true hotwords and distractors.

### Data/Prompt Shape

The old custom datasets generally use normal JSONL fields:

- `key`
- `source`
- `target`
- `pinyin`
- optional `context`
- optional hotword-related fields

They construct token sequences by interleaving text pieces and one speech placeholder, then mask labels so only assistant target tokens contribute to loss.

### Inference Scripts

Old decode scripts contain manual Qwen prompt construction and local checkpoint paths. Useful behavior to migrate conceptually:

- Accept `pinyin` or `decode_pinyin` from test samples.
- Build prompts that can include Pinyin hints.
- Decode output may include combined Pinyin/text formats needing post-processing.

The scripts themselves contain hard-coded local paths and should not be copied.

### Local Utilities

Potentially reusable utilities:

- `examples/asr_librispeech/local/pinyin_fuzz.py`
  - Contains a small self-contained `PinyinConfusionSet`.
- Hotword filtering scripts in `scripts/decode/`
  - Rich but experimental.
  - Include hard-coded/debug behavior and should be treated as optional post-processing references, not training-path code.

### Shared `src` Differences

The old shared `src` changes are not a clean migration target:

- Old `speech_dataset.py` had piece-based prompt construction, optional `speech_position`, and TextGrid/audio masking experiments.
- New `speech_dataset_large.py` is the important large-scale path and already supports iterable multitask loading, prompt injection, distributed worker/rank sharding, and dynamic frame batching.
- New `deepspeed_utils.py` includes dynamic batching support and uneven workload joining logic absent in the old version.
- New `encoder.py`/`slam_model.py` include newer encoder support and generation defaults. Old projector preload and ESPnet pieces are not directly tied to Pinyin-ASR.

Conclusion: avoid touching shared `src/slam_llm` unless later smoke tests prove a generic hook is impossible under `examples/aispeech_asr`.

## New Architecture To Preserve

`examples/aispeech_asr` is already designed for large-scale ASR:

- `src/slam_llm/datasets/speech_dataset_large.py`
  - Iterable dataset, not eager full-list loading.
  - Reads `multitask.jsonl` from a train/dev/test directory.
  - Uses process rank and DataLoader worker id to shard samples.
  - Supports `kaldiio` ark paths.
  - Supports dynamic frame batching via `MultiTaskDynamicBatchDataset`.
  - Supports task-specific prompt selection from `multiprompt.jsonl`.
  - Supports prompt info injection for `append_info_tasks`, currently including `hotword`.

- `examples/aispeech_asr/aispeech_asr_config.py`
  - Defines dynamic batching, prompt path, append-info tasks, model, LoRA, and DeepSpeed config.

- `examples/aispeech_asr/finetune_deepspeed.py` and `finetune_torchrun.py`
  - Use shared pipeline entrypoints.

- `examples/aispeech_asr/inference_batch.py` and `inference_batch_deepspeed.py`
  - Use shared batch inference pipelines.

The migration should extend this multitask interface rather than replace it with the old map-style datasets.

## Proposed Migration Design

### 1. Add Local Pinyin Utilities Under `examples/aispeech_asr`

Create an example-local utility module, likely:

- `examples/aispeech_asr/dataset/pinyin_utils.py`

Responsibilities:

- `PinyinConfusionSet`
- `fuzz_pinyin(pinyin, confusion_prob, delete_prob, insert_prob, filler_pinyins, rng)`
- formatting helpers for Pinyin/text targets
- no hard-coded absolute paths
- optional dependency-free implementation

This keeps the custom logic local to the example and avoids polluting `src/slam_llm`.

### 2. Add an AISpeech-Compatible Dataset Wrapper

Preferred location:

- `examples/aispeech_asr/dataset/pinyin_multitask_dataset.py`

This should subclass or lightly wrap the new large-scale iterable design, preserving:

- rank/worker sharding
- `multitask.jsonl` directory format
- dynamic batching
- audio loading path
- `append_info_tasks`
- collator output contract

Feature additions:

- Recognize Pinyin tasks, for example:
  - `ASR_PY`
  - `pinyin_asr`
  - `pinyin_hint`
  - exact names can be finalized during implementation.
- Read `pinyin` or `decode_pinyin` from each item when present.
- Inject Pinyin into prompt templates when the selected prompt contains `{}` or a named placeholder such as `{pinyin}`.
- Optionally produce combined targets:
  - plain text only
  - `pinyin <|txt|> text`
  - `Pinyin:{pinyin} Text:{target}`
- Apply Pinyin fuzz only for training and only when enabled.
- Preserve regular ASR and existing hotword samples unchanged.

If the current `speech_dataset_large.py` can support this with a small local factory and helper, avoid modifying `src`.

### 3. Extend Config Locally

Update `examples/aispeech_asr/aispeech_asr_config.py` in a later implementation step with optional fields only:

- `pinyin_field: str = "pinyin"`
- `decode_pinyin_field: str = "decode_pinyin"`
- `pinyin_tasks: List[str] = ...`
- `pinyin_target_format: str = "pinyin_txt"` or `"labeled"`
- `enable_pinyin_fuzz: bool = False`
- `pinyin_confusion_prob: float = 0.0`
- `pinyin_delete_prob: float = 0.0`
- `pinyin_insert_prob: float = 0.0`
- `pinyin_prompt_info_key: str = "pinyin"`

Default values should preserve current AISpeech behavior.

### 4. Extend Prompt Examples

Update later:

- `examples/aispeech_asr/conf/prompt.yaml`
- `examples/aispeech_asr/README.md`
- `examples/aispeech_asr/README_zh.md`

Add example prompt lines for `multiprompt.jsonl`, such as:

```json
{"task": "pinyin_asr", "prompt": "Please transcribe the speech. The Pinyin hint is: {}."}
{"task": "pinyin_predict", "prompt": "Please output Pinyin and text for the speech."}
```

Add `multitask.jsonl` examples with `pinyin`.

### 5. Keep Hotword Migration Minimal

The new AISpeech dataset already has first-class task-specific prompt injection for hotwords:

```json
{"task": "hotword", "prompt": "Transcribe speech to text, follow words may occur:{}."}
```

Migration should not port old `hotwords_dataset.py` wholesale. Instead:

- Keep existing explicit `hotword` field support.
- Optionally add a small training-time hotword augmentation mode later if needed:
  - sample hotwords from target
  - add distractors from a provided path
  - inject through the existing `append_info_tasks` mechanism

This can be a second-stage feature because server data can also precompute hotwords into `multitask.jsonl`.

### 6. Inference Compatibility

Batch inference should continue using the existing AISpeech dataset contract.

Add later only if needed:

- Ensure test samples can carry `pinyin` or `decode_pinyin`.
- Ensure prompt construction can inject Pinyin hints in inference mode.
- Optionally add a lightweight post-processor for combined `Pinyin:... Text:...` outputs.

Do not port old manual decode scripts with hard-coded paths.

## Candidate Files For Later Implementation

Expected new/changed files in `SLAM-LLM_latest`:

- New:
  - `examples/aispeech_asr/dataset/pinyin_utils.py`
  - `examples/aispeech_asr/dataset/pinyin_multitask_dataset.py`
  - optionally `examples/aispeech_asr/tests/` or a tiny smoke-test script

- Modify:
  - `examples/aispeech_asr/aispeech_asr_config.py`
  - `examples/aispeech_asr/conf/prompt.yaml`
  - `examples/aispeech_asr/README.md`
  - `examples/aispeech_asr/README_zh.md`
  - scripts only to add commented/example overrides, not machine-specific paths

- Avoid unless absolutely necessary:
  - `src/slam_llm/datasets/speech_dataset_large.py`
  - `src/slam_llm/models/encoder.py`
  - `src/slam_llm/models/slam_model.py`
  - `src/slam_llm/utils/deepspeed_utils.py`

## Compatibility Risks

- **Encoding issues in old files**: Several old files render with mojibake in comments and sample strings. Only ASCII/code behavior should be migrated unless original Chinese text is verified from data.
- **Target format ambiguity**: Old experiments used multiple output formats. A single config-controlled format must be chosen before training.
- **Pinyin tokenization**: Pinyin with tones or non-ASCII tone marks may tokenize differently across Qwen/Vicuna tokenizers. Smoke tests should inspect token lengths and label masks.
- **Prompt formatting**: New AISpeech `prompt_style` currently uses positional `{}` formatting. Named placeholders such as `{pinyin}` need careful implementation to avoid breaking existing hotword prompts.
- **Iterable dataset behavior**: Any new dataset must preserve worker/rank sharding and dynamic batching, otherwise large-scale training may duplicate or skip samples.
- **Hotword augmentation timing**: Old hotword selection happened at collate time across the batch. Recreating that exactly could conflict with iterable/dynamic batching; explicit per-sample hotword fields are safer.
- **Inference target handling**: Inference mode currently yields plain `target`; combined Pinyin/text targets may require post-processing for WER/CER.
- **Dependencies**: Old code references `textgrid`, `jieba`, `Levenshtein`, and local path hacks. Avoid mandatory new dependencies unless guarded and documented.

## Smoke Test Plan For Implementation Phase

No large training jobs.

Recommended checks after implementation:

1. Static import checks:
   - Import `aispeech_asr_config`.
   - Import the new Pinyin dataset factory.
   - Import Pinyin utility functions.

2. Tiny fixture dataset:
   - Create temporary `multitask.jsonl` and `multiprompt.jsonl`.
   - Include one normal ASR item, one hotword item, and one Pinyin item.
   - Use a tiny generated wav or a monkeypatched audio loader if external audio dependencies are unavailable.

3. Dataset iteration:
   - Iterate a few samples with `split=train`.
   - Verify required keys:
     - `input_ids`
     - `labels`
     - `attention_mask`
     - `audio` or `audio_mel`
     - `audio_length`

4. Collator/dynamic batch:
   - Collate a tiny batch.
   - Verify `modality_mask` covers the audio placeholder span.
   - Verify non-target prompt/audio labels are `-100`.

5. Inference mode:
   - Verify `keys` and `targets` survive collate.
   - Verify Pinyin prompt injection works without adding target text to input.

6. Config smoke:
   - Run `python examples/aispeech_asr/finetune_torchrun.py --help` or an equivalent Hydra parse/import check if dependencies allow.

## TODOs For Server Training

- Decide canonical Pinyin target format before full training.
- Prepare AISpeech-format `multitask.jsonl` with `pinyin` fields and optional `hotword` fields.
- Prepare `multiprompt.jsonl` with Pinyin and hotword task prompts.
- Decide whether Pinyin fuzzing should be enabled for first run.
- Verify tokenizer special handling for `<|txt|>`, `Pinyin:`, or any custom delimiters.
- Run a tiny single-GPU overfit/debug job on the server before distributed training.
- Run short DeepSpeed dynamic-batching smoke test across multiple GPUs to confirm no rank hangs.
- Define evaluation post-processing for combined Pinyin/text outputs.
- Compare baseline AISpeech ASR vs Pinyin-hint ASR under the same checkpoint/training recipe.
