# Pinyin-ASR Migration Diff Report

## Scope

This report compares the old custom Pinyin/Hotword ASR implementation in `SLAM-LLM-elder_modified` with the newer large-scale `aispeech_asr` implementation in `SLAM-LLM_latest`.

This is a code-level comparison report only. No source code migration is implemented here.

## 1. Old Custom Pinyin-ASR Features

### Dataset Fields Expected By Old Code

Old map-style datasets read JSONL files eagerly into `self.data_list`.

Common fields:

- `key`: utterance id.
- `source`: audio file path.
- `target`: target transcript.
- `source_len`: used by `get_source_len`.
- `target_len`: optional, used by `get_target_len`.
- `context`: optional contextual text.
- `pinyin`: required by Pinyin datasets.
- `phoneme`: commented alternative to `pinyin` for English-like phonetic experiments.
- `textgrid`: optional in older predictive-ASR experiments.
- `mask_words`: optional list of audio masking intervals.

Old files/functions:

- `examples/asr_librispeech/datasets/predict_pinyin_dataset.py`
  - `SpeechDatasetJsonl.__getitem__` reads `source`, `target`, `key`, `context`, and requires `data_dict["pinyin"]`.
- `examples/asr_librispeech/datasets/pinyin_fuzz_dataset.py`
  - Same required fields as `predict_pinyin_dataset.py`, plus optional Pinyin-fuzz config values.
- `examples/asr_librispeech/datasets/wo_qwen_template.py`
  - Same Pinyin fields, with detailed prompt enabled.
- `examples/asr_librispeech/datasets/hotwords_dataset.py`
  - Reads `source`, `target`, `key`, `context`; hotwords are generated dynamically from `target`.
- `examples/asr_librispeech/datasets/hotwords_more_dataset.py`
  - Same as `hotwords_dataset.py`, plus optional external distractor vocabulary.
- `src/slam_llm/datasets/speech_dataset.py`
  - Older shared implementation accepted prebuilt `pieces` and optional `textgrid`/`mask_words`.

### Prompt / Template Behavior

Old Pinyin datasets use explicit piece lists rather than a single prompt string. Each piece has:

- `type`: `text` or `speech`.
- `is_target`: controls label masking.
- `text`: text content for tokenization.
- `path`: speech path for the speech piece.

Old Qwen-style prompt construction:

- System prefix: `<|im_start|>system\n...<|im_end|>\n`
- User prefix: `<|im_start|>user\n...`
- Speech placeholder inserted as a separate piece.
- User end: `<|im_end|>\n`
- Assistant prefix: `<|im_start|>assistant\n`
- Target text.
- Assistant end: `<|im_end|>\n`

Important old functions:

- `predict_pinyin_dataset.py::conver2qwen_prompt`
- `pinyin_fuzz_dataset.py::conver2qwen_prompt`
- `hotwords_dataset.py::conver2qwen_prompt`
- `hotwords_more_dataset.py::conver2qwen_prompt`

Old prompt variants include:

- Plain ASR: transcribe audio into text.
- Pinyin-only: transcribe audio into Pinyin sequence.
- Pinyin+text: output Pinyin and text.
- Pinyin hint: include an existing Pinyin sequence as guidance.
- Phonetic-symbol prompt variants.
- Context prompt variants.
- Hotword prompt variants.

Only one or two variants are active in code; many are commented experiments.

### Pinyin Generation / Target Construction

The old training code does not generate Pinyin from Chinese text inside the main dataset. It expects a precomputed `pinyin` field in the JSONL sample.

Supporting local scripts such as `local/add_pinyin.py`, `local/add_decode_pinyin.py`, and `local/convert2py.py` appear to prepare or transform Pinyin fields before training/inference. These are data-preparation utilities, not part of the main training dataset path.

Active target construction differs by old dataset:

- `predict_pinyin_dataset.py`
  - Active target format:
    - `Pinyin:{pinyin} Text:{target}`
  - Commented alternatives:
    - `{pinyin}`
    - `{pinyin} <|txt|> {target}`
    - `<|pinyin|> {pinyin} <|txt|> {target}`
    - `Phonetic symbols:{pinyin} Text:{target}`
    - character/Pinyin interleaving.

- `pinyin_fuzz_dataset.py`
  - Active target format:
    - `{pinyin} <|txt|> {target}`
  - Also injects the possibly fuzzed Pinyin into the prompt.

- `wo_qwen_template.py`
  - Uses Pinyin prompt conversion but with detailed prompt behavior enabled.

### Hybrid Output Format

The old implementation has multiple hybrid output formats:

- `Pinyin:{pinyin} Text:{target}`
- `{pinyin} <|txt|> {target}`
- `<|pinyin|> {pinyin} <|txt|> {target}` as a commented variant.
- `Phonetic symbols:{pinyin} Text:{target}` as a commented variant.
- NER experiments use `Text:{text} Name Entity:{entity}`.

Post-processing utilities show that downstream scripts expect to split these formats:

- `local/split_pinyin_text.py`
  - Handles `<|txt|>` and `Pinyin:`/`Text:` formats.
- `local/resort_by_jsonl.py`
  - Parses `Pinyin:` and `Text:`.
- `local/deepseek_zeroshot.py`
  - Parses `Pinyin:` and `Text:`.

Migration implication: choose one canonical output format before training, then document and test decoding cleanup.

### Pinyin Fuzzing

Old file:

- `examples/asr_librispeech/datasets/pinyin_fuzz_dataset.py`

Support file:

- `examples/asr_librispeech/local/pinyin_fuzz.py::PinyinConfusionSet`

Behavior:

- Applies only when `not self.inference_mode`.
- Reads Pinyin from `data_dict["pinyin"]`.
- Mutates that field in-place before prompt/target construction.
- Operations:
  - deletion
  - confusion replacement
  - filler insertion
- Config:
  - `pinyin_confusion_prob`, default `0.3`
  - `pinyin_delete_prob`, default `0.15`
  - `pinyin_insert_prob`, default `0.15`
- Confusion types:
  - nasal finals: `an/ang`, `en/eng`, `in/ing`, `un/ong`
  - retroflex/non-retroflex: `zh/z`, `ch/c`, `sh/s`
  - initial substitutions: `l/n/r`, `f/h`, `j/z/zh`, etc.
  - final substitutions: `i/ei`, `ao/ou`, `ian/iang`, etc.
  - whole-syllable substitutions.

Risk: old filler list contains mojibake in the checked-out file, so it should be rewritten or verified from original UTF-8 source before reuse.

### Hotword-Related Logic

Old hotword files:

- `examples/asr_librispeech/datasets/hotwords_dataset.py`
- `examples/asr_librispeech/datasets/hotwords_more_dataset.py`
- `examples/asr_librispeech/datasets/llama_dataset.py`
- `examples/asr_librispeech/scripts/decode/hotwords_filtering.py`
- `examples/asr_librispeech/scripts/decode/hotwords_filtering_en.py`

Training-time dataset behavior:

- For Chinese:
  - imports `jieba`
  - tokenizes `target`
  - selects words longer than one character
  - samples up to `num_hotwords_per_sample`
- For English:
  - splits by whitespace
  - samples a random n-gram up to `Norder`
- `infer_type == "nobias"` disables selected hotwords.
- Hotwords are joined as a comma-separated string.
- The hotword string is injected into a Qwen-style prompt.

`hotwords_more_dataset.py` adds:

- `distractor_path`
- `num_distractors`
- `load_distractors`
- random true-hotword plus distractor mixing.

Decode-side hotword filtering:

- Performs phonetic similarity and candidate selection.
- Uses Pinyin conversion and Levenshtein-like matching.
- Contains substantial debug and experiment-specific logic.

Migration implication: the new AISpeech example already has explicit `hotword` field injection. Old random hotword sampling/distractors should be optional augmentation, not the first migration step.

### Normalization Logic

Audio normalization:

- Old datasets support `dataset_config.normalize`.
- For raw audio, when `normalize` is true:
  - `torch.nn.functional.layer_norm(audio_raw, audio_raw.shape)`
- This appears in:
  - old `src/slam_llm/datasets/speech_dataset.py`
  - `predict_pinyin_dataset.py`
  - `pinyin_fuzz_dataset.py`
  - `hotwords_dataset.py`
  - `hotwords_more_dataset.py`
  - old decode scripts.

Encoder/config normalization:

- Old and new `WavLMEncoder.load` assert `model_config.normalize == cfg.normalize`.
- Old configs expose `model_config.normalize` and `dataset_config.normalize`.

Text normalization:

- Old `local/normalize.py` uses Whisper English normalizer for scoring files.
- Old post-processing scripts normalize Pinyin tones or split hybrid outputs.
- This is not in the training forward path.

Migration implication:

- Preserve AISpeech raw-audio normalization behavior.
- Do not move scoring/post-processing normalizers into the training dataset unless explicitly needed.

### Collator Behavior

Old Pinyin and hotword datasets share a similar collator pattern:

- Compute `input_prompt_lengths = audio_length + prompt_length`.
- Compute answer lengths from total `input_ids`.
- Left-pad prompt/audio side to align assistant answer starts.
- Right-pad answer side.
- Pad raw audio or mel frames separately.
- Build `audio_mask` or `audio_mel_post_mask`.
- Build `modality_mask` by locating the audio placeholder.
- In inference mode return:
  - `input_ids`
  - `attention_mask`
  - `audio` or `audio_mel`
  - `audio_mask` or `audio_mel_post_mask`
  - `modality_mask`
  - `keys`
  - `targets`
- In training mode return the same plus `labels`.

Important difference:

- Old piece-based datasets can place audio after some text, so `modality_mask` finds the first negative token in `input_ids`.
- New AISpeech dataset always prefixes audio before text, so `modality_mask` starts at position `0` after padding.

Migration implication:

- If Pinyin migration keeps the new audio-prefix layout, the new collator can remain mostly unchanged.
- If Qwen-style system/user text must appear before audio, the collator must use the old “find negative placeholder” logic.

### Model Forward Changes

Old Pinyin functionality does not require a custom model forward. It works by changing `input_ids`, `labels`, and `modality_mask`.

Old shared model differences worth noting:

- `src/slam_llm/models/slam_model.py::setup_encoder_projector`
  - Old code supports `model_config.projector_from_pretrain`.
  - It loads keys starting with `encoder_projector.` and strips that prefix.
- `slam_model.forward`
  - Old code has stricter Hubert branch logic, distinguishing Wav2Vec/Wav2VecCtc vs HubertModel/HubertCtc.
- `slam_model.generate`
  - Old default `top_p=0.92`.

New shared model differences:

- Adds CLAP and emotion2vec support.
- Adds optional text encoder path in `forward`.
- Simplifies Hubert branch.
- Uses `top_p=1.0`.
- Removes `projector_from_pretrain`.

Migration implication:

- Pinyin-ASR should not require shared forward changes.
- Projector pretrain loading is checkpoint initialization convenience, not a new Pinyin loss path.
- Step 3 implements an AISpeech-local `projector_from_pretrain` compatibility loader. The existing `ckpt_path` remains the normal full/partial model loader and is applied afterward when both are configured.

### Encoder / Projector Changes

Old encoder file:

- Has `EspnetWrappedEncoder`.
- Whisper encoder loads from OpenAI Whisper path only.
- Standard WavLM/Hubert/BEATs/EAT/etc.

New encoder file:

- Adds `model_config.whisper_decode` path.
- Adds Hugging Face Whisper encoder path via `encoder_path_hf`.
- Adds CLAP encoder.
- Adds emotion2vec encoder.

Old projector behavior:

- `projector_from_pretrain` exists in old config and shared model.

New projector behavior:

- AISpeech `model_factory` accepts `ckpt_path` and loads full/partial state dict with `strict=False`.
- Shared `setup_encoder_projector` no longer loads `projector_from_pretrain`.
- The migrated AISpeech model factory now optionally extracts only `encoder_projector.*` tensors from old flat or wrapped checkpoints.

Migration implication:

- Keep new encoder/projector code.
- Do not copy old encoder file.
- Keep projector-only initialization local to `examples/aispeech_asr` so other examples retain their existing setup and checkpoint behavior.

### DeepSpeed / Checkpoint Changes

Old `src/slam_llm/utils/deepspeed_utils.py`:

- No dynamic uneven-workload join helper.
- Fixed dataloader length assumptions.
- Saves model on every validation interval when `save_model` is true.
- Has checkpoint timing metrics.

New `src/slam_llm/utils/deepspeed_utils.py`:

- Adds `deepspeed_join(group_join)` for uneven dynamic batches.
- Supports `train_config.batching_strategy == "dynamic"` without relying on `len(train_dataloader)`.
- Creates a short-timeout Gloo group per epoch.
- Uses dynamic-step progress/logging paths.
- Saves only when validation improves in the inspected code path.
- Keeps checkpoint timing metrics.

Migration implication:

- Preserve new DeepSpeed implementation.
- Do not copy old `deepspeed_utils.py`.
- Pinyin dataset must preserve the dynamic batching/iterable dataset assumptions to avoid rank hangs.

## 2. New `aispeech_asr` Architecture

### Dataset Format

New large-scale data expects each split directory to contain:

- `multitask.jsonl`

Each JSONL item uses:

- `key`
- `task`
- `path`
- `target`
- optional task-specific info field, for example:
  - `hotword` when `task == "hotword"`

Prompt file:

- `multiprompt.jsonl`
- Each line contains:
  - `task`
  - `prompt`

Relevant code:

- `src/slam_llm/datasets/speech_dataset_large.py::MultiTaskDataset.__init__`
  - Loads `dataset_config.multitask_prompt_path`.
  - Groups prompts by task.
- `MultiTaskDataset.__iter__`
  - Opens `<data_path>/multitask.jsonl`.
  - Reads item paths using `kaldiio.load_mat`.
  - Selects a random prompt for `item["task"]`.
  - Applies `dataset_config.prompt_style`.
  - If task is in `append_info_tasks`, formats prompt with `item[item["task"]]`.

### Batching Strategy

New batching is dynamic by frame/token length:

- `MultiTaskDynamicBatchDataset`
  - Buffers individual samples.
  - Emits a list of samples when adding another item would exceed the frame budget.
  - Reuses the underlying dataset collator.
- `window_class`
  - Computes `(len(buffer) + 1) * max_frame`.
  - Compares against `train_max_frame_length` or `eval_max_frame_length`.
- `get_speech_dataset`
  - Wraps train split with `train_max_frame_length`.
  - Wraps eval/test with `eval_max_frame_length`.

This is one of the core large-scale optimizations and should be preserved.

### Training Entrypoint

AISpeech entry files:

- `examples/aispeech_asr/finetune_torchrun.py`
  - Calls `slam_llm.pipeline.finetune.main`.
- `examples/aispeech_asr/finetune_deepspeed.py`
  - Calls `slam_llm.pipeline.finetune_deepspeed.main`.
  - Uses `deepspeed_main_wrapper`.

Both define a local `RunConfig` with:

- `dataset_config`
- `model_config`
- `train_config`
- `log_config`
- `fsdp_config`
- `ckpt_path`

### Config Format

AISpeech config file:

- `examples/aispeech_asr/aispeech_asr_config.py`

Important fields:

- `ModelConfig`
  - `file = "examples/aispeech_asr/model/aispeech_asr.py:model_factory"`
  - `whisper_decode`
  - `encoder_path_hf`
  - `qformer_layers`
- `PeftConfig`
  - Larger LoRA target module list than old hotword config.
- `TrainConfig`
  - `batch_size_training: Optional[int] = None`
  - dynamic-friendly settings.
- `DataConfig`
  - `dataset = "multitask_dataset"`
  - `train_max_frame_length`
  - `eval_max_frame_length`
  - `audio_sample_rate`
  - `max_audio_length`
  - `multitask_prompt_path`
  - `prompt_style`
  - `append_info_tasks = ["hotword"]`
  - `file = "examples/aispeech_asr/slam_llm/datasets/speech_dataset_large.py:get_speech_dataset"` in config, although the actual available shared file inspected is `src/slam_llm/datasets/speech_dataset_large.py`.
  - `train_scp_file_path`, `dev_scp_file_path`, `test_scp_file_path`
  - `pad_or_trim`
  - `input_type`
  - `mel_size`
  - `normalize`

### Model Interface

AISpeech model file:

- `examples/aispeech_asr/model/aispeech_asr.py`

Behavior:

- Uses shared helpers:
  - `setup_tokenizer`
  - `setup_encoder`
  - `setup_llm`
  - `setup_encoder_projector`
- Creates `slam_model_asr`, a thin subclass of shared `slam_model`.
- Loads optional `ckpt_path` with `strict=False`.
- Defines an `inference` method for single-wav prompt inference.

Batch training/inference rely primarily on shared `slam_model.forward` and `generate`, driven by the dataset batch.

### Collator Interface

New `MultiTaskDataset.collator` returns:

Training:

- `input_ids`
- `labels`
- `attention_mask`
- `audio` or `audio_mel`
- `audio_mask` or `audio_mel_post_mask`
- `modality_mask`

Inference:

- same input tensors without labels
- `keys`
- `targets`

New collator pads to max sequence length, not old split prompt/answer left/right padding. Since audio is always prefixed, `modality_mask[:, :audio_length] = 1` per sample.

### Large-Scale Training Optimizations

Major improvements in new code:

- Iterable dataset avoids reading huge manifests fully into memory.
- Worker/rank sharding in `MultiTaskDataset.__iter__`.
- Maximum audio length filter.
- Dynamic prompt selection per item/task.
- Dynamic frame batching.
- DeepSpeed dynamic-batch join logic for uneven workloads.
- Optional Hugging Face Whisper path.
- Multi-task JSONL schema for ASR/ST/hotword/context-style tasks.
- Batch inference entrypoints with distributed DeepSpeed option.

## 3. Migration Mapping Table

| Old feature | Old source file/function | New target file/function | Action | Risk |
|---|---|---|---|---|
| Precomputed `pinyin` sample field | `predict_pinyin_dataset.py::__getitem__`, `pinyin_fuzz_dataset.py::__getitem__` | New AISpeech Pinyin dataset wrapper or adapted `MultiTaskDataset.__iter__` | Adapt | Medium |
| Old `source` audio field | all old map datasets | `multitask.jsonl` item `path` in `MultiTaskDataset.__iter__` | Rewrite schema mapping | Low |
| Old eager JSONL loading | `SpeechDatasetJsonl.__init__` | `MultiTaskDataset.__iter__` | Discard | Low |
| Qwen piece list with text/speech pieces | `conver2qwen_prompt` in Pinyin/hotword datasets | Local prompt builder if audio can appear after text; otherwise AISpeech `prompt_style` | Adapt | Medium |
| Qwen chat system/user/assistant wrappers | `predict_pinyin_dataset.py::conver2qwen_prompt` | `dataset_config.prompt_style` plus new prompt examples | Adapt | Medium |
| `Pinyin:{pinyin} Text:{target}` target | `predict_pinyin_dataset.py::conver2qwen_prompt` | New target-format helper | Adapt | Medium |
| `{pinyin} <|txt|> {target}` target | `pinyin_fuzz_dataset.py::conver2qwen_prompt` | New target-format helper | Adapt | Medium |
| Multiple commented target formats | Pinyin dataset comments | README/config docs | Discard except canonical selected format | Low |
| Pinyin generation from text | `local/add_pinyin.py`, `local/convert2py.py` | Data-preparation docs/scripts, not training path | Defer/adapt later | Medium |
| Pinyin fuzzing | `pinyin_fuzz_dataset.py::fuzz_pinyin`, `local/pinyin_fuzz.py` | `examples/aispeech_asr/dataset/pinyin_utils.py` | Rewrite small utility | Medium |
| Mojibake filler Pinyin list | `pinyin_fuzz_dataset.py` | Verified UTF-8 utility constants | Rewrite | High |
| Training-only Pinyin fuzz flag | `if not self.inference_mode` in `pinyin_fuzz_dataset.py` | New config flags in `aispeech_asr_config.py` | Adapt | Low |
| Hotword generated from target | `hotwords_dataset.py::select_hotwords` | Optional augmentation module; prefer explicit `hotword` field first | Defer/adapt | Medium |
| Hotword distractors | `hotwords_more_dataset.py::load_distractors` and `collator` | Optional augmentation config | Defer/adapt | Medium |
| Existing explicit hotword field | old data scripts and new README examples | Already supported by `append_info_tasks=["hotword"]` | Keep new behavior | Low |
| Context prompt injection | old `context` field and commented templates | New task such as `prevtext`, add to `append_info_tasks` | Adapt | Low |
| TextGrid/audio tail masking | old `parse_textgrid`, `mask_future_input`, commented masking | No AISpeech target | Discard for Pinyin migration | Medium |
| Raw audio normalization | old datasets and decode scripts | Already in `MultiTaskDataset.__iter__` | Keep new behavior | Low |
| Whisper mel extraction | old datasets | Already in `MultiTaskDataset.__iter__` | Keep new behavior | Low |
| Old split prompt/answer padding | old dataset `collator` | New collator | Discard unless audio position changes | Medium |
| Old modality mask finds negative placeholder | old collators | New collator currently assumes audio prefix | Adapt only if needed | Medium |
| Model forward for Pinyin | none, dataset-driven | shared `slam_model.forward` | No change | Low |
| `projector_from_pretrain` | old `ModelConfig`, old `setup_encoder_projector` | AISpeech `model_factory` | Adapted locally; load only `encoder_projector.*`, with `ckpt_path` applied afterward | Low |
| Espnet encoder | old `encoder.py::EspnetWrappedEncoder` | no AISpeech need | Discard | Low |
| New CLAP/emotion2vec encoders | not old Pinyin feature | keep new `src` | Keep | Low |
| Old Hubert class-branch handling | old `slam_model.forward` | new shared forward | Do not migrate unless tests fail | Medium |
| Old `top_p=0.92` default | old `slam_model.generate` | new `top_p=1.0` | Discard or expose decode override | Low |
| Old DeepSpeed save-every-validation | old `deepspeed_utils.train` | new dynamic DeepSpeed train loop | Discard | Medium |
| Dynamic batch uneven-rank join | not in old | new `deepspeed_join` | Preserve | High |
| Hybrid output post-processing | `local/split_pinyin_text.py`, `resort_by_jsonl.py` | New optional decode post-processor | Adapt later | Medium |
| Hard-coded local paths in scripts | many old shell/decode scripts | none | Discard | High |

## 4. Implementation Order

### Step 1: Lock The Target Format

Decide one canonical Pinyin training target:

- Recommended for compatibility with old best-known code:
  - `Pinyin:{pinyin} Text:{target}`
- Alternative:
  - `{pinyin} <|txt|> {target}`

Also decide whether inference should return text only or hybrid Pinyin+text.

### Step 2: Add Example-Local Pinyin Utilities

Create a local module under `examples/aispeech_asr`, not `src/slam_llm`.

Recommended file:

- `examples/aispeech_asr/dataset/pinyin_utils.py`

Include:

- `PinyinConfusionSet`
- `fuzz_pinyin`
- `format_pinyin_target`
- `extract_text_from_hybrid_output`

Keep it dependency-light and free of hard-coded paths.

### Step 3: Add A Pinyin-Aware AISpeech Dataset Factory

Do not replace `speech_dataset_large.py` blindly.

Preferred options:

1. Create `examples/aispeech_asr/dataset/pinyin_multitask_dataset.py` by subclassing/wrapping `MultiTaskDataset`.
2. If import paths make wrapping awkward, copy only the minimal large-dataset skeleton and then re-apply Pinyin behavior. Keep rank/worker sharding and dynamic batching identical.

Must preserve:

- Iterable loading.
- Rank/worker sharding.
- Dynamic batch wrapper.
- Collator output keys.
- `append_info_tasks` behavior.

### Step 4: Add Config Flags With Safe Defaults

Modify `examples/aispeech_asr/aispeech_asr_config.py`.

Add optional fields with defaults that do not change current AISpeech behavior:

- `pinyin_tasks`
- `pinyin_field`
- `decode_pinyin_field`
- `pinyin_target_format`
- `enable_pinyin_fuzz`
- `pinyin_confusion_prob`
- `pinyin_delete_prob`
- `pinyin_insert_prob`

Change `DataConfig.file` only when the new dataset wrapper is ready.

### Step 5: Support Prompt Injection For Pinyin

Add `pinyin` or Pinyin task names to the prompt injection mechanism.

Examples:

- `append_info_tasks = ["hotword", "pinyin", "prevtext"]`
- `multiprompt.jsonl`:
  - `{"task": "pinyin", "prompt": "Please transcribe the speech. Pinyin hint: {}."}`
  - `{"task": "pinyin_predict", "prompt": "Please output Pinyin and text for the speech."}`

Avoid named placeholders until tested; the existing implementation uses positional `{}`.

### Step 6: Preserve Existing ASR/Hotword Behavior

Run tiny dataset checks to confirm:

- normal `ASR` samples behave unchanged.
- existing explicit `hotword` samples behave unchanged.
- Pinyin samples use new behavior only for configured Pinyin tasks.

### Step 7: Add Optional Hotword Augmentation Later

Only after the Pinyin path works:

- Add optional true-hotword sampling from `target`.
- Add optional distractor list loading.
- Keep explicit `hotword` field as the primary supported path.

### Step 8: Add Decode/Post-Processing Utilities

If hybrid output is trained:

- Add a small post-processing utility to extract final transcript.
- Support both `Pinyin:`/`Text:` and `<|txt|>` only if needed.
- Keep it out of the training forward path.

### Step 9: Smoke Tests

No large training jobs.

Minimum checks:

- Import new dataset and utility modules.
- Create a tiny temporary AISpeech-style directory with `multitask.jsonl`.
- Include one `ASR`, one `hotword`, and one Pinyin sample.
- Iterate the dataset.
- Collate one dynamic batch.
- Verify:
  - `input_ids`, `labels`, `attention_mask`, `modality_mask`
  - labels mask prompt/audio with `-100`
  - Pinyin target formatting is correct
  - inference mode returns `keys` and `targets`

### Step 10: Server Validation

Before full training:

- Run one tiny single-GPU overfit test.
- Run one short DeepSpeed dynamic-batch test across multiple GPUs.
- Check for no rank hangs.
- Check decoded output post-processing.
- Compare baseline AISpeech ASR and Pinyin-ASR under the same model/checkpoint recipe.

## 5. Implementation Status Through Step 3

The migration should move old Pinyin/Hotword functionality at the dataset and prompt layer, not at the shared model/training layer.

Copying old files would regress the new repo by losing iterable loading, dynamic batching, distributed sharding, and DeepSpeed uneven-workload handling. The safe path is to adapt the old Pinyin target construction and optional fuzzing into the new AISpeech multitask dataset contract, with all behavior controlled by config defaults that preserve current AISpeech training.

### Model-Level Result

The old Pinyin datasets do not require a custom forward pass. They train through the existing causal-LM interface by constructing:

- `input_ids` containing audio placeholders, prompt tokens, and target tokens.
- `modality_mask` marking the audio-placeholder span replaced by projected encoder features.
- `labels` set to `-100` for audio and prompt positions, with ordinary token IDs for the selected text, Pinyin, or hybrid target.

The new Pinyin dataset preserves that contract. Consequently, no second output head, auxiliary loss, label rewrite, or change to `slam_model.forward` was added. `pinyin_target_format` controls whether supervised target tokens are text, Pinyin, or hybrid output.

### Implemented Compatibility

- `examples/aispeech_asr/model/aispeech_asr.py`
  - Added an optional projector-only checkpoint loader for staged Pinyin-ASR training.
  - Accepts flat state dicts and common `state_dict`, `model`, or `module` wrappers.
  - Extracts keys containing `encoder_projector.` and loads them through the current projector module interface.
  - Leaves existing top-level `ckpt_path` behavior intact; `ckpt_path` is applied later and therefore takes precedence.
- `examples/aispeech_asr/aispeech_asr_config.py`
  - Added `model_config.projector_from_pretrain` with a disabled-by-default value.
  - Added `model_config.projector_from_pretrain_strict`, defaulting to strict shape/key validation.

Pinyin behavior remains explicitly opt-in through the Pinyin dataset factory path. Within that factory, `pinyin_prompt_mode` controls prompt use and `pinyin_target_format` controls plain, Pinyin-only, or hybrid targets. These fields provide the roles suggested by `use_pinyin_prompt`, `pinyin_target_mode`, and `hybrid_output_mode` without adding duplicate configuration aliases.

### Shared Modules Preserved

| Shared file inspected | Decision | Reason |
|---|---|---|
| `src/slam_llm/models/encoder.py` | No change | The old committed change is non-functional, while the new file has newer Whisper/HF and encoder support. |
| `src/slam_llm/models/slam_model.py` | No change | Existing modality replacement and `labels=-100` behavior already support all Pinyin target formats. The old Hubert branching is checkpoint-class compatibility, not Pinyin logic, and is not enabled without a real failing checkpoint. |
| `src/slam_llm/datasets/speech_dataset.py` | No change | Old TextGrid/tail masking is a predictive-ASR experiment and the Pinyin path uses the example-local iterable dataset. |
| `src/slam_llm/utils/deepspeed_utils.py` | No change | The new dynamic-batch join, uneven-rank handling, and best-validation checkpoint policy must be preserved. Old save-every-validation behavior is not required for Pinyin. |

Because no `src/slam_llm` file changed, no shared-source compatibility comment was necessary. The rationale is documented here and next to the AISpeech-local projector loader.

### Step 3 Checks

- Parsed the modified Python files with `ast.parse`.
- Exercised projector key extraction for flat, wrapped, and DDP-prefixed state dicts.
- Exercised enabled and disabled projector-loading paths with synthetic objects.
- Instantiated the config classes with dependency stubs and verified safe defaults.
- Ran `git diff --check` successfully.

A full model import was not available in the local bundled runtime because PyTorch is not installed. No model checkpoint was available for validating old HuBERT class-specific output keys, and no training job was run.

### Assumptions And Unresolved Risks

- Old staged checkpoints are assumed to contain keys with an `encoder_projector.` segment. A checkpoint containing only already-stripped projector keys must be converted or loaded through another explicit path.
- `projector_from_pretrain_strict=true` assumes the source and target projector architectures match. Set it to false only for an intentional partial load.
- If both `projector_from_pretrain` and `ckpt_path` contain projector weights, `ckpt_path` wins by design to preserve existing resume semantics.
- The old HuBERT branch is not migrated speculatively. A tiny server smoke test with the intended fairseq checkpoint should confirm whether it returns `encoder_out` and `padding_mask` under the new direct-call interface.
- Hybrid formats using `<|txt|>` assume the selected tokenizer handles that delimiter as intended; tokenizer vocabulary behavior must be checked before real training.

## 6. Bottom Line

Step 3 requires no Pinyin-specific shared forward, encoder, dataset, or DeepSpeed changes. The only retained old model convenience is projector-only initialization, implemented locally and disabled by default so the latest AISpeech APIs and large-scale training behavior remain intact.
