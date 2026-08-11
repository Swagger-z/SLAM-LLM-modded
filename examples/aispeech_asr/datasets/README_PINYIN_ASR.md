# Pinyin-ASR JSONL Dataset

Use this dataset by overriding:

```bash
++dataset_config.file=examples/aispeech_asr/datasets/pinyin_asr_dataset.py:get_speech_dataset
++dataset_config.train_jsonl_path=/path/to/train.jsonl
++dataset_config.val_jsonl_path=/path/to/val.jsonl
++dataset_config.test_jsonl_path=/path/to/test.jsonl
```

Each JSONL line may contain:

```json
{"utt_id": "utt-0001", "audio_path": "/path/to/audio.wav", "text": "今天天气很好", "pinyin": "jin tian tian qi hen hao", "lang": "zh", "duration": 2.4, "hotwords": "天气", "baseline_hyp": "今天气很好"}
```

Field names are configurable with `audio_field`, `text_field`, `utt_id_field`, `pinyin_field`, `hotwords_field`, and `baseline_hyp_field`.

The dataset preserves the AISpeech large-scale style:

- streamed `IterableDataset` loading
- rank/worker sharding for distributed training
- dynamic frame batching through `train_max_frame_length` and `eval_max_frame_length`
- the same collator keys expected by the existing model/pipeline

Prompt modes:

- `pinyin_prompt_mode=auto`: use the Pinyin hint when `pinyin` is present.
- `pinyin_prompt_mode=hint`: always use the Pinyin hint prompt.
- `pinyin_prompt_mode=predict`: ask the model to output Pinyin and text.

Hybrid target formats:

- `pinyin_target_format=text`
- `pinyin_target_format=pinyin_text` for `Pinyin:{pinyin} Text:{text}`
- `pinyin_target_format=txt_token` for `{pinyin} <|txt|> {text}`
- `pinyin_target_format=pinyin_only`

Optional filters:

- `min_duration` and `max_duration` filter by the JSONL duration field before audio loading.
- `max_text_length` filters transcript length, using `text_length_unit=char` or `word`.
- `max_prompt_length` filters tokenized prompt length before audio loading.
- `skip_missing_audio=true` skips missing local audio paths.
- `log_skip_counters=true` logs per-rank/per-worker skip counters at iterator exhaustion.

## Model and checkpoint behavior

Pinyin supervision uses the existing causal-LM forward path. The dataset puts
`-100` in `labels` for audio placeholders and prompt tokens, so only target
tokens contribute to loss. Hybrid targets are ordinary target tokens selected
by `pinyin_target_format`; they do not require a second model head or a custom
loss.

For staged training, `model_config.projector_from_pretrain` can point to an old
full-model checkpoint containing `encoder_projector.*` keys. Only those weights
are loaded. Set `model_config.projector_from_pretrain_strict=false` only when a
deliberate projector architecture mismatch should be tolerated. The existing
top-level `ckpt_path` remains the full/partial model loader and, when both are
set, is applied after `projector_from_pretrain`.

No Pinyin-specific changes are required in the shared encoder, SLAM forward,
speech dataset, or DeepSpeed utilities. In particular, the AISpeech dynamic
batch join and best-validation checkpoint behavior remain unchanged.
