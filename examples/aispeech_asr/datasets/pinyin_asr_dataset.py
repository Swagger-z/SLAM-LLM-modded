import copy
import json
import logging
import os
import random
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import IterableDataset


"""
Pinyin-ASR JSONL dataset for examples/aispeech_asr.

Expected JSONL schema, with field names configurable through dataset_config:

{"utt_id": "utt-0001", "audio_path": "/path/to/audio.wav", "text": "今天天气很好", "pinyin": "jin tian tian qi hen hao", "lang": "zh", "duration": 2.4, "hotwords": "天气", "baseline_hyp": "今天气很好"}

Common configurable field-name options:
  audio_field: "audio_path"
  text_field: "text"
  utt_id_field: "utt_id"
  pinyin_field: "pinyin"
  hotwords_field: "hotwords"
  baseline_hyp_field: "baseline_hyp"

Prompt modes:
  pinyin_prompt_mode="hint": prompt includes a Pinyin hint and target is text.
  pinyin_prompt_mode="predict": prompt asks for Pinyin and text; target is formatted by pinyin_target_format.
  pinyin_prompt_mode="auto": use "hint" if pinyin exists, otherwise normal ASR.
"""


IGNORE_INDEX = -100
logger = logging.getLogger(__name__)


class PinyinConfusionSet:
    """Small confusion set adapted from the old asr_librispeech Pinyin fuzz dataset."""

    def __init__(self):
        self.nasal_pairs = {
            "an": ["ang"],
            "ang": ["an"],
            "en": ["eng"],
            "eng": ["en"],
            "in": ["ing"],
            "ing": ["in"],
            "un": ["ong"],
            "ong": ["un"],
        }
        self.retroflex_pairs = {
            "zh": ["z"],
            "z": ["zh"],
            "ch": ["c"],
            "c": ["ch"],
            "sh": ["s"],
            "s": ["sh"],
        }
        self.initial_pairs = {
            "l": ["n", "r"],
            "n": ["l", "r"],
            "r": ["l", "n"],
            "f": ["h"],
            "h": ["f"],
            "j": ["z", "zh"],
            "q": ["c", "ch"],
            "x": ["s", "sh"],
            "b": ["p"],
            "p": ["b"],
            "d": ["t"],
            "t": ["d"],
            "g": ["k"],
            "k": ["g"],
        }
        self.final_pairs = {
            "i": ["ei"],
            "ei": ["i"],
            "ao": ["ou"],
            "ou": ["ao"],
            "an": ["ang", "en"],
            "en": ["an", "eng"],
            "in": ["ing", "ian"],
            "ian": ["in", "iang"],
            "iang": ["ian"],
            "uan": ["uang"],
            "uang": ["uan"],
            "ong": ["eng"],
            "eng": ["ong"],
        }
        self.syllable_pairs = {
            "chi": ["zi", "ci"],
            "zi": ["chi", "zhi"],
            "ci": ["chi"],
            "shi": ["si", "xi"],
            "si": ["shi"],
            "xi": ["shi"],
            "zhi": ["zi"],
            "ri": ["li"],
            "li": ["ri"],
            "le": ["de", "ne"],
            "de": ["le", "ge"],
            "ne": ["le"],
            "ge": ["de"],
            "fou": ["hu"],
            "hu": ["fou"],
            "jiang": ["zhang"],
            "zhang": ["jiang"],
            "xiang": ["shang"],
            "shang": ["xiang"],
            "jin": ["jing"],
            "jing": ["jin"],
            "yin": ["ying"],
            "ying": ["yin"],
        }

    def get_confusion_set(self, pinyin):
        confused = set()
        if pinyin in self.syllable_pairs:
            confused.update(self.syllable_pairs[pinyin])

        for initial, alternatives in self.initial_pairs.items():
            if pinyin.startswith(initial):
                rest = pinyin[len(initial):]
                for alt in alternatives:
                    confused.add(alt + rest)

        for final, alternatives in self.final_pairs.items():
            if pinyin.endswith(final):
                initial = pinyin[:-len(final)]
                for alt in alternatives:
                    confused.add(initial + alt)

        for end, alternatives in self.nasal_pairs.items():
            if pinyin.endswith(end):
                base = pinyin[:-len(end)]
                for alt in alternatives:
                    confused.add(base + alt)

        for initial, alternatives in self.retroflex_pairs.items():
            if pinyin.startswith(initial):
                rest = pinyin[len(initial):]
                for alt in alternatives:
                    confused.add(alt + rest)

        confused.discard(pinyin)
        return list(confused)


def _cfg(config, name, default=None):
    if hasattr(config, "get"):
        return config.get(name, default)
    return getattr(config, name, default)


def _first_cfg(config, names, default=None):
    for name in names:
        value = _cfg(config, name, None)
        if value not in (None, ""):
            return value
    return default


def _as_bool(value):
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _split_items(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def _format_field_list(value):
    items = _split_items(value)
    return ", ".join(items)


def _item_get(item, primary_field, fallback_fields=None, default=None):
    fields = [primary_field] + list(fallback_fields or [])
    for field in fields:
        if field in item and item[field] not in (None, ""):
            return item[field]
    return default


def _to_float(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _text_length(text, unit):
    if text is None:
        return 0
    if unit == "word":
        return len(str(text).split())
    return len(str(text))


def _safe_format(template, **values):
    try:
        return template.format(**values)
    except (KeyError, IndexError):
        return template.format(values.get("pinyin", ""))


def _format_pinyin_target(text, pinyin, target_format):
    target_format = (target_format or "text").lower()
    if target_format == "text":
        return text
    if target_format in {"pinyin_text", "labeled"}:
        return f"Pinyin:{pinyin} Text:{text}"
    if target_format in {"txt_token", "old_txt"}:
        return f"{pinyin} <|txt|> {text}"
    if target_format == "pinyin_only":
        return pinyin
    raise ValueError(f"Unsupported pinyin_target_format: {target_format}")


def _resolve_manifest_path(dataset_config, split):
    if split == "train":
        names = ["train_jsonl_path", "train_data_path", "train_scp_file_path"]
    elif split == "val":
        names = ["val_jsonl_path", "dev_jsonl_path", "val_data_path", "dev_scp_file_path"]
    elif split == "test":
        names = ["test_jsonl_path", "test_data_path", "test_scp_file_path"]
    else:
        raise ValueError("split must be train, val, or test")

    path = _first_cfg(dataset_config, names)
    if path is None:
        raise ValueError(f"No manifest path configured for split={split}")

    if os.path.isdir(path):
        candidate = os.path.join(path, "multitask.jsonl")
        if os.path.exists(candidate):
            return candidate
        candidate = os.path.join(path, "pinyin_asr.jsonl")
        if os.path.exists(candidate):
            return candidate
    return path


def _load_audio(audio_path, input_type, normalize, pad_or_trim, mel_size, audio_sample_rate):
    import whisper

    audio_raw = whisper.load_audio(audio_path, sr=audio_sample_rate)
    audio_mel = None

    if input_type == "raw":
        audio_raw = torch.from_numpy(audio_raw).float()
        if normalize:
            audio_raw = torch.nn.functional.layer_norm(audio_raw, audio_raw.shape)
        audio_length = len(audio_raw) // 320
        audio_length = audio_length // 5
    elif input_type == "mel":
        if pad_or_trim:
            audio_raw = whisper.pad_or_trim(audio_raw)
        audio_mel = whisper.log_mel_spectrogram(audio_raw, n_mels=mel_size).permute(1, 0)
        audio_length = (audio_mel.shape[0] + 1) // 2
        audio_length = audio_length // 5
    else:
        raise ValueError("input_type must be one of [raw, mel]")

    return audio_raw, audio_mel, audio_length


def _pad(sequence, max_length, padding_idx=0):
    if isinstance(sequence, torch.Tensor):
        if len(sequence) < max_length:
            shape = [max_length - len(sequence)] + list(sequence.size())[1:]
            return torch.cat((sequence, torch.full(shape, padding_idx, dtype=sequence.dtype)))
        return sequence[:max_length]
    if isinstance(sequence, np.ndarray):
        if len(sequence) < max_length:
            shape = (max_length - len(sequence),) + sequence.shape[1:]
            return np.concatenate((sequence, np.full(shape, padding_idx)))
        return sequence[:max_length]
    if len(sequence) < max_length:
        return sequence + [padding_idx] * (max_length - len(sequence))
    return sequence[:max_length]


class PinyinASRJsonlDataset(IterableDataset):
    def __init__(self, dataset_config, tokenizer=None, split="train"):
        super().__init__()
        self.dataset_config = dataset_config
        self.tokenizer = tokenizer
        self.split = split
        self.manifest_path = _resolve_manifest_path(dataset_config, split)

        self.audio_field = _cfg(dataset_config, "audio_field", "audio_path")
        self.text_field = _cfg(dataset_config, "text_field", "text")
        self.utt_id_field = _cfg(dataset_config, "utt_id_field", "utt_id")
        self.lang_field = _cfg(dataset_config, "lang_field", "lang")
        self.duration_field = _cfg(dataset_config, "duration_field", "duration")
        self.hotwords_field = _cfg(dataset_config, "hotwords_field", "hotwords")
        self.pinyin_field = _cfg(dataset_config, "pinyin_field", "pinyin")
        self.baseline_hyp_field = _cfg(dataset_config, "baseline_hyp_field", "baseline_hyp")

        self.prompt_template = _cfg(dataset_config, "prompt_style", "{}")
        self.default_prompt = _cfg(dataset_config, "prompt", "Please transcribe the following audio into text.")
        self.pinyin_hint_prompt = _cfg(
            dataset_config,
            "pinyin_hint_prompt",
            "Please transcribe the following audio into text. The Pinyin hint is: {pinyin}.",
        )
        self.pinyin_predict_prompt = _cfg(
            dataset_config,
            "pinyin_predict_prompt",
            "Please transcribe the following audio into Pinyin and text.",
        )
        self.hotword_prompt = _cfg(
            dataset_config,
            "hotword_prompt",
            "Please transcribe the following audio into text. Hotwords may include: {hotwords}.",
        )
        self.baseline_prompt = _cfg(
            dataset_config,
            "baseline_prompt",
            "Please transcribe the following audio into text. A baseline hypothesis is: {baseline_hyp}.",
        )

        self.pinyin_prompt_mode = _cfg(dataset_config, "pinyin_prompt_mode", "auto")
        self.pinyin_target_format = _cfg(dataset_config, "pinyin_target_format", "text")
        self.enable_pinyin_fuzz = _as_bool(_cfg(dataset_config, "enable_pinyin_fuzz", False))
        self.pinyin_confusion_prob = float(_cfg(dataset_config, "pinyin_confusion_prob", 0.3))
        self.pinyin_delete_prob = float(_cfg(dataset_config, "pinyin_delete_prob", 0.15))
        self.pinyin_insert_prob = float(_cfg(dataset_config, "pinyin_insert_prob", 0.15))
        self.filler_pinyins = _split_items(
            _cfg(
                dataset_config,
                "pinyin_filler_tokens",
                "a,ai,an,ang,en,eng,ou,ei,la,le,ma,me,ba,ne,hao",
            )
        )
        self.pinyin_confuser = PinyinConfusionSet()

        self.input_type = _cfg(dataset_config, "input_type", "raw")
        self.pad_or_trim = _as_bool(_cfg(dataset_config, "pad_or_trim", False))
        self.mel_size = int(_cfg(dataset_config, "mel_size", 80))
        self.normalize = _as_bool(_cfg(dataset_config, "normalize", False))
        self.max_audio_length = float(_cfg(dataset_config, "max_audio_length", 30))
        self.max_duration = _to_float(_cfg(dataset_config, "max_duration", None))
        if self.max_duration is None:
            self.max_duration = self.max_audio_length
        self.min_duration = _to_float(_cfg(dataset_config, "min_duration", None))
        self.max_text_length = _cfg(dataset_config, "max_text_length", None)
        self.max_text_length = int(self.max_text_length) if self.max_text_length not in (None, "") else None
        self.text_length_unit = _cfg(dataset_config, "text_length_unit", "char")
        self.max_prompt_length = _cfg(dataset_config, "max_prompt_length", None)
        self.max_prompt_length = int(self.max_prompt_length) if self.max_prompt_length not in (None, "") else None
        self.skip_missing_audio = _as_bool(_cfg(dataset_config, "skip_missing_audio", True))
        self.log_skip_counters = _as_bool(_cfg(dataset_config, "log_skip_counters", True))
        self.audio_sample_rate = int(_cfg(dataset_config, "audio_sample_rate", 16000))
        self.fix_length_audio = int(_cfg(dataset_config, "fix_length_audio", -1))
        self.inference_mode = _as_bool(_cfg(dataset_config, "inference_mode", False))

        if self.input_type not in ["raw", "mel"]:
            raise ValueError("input_type must be one of [raw, mel]")

    def _iter_lines_for_worker(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            num_workers = 1
            worker_id = 0
        else:
            num_workers = worker_info.num_workers
            worker_id = worker_info.id

        if dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
            rank = dist.get_rank()
        else:
            world_size = 1
            rank = 0

        total_workers = num_workers * world_size
        worker_rank = rank * num_workers + worker_id
        self._worker_log_id = f"rank={rank}, worker={worker_id}, split={self.split}"

        with open(self.manifest_path, encoding="utf-8") as manifest:
            for line_id, line in enumerate(manifest):
                if line_id % total_workers == worker_rank:
                    line = line.strip()
                    if line:
                        yield json.loads(line)

    def _new_counters(self):
        return {
            "seen": 0,
            "yielded": 0,
            "skip_missing_fields": 0,
            "skip_missing_audio": 0,
            "skip_invalid_duration": 0,
            "skip_short_duration": 0,
            "skip_long_duration": 0,
            "skip_long_text": 0,
            "skip_long_prompt": 0,
            "skip_audio_load_error": 0,
        }

    def _log_counters(self, counters):
        if not self.log_skip_counters:
            return
        logger.info(
            "PinyinASRJsonlDataset %s counters: %s",
            getattr(self, "_worker_log_id", f"split={self.split}"),
            counters,
        )

    def _audio_path_exists(self, audio_path):
        if not self.skip_missing_audio:
            return True
        return os.path.isfile(str(audio_path))

    def _duration_allowed(self, duration, counters):
        if duration in (None, ""):
            return True
        duration = _to_float(duration)
        if duration is None:
            counters["skip_invalid_duration"] += 1
            return False
        if self.min_duration is not None and duration < self.min_duration:
            counters["skip_short_duration"] += 1
            return False
        if self.max_duration is not None and duration > self.max_duration:
            counters["skip_long_duration"] += 1
            return False
        return True

    def _fuzz_pinyin(self, pinyin):
        if not pinyin:
            return pinyin

        pinyins = pinyin.split()
        processed = []
        for token in pinyins:
            if random.random() < self.pinyin_delete_prob:
                continue
            if random.random() < self.pinyin_confusion_prob:
                confused = self.pinyin_confuser.get_confusion_set(token)
                if confused:
                    token = random.choice(confused)
            processed.append(token)
            if self.filler_pinyins and random.random() < self.pinyin_insert_prob:
                processed.append(random.choice(self.filler_pinyins))

        if not processed:
            return pinyins[0]
        return " ".join(processed)

    def _build_prompt_and_target(self, item, text):
        pinyin = _item_get(item, self.pinyin_field, ["decode_pinyin"], "")
        hotwords = _format_field_list(_item_get(item, self.hotwords_field, ["hotword", "bias_words"]))
        baseline_hyp = _item_get(item, self.baseline_hyp_field, ["hyp", "ctc_hyp"], "")
        lang = _item_get(item, self.lang_field, ["language"], "")

        if self.enable_pinyin_fuzz and not self.inference_mode:
            pinyin = self._fuzz_pinyin(pinyin)

        values = {
            "text": text,
            "pinyin": pinyin,
            "hotwords": hotwords,
            "baseline_hyp": baseline_hyp,
            "lang": lang,
        }

        mode = self.pinyin_prompt_mode.lower()
        if mode == "predict":
            prompt = self.pinyin_predict_prompt
            target = _format_pinyin_target(text, pinyin, self.pinyin_target_format)
        elif mode == "hint" or (mode == "auto" and pinyin):
            prompt = self.pinyin_hint_prompt
            target = _format_pinyin_target(text, pinyin, self.pinyin_target_format)
        elif hotwords:
            prompt = self.hotword_prompt
            target = text
        elif baseline_hyp:
            prompt = self.baseline_prompt
            target = text
        else:
            prompt = self.default_prompt
            target = text

        prompt = _safe_format(prompt, **values)
        prompt = self.prompt_template.format(prompt)
        return prompt, target

    def __iter__(self):
        counters = self._new_counters()
        for item in self._iter_lines_for_worker():
            counters["seen"] += 1
            audio_path = _item_get(item, self.audio_field, ["path", "source", "wav", "wav_path"])
            text = _item_get(item, self.text_field, ["target", "transcript"])
            if not audio_path or text is None:
                counters["skip_missing_fields"] += 1
                continue

            if not self._audio_path_exists(audio_path):
                counters["skip_missing_audio"] += 1
                continue

            duration = _item_get(item, self.duration_field, ["audio_duration", "duration_sec"])
            if not self._duration_allowed(duration, counters):
                continue

            if self.max_text_length is not None and _text_length(text, self.text_length_unit) > self.max_text_length:
                counters["skip_long_text"] += 1
                continue

            prompt, target = self._build_prompt_and_target(item, text)
            prompt_ids = self.tokenizer.encode(prompt)
            if self.max_prompt_length is not None and len(prompt_ids) > self.max_prompt_length:
                counters["skip_long_prompt"] += 1
                continue

            try:
                audio_raw, audio_mel, audio_length = _load_audio(
                    audio_path,
                    self.input_type,
                    self.normalize,
                    self.pad_or_trim,
                    self.mel_size,
                    self.audio_sample_rate,
                )
            except Exception as exc:
                counters["skip_audio_load_error"] += 1
                if counters["skip_audio_load_error"] <= 3:
                    logger.warning("Failed to load audio %s: %s", audio_path, exc)
                continue

            if duration is None:
                raw_num_samples = len(audio_raw) if self.input_type == "raw" else len(audio_mel) * 320
                loaded_duration = raw_num_samples / self.audio_sample_rate
                if self.min_duration is not None and loaded_duration < self.min_duration:
                    counters["skip_short_duration"] += 1
                    continue
                if self.max_duration is not None and loaded_duration > self.max_duration:
                    counters["skip_long_duration"] += 1
                    continue

            if self.fix_length_audio > 0:
                audio_length = self.fix_length_audio
            audio_pseudo = torch.full((audio_length,), -1, dtype=torch.int64)

            prompt_length = len(prompt_ids)
            counters["yielded"] += 1

            if self.inference_mode:
                prompt_ids = torch.tensor(prompt_ids, dtype=torch.int64)
                input_ids = torch.cat((audio_pseudo, prompt_ids))
                yield {
                    "input_ids": input_ids,
                    "attention_mask": input_ids.ge(-1),
                    "audio": audio_raw if self.input_type == "raw" else None,
                    "audio_mel": audio_mel if self.input_type == "mel" else None,
                    "audio_length": audio_length,
                    "key": str(_item_get(item, self.utt_id_field, ["key", "id"], "")),
                    "target": text,
                }
                continue

            answer = target
            example_ids = self.tokenizer.encode(prompt + answer)
            example_ids.append(self.tokenizer.eos_token_id)
            example_ids = torch.tensor(example_ids, dtype=torch.int64)
            input_ids = torch.cat((audio_pseudo, example_ids))

            labels = copy.deepcopy(input_ids)
            labels[: audio_length + prompt_length] = -1
            attention_mask = input_ids.ge(-1)
            label_mask = labels.ge(0)
            input_ids[~attention_mask] = 0
            labels[~label_mask] = IGNORE_INDEX

            yield {
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
                "audio": audio_raw if self.input_type == "raw" else None,
                "audio_mel": audio_mel if self.input_type == "mel" else None,
                "audio_length": audio_length,
            }
        self._log_counters(counters)

    def collator(self, samples):
        assert samples is not None
        input_ids_max_length = max(s["input_ids"].shape[0] for s in samples)
        input_ids = torch.stack([
            _pad(s["input_ids"], input_ids_max_length, self.tokenizer.pad_token_id)
            for s in samples
        ])
        attention_mask = torch.stack([
            _pad(s["attention_mask"], input_ids_max_length, False)
            for s in samples
        ])

        if self.input_type == "raw":
            audio_raw_max_length = max(s["audio"].shape[0] for s in samples)
            audio_raw = torch.stack([_pad(s["audio"], audio_raw_max_length, 0) for s in samples])
            audio_mask = torch.zeros(len(samples), audio_raw_max_length)
            for line, sample in enumerate(samples):
                audio_mask[line, : sample["audio"].shape[0]] = 1
            audio_mel = None
            audio_mel_post_mask = None
        else:
            audio_mel_max_length = max(s["audio_mel"].shape[0] for s in samples)
            audio_mel = torch.stack([_pad(s["audio_mel"], audio_mel_max_length, 0) for s in samples])
            audio_mel_post_mask = torch.zeros(len(samples), (audio_mel_max_length + 1) // 2)
            for line, sample in enumerate(samples):
                audio_mel_post_mask[line, : (sample["audio_mel"].shape[0] + 1) // 2] = 1
            audio_raw = None
            audio_mask = None

        modality_mask = torch.zeros_like(attention_mask)
        for line, sample in enumerate(samples):
            modality_mask[line, : sample["audio_length"]] = 1

        if self.inference_mode:
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "audio": audio_raw,
                "audio_mask": audio_mask,
                "audio_mel": audio_mel,
                "audio_mel_post_mask": audio_mel_post_mask,
                "modality_mask": modality_mask,
                "keys": [s["key"] for s in samples],
                "targets": [s["target"] for s in samples],
            }

        labels = torch.stack([_pad(s["labels"], input_ids_max_length, IGNORE_INDEX) for s in samples])
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "audio": audio_raw,
            "audio_mask": audio_mask,
            "audio_mel": audio_mel,
            "audio_mel_post_mask": audio_mel_post_mask,
            "modality_mask": modality_mask,
        }


class PinyinASRDynamicBatchDataset(IterableDataset):
    def __init__(self, dataset, window_class):
        super().__init__()
        self.dp = dataset
        self.window_class = window_class
        self.collator = self.dp.collator
        self._buffer = []

    def __iter__(self):
        for elem in self.dp:
            if not self.window_class(elem, self._buffer):
                self._buffer.append(elem)
            else:
                if len(self._buffer) > 0:
                    yield self._buffer
                self._buffer = [elem]
        if len(self._buffer) > 0:
            yield self._buffer
        self._buffer = []


def window_class(elem, buffer, max_frame_length):
    if len(buffer) == 0:
        return True
    max_frame = max(len(elem["input_ids"]), max(len(item["input_ids"]) for item in buffer))
    return (len(buffer) + 1) * max_frame > max_frame_length


def get_speech_dataset(dataset_config, tokenizer, split):
    dataset = PinyinASRJsonlDataset(dataset_config, tokenizer, split)
    if split == "train":
        max_frame_length = _cfg(dataset_config, "train_max_frame_length", 1500)
    else:
        max_frame_length = _cfg(dataset_config, "eval_max_frame_length", 1000)
    return PinyinASRDynamicBatchDataset(dataset, partial(window_class, max_frame_length=max_frame_length))
