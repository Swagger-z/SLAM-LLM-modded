import os.path as osp
import random
import json, yaml
import copy
import numpy as np
from scipy import signal
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset
import whisper
from slam_llm.utils.compute_utils import calculate_output_length_1d


class HotwordsDataset(torch.utils.data.Dataset):
    def __init__(
            self,
            dataset_config,
            tokenizer=None,
            split='train',
        ):
        super().__init__()
        self.dataset_config = dataset_config
        self.tokenizer = tokenizer
        data_parallel_size = 1
        self.IGNORE_INDEX = -100  # The default setting in CrossEntropyLoss
        self.prompt = dataset_config.get("prompt", None)
        self.mel_size = dataset_config.get("mel_size", 80) # 80 for whisper large v1 and v2, 128 for large v3
        self.prompt_template = "USER: {}\n ASSISTANT:"
        self.answer_template = "{}"
        self.fix_length_audio = dataset_config.get("fix_length_audio", -1)
        self.inference_mode = dataset_config.get("inference_mode", False)
        self.normalize = dataset_config.get("normalize", False)
        self.input_type = dataset_config.get("input_type", None)
        assert self.input_type in ["raw", "mel"], "input_type must be one of [raw, mel]" 
        self.Pkeep = dataset_config.get("Pkeep", 0.5)
        self.Norder = dataset_config.get("Norder", 4)
        self.language = dataset_config.get("language", "en")  # 添加语言设置
        if self.language == "zh":
            # 导入中文分词器
            try:
                import jieba
                self.tokenizer_zh = jieba
            except ImportError:
                raise ImportError("请安装jieba: pip install jieba")
        self.num_hotwords_per_sample = dataset_config.get("num_hotwords_per_sample", 2)
        self.data_list = []
        if split == "train":
            with open(dataset_config.train_data_path, encoding='utf-8') as fin:
                for line in fin:
                    data_dict = json.loads(line.strip())
                    self.data_list.append(data_dict)
        else:
            with open(dataset_config.val_data_path, encoding='utf-8') as fin:
                for line in fin:
                    data_dict = json.loads(line.strip())
                    self.data_list.append(data_dict)

        self.prompt_template_path = dataset_config.get("prompt_template_path", None)
        self.detailed_prompt = False
        self.template_example()

    def get_source_len(self, data_dict):
        return data_dict["source_len"]

    def get_target_len(self, data_dict):
        return data_dict["target_len"] if "target_len" in data_dict else 0
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, index):
        data_dict = self.data_list[index]
        # load common jsonl file
        speech_path = data_dict.get("source", None)
        context = data_dict.get("context", None)
        target = data_dict.get("target", None)
        key = data_dict.get("key", None)
        
        audio_raw = whisper.load_audio(speech_path)
        audio_mel = None
        if self.input_type == "raw":
            audio_raw = torch.from_numpy(audio_raw)
            if self.normalize:
                audio_raw = torch.nn.functional.layer_norm(audio_raw, audio_raw.shape)
            audio_length = len(audio_raw) // 320 # ad-hoc for fairseq 320x downsample
            audio_length = audio_length // 5 # ad-hoc for 5x fc downsample
        elif self.input_type == "mel":
            audio_raw = whisper.pad_or_trim(audio_raw)
            audio_mel = whisper.log_mel_spectrogram(audio_raw, n_mels=self.mel_size).permute(1, 0)
            audio_length = (audio_mel.shape[0] + 1) // 2  # ad-hoc for whisper for 2x downsample from mel to feats
            audio_length = audio_length // 5 # ad-hoc for 5x fc downsample
        if self.fix_length_audio > 0:
            audio_length = self.fix_length_audio
        audio_pseudo = torch.full((audio_length,), -1) # placeholder
         
        return {
            "speech_path": speech_path,
            "audio": audio_raw if self.input_type == "raw" else None,
            "audio_mel": audio_mel if self.input_type == "mel" else None,
            "audio_length": audio_length,
            "audio_pseudo": audio_pseudo,
            "key": key,
            "target": target,
            "context": context,
        }


    def pad(self, sequence, max_length, padding_idx=0):
        if isinstance(sequence, (int, list, tuple)):
            if len(sequence) < max_length:
                sequence = sequence + [padding_idx] * (max_length - len(sequence))
            else:
                sequence = sequence[:max_length]
        elif isinstance(sequence, torch.Tensor):
            if len(sequence) < max_length:
                sequence = torch.cat(
                    (sequence, torch.full(([max_length - len(sequence)] + list(sequence.size())[1:]), padding_idx)))
            else:
                sequence = sequence[:max_length]
        elif isinstance(sequence, np.ndarray):
            if len(sequence) < max_length:
                sequence = np.concatenate(
                    (sequence, np.full((max_length - len(sequence),) + sequence.shape[1:], padding_idx)))
            else:
                sequence = sequence[:max_length]
        else:
            raise Exception("Type mismatch during padding!")
        return sequence

    @classmethod
    def padding(cls, sequence, padding_length, padding_idx=0, padding_side="right"):
        if isinstance(sequence, (int, list, tuple)):
            if padding_length >= 0:
                sequence = sequence + [padding_idx] * padding_length
            else:
                sequence = sequence[:padding_length]
        elif isinstance(sequence, torch.Tensor):
            if sequence.ndimension() == 2:
                if padding_length >= 0:
                    sequence = torch.nn.functional.pad(sequence, (0, padding_length))
                else:
                    sequence = sequence[:, :padding_length]
            else:
                if padding_length >= 0:
                    if padding_side == "left":
                        sequence = torch.cat((torch.full(([padding_length] + list(sequence.size())[1:]), padding_idx), sequence))
                    else:
                        sequence = torch.cat((sequence, torch.full(([padding_length] + list(sequence.size())[1:]), padding_idx)))
                else:
                    sequence = sequence[:padding_length]
        elif isinstance(sequence, np.ndarray):
            if padding_length >= 0:
                sequence = np.concatenate(
                    (sequence, np.full((padding_length,) + sequence.shape[1:], padding_idx)))
            else:
                sequence = sequence[:padding_length]
        else:
            raise Exception("Type mismatch during padding!")
        return sequence

    def select_hotwords(self, label, num_hotwords_per_sample=None):
        if self.language == "zh":
            words = list(self.tokenizer_zh.cut(label))
            longer2words = [word for word in words if len(word) > 1]
            if longer2words:
                if num_hotwords_per_sample is None:
                    num_hotwords_per_sample = random.randint(1, min(self.num_hotwords_per_sample, len(longer2words)))
                selected_words = random.sample(longer2words, num_hotwords_per_sample)
                return selected_words
            else:
                return None
        else:
            words = label.split()
            n = min(random.randint(1, self.Norder), len(words))
            selected_ngrams = words[random.randint(0, len(words)-n):random.randint(0, len(words)-n)+n]
            return selected_ngrams

    def collator(self, samples):
        assert samples is not None

        if self.dataset_config.infer_type=="nobias":
            selected_ngrams=""
        else:
            selected_ngrams_list = []
            if random.random() < 0.3:
                for s in samples:
                    label = s['target']
                    selected_ngrams = self.select_hotwords(label)
                    if selected_ngrams:
                        selected_ngrams_list.extend(selected_ngrams)
                    # print(f"selected_ngrams: {selected_ngrams}", flush=True)
                    # print(f"selected_ngrams_list: {selected_ngrams_list}", flush=True)
                    # if random.random() < self.Pkeep:
                    #     if self.language == "zh":
                    #         # 中文分词处理
                    #         words = list(self.tokenizer_zh.cut(label))
                    #         longer2words = [word for word in words if len(word) > 1]
                    #         if longer2words:
                    #             num_hotwords_per_sample = random.randint(1, min(self.num_hotwords_per_sample, len(longer2words)))
                    #             selected_words = random.sample(longer2words, num_hotwords_per_sample)
                    #             selected_ngrams_list.append(" ".join(selected_words))
                    #     else:
                    #         # 英文直接split
                    #         words = label.split()
                    #         n = min(random.randint(1, self.Norder), len(words))
                    #         if len(words) >= n:
                    #             start_index = random.randint(0, len(words)-n)
                    #             selected_ngrams = words[start_index:start_index + n]
                    #             selected_ngrams_list.append("".join(selected_ngrams) if self.language == "zh" else " ".join(selected_ngrams))
            
                # if selected_ngrams_list is not None:
                    # selected_ngrams = ",".join(selected_ngrams_list)
                    selected_ngrams = ", ".join([ngram for ngram in selected_ngrams_list if ngram is not None]) 
            else:
                # selected_ngrams = "NOBIAS"
                selected_ngrams=""
            # print(f"selected_ngrams: {selected_ngrams}", flush=True)
                # selected_ngrams = "no relevant hotwords"
            # print(f"selected_ngrams: {selected_ngrams}", flush=True)


        for sample in samples:
            speech_path = sample.get("speech_path", None)
            target = sample.get("target", None)
            key = sample.get("key", None)
            context = sample.get("context", None)
            prompt = self.conver2qwen_prompt(speech_path, target, selected_ngrams, context, detailed_prompt=False)
            # print(f"prompt: {prompt}", flush=True)
            # pieces = prompt.get("pieces", [])

            example_ids = []
            label_masks = []
            prompt_length = 0
            audio_length = 0
            _processed_speech = False
            target = None

            for piece in prompt:
                _type = piece.get('type', None)
                _is_target = piece.get('is_target', False)
                
                if self.inference_mode and _is_target:
                    assert _type == 'text'
                    target = piece.get('text', '')
                    break
                
                if _type == 'text':
                    text = piece.get('text', '')
                    text_ids = self.tokenizer.encode(text)
                    example_ids.extend(text_ids)
                    text_id_length = len(text_ids)
                    prompt_length += text_id_length
                    label_masks.extend([_is_target for _ in range(text_id_length)])
                elif _type == 'speech':
                    assert not _processed_speech
                    _path = piece['path']
                    audio_raw, audio_mel, audio_length, audio_pseudo = sample['audio'], sample['audio_mel'], sample['audio_length'], sample['audio_pseudo']
                    example_ids.extend(audio_pseudo.tolist())
                    label_masks.extend([False for _ in range(audio_length)])
                    _processed_speech = True
                else:
                    raise ValueError("Invalid piece type: {}".format(_type))

            example_ids = torch.tensor(example_ids, dtype=torch.int64)
            label_masks = torch.tensor(label_masks, dtype=torch.bool)
            labels_ids = copy.deepcopy(example_ids)
            labels_ids[~label_masks] = self.IGNORE_INDEX
            sample["input_ids"] = example_ids
            sample["attention_mask"] = example_ids.ge(-1)
            sample["labels"] = labels_ids
            sample["prompt_length"] = prompt_length
            sample["audio_length"] = audio_length
        
        # inplement padding as contextual asr opensourced in SLT2024
        # input_ids_max_length = max([s['input_ids'].shape[0] for s in samples])
        # input_ids = torch.stack([self.pad(s['input_ids'], input_ids_max_length, self.tokenizer.pad_token_id) for s in samples])
        # attention_mask = torch.stack([self.pad(s['attention_mask'], input_ids_max_length, False) for s in samples])

        # if self.input_type == "raw":
        #     audio_raw_max_length = max([s['audio'].shape[0] for s in samples])
        #     audio_raw = torch.stack([self.pad(s['audio'], audio_raw_max_length, 0) for s in samples])
        #     audio_mask = torch.zeros(len(samples), audio_raw_max_length)
        #     for line, sample in enumerate(samples):
        #         audio_mask[line, :sample['audio'].shape[0]] = 1
        # elif self.input_type == "mel":
        #     audio_mel_max_length = max([s['audio_mel'].shape[0] for s in samples])
        #     audio_mel = torch.stack([self.pad(s['audio_mel'], audio_mel_max_length, 0) for s in samples])
        #     audio_mel_post_mask = torch.zeros(len(samples), (audio_mel_max_length + 1) // 2) # ad-hoc for whisper for 2x downsample from mel to feats
        #     for line, sample in enumerate(samples):
        #         audio_mel_post_mask[line, :(sample['audio_mel'].shape[0] + 1) // 2] = 1
    
        # modality_mask = torch.zeros_like(attention_mask)
        # for line, sample in enumerate(samples):
        #     modality_mask[line, :sample['audio_length']] = 1

        # if self.inference_mode:
        #     keys = [s['key'] for s in samples]
        #     targets = [s['target'] for s in samples]
        #     return {
        #         "input_ids": input_ids,
        #         "attention_mask": attention_mask,
        #         "audio": audio_raw if self.input_type == "raw" else None,
        #         "audio_mask": audio_mask if self.input_type == "raw" else None,
        #         "audio_mel": audio_mel if self.input_type == "mel" else None,
        #         "audio_mel_post_mask": audio_mel_post_mask if self.input_type == "mel" else None,
        #         "modality_mask": modality_mask,
        #         "keys": keys,
        #         "targets": targets
        #     }
        # else:
        #     labels = torch.stack([self.pad(s['labels'], input_ids_max_length, self.IGNORE_INDEX) for s in samples])
        #     return {
        #         "input_ids": input_ids,
        #         "labels": labels,
        #         "attention_mask": attention_mask,
        #         "audio": audio_raw if self.input_type == "raw" else None,
        #         "audio_mask": audio_mask if self.input_type == "raw" else None,
        #         "audio_mel": audio_mel if self.input_type == "mel" else None,
        #         "audio_mel_post_mask": audio_mel_post_mask if self.input_type == "mel" else None,
        #         "modality_mask": modality_mask
        #     }

        assert samples is not None 
        input_prompt_lengths = [s["audio_length"] + s['prompt_length'] for s in samples] #[120, 48, 82, 42]
        input_answer_lengths = [len(s["input_ids"]) - s["audio_length"] - s['prompt_length'] for s in samples]  #[0, 0, 0, 0]

        input_prompt_max_length = max(input_prompt_lengths)
        input_answer_max_length = max(input_answer_lengths)
        
        input_ids = torch.stack([
            self.padding(
                self.padding(samples[index]["input_ids"], input_prompt_max_length - input_prompt_lengths[index], self.tokenizer.pad_token_id, padding_side="left"),
                input_answer_max_length - input_answer_lengths[index], self.tokenizer.pad_token_id
            ) for index in range(len(samples))
        ])

        attention_mask = torch.stack([
            self.padding(
                self.padding(samples[index]["attention_mask"], input_prompt_max_length - input_prompt_lengths[index], False, padding_side="left"),
                input_answer_max_length - input_answer_lengths[index], False
            ) for index in range(len(samples))
        ])


        if self.input_type == "raw":
            audio_raw_max_length = max([s['audio'].shape[0] for s in samples])
            audio_raw = torch.stack([self.pad(s['audio'], audio_raw_max_length, 0)
                                     for s in samples])
            audio_mask = torch.zeros(len(samples), audio_raw_max_length)
            for line, sample in enumerate(samples):
                audio_mask[line, :sample['audio'].shape[0]] = 1
        elif self.input_type == "mel":
            audio_mel_max_length = max([s['audio_mel'].shape[0] for s in samples])
            audio_mel = torch.stack([self.pad(s['audio_mel'], audio_mel_max_length, 0)
                                  for s in samples])
            audio_mel_post_mask = torch.zeros(len(samples), (audio_mel_max_length + 1) // 2) # ad-hoc for whisper for 2x downsample from mel to feats
            for line, sample in enumerate(samples):
                audio_mel_post_mask[line, :(sample['audio_mel'].shape[0] + 1) // 2] = 1
    
        modality_mask = torch.zeros_like(attention_mask)
        for index in range(len(samples)):
            padding_left = input_prompt_max_length - input_prompt_lengths[index]
            left = padding_left + (samples[index]['input_ids'] < 0).float().argmax().item()
            modality_mask[index, left:left+samples[index]["audio_length"]] = True

        if self.inference_mode:
            keys = [s['key'] for s in samples]
            targets = [s['target'] for s in samples]

            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "audio": audio_raw if self.input_type == "raw" else None,
                "audio_mask": audio_mask if self.input_type == "raw" else None,
                "audio_mel": audio_mel if self.input_type == "mel" else None,
                "audio_mel_post_mask": audio_mel_post_mask if self.input_type == "mel" else None,
                "modality_mask": modality_mask,
                "keys": keys,
                "targets": targets
            }

        labels = torch.stack([
            self.padding(
                self.padding(samples[index]['labels'], input_prompt_max_length - input_prompt_lengths[index], self.IGNORE_INDEX, padding_side="left"),
                input_answer_max_length - input_answer_lengths[index], self.IGNORE_INDEX)
            for index in range(len(samples))
        ])
        
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "audio": audio_raw if self.input_type == "raw" else None,
            "audio_mask": audio_mask if self.input_type == "raw" else None,
            "audio_mel": audio_mel if self.input_type == "mel" else None,
            "audio_mel_post_mask": audio_mel_post_mask if self.input_type == "mel" else None,
            "modality_mask": modality_mask
        }

    def conver2qwen_prompt(self, speech_path, target, hotwords="", context=None, detailed_prompt=False):
        """将数据转换为Qwen格式的prompt
        Args:
            hotwords: 热词
            context: 对话历史上下文
            speech_path: 语音文件路径
            target: 目标文本(可选)
        Returns:
            转换后的pieces列表
        """
        # template = random.choice(self.prompt_templates).strip()
        if detailed_prompt:
            # sys_prompt = "You are a helpful assistant."
            sys_prompt = "You are a proficient speech recognition assistant. Your duty is to transcribe speech into text following these guidelines: 1. Output the transcription directly without any redundant or duplicate content. 2. If context is provided, infer useful clues and filter out useless information from the context to assist the recognition of the current speech. 3. Never repeat the given context and only output the transcription of the current speech input."
        else:
            # sys_prompt = "You are a helpful speech recognition assistant."
            sys_prompt = "You are a helpful assistant."
        
        # template = "Please transcribe the following audio into text with hotwords list might include distractors \"{hotwords}\" {audio}"
        # template = "Please refer to the following conversation history: \"{context}\" and hotwords list might include distractors: \"{hotwords}\"\n transcribe the following audio into text, audio: {audio}"
        if context is not None:
            context = context.replace("\n", " ")
        # template = "Please refer to the following conversation history: \"{context}\"\n transcribe the following audio into text.\n{audio}"
        # template = "Please transcribe the following audio into text.\n{audio}"
        # template = "Please refer to the following conversation history.\n {context}\n and hotwords list might include distractors.\n {hotwords}\ntranscribe the following audio into text.{audio}"
        template = "Please refer to the hotwords list might include distractors.\n {hotwords}\ntranscribe the following audio into text.{audio}"
        # template = "Hotwords \"{hotwords}\" {audio}"
        # assert speech_path and target, f"speech_path and target must be provided, speech_path: {speech_path}, target: {target}"
        assert "{audio}" in template, "template must contain {audio}"
        # 一次性完成所有替换
        # template = template.format(
        #     hotwords=hotwords if hotwords else "",
        #     audio="{audio}",  # 保持 {audio} 占位符不变
        #     context=context if context else ""
        # )
        template = template.format(
            hotwords=hotwords if hotwords else "",
            audio="{audio}",  # 保持 {audio} 占位符不变
        )

        # template = template.format(
        #     audio="{audio}",  # 保持 {audio} 占位符不变
        #     context=context if context else ""
        # )
        # print(f"template: {template}", flush=True)
        # 将模板按照 {audio} 分割
        pre_audio, post_audio = template.split("{audio}")
        
        if post_audio:
            pieces = [
                {
                    "type": "text", 
                    "is_target": False,
                    "text": f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
                },
                {
                    "type": "text",
                    "is_target": False, 
                    "text": f"<|im_start|>user\n{pre_audio}\n"
                },
                {
                    "type": "speech",
                    "is_target": False,
                    "path": speech_path
                },
                {
                    "type": "text",
                    "is_target": False,
                    "text": f"{post_audio}<|im_end|>\n"
                },
                {
                    "type": "text", 
                    "is_target": False,
                    "text": "<|im_start|>assistant\n"
                },
                {
                    "type": "text",
                    "is_target": True,
                    "text": target
                },
                {
                    "type": "text",
                    "is_target": True, 
                    "text": "<|im_end|>\n"
                }
            ]
        else:
            pieces = [
                {
                    "type": "text", 
                    "is_target": False,
                    "text": f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
                },
                {
                    "type": "text",
                    "is_target": False, 
                    "text": f"<|im_start|>user\n{pre_audio}\n"
                },
                {
                    "type": "speech",
                    "is_target": False,
                    "path": speech_path
                },
                {
                    "type": "text",
                    "is_target": False,
                    "text": "<|im_end|>\n"
                },
                {
                    "type": "text", 
                    "is_target": False,
                    "text": "<|im_start|>assistant\n"
                },
                {
                    "type": "text",
                    "is_target": True,
                    "text": target
                },
                {
                    "type": "text",
                    "is_target": True, 
                    "text": "<|im_end|>\n"
                }
            ]
        return pieces

    def template_example(self):
        if self.language == "zh":
            speech_path = "AAAAA.wav"
            target = "去年美国队长阿伦亨德森就曾在四月登陸"
        else:
            speech_path = "AAAAA.wav"
            target = "Last year Captain America's actor Alan Henderson landed in April"
        hotwords = self.select_hotwords(target, num_hotwords_per_sample=2)
        context = "你好今天天气怎么样\n美国的天气真是糟糕"
        hotwords = ", ".join(hotwords)
        pieces = self.conver2qwen_prompt(speech_path, target, hotwords=hotwords, context=context, detailed_prompt=self.detailed_prompt)
        print(f"pieces: {pieces}", flush=True)
        # save the template to file
        if self.prompt_template_path:
            with open(self.prompt_template_path, "w") as f:
                f.write(str(pieces))


def get_speech_dataset(dataset_config, tokenizer, split):
    dataset = HotwordsDataset(dataset_config, tokenizer, split)
    return dataset
