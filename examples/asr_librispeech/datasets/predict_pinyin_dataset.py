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
import random
import textgrid

# 本地pinyin_fuzz
import sys
sys.path.append('/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/local')
import os
os.environ['PYTHONPATH'] = '/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/local'
from pinyin_fuzz import PinyinConfusionSet


def parse_textgrid(textgrid_path):
    tg = textgrid.TextGrid.fromFile(textgrid_path)
    words = tg.getFirst('words')
    
    # 找到最后一个非空的interval作为EOU
    eou = max(interval.maxTime for interval in words if interval.mark.strip())
    
    # 收集所有非空的词和它们的时间间隔
    word_intervals = [(interval.mark, interval) for interval in words if interval.mark.strip()]
    
    return eou, word_intervals

class SpeechDatasetJsonl(torch.utils.data.Dataset):
    
    def __init__(self,
                 dataset_config,
                 tokenizer=None,
                 split='train',
                 ):
        super().__init__()
        self.dataset_config = dataset_config
        self.tokenizer = tokenizer
        # data_parallel_size = dist.get_world_size()
        data_parallel_size = 1
        
        # self.data_list = contents
        self.IGNORE_INDEX = -100  # The default setting in CrossEntropyLoss
        self.prompt = dataset_config.get("prompt", None)
        self.mel_size = dataset_config.get("mel_size", 80) # 80 for whisper large v1 and v2, 128 for large v3
        # self.prompt_library = [
        #     "Begin by converting the spoken words into written text. ",
        #     "Can you transcribe the speech into a written format? ",
        #     "Focus on translating the audible content into text. ",
        #     "Transcribe the speech by carefully listening to it. ",
        #     "Would you kindly write down the content of the speech? ",
        #     "Analyze the speech and create a written transcription. ",
        #     "Engage with the speech to produce a text-based version. ",
        #     "Can you document the speech in written form? ",
        #     "Transform the spoken words into text accurately. ",
        #     "How about putting the speech's content into writing? "
        # ]
        self.prompt_template = "USER: {}\n ASSISTANT:"
        self.answer_template = "{}"
        self.fix_length_audio = dataset_config.get("fix_length_audio", -1)
        self.inference_mode = dataset_config.get("inference_mode", False)
        self.normalize = dataset_config.get("normalize", False)
        self.input_type = dataset_config.get("input_type", None)
        self.speech_position = dataset_config.get('speech_position', 'prefix')
        self.detailed_prompt = False
        assert self.input_type in ["raw", "mel"], "input_type must be one of [raw, mel]" 
        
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

        # template_example()
        self.prompt_template_path = dataset_config.get("prompt_template_path", None)
        self.template_example()


    def mask_future_input(self, audio, sample_rate=16000):
        if random.random() > 0.5:
            return audio
        
        duration = len(audio) / sample_rate
        # mask_start = duration - random.uniform(0, self.max_mask_duration)
        mask_start = max(0, duration - random.uniform(0, min(duration, 0.5)))
        # print(f"mask_start: {mask_start}, duration: {duration}", flush=True)
        mask_start_sample = int(mask_start * sample_rate)
        
        if isinstance(audio, np.ndarray):
            audio[mask_start_sample:] = 0
        elif isinstance(audio, torch.Tensor):
            audio[mask_start_sample:] = 0
        
        return audio


    def get_source_len(self, data_dict):
        return data_dict["source_len"]

    def get_target_len(self, data_dict):
    
        return data_dict["target_len"] if "target_len" in data_dict else 0
    
    def __len__(self):
        return len(self.data_list)
    

    def __getitem__(self, index):
        data_dict = self.data_list[index]
        # data_dict = self.data_list[index]
        # key = data_dict.get("key", None)
        # pieces = data_dict.get("pieces", [])

        speech_path = data_dict.get("source", None)
        context = data_dict.get("context", None)
        target = data_dict.get("target", None)
        key = data_dict.get("key", None)

        # For Chinese
        pieces = self.conver2qwen_prompt(speech_path, target, pinyin=data_dict["pinyin"], detailed_prompt=False)
        # pieces = self.conver2qwen_prompt(speech_path, target, pinyin=data_dict["pinyin"], detailed_prompt=self.detailed_prompt)
        # pieces = self.conver2qwen_prompt(speech_path, target, detailed_prompt=self.detailed_prompt)

        # For English
        # pieces = self.conver2qwen_prompt(speech_path, target, pinyin=data_dict["phoneme"], detailed_prompt=False)
        # print(f"pieces: {pieces}", flush=True)

        def load_audio(audio_path):
            audio_raw = whisper.load_audio(audio_path)
            audio_mel = None

            if self.input_type == "raw":
                audio_raw = torch.from_numpy(audio_raw)
                if self.normalize:
                    audio_raw = torch.nn.functional.layer_norm(audio_raw, audio_raw.shape)
                audio_length = len(audio_raw) // 320 # ad-hoc for fairseq 320x downsample
                audio_length = audio_length // 5 # ad-hoc for 5x fc downsample
            elif self.input_type == "mel":
                audio_raw = whisper.pad_or_trim(audio_raw)
                # audio_raw = np.concatenate((np.zeros(random.randint(0, 16000)), audio_raw, np.zeros(random.randint(0, 16000)))).astype(audio_raw.dtype)[:16000*30]
                audio_mel = whisper.log_mel_spectrogram(audio_raw, n_mels=self.mel_size).permute(1, 0)
                audio_length = (audio_mel.shape[0] + 1) // 2  # ad-hoc for whisper for 2x downsample from mel to feats
                audio_length = audio_length // 5 # ad-hoc for 5x fc downsample
                # audio_length = calculate_output_length_1d(audio_length, 5, 5, 0) # ad-hoc for 5x cov1d downsample
            if self.fix_length_audio > 0:
                audio_length = self.fix_length_audio
            audio_pseudo = torch.full((audio_length,), -1) # placeholder
            
            return audio_raw, audio_mel, audio_length, audio_pseudo
        
        example_ids = []
        label_masks = []
        
        prompt_length = 0
        audio_length = 0
        _processed_speech = False
        target = None
        
        for piece in pieces:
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
                audio_raw, audio_mel, audio_length, audio_pseudo = load_audio(_path)
                example_ids.extend(audio_pseudo.tolist())
                label_masks.extend([False for _ in range(audio_length)])
                _processed_speech = True
            else:
                raise ValueError("Invalid piece type: {}".format(_type))
            
        example_ids = torch.tensor(example_ids, dtype=torch.int64)
        label_masks = torch.tensor(label_masks, dtype=torch.bool)
            
        ret = {
            'input_ids': example_ids,
            'attention_mask': example_ids.ge(-1),
            "audio": audio_raw if self.input_type == "raw" else None,
            "audio_mel": audio_mel if self.input_type == "mel" else None,
            "audio_length": audio_length,
            "prompt_length": prompt_length,
        }
        
        if self.inference_mode:
            assert target is not None
            ret.update({
                'key': key,
                'target': target,
            })
        
        else:
            labels_ids = copy.deepcopy(example_ids)
            labels_ids[~label_masks] = self.IGNORE_INDEX
            
            ret.update({
                'labels': labels_ids,
            })
        return ret
                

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

    def collator(self, samples):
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
    
    def conver2qwen_prompt(self, speech_path, target, hotwords="",pinyin="", context=None, detailed_prompt=False, template=None):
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
            # sys_prompt = "You are a proficient speech recognition assistant. Your duty is to transform speech into accurate text following these guidelines: 1. Transcribe speech to text. 2. Output the transcription directly without any redundant or duplicate content. 3. Never repeat the conversation history text and only output the transcription of the current speech input."
            sys_prompt = "You are a helpful speech recognition assistant. Your duty is to trancribe speech into corresponding pinyin sequence and text in format of <|pinyin|> pinyin sequence <|txt|> text, do not output any redundant or duplicate content."
            # sys_prompt = "You are a helpful speech recognition assistant. Your duty is to trancribe speech into corresponding pinyin sequence and text in format of <|pinyin|> pinyin sequence <|txt|> text without any redundant or duplicate content."
        else:
            sys_prompt = "You are a helpful assistant."
        
        if template is None:
            # template = "Transcribe speech to text. Some hotwords might help. The hotwords are {hotwords} {audio} {pinyin}"
            # template = "Transcribe speech to text {audio}"
            # template = "Please transcribe the following audio into pinyin sequence.\n {audio}"
            # template = "Please transcribe the following audio into text.\n {audio}"
            # template = "Please transcribe the following audio into pinyin sequence and text with pinyin sequence assist {pinyin}.\n {audio}"
            # template = "<|pinyin|> {pinyin}.\n {audio}"
            # template = "Please transcribe the following audio into pinyin sequence and text. {audio}"
            # template = "Please transcribe the following audio into pinyin sequence and text successively in format of pinyin sequence <|txt|> text. {audio}"
            # template = "Please transcribe the following audio into pinyin sequence and text in format of Pinyin: pinyin sequence Text: text transcription. Audio: {audio}"
            template = "Please transcribe the following audio into phonetic symbols sequence and text in format of Phonetic symbols: phonetic symbols sequence Text: text transcription. Audio: {audio}"
            # template = "Please transcribe the following audio into transcription in format of text with pinyin like this: Text with pinyin: 今 jīn 晚 wǎn. Audio: {audio}"

        assert speech_path and target, f"speech_path and target must be provided, speech_path: {speech_path}, target: {target}"
        assert "{audio}" in template, "template must contain {audio}"
        # 一次性完成所有替换
        # template = template.format(
        #     hotwords=hotwords if hotwords else "",
        #     pinyin=pinyin if pinyin else "",
        #     audio="{audio}",  # 保持 {audio} 占位符不变
        #     context=context if context else ""
        # )
        # 将模板按照 {audio} 分割
        pre_audio, post_audio = template.split("{audio}")
        # target = pinyin
        # target = pinyin  + " <|txt|> " + target
        # target =  " <|pinyin|> " + pinyin + " <|txt|> " + target
        # target =  pinyin + " <|txt|> " + target
        target = f"Pinyin:{pinyin} Text:{target}"
        # target = f"Phonetic symbols:{pinyin} Text:{target}"

        # convert to text with pinyin
        # pinyin_text_pairs = [f"{p} {t}" for p, t in zip(pinyin.split(), target)]
        
        # pinyin_text_pairs = []
        # pinyin_tokens = pinyin.split()

        # # 处理 target：先分词
        # target_tokens = []
        # current_eng = []

        # for char in target:
        #     if all(ord(c) < 128 for c in char):  # 英文
        #         current_eng.append(char)
        #     else:  # 中文
        #         if current_eng:  # 处理累积的英文
        #             target_tokens.append(''.join(current_eng))
        #             current_eng = []
        #         target_tokens.append(char)

        # if current_eng:  # 处理末尾的英文
        #     target_tokens.append(''.join(current_eng))

        # # 直接组合拼音和对应字符
        # pinyin_text_pairs = [f"{p} {t}" for p, t in zip(pinyin_tokens, target_tokens)]
        # # print(pinyin_text_pairs)

        # target = "Text with pinyin: " + " ".join(pinyin_text_pairs)
        # print(f"target: {target}", flush=True)
        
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
        # hotwords = "美国队长"
        pinyin = "qù nián měi guó duì zhǎng Alan hēn dé sēn jiù céng zài sì yuè dēng lù CS"
        # context = "去年美国队长阿伦·亨德森就曾在四月登陸"
        speech_path = "AAAAA.wav"
        target = "去年美国队长Alan亨德森就曾在四月登陸CS"
        pieces = self.conver2qwen_prompt(speech_path, target, pinyin=pinyin, detailed_prompt=self.detailed_prompt)
        print(f"pieces: {pieces}", flush=True)
        # save the template to file
        if self.prompt_template_path:
            with open(self.prompt_template_path, "w") as f:
                f.write(str(pieces))

def get_speech_dataset(dataset_config, tokenizer, split):
    dataset = SpeechDatasetJsonl(dataset_config, tokenizer, split)

    return dataset
