import sys, os, shutil
from pathlib import Path
import regex as re
from loguru import logger
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict, Counter
from functools import partial
from itertools import chain, product, combinations, permutations, islice
from typing import Optional, List, Mapping, Callable, Any, Union
import json, yaml, pickle
import torch
import typer
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat, reduce, einsum
import whisper, types
from transformers import AutoModelForCausalLM, AutoTokenizer
# from cs_logits_processor import CodeSwitchGenerationLogitsProcessor
import multiprocessing as mtp
import random
from pypinyin import lazy_pinyin, Style
import re

from slam_llm.utils.compute_utils import calculate_output_length_1d
import logging
logger = logging.getLogger(__name__)

sys.path.append('/data/zhengjie/research/SLAM-LLM/src')
sys.path.append('/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/local')
os.environ['PYTHONPATH'] = '/data/zhengjie/research/SLAM-LLM/src:' + '/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/local' + os.environ.get('PYTHONPATH', '')


logits_processors = []

"""
    usage:
        CUDA_VISIBLE_DEVICES=0,1,2,3 python decode.py 
            /data/zhengjie/datasets/asr-research-data/MagicData-RAMC-segs/trans/test_abs_context.jsonl 
            2 
            /data/zhengjie/research/SLAM-LLM/models/Qwen2.5-7b-magicdata-linear-steplrwarmupkeep1e-4-whisperlarge-wi-context-20241009/asr_epoch_2_step_2672 
            /data/zhengjie/research/SLAM-LLM/models/Qwen2.5-7b-magicdata-linear-steplrwarmupkeep1e-4-whisperlarge-wi-context-20241009/asr_epoch_2_step_2672/decode_testset_beam4_pred_qwen_pred
"""

def to_pinyin(text):
    # """转换为拼音（无声调）"""
    # return ' '.join(lazy_pinyin(text, style=Style.NORMAL))
    """转换为拼音（带声调）"""
    return ' '.join(lazy_pinyin(text, style=Style.TONE3))

def build_ngram_index(names, n=2):
    """构建N-Gram倒排索引"""
    index = {}
    for name in names:
        for i in range(len(name) - n + 1):
            ngram = name[i:i+n].lower()
            index.setdefault(ngram, set()).add(name)
    return index

def find_candidate_names(sentence, ngram_index, n=2):
    """通过N-Gram倒排索引找到候选人名"""
    candidates = set()
    for i in range(len(sentence) - n + 1):
        ngram = sentence[i:i+n].lower()
        candidates.update(ngram_index.get(ngram, []))       
    return candidates

@lru_cache(maxsize=100000)
def similarity(name, sentence):
    return Levenshtein.ratio(name, sentence)

def generate_ngrams(sentence, n):
    """生成长度为n的n-grams"""
    sentence = sentence.split()
    return [' '.join(sentence[i:i+n]) for i in range(len(sentence)-n+1)]

def calculate_similarity_score(name, sentence, length_tolerance=3):
    """计算相似度分数"""
    max_similarity = 0
    
    # 如果是中文，转换为拼音
    if is_chinese(name) or is_chinese(sentence):
        name = to_pinyin(name)
        sentence = to_pinyin(sentence)
    
    name_words = name.split()
    name_length = len(name_words)
    sentence_ngrams = generate_ngrams(sentence, name_length)
    
    for ngram in sentence_ngrams:
        if abs(len(ngram) - len(name)) <= length_tolerance:
            sim = similarity(name.lower(), ngram.lower())
            max_similarity = max(max_similarity, sim)
    return max_similarity

def score_candidates(candidates, sentence):
    """为候选人名计算得分"""
    scores = {}
    for candidate in candidates:
        score = calculate_similarity_score(candidate, sentence)
        scores[candidate] = score
    return scores



def extract_gt_hotwords(target, hotwords_list):
    gt_hotwords = []
    for hotword in hotwords_list:
        # print(f"hotword: {hotword}", flush=True)
        # print(f"target: {target}", flush=True)
        if hotword in target:
            gt_hotwords.append(hotword)
    gt_hotwords = " ".join(gt_hotwords)
    return gt_hotwords


def load_speech_encoder(encoder_path, device):
    def extract_variable_length_features(self, x: torch.Tensor):
        """
        x : torch.Tensor, shape = (batch_size, n_mels, n_ctx)
            the mel spectrogram of the audio
        """
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)

        # assert x.shape[1:] == self.positional_embedding.shape, "incorrect audio shape"
        # x = (x + self.positional_embedding).to(x.dtype)
        x = (x + self.positional_embedding[: x.shape[1]]).to(x.dtype)

        for block in self.blocks:
            x = block(x)

        x = self.ln_post(x)
        return x
    
    encoder = whisper.load_model(name=encoder_path, device=device).encoder
    encoder.extract_variable_length_features = types.MethodType(extract_variable_length_features, encoder)
    return encoder

from slam_llm.models.projector import EncoderProjectorConcat
from omegaconf import OmegaConf
def load_projector(config_path, model_path, device):
    model_config = OmegaConf.load(config_path).model_config
    encoder_projector = EncoderProjectorConcat(model_config)
    # encoder_projector.load_state_dict({k.replace('encoder_projector.', ''): v for k, v in torch.load(model_path, map_location='cpu').items()})
    # deepspeed保存的pt多了一部分
    # 加载模型状态
    state_dict = torch.load(model_path, map_location='cpu')
    
    # 创建一个新的状态字典，忽略 'encoder.positional_embedding' 键
    filtered_state_dict = {
        k.replace('encoder_projector.', ''): v 
        for k, v in state_dict.items() 
        if not k.startswith('encoder.positional_embedding')
    }
    
    # 加载过滤后的状态字典
    encoder_projector.load_state_dict(filtered_state_dict)
    encoder_projector.to(device=device)
    return encoder_projector


def load_llm(llm_path, device_map):
    llm_model = AutoModelForCausalLM.from_pretrained(llm_path, device_map=device_map)
    tokenizer = AutoTokenizer.from_pretrained(llm_path)
    return llm_model, tokenizer



@torch.no_grad()
def extract_encoder_feature(wav_path, encoder):

    device = next(iter(encoder.parameters())).device

    audio_raw = whisper.load_audio(wav_path)
    audio_raw = whisper.pad_or_trim(audio_raw)

    mel_size = 128 # 80 for large v1 and v2, 128 for large v3
    audio_mel = (
        whisper.log_mel_spectrogram(audio_raw, n_mels=mel_size)
        .permute(1, 0)[None, :, :]
        .to(device)
    )

    encoder_outs = encoder.extract_variable_length_features(
        audio_mel.permute(0, 2, 1)
    )
    return encoder_outs

@torch.no_grad()
def extract_speech_embeds(wav_path, encoder, projector):

    encoder_outs = extract_encoder_feature(wav_path, encoder)
    speech_embeds = projector(encoder_outs)
    return speech_embeds

@torch.no_grad()
def extract_text_embeds(text, tokenizer, llm_model):
    device = next(iter(llm_model.parameters())).device
    return llm_model.model.embed_tokens(tokenizer(text, return_tensors='pt').input_ids.to(device=device))


from transformers.generation.stopping_criteria import StoppingCriteria
class StopOnTokens(StoppingCriteria):
    def __init__(self, stop_token_ids):
        self.stop_token_ids = set(stop_token_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        # import pdb; pdb.set_trace()
        # import pdb; pdb.set_trace()
        ret = [(len(set(input_ids[i].tolist()) & self.stop_token_ids) > 0) for i in range(input_ids.size(0))]
        ret = torch.BoolTensor(ret).to(device=input_ids.device, dtype=torch.bool)
        return ret


def decode(uttid, wav_path, hotwords, target, **kwargs):

    global llm_model, tokenizer, encoder, projector
    device = next(iter(llm_model.parameters())).device
    sys_prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    
    # pre_prompt = "<|im_start|>user\nTranscribe the following audio into text.\n"
    # pre_prompt = "<|im_start|>user\nPlease transcribe the following audio into text.\n"

    gt_hotwords = extract_gt_hotwords(target, hotwords)
    pre_prompt = f"<|im_start|>user\nTranscribe speech to text. Some hotwords might help. The hotwords are {gt_hotwords}.\n"
    print(f"pre_prompt: {pre_prompt}", flush=True)

    post_prompt = "<|im_end|>\n<|im_start|>assistant\n"
    print(f"pre_prompt: {pre_prompt}", flush=True)
    sys_embeds = llm_model.model.embed_tokens(tokenizer(sys_prompt, return_tensors='pt').input_ids.to(device=device))
    pre_embeds = llm_model.model.embed_tokens(tokenizer(pre_prompt, return_tensors='pt').input_ids.to(device=device))
    post_embeds = llm_model.model.embed_tokens(tokenizer(post_prompt, return_tensors='pt').input_ids.to(device=device))
    eos_embeds = llm_model.model.embed_tokens(tokenizer('<|im_end|>\n', return_tensors='pt').input_ids.to(device=device))

    speech_embeds = extract_speech_embeds(wav_path, encoder, projector)
    input_embeds = torch.cat([sys_embeds, pre_embeds, speech_embeds, post_embeds], dim=1)
    attention_masks = torch.ones(*input_embeds.shape[:2], dtype=torch.long, device=device)
    
    try:
        with torch.no_grad():
            model_outputs = llm_model.generate(
                inputs_embeds=input_embeds,
                stopping_criteria=[StopOnTokens(stop_token_ids=[151643,151645])],
                attention_mask=attention_masks,
                repetition_penalty=10.0,
                max_new_tokens=256, 
                min_length=1,
                num_beams=4,
                top_p=1.0,
                do_sample=False,
                temperature=0.1,
                pad_token_id=151643,
                eos_token_id=151645,
                # logits_processor=logits_processors,
                **kwargs
            )
        ret = tokenizer.batch_decode(model_outputs)
        print(f"ret: {ret}", flush=True)
    except Exception as e:
        logger.warning(f"Error in decoding {uttid}: {e}")
        ret = ['<|im_end|>']
    return uttid, ret


def init(ckpt_path, num_devices):
    _rank = mtp.current_process()._identity[0] - 1
    device = torch.device(f"cuda:{_rank % num_devices}")
    torch.set_default_device(device)

    global encoder, projector, llm_model, tokenizer, logits_processors

    ckpt_path = Path(ckpt_path)
    config_path = ckpt_path.parent / '.hydra' / 'config.yaml'
    with config_path.open() as f:
        config = yaml.safe_load(f)
    llm_path = Path(config['model_config']['llm_path'])
    model_path = ckpt_path / 'pytorch_model.bin'
    encoder_path = Path(config['model_config']['encoder_path'])


    logger.info(f"Loading projector ...")
    projector = load_projector(config_path, model_path, device)
    logger.info(f"Loading speech encoder ...")
    encoder = load_speech_encoder(encoder_path, device)
    logger.info(f"Loading LLM ...")
    llm_model, tokenizer = load_llm(llm_path, device)
    

    # logger.info(f"Loading logits processors ...")
    # logits_processors.append(CodeSwitchGenerationLogitsProcessor(
    #     tokenizer, 
    #     stop_words_ids=[[tokenizer.eos_token_id]],
    #     total_num_tokens=llm_model.lm_head.out_features,
    #     alpha=0.15
    # ))

    logger.info(f"Process {_rank} on {device=} initialized.")

def parse_args():
    parser = argparse.ArgumentParser(description='Decode audio files using SLAM-LLM model.')
    parser.add_argument('--manifest_path', type=str, required=True,
                      help='Path to manifest file')
    parser.add_argument('--num_workers_per_device', type=int, default=1,
                      help='Number of workers per device')
    parser.add_argument('--ckpt_path', type=str, required=True,
                      help='Path to checkpoint')
    parser.add_argument('--output_path', type=str, required=True,
                      help='Output path')
    parser.add_argument('--hotwords_list_path', type=str, required=True,
                      help='Path to hotwords list file')
    parser.add_argument('--ctc_file', type=str, required=False,
                      help='Path to CTC file')
    parser.add_argument('--word_freq.txt', type=str, default='magicdata',
                      help='Path to word frequency file')
    parser.add_argument('--lang', type=str, default='zh',
                      help='Language')

    return parser.parse_args()

def main():
    args = parse_args()

    manifest = []
    for line in manifest_path.read_text().splitlines():
        manifest.append(json.loads(line))

    ctc_results = {}
    with open(args.ctc_file, 'r') as f:
        for line in f:
            uttid, ctc = line.strip().split()
            ctc_results[uttid] = ctc
        print(f"load {len(ctc_results)} ctc results from {args.ctc_file} like {uttid} -> {ctc}")
    
    word_freq = {}
    with open(args.word_freq_file, 'r') as f:
        for line in f:
            word, freq = line.strip().split()
            word_freq[word] = int(freq)
        print(f"load {len(word_freq)} word frequency from {args.word_freq_file} like {word} -> {freq}")

    logger.info(f"Loaded {len(manifest)} samples from {manifest_path}")
    num_devices = torch.cuda.device_count()
    num_processes = num_devices * num_workers_per_device
    
    pool = ProcessPoolExecutor(
        max_workers=num_processes,
        initializer=init,
        initargs=(ckpt_path.as_posix(), num_devices)
    )

    hotwords_list = hotwords_list_path.read_text().splitlines()
    # print(f"hotwords_list: {hotwords_list}", flush=True)

    futures = []
    for sample in manifest:
        futures.append(pool.submit(decode, sample['key'], sample['source'],hotwords=hotwords_list, target=sample['target']))

    with output_path.open('w') as f:
        for future in tqdm(as_completed(futures), total=len(futures)):
            uttid, ret = future.result()
            ret = ret[0][:-10]
            f.write(f"{uttid}\t{ret}\n")
            f.flush()
    

    pool.shutdown()


def filter_hotwords_by_ctcassist(speech_embeds, hotwords_list, ctc_text, word_freq, filter_infer_sentence_few=True, probability_threshold=0.95, word_num=10):
    """
    过滤热词主函数
    
    Args:
        speech_embeds: 语音特征
        hotwords_list: 候选热词列表
        ctc_text: CTC解码文本
        common_words_5k: 常用词集合
        probability_threshold: 相似度阈值
        word_num: 最大保留词数
    """
    # 过滤常用词
    words_list = ctc_text.lower().split()
    filtered_words = [word for word in words_list if word not in word_freq]
    infer_sentence = ' '.join(filtered_words)
    
    # 构建ngram索引
    ngram_index = build_ngram_index(hotwords_list)
    
    # 找到候选词
    candidates = find_candidate_names(infer_sentence, ngram_index)
    
    # 计算相似度得分
    scores = score_candidates(candidates, infer_sentence)
    sorted_dict = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    
    if filter_infer_sentence_few:
        # 根据阈值和数量过滤
        high_score_items = [(k, v) for k, v in sorted_dict if v > probability_threshold]
        if len(high_score_items) < word_num:
            high_score_items = sorted_dict[:word_num]
    
        filtered_hotwords = [k for k, _ in high_score_items]
    return filtered_hotwords

def filter_hotwords_by_similarity(speech_embeds, hotwords_list, tokenizer, llm_model, top_k=5):
    device = next(iter(llm_model.parameters())).device
    
    # [num_words, max_len]
    hotwords_tokens = tokenizer(hotwords_list, padding=True, return_tensors='pt').to(device)
    
    # [num_words, max_len, dim]
    with torch.no_grad():
        hotwords_embeds = llm_model.model.embed_tokens(hotwords_tokens.input_ids)
    
    # [T, D] -> [1, D]
    speech_mean = speech_embeds.mean(dim=0, keepdim=True)
    
    # [num_words, L, D] -> [num_words, D]
    hotwords_embeds = hotwords_embeds.mean(dim=1)
    
    # [1, D], [num_words, D] -> [1, num_words]
    similarity = F.cosine_similarity(speech_mean.unsqueeze(1), hotwords_embeds.unsqueeze(0), dim=2)
    
    topk_values, topk_indices = torch.topk(similarity[0], min(top_k, len(hotwords_list)))
    return [hotwords_list[i] for i in topk_indices]


if __name__ == '__main__':
    typer.run(main)