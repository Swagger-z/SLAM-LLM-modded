import sys
import os
import shutil
import warnings
import json
import yaml
import random
import datetime
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Optional, List, Mapping, Callable, Any, Union
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mtp
import regex as re
import torch
import torch.nn.functional as F
import typer
from typer import Option, Argument
from loguru import logger
from tqdm import tqdm
import whisper
import types
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.append('/data/zhengjie/research/SLAM-LLM/src')
sys.path.append('/data/zhengjie/research/fairseq')
os.environ['PYTHONPATH'] = '/data/zhengjie/research/SLAM-LLM/src:/data/zhengjie/research/fairseq:' + os.environ.get('PYTHONPATH', '')

# 更新 visible_gpus 的设置
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if visible_devices:
    visible_gpus = list(range(len(visible_devices.split(","))))
else:
    visible_gpus = list(range(torch.cuda.device_count()))

# 在文件顶部设置内存分配策略
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

def extract_gt_hotwords(target, hotwords_list):
    gt_hotwords = []
    for hotword in hotwords_list:
        hotword = hotword.strip()
        if hotword in target:
            gt_hotwords.append(hotword)
    gt_hotwords = ", ".join(gt_hotwords)
    # if gt_hotwords == "":
        # gt_hotwords = "NOBIAS"
    return gt_hotwords

def extract_full_hotwords(target, hotwords_list):
    full_hotwords = []
    for hotword in hotwords_list:
        hotword = hotword.strip()
        full_hotwords.append(hotword)
    return full_hotwords

def extract_gt_hotwords_with_distractors_all(target, hotwords_list, num_total_words=0):
    """
    从目标文本中提取存在的热词，并添加干扰词使总数达到指定值
    
    参数:
        target: 目标文本
        hotwords_list: 热词列表
        num_total_words: 返回的总词数（热词+干扰词）
    
    返回:
        逗号分隔的热词和干扰词字符串
    """
    import random
    
    # 提取目标文本中存在的热词
    gt_hotwords = []
    remaining_hotwords = []  # 不在目标文本中的热词（用作干扰词）
    
    for hotword in hotwords_list:
        hotword = hotword.strip()
        if hotword in target:
            gt_hotwords.append(hotword)
        else:
            remaining_hotwords.append(hotword)
    
    # 如果热词数量不足指定值，添加干扰词
    num_distractors_needed = max(0, num_total_words - len(gt_hotwords))
    
    # 从不在目标中的热词中随机选择干扰词
    distractors = []
    if num_distractors_needed > 0 and remaining_hotwords:
        # 确保不要请求超过可用干扰词的数量
        num_distractors = min(num_distractors_needed, len(remaining_hotwords))
        distractors = random.sample(remaining_hotwords, num_distractors)
    
    # 合并热词和干扰词
    result_words = gt_hotwords + distractors
    
    # 如果总数仍不足N且有足够的热词，可以随机重复一些热词
    while len(result_words) < num_total_words and gt_hotwords:
        result_words.append(random.choice(gt_hotwords))
    
    # 打乱顺序，使热词和干扰词混合
    random.shuffle(result_words)
    
    # 连接为逗号分隔的字符串
    result = ", ".join(result_words)
    
    # # 如果没有词，返回"NOBIAS"（已注释）
    # if result == "":
    #     result = "NOBIAS"
    
    return result


def extract_gt_hotwords_with_distractors(target, hotwords_list, num_total_words=0):
    """
    从目标文本中提取存在的热词，并添加干扰词使总数达到指定值
    如果目标文本中没有热词，则返回空字符串
    
    参数:
        target: 目标文本
        hotwords_list: 热词列表
        num_total_words: 返回的总词数（热词+干扰词）
    
    返回:
        逗号分隔的热词和干扰词字符串，如果没有热词则返回空字符串
    """
    import random

    num_total_words = min(num_total_words, len(hotwords_list))
    logger.info(f"num_total_words: {num_total_words}")
    
    # 提取目标文本中存在的热词
    gt_hotwords = []
    remaining_hotwords = []  # 不在目标文本中的热词（用作干扰词）
    
    for hotword in hotwords_list:
        hotword = hotword.strip()
        if hotword in target:
            gt_hotwords.append(hotword)
        else:
            remaining_hotwords.append(hotword)
    
    # print(f"gt_hotwords: {gt_hotwords}", flush=True)
    # print(f"remaining_hotwords: {remaining_hotwords}", flush=True)
    # 如果目标文本中没有热词，直接返回空字符串
    if not gt_hotwords:
        # print(f"no hotwords in target: {target}", flush=True)
        return ""
    
    # 只有当目标文本中有热词时，才添加干扰词
    # 计算需要添加的干扰词数量
    num_distractors_needed = max(0, num_total_words - len(gt_hotwords))
    
    # 从不在目标中的热词中随机选择干扰词
    distractors = []
    if num_distractors_needed > 0 and remaining_hotwords:
        # 确保不要请求超过可用干扰词的数量
        num_distractors = min(num_distractors_needed, len(remaining_hotwords))
        distractors = random.sample(remaining_hotwords, num_distractors)
    
    # 合并热词和干扰词
    result_words = gt_hotwords + distractors
    
    # 如果总数仍不足N且有足够的热词，可以随机重复一些热词
    while len(result_words) < num_total_words and gt_hotwords:
        result_words.append(random.choice(result_words))
    
    # 打乱顺序，使热词和干扰词混合
    random.shuffle(result_words)
    
    # 连接为逗号分隔的字符串
    result = ", ".join(result_words)
    
    return result


def load_hotwords_lookup_table(hotwords_path: str) -> dict:
    """
    从指定路径加载热词JSON文件，并将其作为一个完整的字典（查询表）返回。
    键是音频ID，值是filtered_hotwords列表。
    """
    if not hotwords_path:
        return {}
    
    try:
        with open(hotwords_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 处理可能缺少根花括号的JSON文件
        if not content.strip().startswith('{'):
            content = '{' + content.strip().rstrip(',') + '}'
        
        data = json.loads(content)
        
        # 修改返回形式为 {key: filtered_hotwords}
        processed_data = {key: value.get('filtered_hotwords', []) for key, value in data.items()}
        
        return processed_data

    except Exception as e:
        return {}

def load_hubert_encoder(encoder_path, device):
    import fairseq
    models, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([encoder_path])
    model = models[0]
    if cfg.model._name == 'hubert_ctc' or cfg.model._name == 'wav2vec_ctc':
        model.w2v_encoder.proj = None
        model.w2v_encoder.apply_mask = False
    model = model.to(device)
    model.eval()
    return model

def load_whisper_encoder(encoder_path, device):
    def extract_variable_length_features(self, x: torch.Tensor):
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)
        x = (x + self.positional_embedding[: x.shape[1]]).to(x.dtype)
        for block in self.blocks:
            x = block(x)
        x = self.ln_post(x)
        return x
    
    encoder = whisper.load_model(name=encoder_path, device=device).encoder
    encoder.eval()
    encoder.extract_variable_length_features = types.MethodType(extract_variable_length_features, encoder)
    return encoder

@torch.no_grad()
def extract_hubert_features(wav_path, encoder):
    device = next(iter(encoder.parameters())).device
    audio_raw = whisper.load_audio(wav_path)
    audio_raw = torch.from_numpy(audio_raw)
    audio_raw = torch.nn.functional.layer_norm(audio_raw, audio_raw.shape)
    audio_raw = audio_raw.unsqueeze(0).to(device)
    audio_mask = torch.ones_like(audio_raw, dtype=torch.long, device=device)
    
    if encoder.__class__.__name__.startswith('Wav2Vec2'):
        results = encoder.extract_features(source=audio_raw, padding_mask=1-audio_mask, mask=False, layer=9)
        encoder_outs = results["x"]
    else:
        results = encoder(source=audio_raw, padding_mask=1-audio_mask, mask=False, features_only=True)
        encoder_outs = results["x"] if "x" in results else results["encoder_out"].transpose(0, 1)
    return encoder_outs

@torch.no_grad()
def extract_whisper_features(wav_path, encoder):
    device = next(iter(encoder.parameters())).device
    audio_raw = whisper.load_audio(wav_path)
    audio_raw = whisper.pad_or_trim(audio_raw)
    mel_size = 128  # 80 for large v1 and v2, 128 for large v3
    audio_mel = whisper.log_mel_spectrogram(audio_raw, n_mels=mel_size).permute(1, 0)[None, :, :].to(device)
    encoder_outs = encoder.extract_variable_length_features(audio_mel.permute(0, 2, 1))

    return encoder_outs

@torch.no_grad()
def extract_speech_embeds(wav_path, encoder, projector):
    encoder_outs = extract_features(wav_path, encoder)
    speech_embeds = projector(encoder_outs)
    return speech_embeds

def parse_key(key, dataset='magicdata'):
    if dataset == 'hkust_wo_st':
        parts = key.split('-')
        id_part = parts[0]
        num = parts[2]
    elif dataset == 'magicdata':
        parts = key.split('_')
        id_part = parts[0]
        num = int(parts[1])
    elif dataset == 'swbd':
        parts = key.split('_')
        id_part = parts[0] + '_' + parts[1].split('-')[0]
        num = parts[2].split('-')[0]
    elif dataset == 'hkust_longseg':
        parts = key.split('-')
        id_part = parts[0]
        num = parts[2]
    elif dataset == 'magicdata_longseg':
        parts = key.split('_')
        id_part = parts[0]
        num = int(parts[1])
    elif dataset == 'bjga':
        parts = key.split('_turn_')
        id_part = parts[0]
        num = int(parts[1])
    else:
        raise ValueError(f"Invalid dataset: {dataset}")
    return id_part, num

def truncate_context(context, max_length=100):
    if len(context) <= max_length:
        return context
    sentences = context.split(' ')
    truncated = []
    current_length = 0
    for sentence in reversed(sentences):
        if current_length + len(sentence) <= max_length:
            truncated.insert(0, sentence)
            current_length += len(sentence)
        else:
            break
    return ' '.join(truncated)

from slam_llm.models.projector import EncoderProjectorConcat
from omegaconf import OmegaConf

def load_projector(config_path, model_path, device):
    model_config = OmegaConf.load(config_path).model_config
    encoder_projector = EncoderProjectorConcat(model_config)
    state_dict = torch.load(model_path, map_location='cpu')
    filtered_state_dict = {
        k.replace('encoder_projector.', ''): v 
        for k, v in state_dict.items() 
        if k.startswith('encoder_projector')
    }
    encoder_projector.load_state_dict(filtered_state_dict)
    encoder_projector.to(device=device)
    return encoder_projector

def load_llm(llm_path, device, lora_path=None):
    llm_model = AutoModelForCausalLM.from_pretrained(llm_path, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained(llm_path)

    if lora_path is not None:
        # add lora without dropout for eval
        from peft import get_peft_model, LoraConfig
        logger.info(f"Loading LoRA modules")
        # loraconfig = LoraConfig(
        #     target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","gate_proj","down_proj"],
        #     r=8,
        #     lora_alpha=16,
        #     bias="none",
        #     task_type="CAUSAL_LM"
        # )
        loraconfig = LoraConfig(
            target_modules=["q_proj","v_proj"],
            r=8,
            lora_alpha=16,
            bias="none",
            task_type="CAUSAL_LM"
        )
        llm_model = get_peft_model(llm_model, loraconfig)
        state_dict = torch.load(lora_path, map_location='cpu')
        filtered_state_dict = {
            k.replace('llm.', ''): v
            for k, v in state_dict.items()
            if k.startswith('llm')
        }
        # # 将embed_tokens相关的参数换一个名字
        # filtered_state_dict = {
        #     (k.replace('modules_to_save.default.', '') if 'embed_tokens' in k else k): v
        #     for k, v in filtered_state_dict.items()
        # }
        # # 将lm_head相关的参数换一个名字
        # filtered_state_dict = {
        #     (k.replace('modules_to_save.default.', '') if 'lm_head' in k else k): v
        #     for k, v in filtered_state_dict.items()
        # }
        llm_model.load_state_dict(filtered_state_dict, strict=False)
        llm_model.eval()

    return llm_model, tokenizer


@torch.no_grad()
def extract_text_embeds(text, tokenizer, llm_model, lora=False):
    device = next(iter(llm_model.parameters())).device
    if lora:
        return llm_model.base_model.model.model.embed_tokens(tokenizer(text, return_tensors='pt').input_ids.to(device=device))
    return llm_model.model.embed_tokens(tokenizer(text, return_tensors='pt').input_ids.to(device=device))

def init(ckpt_path, num_gpus, encoder_type):
    global encoder, projector, llm_model, tokenizer, extract_features
    
    # 为每个进程分配一个GPU
    worker_id = mtp.current_process()._identity[0] % num_gpus
    device = f"cuda:{worker_id}"
    torch.cuda.set_device(device)
    
    # 载入checkpoints
    ckpt_path = Path(ckpt_path)
    config_path = ckpt_path.parent / '.hydra' / 'config.yaml'
    print(f"config_path: {config_path}")
    with config_path.open() as f:
        config = yaml.safe_load(f)
    
    # 加载encoder
    if encoder_type == "hubert":
        encoder = load_hubert_encoder(config['model_config']['encoder_path'], device)
        extract_features = extract_hubert_features
    else:
        encoder = load_whisper_encoder(config['model_config']['encoder_path'], device)
        extract_features = extract_whisper_features
    
    # 加载projector
    projector = load_projector(config_path, ckpt_path / 'pytorch_model.bin', device)
    # 加载LLM
    if config['train_config']['use_peft']:
        llm_model, tokenizer = load_llm(config['model_config']['llm_path'], device, lora_path=ckpt_path / 'pytorch_model.bin')
    else:
        llm_model, tokenizer = load_llm(config['model_config']['llm_path'], device)

from transformers.generation.stopping_criteria import StoppingCriteria
class StopOnTokens(StoppingCriteria):
    def __init__(self, stop_token_ids):
        self.stop_token_ids = set(stop_token_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        ret = [(len(set(input_ids[i].tolist()) & self.stop_token_ids) > 0) for i in range(input_ids.size(0))]
        ret = torch.BoolTensor(ret).to(device=input_ids.device, dtype=torch.bool)
        return ret

def decode_with_context(uttid, wav_path, context, prompt, encoder, projector, llm_model, tokenizer, hotwords_list=None, target=None, lora=False, load_filtered_hotwords=False):
    device = next(iter(llm_model.parameters())).device
    
    sys_prompt = prompt['sys_prompt']
    pre_prompt = prompt['pre_prompt']
    post_prompt = prompt['post_prompt']

    if hotwords_list is not None and target is not None:
        # hotwords = extract_gt_hotwords(target, hotwords_list)
        if load_filtered_hotwords:
            hotwords = hotwords_list.get(uttid, "")
            if hotwords != '':
                print(f"hotwords exist: {hotwords} in utt {uttid}", flush=True)
        else:
            hotwords = extract_gt_hotwords_with_distractors(target, hotwords_list, num_total_words=100)
        # hotwords = extract_full_hotwords(target, hotwords_list)
        pre_prompt = pre_prompt.format(context=context, hotwords=hotwords)
    else:
        pre_prompt = pre_prompt.format(context=context)
    
    # print(f"sys_prompt: {sys_prompt}", flush=True)
    # print(f"pre_prompt: {pre_prompt}", flush=True)
    # print(f"post_prompt: {post_prompt}", flush=True)
    
    sys_embeds = extract_text_embeds(sys_prompt, tokenizer, llm_model, lora=lora)
    pre_embeds = extract_text_embeds(pre_prompt, tokenizer, llm_model, lora=lora)
    post_embeds = extract_text_embeds(post_prompt, tokenizer, llm_model, lora=lora)

    # print(f"sys_prompt tokens: {tokenizer(sys_prompt, return_tensors='pt').input_ids}")
    # print(f"pre_prompt tokens: {tokenizer(pre_prompt, return_tensors='pt').input_ids}")
    # print(f"post_prompt tokens: {tokenizer(post_prompt, return_tensors='pt').input_ids}")

    # print(f"sys_embeds {sys_embeds.size()}: {sys_embeds}", flush=True)
    # print(f"pre_embeds {pre_embeds.size()}: {pre_embeds}", flush=True)
    # print(f"post_embeds {post_embeds.size()}: {post_embeds}", flush=True)

    speech_embeds = extract_speech_embeds(wav_path, encoder, projector)
    input_embeds = torch.cat([sys_embeds, pre_embeds, speech_embeds, post_embeds], dim=1)
    attention_masks = torch.ones(*input_embeds.shape[:2], dtype=torch.long, device=device)

    try:
        with torch.no_grad():
            # model_outputs = llm_model.generate(
            #     inputs_embeds=input_embeds,
            #     attention_mask=attention_masks,
            #     **kwargs
            # )
            model_outputs = llm_model.generate(
                inputs_embeds=input_embeds,
                stopping_criteria=[StopOnTokens(stop_token_ids=[151643,151645])],
                attention_mask=attention_masks,
                repetition_penalty=10.0,
                min_length=1,
                max_new_tokens=256, 
                num_beams=4,
                top_p=1.0,
                do_sample=False,
                temperature=1.0,
                pad_token_id=151643,
                eos_token_id=151645,
            )
        ret = tokenizer.batch_decode(model_outputs)
        return ret[0][:-10]  # Remove '<|im_end|>'
        # ret = ret[0][:-len(tokenizer.eos_token)]
    except Exception as e:
        logger.warning(f"Error in decoding {uttid}: {e}")
        return '<|im_end|>'
        # ret = tokenizer.eos_token
    
    return ret

def decode_without_context(uttid, wav_path, prompt, hotwords_list=None, target=None, lora=False, load_filtered_hotwords=False, **kwargs):
    global encoder, projector, llm_model, tokenizer
    
    try:
        device = next(iter(llm_model.parameters())).device
        
        sys_prompt = prompt['sys_prompt']
        pre_prompt = prompt['pre_prompt']
        post_prompt = prompt['post_prompt']
        
        # print(f"\n\ndebug: {uttid}", flush=True)
        # print(f"target: {target}\n\n", flush=True)
        # print(f"hotwords_list: {hotwords_list}\n\n", flush=True)

        if hotwords_list and target:
            if load_filtered_hotwords:
                hotwords = hotwords_list.get(uttid, "")
                if hotwords != '':
                    print(f"hotwords exist: {hotwords} in utt {uttid}", flush=True)
            else:
                # hotwords = extract_gt_hotwords(target, hotwords_list)
                hotwords = extract_gt_hotwords_with_distractors(target, hotwords_list, num_total_words=100)
            # hotwords = extract_full_hotwords(target, hotwords_list)
            if hotwords != '':
                print(f"hotwords exist: {hotwords}", flush=True)
            pre_prompt = pre_prompt.format(hotwords=hotwords)
        
        # test
        # print(f"uttid: {uttid}, pre_prompt: {pre_prompt}", flush=True)
        # print(f"uttid: {uttid}, target: {target}", flush=True)
        # print(f"uttid: {uttid}, hotwords_list: {hotwords_list}", flush=True)

        if lora:
            sys_embeds = extract_text_embeds(sys_prompt, tokenizer, llm_model, lora=True)
            pre_embeds = extract_text_embeds(pre_prompt, tokenizer, llm_model, lora=True)
            post_embeds = extract_text_embeds(post_prompt, tokenizer, llm_model, lora=True)
        else:
            sys_embeds = llm_model.model.embed_tokens(tokenizer(sys_prompt, return_tensors='pt').input_ids.to(device=device))
            pre_embeds = llm_model.model.embed_tokens(tokenizer(pre_prompt, return_tensors='pt').input_ids.to(device=device))
            post_embeds = llm_model.model.embed_tokens(tokenizer(post_prompt, return_tensors='pt').input_ids.to(device=device))

        speech_embeds = extract_speech_embeds(wav_path, encoder, projector)
        input_embeds = torch.cat([sys_embeds, pre_embeds, speech_embeds, post_embeds], dim=1)
        attention_masks = torch.ones(*input_embeds.shape[:2], dtype=torch.long, device=device)

        with torch.no_grad():
            model_outputs = llm_model.generate(
                inputs_embeds=input_embeds,
                stopping_criteria=[StopOnTokens(stop_token_ids=[151643,151645])],
                attention_mask=attention_masks,
                repetition_penalty=10.0,
                max_new_tokens=256, 
                num_beams=4,
                do_sample=False,
                pad_token_id=151643,
                eos_token_id=151645,
            )
        ret = tokenizer.batch_decode(model_outputs)
        print(f"uttid: {uttid}, ret: {ret}", flush=True)
        # ret = ret[0][:-len(tokenizer.eos_token)]
        # return ret[0][:-10]  # Remove '<|im_end|>'
        ret = ret[0][:-10]
        
        #  主动清理所有中间变量
        for var in [sys_embeds, pre_embeds, post_embeds, speech_embeds, 
                   input_embeds, attention_masks, model_outputs]:
            if isinstance(var, torch.Tensor):
                del var
        
        # 强制执行垃圾回收
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        return uttid, ret
    
    except Exception as e:
        logger.error(f"Error processing {uttid}: {str(e)}")
        torch.cuda.empty_cache()
        return uttid, '<|im_end|>'

def acquire_gpu(gpu_queue):
    return gpu_queue.get()

def release_gpu(gpu_queue, gpu_id):
    gpu_queue.put(gpu_id)

def process_conversation(conv_id, samples, gpu_queue, ckpt_path, config, output_dir, decode_type, prompt, hotwords_path=None, load_filtered_hotwords=False, **kwargs):
    gpu_id = acquire_gpu(gpu_queue)
    try:
        # 设置GPU
        device = torch.device(f"cuda:{gpu_id}")
        torch.set_default_device(device)
        
        # 加载模型
        encoder, projector, llm_model, tokenizer = load_models(ckpt_path, config, device)
        
        # 处理对话
        context = ""
        results = []
        
        for i, sample in sorted(samples, key=lambda x: x[0]):
            uttid = sample['key']
            wav_path = sample['source']
            target = sample['target']
            
            if decode_type == "fusion":
                transcription = decode_with_context(uttid, wav_path, context, prompt, encoder, projector, llm_model, tokenizer, target=target, lora=config['train_config']['use_peft'], load_filtered_hotwords=load_filtered_hotwords, **kwargs)
            elif decode_type == "context":
                transcription = decode_with_context(uttid, wav_path, context, prompt, encoder, projector, llm_model, tokenizer, lora=config['train_config']['use_peft'], load_filtered_hotwords=load_filtered_hotwords, **kwargs)
            else:
                raise ValueError(f"Invalid decode type: {decode_type}")
            results.append((uttid, transcription))
            context = truncate_context(context + ' ' + transcription, max_length=100)
            logger.info(f"uttid: {uttid}, transcription: {transcription}")
            logger.info(f"GPU {gpu_id}: Finished processing conversation {conv_id} turn {i}, context: {context}")

        logger.info(f"GPU {gpu_id}: Finished processing conversation: {conv_id}")
        return results
    
    finally:
        # 明确释放CUDA内存
        del encoder, projector, llm_model, tokenizer
        torch.cuda.empty_cache()
        release_gpu(gpu_queue, gpu_id)

# 将模型加载拆分为单独函数
def load_models(ckpt_path, config, device):
    ckpt_path = Path(ckpt_path)
    config_path = ckpt_path.parent / '.hydra' / 'config.yaml'
    with config_path.open() as f:
        config = yaml.safe_load(f)
    
    # 根据encoder_type选择加载函数和特征提取函数
    if config['model_config']['encoder_name'] == "hubert":
        encoder = load_hubert_encoder(config['model_config']['encoder_path'], device)
        global extract_features
        extract_features = extract_hubert_features
    else:  # whisper
        encoder = load_whisper_encoder(config['model_config']['encoder_path'], device)
        extract_features = extract_whisper_features

    projector = load_projector(config_path, ckpt_path / 'pytorch_model.bin', device)
    if config['train_config']['use_peft']:
        llm_model, tokenizer = load_llm(config['model_config']['llm_path'], device, lora_path=ckpt_path / 'pytorch_model.bin')
    else:
        llm_model, tokenizer = load_llm(config['model_config']['llm_path'], device)
    
    return encoder, projector, llm_model, tokenizer

# 将包装函数移到全局作用域
def process_conversation_wrapper(args_dict):
    return process_conversation(**args_dict)

def parse_args():
    parser = argparse.ArgumentParser(description='Decode audio files using SLAM-LLM model.')
    parser.add_argument('--manifest_path', type=str, required=True,
                      help='Path to manifest file')
    parser.add_argument('--num_workers_per_device', type=int, default=1,
                      help='Number of workers per device')
    parser.add_argument('--ckpt_path', type=str, required=True,
                      help='Path to checkpoint')
    parser.add_argument('--output_dir', type=str, required=True,
                      help='Output directory')
    parser.add_argument('--encoder_type', type=str, default='hubert',
                      choices=['hubert', 'whisper'],
                      help='Encoder type (hubert/whisper)')
    parser.add_argument('--decode_type', type=str, default='base',
                      choices=['base', 'context', 'hotwords', 'fusion'],
                      help='Decode type')
    parser.add_argument('--dataset', type=str, default='magicdata',
                      help='Dataset type')
    parser.add_argument('--stop_criteria', type=bool, default=True,
                      help='Whether to use stop criteria')
    parser.add_argument('--hotwords_path', type=str, default=None,
                      help='Path to hotwords file')
    parser.add_argument('--load_filtered_hotwords', action='store_true', default=False,
                      help='Whether to load filtered hotwords from JSON')
    parser.add_argument('--lora', action='store_true', default=False,
                      help='Whether to use LoRA')
    return parser.parse_args()

def main():
    args = parse_args()
    
    if args.decode_type == "hotwords" and not args.hotwords_path:
        raise ValueError("hotwords_path must be provided when decode_type is hotwords")
        
    manifest = [json.loads(line) for line in Path(args.manifest_path).read_text().splitlines()]
    logger.info(f"Loaded {len(manifest)} samples from {args.manifest_path}")
    
    num_devices = torch.cuda.device_count()
    num_processes = num_devices * args.num_workers_per_device

    # 构建prompt template
    if args.decode_type == "fusion":
        prompt = {
            'sys_prompt': "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
            # 'pre_prompt': "<|im_start|>user\nTranscribe speech to text. Some hotwords and conversation history might help. The hotwords are {hotwords}. the conversation history is: {context}.\n",
            'pre_prompt': "<|im_start|>user\nPlease refer to the following conversation history: \n {context}\n and hotwords list might include distractors.\n {hotwords}\ntranscribe the following audio into text.\n",
            'post_prompt': "<|im_end|>\n<|im_start|>assistant\n"
        }
        # prompt = {
        #     'sys_prompt': "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
        #     'pre_prompt': "<|im_start|>user\n<STARTOFCONTEXT>{context}<ENDOFCONTEXT> <STARTOFHOTWORDS>{hotwords}<ENDOFHOTWORDS> <AUDIO> \n",
        #     'post_prompt': " <ASR><|im_end|>\n<|im_start|>assistant\n"
        # }
    elif args.decode_type == "context":
        prompt = {
            'sys_prompt': "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
            'pre_prompt': "<|im_start|>user\nPlease refer to the following conversation history.\n{context}\ntranscribe the following audio into text.\n",
            # 'pre_prompt': "<|im_start|>user\nPlease refer to the following conversation history: \"{context}\"\n transcribe the following audio into text, audio: \n",
            # 'pre_prompt': "<|im_start|>user\nPlease refer to the following conversation history: \"{context}\"\n transcribe the following audio into text.\n\n",
            'post_prompt': "<|im_end|>\n<|im_start|>assistant\n"
        }
    elif args.decode_type == "hotwords":
        prompt = {
            'sys_prompt': "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
            # 'pre_prompt': "<|im_start|>user\nTranscribe speech to text. Some hotwords might help. The hotwords are {hotwords}.\n",
            # 'pre_prompt': "<|im_start|>user\nPlease transcribe the following audio into text with hotwords list including distractors \"{hotwords}\"\n",
            # 'pre_prompt': "<|im_start|>user\nPlease transcribe the following audio into text with hotwords list might include distractors \"{hotwords}\"\n",
            'pre_prompt': "<|im_start|>user\nPlease refer to the hotwords list might include distractors.\n {hotwords}\ntranscribe the following audio into text.\n",
            'post_prompt': "<|im_end|>\n<|im_start|>assistant\n"
        }
        # # hotwords out
        # prompt = {
        #     'sys_prompt': "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
        #     'pre_prompt': "<|im_start|>user\nPlease refer to the hotwords list might include distractors.\n {hotwords}\ntranscribe the following audio into text.\n",
        #     'post_prompt': ". When you recognize a word or phrase from the provided hotwords list, you must enclose it in <hw> and </hw> tags.<|im_end|>\n<|im_start|>assistant\n"
        # }
    elif args.decode_type == "base":
        prompt = {
            'sys_prompt': "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
            'pre_prompt': "<|im_start|>user\nPlease transcribe the following audio into text.\n\n",
            'post_prompt': "<|im_end|>\n<|im_start|>assistant\n"
        }
        # prompt = {
        #     'sys_prompt': "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
        #     'pre_prompt': "<|im_start|>user\n<AUDIO> \n",
        #     'post_prompt': " <ASR><|im_end|>\n<|im_start|>assistant\n"
        # }
    else:
        raise ValueError(f"Invalid decode type: {args.decode_type}")
    

    # 之前实验错了
    wrong_prompt = False
    if wrong_prompt:
        prompt['post_prompt'] = "<|im_start|>assistant\n"

    print("="*50 + " 解码设置 " + "="*50)
    print(f"decode type: {args.decode_type}")
    print(f"prompt: {prompt}")
    print("="*50 + " 解码设置 " + "="*50)

    # 提前打开输出文件
    output_path = args.output_dir + f"_decode.txt"
    print(f"output_path: {output_path}", flush=True)
    f_out = open(output_path, 'w')

    # hotwords_dict = None
    hotwords = None
    if args.decode_type in ["hotwords", "fusion"] and args.hotwords_path:
        if args.load_filtered_hotwords:
            hotwords = load_hotwords_lookup_table(args.hotwords_path)
        else:
            with open(args.hotwords_path, 'r') as file:
                hotwords = file.read().splitlines()

    if args.decode_type == "context" or args.decode_type == "fusion":
        # 按对话分组处理
        conversations = defaultdict(list)
        for sample in manifest:
            id_part, num = parse_key(sample['key'], args.dataset)
            conversations[id_part].append((num, sample))

        # 创建GPU队列
        gpu_queue = mtp.Manager().Queue()
        for gpu_id in visible_gpus:
            gpu_queue.put(gpu_id)

        # 加载config
        ckpt_path = Path(args.ckpt_path)
        config_path = ckpt_path.parent / '.hydra' / 'config.yaml'
        with config_path.open() as f:
            config = yaml.safe_load(f)

        # 准备参数列表
        if args.decode_type == "fusion":
            # print(f"load hotwords from {args.hotwords_path} decode type: {args.decode_type}")
            # print(f"prompt: {prompt}", flush=True)
            # with open(args.hotwords_path, 'r') as file:
            #     hotwords = file.read().splitlines()
            conversation_args = [
                {
                    'conv_id': conv_id,
                    'samples': samples,
                    'gpu_queue': gpu_queue,
                    'ckpt_path': args.ckpt_path,
                    'config': config,
                    'output_dir': args.output_dir,
                    'hotwords_list': hotwords,
                    'decode_type': args.decode_type,
                    'prompt': prompt,
                    'hotwords_path': args.hotwords_path,
                    'load_filtered_hotwords': args.load_filtered_hotwords,
                }
                for conv_id, samples in conversations.items()
            ]
        else:
            print(f"decode type: {args.decode_type}")
            conversation_args = [
                {
                    'conv_id': conv_id,
                    'samples': samples,
                    'gpu_queue': gpu_queue,
                    'ckpt_path': args.ckpt_path,
                    'config': config,
                    'output_dir': args.output_dir,
                    'prompt': prompt,
                    'decode_type': args.decode_type,
                }
                for conv_id, samples in conversations.items()
            ]

        # 直接使用全局的包装函数
        with mtp.Pool(len(visible_gpus)) as pool:
            for conversation_results in tqdm(
                pool.imap(process_conversation_wrapper, conversation_args),
                total=len(conversations),
                desc="Processing conversations"
            ):
                print(f"conversation_results: {conversation_results}", flush=True)
                for uttid, transcription in conversation_results:
                    f_out.write(f"{uttid}\t{transcription}\n")
                    f_out.flush()
    
    else:
        # 减少并行进程数量，每个GPU只运行一个进程
        num_processes = num_devices
        
        pool = ProcessPoolExecutor(
            max_workers=num_processes,
            initializer=init,
            initargs=(args.ckpt_path, num_devices, args.encoder_type)
        )

        # 分批处理，避免一次提交太多任务
        batch_size = 20  # 每批处理的样本数量
        futures_all = []
        
        if args.decode_type == "hotwords":
            # print(f"load hotwords from {args.hotwords_path} decode type: {args.decode_type}")
            # with open(args.hotwords_path, 'r') as file:
            #     hotwords = file.read().splitlines()
            # 按批次提交任务
            for i in range(0, len(manifest), batch_size):
                batch = manifest[i:i+batch_size]
                futures = [
                    pool.submit(
                        decode_without_context,
                        sample['key'],
                        sample['source'],
                        prompt,
                        hotwords_list=hotwords if 'hotwords' in locals() else None,
                        target=sample['target'],
                        lora=args.lora,
                        load_filtered_hotwords=args.load_filtered_hotwords,
                    )
                    for sample in batch
                ]
                
                # 等待当前批次完成
                for future in tqdm(as_completed(futures), total=len(futures)):
                    uttid, transcription = future.result()
                    f_out.write(f"{uttid}\t{transcription}\n")
                    f_out.flush()
                
                # 每批完成后清理缓存
                torch.cuda.empty_cache()
                
        elif args.decode_type == "base":
            # 类似地修改base模式的批处理
            for i in range(0, len(manifest), batch_size):
                batch = manifest[i:i+batch_size]
                futures = [
                    pool.submit(
                        decode_without_context,
                        sample['key'],
                        sample['source'],
                        prompt,
                        lora=args.lora,
                    )
                    for sample in batch
                ]
                
                # 等待当前批次完成
                for future in tqdm(as_completed(futures), total=len(futures)):
                    uttid, transcription = future.result()
                    f_out.write(f"{uttid}\t{transcription}\n")
                    f_out.flush()
                
                # 每批完成后清理缓存
                torch.cuda.empty_cache()

        pool.shutdown()
    
    # 最后关闭文件
    f_out.close()

if __name__ == '__main__':
    main()