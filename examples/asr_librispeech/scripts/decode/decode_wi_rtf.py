import sys
import os
import shutil
import warnings
import json
import yaml
import random
import datetime
import argparse
import time  # For RTF calculation
import soundfile as sf # For audio duration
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

# ---------------------- Hotwords Utils ----------------------

def load_hotwords_lookup_table(hotwords_path: str) -> dict:
    if not hotwords_path:
        return {}
    
    logger.info(f"Loading hotwords lookup table from {hotwords_path}...")
    try:
        with open(hotwords_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        if not content.strip().startswith('{'):
            content = '{' + content.strip().rstrip(',') + '}'
        
        data = json.loads(content)
        
        processed_data = {}
        for key, value in data.items():
            if isinstance(value, dict):
                processed_data[key] = value.get('filtered_hotwords', "")
            else:
                processed_data[key] = str(value)
        
        logger.info(f"Loaded {len(processed_data)} hotwords entries.")
        return processed_data

    except Exception as e:
        logger.error(f"Error loading hotwords file: {e}")
        return {}

def extract_gt_hotwords(target, hotwords_list):
    gt_hotwords = []
    target_list = target.strip().split()
    for hotword in hotwords_list:
        hotword = hotword.strip()
        if hotword in target_list:
            gt_hotwords.append(hotword)
    gt_hotwords = ", ".join(gt_hotwords)
    return gt_hotwords

def extract_gt_hotwords_with_distractors(target, hotwords_list, num_total_words=100):
    import random
    gt_hotwords = []
    remaining_hotwords = [] 
    
    for hotword in hotwords_list:
        hotword = hotword.strip()
        if hotword in target:
            gt_hotwords.append(hotword)
        else:
            remaining_hotwords.append(hotword)
            
    num_distractors_needed = max(0, num_total_words - len(gt_hotwords))
    distractors = []
    if num_distractors_needed > 0 and remaining_hotwords:
        num_distractors = min(num_distractors_needed, len(remaining_hotwords))
        distractors = random.sample(remaining_hotwords, num_distractors)
    
    result_words = gt_hotwords + distractors
    
    while len(result_words) < num_total_words and gt_hotwords:
        result_words.append(random.choice(result_words)) 
    
    random.shuffle(result_words)
    result = ", ".join(result_words)
    return result

# ---------------------- Model Loaders ----------------------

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
    mel_size = 128 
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
        from peft import get_peft_model, LoraConfig
        logger.info(f"Loading LoRA modules")
        loraconfig = LoraConfig(
            target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","gate_proj","down_proj"],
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
    
    worker_id = mtp.current_process()._identity[0] % num_gpus
    device = f"cuda:{worker_id}"
    torch.cuda.set_device(device)
    
    ckpt_path = Path(ckpt_path)
    config_path = ckpt_path.parent / '.hydra' / 'config.yaml'
    print(f"config_path: {config_path}")
    with config_path.open() as f:
        config = yaml.safe_load(f)
    
    if encoder_type == "hubert":
        encoder = load_hubert_encoder(config['model_config']['encoder_path'], device)
        extract_features = extract_hubert_features
    else:
        encoder = load_whisper_encoder(config['model_config']['encoder_path'], device)
        extract_features = extract_whisper_features
    
    projector = load_projector(config_path, ckpt_path / 'pytorch_model.bin', device)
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

# ---------------------- Decoding Logic ----------------------

def decode_with_context(uttid, wav_path, context, prompt, encoder, projector, llm_model, tokenizer, 
                        hotwords_str_from_sample="", 
                        global_hotwords_list=None,   
                        target=None, 
                        load_filtered_hotwords=False, 
                        lora=False):
    
    device = next(iter(llm_model.parameters())).device
    
    # 1. 获取音频时长
    try:
        audio_info = sf.info(wav_path)
        audio_duration = audio_info.duration
    except Exception as e:
        audio_duration = 0.0
        logger.warning(f"Failed to get duration for {wav_path}: {e}")

    # 2. 计时开始 & 显存重置 [Memory]
    start_time = time.time()
    torch.cuda.reset_peak_memory_stats(device) # 重置显存峰值统计

    sys_prompt = prompt['sys_prompt']
    pre_prompt = prompt['pre_prompt']
    post_prompt = prompt['post_prompt']

    # ------------------ Hotwords Logic ------------------
    current_hotwords = ""
    
    if load_filtered_hotwords:
        current_hotwords = hotwords_str_from_sample
        if current_hotwords:
             print(f"[{uttid}] Using filtered hotwords: {current_hotwords}", flush=True)
    elif global_hotwords_list and target is not None:
        current_hotwords = extract_gt_hotwords_with_distractors(target, global_hotwords_list, num_total_words=100)
    
    if "{hotwords}" in pre_prompt:
        if "{context}" in pre_prompt:
            pre_prompt = pre_prompt.format(context=context, hotwords=current_hotwords)
        else:
            pre_prompt = pre_prompt.format(hotwords=current_hotwords)
    else:
        if "{context}" in pre_prompt:
             pre_prompt = pre_prompt.format(context=context)

    sys_embeds = extract_text_embeds(sys_prompt, tokenizer, llm_model, lora=lora)
    pre_embeds = extract_text_embeds(pre_prompt, tokenizer, llm_model, lora=lora)
    post_embeds = extract_text_embeds(post_prompt, tokenizer, llm_model, lora=lora)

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
        final_ret = ret[0][:-10]  # Remove '<|im_end|>'
    except Exception as e:
        logger.warning(f"Error in decoding {uttid}: {e}")
        final_ret = '<|im_end|>'
    
    # 3. 记录峰值显存 (GB) [Memory]
    peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    # 4. 计时结束
    end_time = time.time()
    inference_time = end_time - start_time

    return final_ret, inference_time, audio_duration, peak_memory

def decode_without_context(uttid, wav_path, prompt, 
                           hotwords_str_from_sample="", 
                           global_hotwords_list=None,   
                           target=None, 
                           load_filtered_hotwords=False, 
                           lora=False, 
                           **kwargs):
    global encoder, projector, llm_model, tokenizer
    
    # 1. 获取音频时长
    try:
        audio_info = sf.info(wav_path)
        audio_duration = audio_info.duration
    except Exception:
        audio_duration = 0.0

    # 2. 计时开始
    start_time = time.time()

    try:
        device = next(iter(llm_model.parameters())).device
        
        # [Memory] 重置显存峰值统计
        torch.cuda.reset_peak_memory_stats(device)
        
        sys_prompt = prompt['sys_prompt']
        pre_prompt = prompt['pre_prompt']
        post_prompt = prompt['post_prompt']
        
        # ------------------ Hotwords Logic ------------------
        current_hotwords = ""
        
        if load_filtered_hotwords:
            current_hotwords = hotwords_str_from_sample
            if current_hotwords:
                pass 
        elif global_hotwords_list and target:
            current_hotwords = extract_gt_hotwords_with_distractors(target, global_hotwords_list, num_total_words=100)
        
        if "{hotwords}" in pre_prompt:
             pre_prompt = pre_prompt.format(hotwords=current_hotwords)
        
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
        final_ret = ret[0][:-10]
        
        # [Memory] 在清理之前记录峰值显存
        peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 3) # GB

        # 3. 计时结束 (在清理之前！)
        end_time = time.time()
        inference_time = end_time - start_time
        
        # Cleanup
        for var in [sys_embeds, pre_embeds, post_embeds, speech_embeds, 
                    input_embeds, attention_masks, model_outputs]:
            if 'var' in locals() and isinstance(var, torch.Tensor):
                del var
        
        return uttid, final_ret, inference_time, audio_duration, peak_memory
    
    except Exception as e:
        logger.error(f"Error processing {uttid}: {str(e)}")
        end_time = time.time()
        torch.cuda.empty_cache() 
        # 出错时显存为0或保持之前的状态
        return uttid, '<|im_end|>', end_time - start_time, audio_duration, 0.0

def acquire_gpu(gpu_queue):
    return gpu_queue.get()

def release_gpu(gpu_queue, gpu_id):
    gpu_queue.put(gpu_id)

def process_conversation(conv_id, samples, gpu_queue, ckpt_path, config, output_dir, decode_type, prompt, 
                         context_length=100, 
                         load_filtered_hotwords=False, 
                         global_hotwords_list=None,   
                         hotwords_path=None, 
                         **kwargs):
    
    gpu_id = acquire_gpu(gpu_queue)
    try:
        device = torch.device(f"cuda:{gpu_id}")
        torch.set_default_device(device)
        
        encoder, projector, llm_model, tokenizer = load_models(ckpt_path, config, device)
        
        context = ""
        results = []

        max_mem_so_far = 0.0 # 记录当前对话的最高值
        
        for i, sample_data in sorted(samples, key=lambda x: x[0]):
            # sample_data = sample[1]
            uttid = sample_data['key']
            wav_path = sample_data['source']
            target = sample_data['target']
            
            hotwords_str = sample_data.get('hotwords_context', "")
            
            if decode_type == "fusion":
                transcription, infer_time, audio_dur, peak_mem = decode_with_context(
                    uttid, wav_path, context, prompt, encoder, projector, llm_model, tokenizer, 
                    target=target, 
                    lora=config['train_config']['use_peft'],
                    hotwords_str_from_sample=hotwords_str,  
                    global_hotwords_list=global_hotwords_list, 
                    load_filtered_hotwords=load_filtered_hotwords, 
                    **kwargs
                )
            elif decode_type == "context":
                transcription, infer_time, audio_dur, peak_mem = decode_with_context(
                    uttid, wav_path, context, prompt, encoder, projector, llm_model, tokenizer, 
                    lora=config['train_config']['use_peft'], 
                    **kwargs
                )
            else:
                raise ValueError(f"Invalid decode type: {decode_type}")
            
            results.append((uttid, transcription, infer_time, audio_dur, peak_mem))
            
            context = truncate_context(context + ' ' + transcription, max_length=context_length)
            
            logger.info(f"uttid: {uttid}, transcription: {transcription}")
            logger.info(f"GPU {gpu_id}: Finished processing conversation {conv_id} turn {i}, context: {context}")

            # [优化日志] 只打印关键信息，或者当显存创新高时才强调
            # if peak_mem > max_mem_so_far:
            # max_mem_so_far = peak_mem
                # 加上 Log，这样你能看到随着 Context 变长，显存是不是在涨
            logger.info(f"Turn {i} (CtxLen {len(context)}): New Peak Mem {peak_mem:.2f} GB")
            # else:
                # 普通日志，不打印显存以免刷屏
                # logger.info(f"Turn {i} processed. RTF: {infer_time/audio_dur:.2f}")

        return results
    
    finally:
        del encoder, projector, llm_model, tokenizer
        torch.cuda.empty_cache()
        release_gpu(gpu_queue, gpu_id)

def load_models(ckpt_path, config, device):
    ckpt_path = Path(ckpt_path)
    config_path = ckpt_path.parent / '.hydra' / 'config.yaml'
    with config_path.open() as f:
        config = yaml.safe_load(f)
    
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

def process_conversation_wrapper(args_dict):
    return process_conversation(**args_dict)

def parse_args():
    parser = argparse.ArgumentParser(description='Decode audio files using SLAM-LLM model.')
    parser.add_argument('--manifest_path', type=str, required=True, help='Path to manifest file')
    parser.add_argument('--num_workers_per_device', type=int, default=1, help='Number of workers per device')
    parser.add_argument('--ckpt_path', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--encoder_type', type=str, default='hubert', choices=['hubert', 'whisper'], help='Encoder type')
    parser.add_argument('--decode_type', type=str, default='base', choices=['base', 'context', 'hotwords', 'fusion'], help='Decode type')
    parser.add_argument('--dataset', type=str, default='magicdata', help='Dataset type')
    parser.add_argument('--hotwords_path', type=str, default=None, help='Path to hotwords file')
    parser.add_argument('--lora', action='store_true', default=False, help='Whether to use LoRA')
    parser.add_argument('--context_length', type=int, default=100, help='Maximum length of conversation history context')
    parser.add_argument('--load_filtered_hotwords', action='store_true', default=False, help='Whether to load filtered hotwords directly')
    return parser.parse_args()

def main():
    args = parse_args()
    
    if args.decode_type in ["hotwords", "fusion"] and not args.hotwords_path:
        raise ValueError("hotwords_path must be provided when decode_type is hotwords or fusion")
        
    manifest = [json.loads(line) for line in Path(args.manifest_path).read_text().splitlines()]
    logger.info(f"Loaded {len(manifest)} samples from {args.manifest_path}")
    
    # ------------------ Pre-load Hotwords & Inject ------------------
    hotwords_lookup = None
    global_hotwords_list = []
    
    if args.decode_type in ["hotwords", "fusion"]:
        if args.load_filtered_hotwords:
            hotwords_lookup = load_hotwords_lookup_table(args.hotwords_path)
        else:
            logger.info(f"Loading global hotwords list from {args.hotwords_path}")
            with open(args.hotwords_path, 'r', encoding='utf-8') as f:
                global_hotwords_list = [line.strip() for line in f if line.strip()]

        logger.info("Injecting hotwords info into samples...")
        for sample in manifest:
            uttid = sample['key']
            sample['hotwords_context'] = ""
            if hotwords_lookup:
                sample['hotwords_context'] = hotwords_lookup.get(uttid, "")
        logger.info("Hotwords injection done.")
        # ----------------------------------------------------------------------

    num_devices = torch.cuda.device_count()
    
    # Qwen Template
    if args.decode_type == "fusion":
        prompt = {
            'sys_prompt': "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
            'pre_prompt': "<|im_start|>user\nPlease refer to the following conversation history: \n {context}\n and hotwords list might include distractors.\n {hotwords}\ntranscribe the following audio into text.\n",
            'post_prompt': "<|im_end|>\n<|im_start|>assistant\n"
        }
    elif args.decode_type == "context":
        prompt = {
            'sys_prompt': "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
            'pre_prompt': "<|im_start|>user\nPlease refer to the following conversation history.\n{context}\ntranscribe the following audio into text.\n",
            'post_prompt': "<|im_end|>\n<|im_start|>assistant\n"
        }
    elif args.decode_type == "hotwords":
        prompt = {
            'sys_prompt': "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
            'pre_prompt': "<|im_start|>user\nPlease refer to the hotwords list might include distractors.\n {hotwords}\ntranscribe the following audio into text.\n",
            'post_prompt': "<|im_end|>\n<|im_start|>assistant\n"
        }
    elif args.decode_type == "base":
        prompt = {
            'sys_prompt': "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
            'pre_prompt': "<|im_start|>user\nPlease transcribe the following audio into text and extract name entity in format of Text: text transcription Name Entity: name entity. Audio: \n",
            'post_prompt': "<|im_end|>\n<|im_start|>assistant\n"
        }
    else:
        raise ValueError(f"Invalid decode type: {args.decode_type}")
    
    print("="*50 + " 解码设置 (Qwen) " + "="*50)
    print(f"decode type: {args.decode_type}")
    print(f"prompt: {prompt}")
    print(f"context length: {args.context_length}")
    print(f"load_filtered_hotwords: {args.load_filtered_hotwords}")
    print("="*50 + " 解码设置 (Qwen) " + "="*50)

    output_path = args.output_dir + f"_decode.txt"
    print(f"output_path: {output_path}", flush=True)
    f_out = open(output_path, 'w')

    # Accumulators
    total_audio_duration = 0.0
    total_inference_time = 0.0
    global_max_memory = 0.0 # [Memory] Global Max

    if args.decode_type == "context" or args.decode_type == "fusion":
        conversations = defaultdict(list)
        for sample in manifest:
            id_part, num = parse_key(sample['key'], args.dataset)
            conversations[id_part].append((num, sample))

        gpu_queue = mtp.Manager().Queue()
        for gpu_id in visible_gpus:
            gpu_queue.put(gpu_id)

        ckpt_path = Path(args.ckpt_path)
        config_path = ckpt_path.parent / '.hydra' / 'config.yaml'
        with config_path.open() as f:
            config = yaml.safe_load(f)

        conversation_args = [
            {
                'conv_id': conv_id,
                'samples': samples,
                'gpu_queue': gpu_queue,
                'ckpt_path': args.ckpt_path,
                'config': config,
                'output_dir': args.output_dir,
                'decode_type': args.decode_type,
                'prompt': prompt,
                'context_length': args.context_length,
                'hotwords_path': args.hotwords_path,
                'load_filtered_hotwords': args.load_filtered_hotwords,
                'global_hotwords_list': global_hotwords_list
            }
            for conv_id, samples in conversations.items()
        ]

        with mtp.Pool(len(visible_gpus)) as pool:
            for conversation_results in tqdm(
                pool.imap(process_conversation_wrapper, conversation_args),
                total=len(conversations),
                desc="Processing conversations"
            ):
                for uttid, transcription, infer_time, audio_dur, peak_mem in conversation_results:
                    f_out.write(f"{uttid}\t{transcription}\n")
                    f_out.flush()
                    total_audio_duration += audio_dur
                    total_inference_time += infer_time
                    if peak_mem > global_max_memory:
                        global_max_memory = peak_mem
    
    else:
        # Base or Hotwords
        num_processes = num_devices
        pool = ProcessPoolExecutor(
            max_workers=num_processes,
            initializer=init,
            initargs=(args.ckpt_path, num_devices, args.encoder_type)
        )

        batch_size = 20
        
        for i in range(0, len(manifest), batch_size):
            batch = manifest[i:i+batch_size]
            futures = [
                pool.submit(
                    decode_without_context,
                    sample['key'],
                    sample['source'],
                    prompt,
                    hotwords_str_from_sample=sample.get('hotwords_context', ""),
                    global_hotwords_list=global_hotwords_list,
                    target=sample['target'],
                    load_filtered_hotwords=args.load_filtered_hotwords,
                    lora=args.lora
                )
                for sample in batch
            ]
            
            for future in tqdm(as_completed(futures), total=len(futures)):
                uttid, transcription, infer_time, audio_dur, peak_mem = future.result()
                f_out.write(f"{uttid}\t{transcription}\n")
                f_out.flush()
                total_audio_duration += audio_dur
                total_inference_time += infer_time
                if peak_mem > global_max_memory:
                    global_max_memory = peak_mem
            
            # 手动清理主进程缓存不是必须的，因为worker是独立的，但加上无妨
            torch.cuda.empty_cache()

        pool.shutdown()
    
    f_out.close()

    # Print Stats
    if total_audio_duration > 0:
        rtf = total_inference_time / total_audio_duration
        print("\n" + "="*50)
        print(f"Total Audio Duration: {total_audio_duration:.2f} seconds")
        print(f"Total Inference Time: {total_inference_time:.2f} seconds")
        print(f"Real-Time Factor (RTF): {rtf:.4f}")
        print(f"Max Peak GPU Memory: {global_max_memory:.2f} GB")
        print("="*50 + "\n")
    else:
        print("Warning: Total audio duration is 0.")

if __name__ == '__main__':
    main()