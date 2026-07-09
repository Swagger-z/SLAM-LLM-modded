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
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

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

def extract_gt_hotwords(target, hotwords_list):
    gt_hotwords = []
    target_list = target
    for hotword in hotwords_list:
        hotword = hotword.strip()
        if hotword in target_list:
            gt_hotwords.append(hotword)
    gt_hotwords = ", ".join(gt_hotwords)
    return gt_hotwords

def extract_gt_hotwords_with_distractors(target, hotwords_list, num_total_words=100):
    """
    从目标文本中提取存在的热词，并添加干扰词使总数达到指定值
    如果目标文本中没有热词，则返回空字符串
    """
    import random

    # 限制最大词数
    num_total_words = min(num_total_words, len(hotwords_list))
    
    # 提取目标文本中存在的热词
    gt_hotwords = []
    remaining_hotwords = []  # 不在目标文本中的热词（用作干扰词）
    
    for hotword in hotwords_list:
        hotword = hotword.strip()
        if hotword in target:
            gt_hotwords.append(hotword)
        else:
            remaining_hotwords.append(hotword)
    
    # 如果目标文本中没有热词，直接返回空字符串
    if not gt_hotwords:
        return ""
    
    # 计算需要添加的干扰词数量
    num_distractors_needed = max(0, num_total_words - len(gt_hotwords))
    
    # 从不在目标中的热词中随机选择干扰词
    distractors = []
    if num_distractors_needed > 0 and remaining_hotwords:
        num_distractors = min(num_distractors_needed, len(remaining_hotwords))
        distractors = random.sample(remaining_hotwords, num_distractors)
    
    # 合并热词和干扰词
    result_words = gt_hotwords + distractors
    
    # 如果总数仍不足N且有足够的热词，可以随机重复一些热词（补足长度）
    while len(result_words) < num_total_words and gt_hotwords:
        result_words.append(random.choice(result_words))
    
    # 打乱顺序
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
        
        # 处理可能缺少根花括号的JSON文件 (容错)
        if not content.strip().startswith('{'):
            content = '{' + content.strip().rstrip(',') + '}'
        
        data = json.loads(content)
        
        # 提取 {key: filtered_hotwords_string} 
        # 注意：这里假设 filtered_hotwords 在 json 里已经是 list 或者 string，如果需要进一步处理可以在这里做
        # 下面的 .get('filtered_hotwords', []) 假设 json 结构是 {key: {..., "filtered_hotwords": [...]}}
        processed_data = {}
        for key, value in data.items():
            hw = value.get('filtered_hotwords', [])
            if isinstance(hw, list):
                hw = ", ".join(hw)
            processed_data[key] = hw
        
        return processed_data

    except Exception as e:
        logger.error(f"Error loading hotwords table: {e}")
        return {}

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
        # Llama 3 standard target modules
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
    # [IMPORTANT for Llama-3] add_special_tokens=False
    input_ids = tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids.to(device=device)
    if lora:
        return llm_model.base_model.model.model.embed_tokens(input_ids)
    return llm_model.model.embed_tokens(input_ids)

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

def decode_with_context(uttid, wav_path, context, prompt, encoder, projector, llm_model, tokenizer, hotwords_list=None, target=None, lora=False, load_filtered_hotwords=False):
    device = next(iter(llm_model.parameters())).device
    
    sys_prompt = prompt['sys_prompt']
    pre_prompt = prompt['pre_prompt']
    post_prompt = prompt['post_prompt']

    if hotwords_list is not None and target is not None:
        if load_filtered_hotwords:
            # 模式 A: 从 lookup table (dict) 中直接获取
            hotwords = hotwords_list.get(uttid, "")
            if hotwords != '':
                print(f"filtered hotwords found for {uttid}: {hotwords}", flush=True)
        else:
            # 模式 B: 从 list 中提取并添加干扰词
            hotwords = extract_gt_hotwords_with_distractors(target, hotwords_list, num_total_words=100)
        
        pre_prompt = pre_prompt.format(context=context, hotwords=hotwords)
        # print(f"pre_prompt: {pre_prompt}", flush=True)
    else:
        pre_prompt = pre_prompt.format(context=context)
    
    sys_embeds = extract_text_embeds(sys_prompt, tokenizer, llm_model, lora=lora)
    pre_embeds = extract_text_embeds(pre_prompt, tokenizer, llm_model, lora=lora)
    post_embeds = extract_text_embeds(post_prompt, tokenizer, llm_model, lora=lora)

    speech_embeds = extract_speech_embeds(wav_path, encoder, projector)
    input_embeds = torch.cat([sys_embeds, pre_embeds, speech_embeds, post_embeds], dim=1)
    attention_masks = torch.ones(*input_embeds.shape[:2], dtype=torch.long, device=device)

    # Llama-3 IDs
    stop_ids = [128001, 128009]

    try:
        with torch.no_grad():
            model_outputs = llm_model.generate(
                inputs_embeds=input_embeds,
                stopping_criteria=[StopOnTokens(stop_token_ids=stop_ids)],
                attention_mask=attention_masks,
                
                # 【关键配置：防止死循环】
                repetition_penalty=1.0,  # 保持 1.0 (无惩罚)，或最多 1.1
                num_beams=1,             # 使用 Greedy Search
                do_sample=False,
                
                min_length=1,
                max_new_tokens=256, 
                pad_token_id=128001, 
                eos_token_id=stop_ids,
            )
        ret = tokenizer.batch_decode(model_outputs)
        
        # 清理输出中的 special tokens
        clean_ret = ret[0]
        for token in ['<|eot_id|>', '<|end_of_text|>', '<|start_header_id|>', '<|end_header_id|>']:
             clean_ret = clean_ret.replace(token, '')
        return clean_ret.strip()
    
    except Exception as e:
        logger.warning(f"Error in decoding {uttid}: {e}")
        return ''
    
    return ''

def decode_without_context(uttid, wav_path, prompt, hotwords_list=None, target=None, lora=False, load_filtered_hotwords=False, **kwargs):
    global encoder, projector, llm_model, tokenizer
    
    try:
        device = next(iter(llm_model.parameters())).device
        
        sys_prompt = prompt['sys_prompt']
        pre_prompt = prompt['pre_prompt']
        post_prompt = prompt['post_prompt']
        
        if hotwords_list is not None and target is not None:
            if load_filtered_hotwords:
                # 模式 A: 从 lookup table (dict) 中直接获取
                hotwords = hotwords_list.get(uttid, "")
                if hotwords != '':
                    print(f"filtered hotwords found for {uttid}: {hotwords}", flush=True)
            else:
                # 模式 B: 从 list 中提取并添加干扰词
                hotwords = extract_gt_hotwords_with_distractors(target, hotwords_list, num_total_words=100)
            
            if hotwords != '':
                print(f"hotwords used: {hotwords}", flush=True)
            pre_prompt = pre_prompt.format(hotwords=hotwords)

        sys_embeds = extract_text_embeds(sys_prompt, tokenizer, llm_model, lora=lora)
        pre_embeds = extract_text_embeds(pre_prompt, tokenizer, llm_model, lora=lora)
        post_embeds = extract_text_embeds(post_prompt, tokenizer, llm_model, lora=lora)

        speech_embeds = extract_speech_embeds(wav_path, encoder, projector)
        input_embeds = torch.cat([sys_embeds, pre_embeds, speech_embeds, post_embeds], dim=1)
        attention_masks = torch.ones(*input_embeds.shape[:2], dtype=torch.long, device=device)

        # Llama-3 IDs
        stop_ids = [128001, 128009]

        with torch.no_grad():
            model_outputs = llm_model.generate(
                inputs_embeds=input_embeds,
                stopping_criteria=[StopOnTokens(stop_token_ids=stop_ids)],
                attention_mask=attention_masks,
                
                # 【关键配置：防止死循环】
                repetition_penalty=1.0, 
                num_beams=1,             
                do_sample=False,
                
                min_length=1,
                max_new_tokens=256, 
                pad_token_id=128001,
                eos_token_id=stop_ids,
            )
        ret = tokenizer.batch_decode(model_outputs)
        print(f"uttid: {uttid}, ret: {ret}", flush=True)
        
        clean_ret = ret[0]
        for token in ['<|eot_id|>', '<|end_of_text|>', '<|start_header_id|>', '<|end_header_id|>']:
             clean_ret = clean_ret.replace(token, '')
        clean_ret = clean_ret.strip()

        # 主动清理
        for var in [sys_embeds, pre_embeds, post_embeds, speech_embeds, 
                   input_embeds, attention_masks, model_outputs]:
            if isinstance(var, torch.Tensor):
                del var
        
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        return uttid, clean_ret
    
    except Exception as e:
        logger.error(f"Error processing {uttid}: {str(e)}")
        torch.cuda.empty_cache()
        return uttid, ''

def acquire_gpu(gpu_queue):
    return gpu_queue.get()

def release_gpu(gpu_queue, gpu_id):
    gpu_queue.put(gpu_id)

def process_conversation(conv_id, samples, gpu_queue, ckpt_path, config, output_dir, decode_type, prompt, hotwords_path=None, load_filtered_hotwords=False, **kwargs):
    gpu_id = acquire_gpu(gpu_queue)
    try:
        device = torch.device(f"cuda:{gpu_id}")
        torch.set_default_device(device)
        
        encoder, projector, llm_model, tokenizer = load_models(ckpt_path, config, device)
        
        context = ""
        results = []
        
        for i, sample in sorted(samples, key=lambda x: x[0]):
            uttid = sample['key']
            wav_path = sample['source']
            target = sample['target']
            
            if decode_type == "fusion":
                transcription = decode_with_context(
                    uttid, wav_path, context, prompt, encoder, projector, llm_model, tokenizer, 
                    hotwords_list=kwargs.get('hotwords_list'), # 从 kwargs 获取 hotwords_list
                    target=target, 
                    lora=config['train_config']['use_peft'], 
                    load_filtered_hotwords=load_filtered_hotwords, 
                    **kwargs
                )
            elif decode_type == "context":
                transcription = decode_with_context(
                    uttid, wav_path, context, prompt, encoder, projector, llm_model, tokenizer, 
                    lora=config['train_config']['use_peft'], 
                    load_filtered_hotwords=load_filtered_hotwords, 
                    **kwargs
                )
            else:
                raise ValueError(f"Invalid decode type: {decode_type}")
            results.append((uttid, transcription))
            context = truncate_context(context + ' ' + transcription, max_length=100)
            logger.info(f"uttid: {uttid}, transcription: {transcription}")
            logger.info(f"GPU {gpu_id}: Finished processing conversation {conv_id} turn {i}, context: {context}")

        logger.info(f"GPU {gpu_id}: Finished processing conversation: {conv_id}")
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
    parser.add_argument('--hotwords_path', type=str, default=None,
                      help='Path to hotwords file')
    # 新增参数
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
    
    # Llama-3 Template Components
    bos = "<|begin_of_text|>"
    start_header = "<|start_header_id|>"
    end_header = "<|end_header_id|>"
    eot = "<|eot_id|>"
    
    sys_content = "You are an automatic speech recognition assistant. Transcribe the audio into text verbatim."
    sys_str = f"{bos}{start_header}system{end_header}\n\n{sys_content}{eot}"

    user_header_str = f"{start_header}user{end_header}\n\n"
    assistant_header_str = f"{eot}{start_header}assistant{end_header}\n\n"

    if args.decode_type == "fusion":
        prompt = {
            'sys_prompt': sys_str,
            'pre_prompt': f"{user_header_str}Please refer to the following conversation history: \n {{context}}\n and hotwords list might include distractors.\n {{hotwords}}\ntranscribe the following audio into text.\n",
            'post_prompt': assistant_header_str
        }
    elif args.decode_type == "context":
        prompt = {
            'sys_prompt': sys_str,
            'pre_prompt': f"{user_header_str}Please refer to the following conversation history.\n{{context}}\ntranscribe the following audio into text.\n",
            'post_prompt': assistant_header_str
        }
    elif args.decode_type == "hotwords":
        prompt = {
            'sys_prompt': sys_str,
            'pre_prompt': f"{user_header_str}Please refer to the hotwords list might include distractors.\n {{hotwords}}\ntranscribe the following audio into text.\n",
            'post_prompt': assistant_header_str
        }
    elif args.decode_type == "base":
        prompt = {
            'sys_prompt': sys_str,
            'pre_prompt': f"{user_header_str}Please transcribe the following audio into text.\n",
            'post_prompt': assistant_header_str
        }
    else:
        raise ValueError(f"Invalid decode type: {args.decode_type}")

    print("="*50 + " 解码设置 (Llama-3) " + "="*50)
    print(f"decode type: {args.decode_type}")
    print(f"prompt: {prompt}")
    print("="*50 + " 解码设置 (Llama-3) " + "="*50)

    output_path = args.output_dir + f"_decode.txt"
    print(f"output_path: {output_path}", flush=True)
    f_out = open(output_path, 'w')

    # 加载热词
    hotwords_data = None
    if args.decode_type in ["hotwords", "fusion"] and args.hotwords_path:
        if args.load_filtered_hotwords:
            print(f"Loading filtered hotwords table from {args.hotwords_path}...")
            hotwords_data = load_hotwords_lookup_table(args.hotwords_path)
        else:
            print(f"Loading hotwords list from {args.hotwords_path}...")
            with open(args.hotwords_path, 'r') as file:
                hotwords_data = file.read().splitlines()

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

        conversation_args = []
        for conv_id, samples in conversations.items():
            arg = {
                'conv_id': conv_id,
                'samples': samples,
                'gpu_queue': gpu_queue,
                'ckpt_path': args.ckpt_path,
                'config': config,
                'output_dir': args.output_dir,
                'decode_type': args.decode_type,
                'prompt': prompt,
                'hotwords_path': args.hotwords_path,
                'load_filtered_hotwords': args.load_filtered_hotwords,
            }
            if args.decode_type == "fusion":
                 arg['hotwords_list'] = hotwords_data
            conversation_args.append(arg)

        with mtp.Pool(len(visible_gpus)) as pool:
            for conversation_results in tqdm(
                pool.imap(process_conversation_wrapper, conversation_args),
                total=len(conversations),
                desc="Processing conversations"
            ):
                for uttid, transcription in conversation_results:
                    f_out.write(f"{uttid}\t{transcription}\n")
                    f_out.flush()
    
    else:
        num_processes = num_devices
        pool = ProcessPoolExecutor(
            max_workers=num_processes,
            initializer=init,
            initargs=(args.ckpt_path, num_devices, args.encoder_type)
        )

        batch_size = 20
        futures_all = []
        
        # 统一处理 base 和 hotwords 的循环
        for i in range(0, len(manifest), batch_size):
            batch = manifest[i:i+batch_size]
            
            # 构建参数
            futures = []
            for sample in batch:
                kwargs = {
                    'uttid': sample['key'],
                    'wav_path': sample['source'],
                    'prompt': prompt,
                    'lora': args.lora,
                }
                if args.decode_type == "hotwords":
                    kwargs['hotwords_list'] = hotwords_data
                    kwargs['target'] = sample['target']
                    kwargs['load_filtered_hotwords'] = args.load_filtered_hotwords
                
                futures.append(pool.submit(decode_without_context, **kwargs))
            
            for future in tqdm(as_completed(futures), total=len(futures)):
                uttid, transcription = future.result()
                f_out.write(f"{uttid}\t{transcription}\n")
                f_out.flush()
            torch.cuda.empty_cache()

        pool.shutdown()
    
    f_out.close()

if __name__ == '__main__':
    main()