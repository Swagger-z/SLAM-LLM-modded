import sys, os
from pathlib import Path
import regex as re
from loguru import logger
from tqdm import tqdm
from collections import defaultdict
from typing import Optional, List, Mapping, Callable, Any, Union
import json, yaml
import torch
import typer
import torch.nn.functional as F
import whisper, types
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.multiprocessing as mp
from torch.multiprocessing import Pool, Manager, set_start_method
import datetime

sys.path.append('/data/zhengjie/research/SLAM-LLM/src')
os.environ['PYTHONPATH'] = '/data/zhengjie/research/SLAM-LLM/src:' + os.environ.get('PYTHONPATH', '')

# 更新 visible_gpus 的设置
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if visible_devices:
    visible_gpus = list(range(len(visible_devices.split(","))))
else:
    visible_gpus = list(range(torch.cuda.device_count()))


def load_speech_encoder(encoder_path, device):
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
    encoder.extract_variable_length_features = types.MethodType(extract_variable_length_features, encoder)
    return encoder

from slam_llm.models.projector import EncoderProjectorConcat
from omegaconf import OmegaConf
def load_projector(config_path, model_path, device):
    model_config = OmegaConf.load(config_path).model_config
    encoder_projector = EncoderProjectorConcat(model_config)
    state_dict = torch.load(model_path, map_location='cpu')
    filtered_state_dict = {
        k.replace('encoder_projector.', ''): v 
        for k, v in state_dict.items() 
        if not k.startswith('encoder.positional_embedding')
    }
    encoder_projector.load_state_dict(filtered_state_dict)
    encoder_projector.to(device=device)
    return encoder_projector

def load_llm(llm_path, device):
    llm_model = AutoModelForCausalLM.from_pretrained(llm_path, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained(llm_path)
    return llm_model, tokenizer

@torch.no_grad()
def extract_encoder_feature(wav_path, encoder):
    device = next(iter(encoder.parameters())).device
    audio_raw = whisper.load_audio(wav_path)
    audio_raw = whisper.pad_or_trim(audio_raw)
    mel_size = 128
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

def decode(uttid, wav_path, context, llm_model, tokenizer, encoder, projector, device, **kwargs):
    sys_prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    pre_prompt_part1 = "<|im_start|>user\nPlease refer to the following conversation history.\n"
    pre_prompt_part2 = "\ntranscribe the following audio into text.\n"
    pre_prompt = pre_prompt_part1 + context + pre_prompt_part2
    post_prompt = "<|im_end|>\n<|im_start|>assistant\n"
    print(f"sys_prompt: {sys_prompt}", flush=True)
    print(f"pre_prompt: {pre_prompt}", flush=True)
    print(f"post_prompt: {post_prompt}", flush=True)
    
    sys_embeds = llm_model.model.embed_tokens(tokenizer(sys_prompt, return_tensors='pt').input_ids.to(device=device))
    pre_embeds = llm_model.model.embed_tokens(tokenizer(pre_prompt, return_tensors='pt').input_ids.to(device=device))
    post_embeds = llm_model.model.embed_tokens(tokenizer(post_prompt, return_tensors='pt').input_ids.to(device=device))

    print(f"sys_prompt tokens: {tokenizer(sys_prompt, return_tensors='pt').input_ids}")
    print(f"pre_prompt tokens: {tokenizer(pre_prompt, return_tensors='pt').input_ids}")
    print(f"post_prompt tokens: {tokenizer(post_prompt, return_tensors='pt').input_ids}")

    print(f"sys_embeds {sys_embeds.size()}: {sys_embeds}", flush=True)
    print(f"pre_embeds {pre_embeds.size()}: {pre_embeds}", flush=True)
    print(f"post_embeds {post_embeds.size()}: {post_embeds}", flush=True)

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
                temperature=1.0,
                pad_token_id=151643,
                eos_token_id=151645,
                **kwargs
            )
        ret = tokenizer.batch_decode(model_outputs)
        return ret[0][:-10]  # Remove the last 10 characters (probably '<|im_end|>')
    except Exception as e:
        logger.warning(f"Error in decoding {uttid}: {e}")
        return '<|im_end|>'

def parse_key(key, dataset='hkust'):
    if dataset == 'hkust':
        parts = key.split('-')
        id_part = parts[0]
        num = parts[2]
    elif dataset == 'magicdata':
        parts = key.split('_')
        id_part = parts[0]
        num = int(parts[1])
    else:
        parts = key.split('-')
        id_part = parts[0]
        num = int(parts[-1])
    return id_part, num

def setup_logger(output_dir: Path, gpu_id: int):
    output_dir = output_dir / 'decode_log'
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f"gpu_{gpu_id}_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logger.add(log_file, rotation="500 MB", level="INFO")

def get_available_gpu(gpu_queue):
    gpu_id = gpu_queue.get()  # This will block if all GPUs are in use
    return gpu_id

def release_gpu(gpu_queue, gpu_id):
    gpu_queue.put(gpu_id)

def process_conversation(args):
    conv_id, samples, gpu_queue, ckpt_path, config, output_dir = args
    
    gpu_id = get_available_gpu(gpu_queue)
    try:
        setup_logger(output_dir, gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)

        logger.info(f"GPU {gpu_id}: Loading models")
        projector = load_projector(ckpt_path.parent / '.hydra' / 'config.yaml', ckpt_path / 'pytorch_model.bin', device)
        encoder = load_speech_encoder(config['model_config']['encoder_path'], device)
        llm_model, tokenizer = load_llm(Path(config['model_config']['llm_path']), device)

        logger.info(f"GPU {gpu_id}: Processing conversation {conv_id}")
        context = ""
        results = []

        for i, (_, sample) in enumerate(sorted(samples, key=lambda x: x[0]), 1):
            uttid = sample['key']
            wav_path = sample['source']
            
            logger.info(f"GPU {gpu_id}: Processing utterance {i}/{len(samples)} of conversation {conv_id}")
            logger.info(f"GPU {gpu_id}: Utterance ID: {uttid}")
            logger.info(f"GPU {gpu_id}: Current context:\n{context}")
            
            transcription = decode(uttid, wav_path, context, llm_model, tokenizer, encoder, projector, device)
            
            logger.info(f"GPU {gpu_id}: Decoded transcription for {uttid}: {transcription}")
            
            results.append((uttid, transcription))  
            context = truncate_context(context + ' ' + transcription)

        logger.info(f"GPU {gpu_id}: Finished processing conversation: {conv_id}")
        return results
    finally:
        release_gpu(gpu_queue, gpu_id)

def main(
    manifest_path: Path,
    ckpt_path: Path,
    output_path: Path,
):
    set_start_method('spawn', force=True)

    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for line in manifest_path.read_text().splitlines():
        manifest.append(json.loads(line))

    logger.info(f"Loaded {len(manifest)} samples from {manifest_path}")

    ckpt_path = Path(ckpt_path)
    config_path = ckpt_path.parent / '.hydra' / 'config.yaml'
    with config_path.open() as f:
        config = yaml.safe_load(f)

    # Group samples by conversation
    conversations = defaultdict(list)
    for sample in manifest:
        id_part, num = parse_key(sample['key'], dataset='magicdata')
        conversations[id_part].append((num, sample))

    num_gpus = len(visible_gpus)
    logger.info(f"Number of available GPUs: {num_gpus}")

    # 创建 GPU 队列
    manager = Manager()
    gpu_queue = manager.Queue()
    for gpu_id in visible_gpus:
        gpu_queue.put(gpu_id)

    # 准备参数列表
    conversation_args = [
        (conv_id, samples, gpu_queue, ckpt_path, config, output_dir) 
        for conv_id, samples in conversations.items()
    ]

    # 使用进程池处理对话
    with Pool(num_gpus) as pool:
        all_results = list(tqdm(
            pool.imap(process_conversation, conversation_args),
            total=len(conversations),
            desc="Processing conversations"
        ))

    # 将结果写入输出文件
    with output_path.open('w') as f:
        for conversation_results in all_results:
            for uttid, transcription in conversation_results:
                f.write(f"{uttid}\t{transcription}\n")

    logger.info(f"Decoding complete. Output written to {output_path}")

if __name__ == '__main__':
    typer.run(main)