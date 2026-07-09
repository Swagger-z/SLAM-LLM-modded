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

from local.sort_conversation import parse_key4librispeech, parse_key4swbd, parse_key4magicdata

sys.path.append('/data/zhengjie/research/SLAM-LLM/src')
sys.path.append('/data/zhengjie/research/fairseq')
os.environ['PYTHONPATH'] = '/data/zhengjie/research/SLAM-LLM/src:' + '/data/zhengjie/research/fairseq:' + os.environ.get('PYTHONPATH', '')

# usage:
"""
    CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 python sequence_decode_multigpu_hubert.py \
    --dataset hkust \
    ../asr_magicdata/datasets/hkust_wo_st/hkust_test.jsonl \
    /data/zhengjie/research/SLAM-LLM/models/Qwen2-7b-pretrain-hkust-linear-steplrwarmupkeep1e-4-hubert-w-context-simpleprompt-20241228/asr_epoch_4_step_896 \
    /data/zhengjie/research/SLAM-LLM/models/Qwen2-7b-pretrain-hkust-linear-steplrwarmupkeep1e-4-hubert-w-context-simpleprompt-20241228/asr_epoch_4_step_896/decode_test_rp10_beam4_wi_stopcriteria
"""


# 更新 visible_gpus 的设置
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if visible_devices:
    visible_gpus = list(range(len(visible_devices.split(","))))
else:
    visible_gpus = list(range(torch.cuda.device_count()))

def load_speech_encoder(encoder_path, device):
    import fairseq
    # print(f'Loading encoder from {encoder_path}', flush=True)
    models, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([encoder_path])
    # print(f"cfg.model.apply_mask: {cfg.model.apply_mask}", flush=True)
    # print(f'Loaded encoder from {encoder_path}', flush=True)
    model = models[0]
    if cfg.model._name == 'hubert_ctc' or cfg.model._name == 'wav2vec_ctc':
        model.w2v_encoder.proj = None
        model.w2v_encoder.apply_mask = False
    model = model.to(device)
    model.eval()
    return model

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

def load_llm(llm_path, model_path, device):
    # 加载基础模型和分词器
    llm_model = AutoModelForCausalLM.from_pretrained(llm_path, device_map=device)
    tokenizer = AutoTokenizer.from_pretrained(llm_path)
    
    # 加载训练好的状态字典
    state_dict = torch.load(model_path, map_location='cpu')
    
    # 获取经过训练的 embedding 权重
    if "llm.model.embed_tokens.weight" in state_dict:
        # 将训练好的 embedding 加载到模型中
        llm_model.model.embed_tokens.weight.data = state_dict["llm.model.embed_tokens.weight"].to(device)
        print("Successfully loaded tuned embeddings")
    else:
        print("Warning: No tuned embeddings found in state dict")
    
    return llm_model, tokenizer

# @torch.no_grad()
# def extract_encoder_feature(wav_path, encoder):
#     device = next(iter(encoder.parameters())).device

#     audio_raw = whisper.load_audio(wav_path)
#     audio_raw = torch.from_numpy(audio_raw)
#     # print(f'audio_raw shape: {audio_raw.shape}', flush=True)
#     audio_raw = torch.nn.functional.layer_norm(audio_raw, audio_raw.shape)
#     audio_raw = audio_raw.unsqueeze(0).to(device)
#     # print(f'audio_raw shape: {audio_raw.shape}', flush=True)
#     results = encoder(source = audio_raw, mask=False, features_only=True)
    
#     encoder_outs = results['x']
#     # print(f'encoder_outs shape: {encoder_outs.shape}', flush=True)
#     return encoder_outs

@torch.no_grad()
def extract_encoder_feature(wav_path, encoder):
    device = next(iter(encoder.parameters())).device

    audio_raw = whisper.load_audio(wav_path)
    audio_raw = torch.from_numpy(audio_raw)
    audio_raw = torch.nn.functional.layer_norm(audio_raw, audio_raw.shape)
    audio_raw = audio_raw.unsqueeze(0).to(device)
    
    # 创建padding_mask（全1表示无padding）
    audio_mask = torch.ones_like(audio_raw, dtype=torch.long, device=device)
    
    # 根据encoder类型选择不同的特征提取方法
    if encoder.__class__.__name__.startswith('Wav2Vec2'):
        # wav2vec2模型的特征提取
        results = encoder.extract_features(
            source=audio_raw, 
            padding_mask=1-audio_mask, 
            mask=False,  # 推理时不使用mask
            layer=9
        )
        # results2 = encoder.extract_features(
        #     source=audio_raw, 
        #     padding_mask=1-audio_mask, 
        #     mask=False,  # 推理时不使用mask
        # )
        # print(f'results: {results.keys()}', flush=True)
        # print(f'results: {results["x"].shape}', flush=True)
        # print(f'results: {results["x"][:, :, 0:10]}', flush=True)
        # print(f'results2: {results2["x"][:, :, 0:10]}', flush=True)
        encoder_outs = results["x"]
    else:
        # hubert模型的特征提取
        results = encoder(
            source=audio_raw, 
            padding_mask=1-audio_mask, 
            mask=False,  # 推理时不使用mask
            features_only=True
        )
        # print(f'results: {results.keys()}', flush=True)
        # print(f'results["encoder_out"]: {results["encoder_out"].shape}', flush=True)
        # 检查返回结果的格式
        if "x" in results:
            # pretrain模型
            encoder_outs = results["x"]
        else:
            # finetune模型
            encoder_outs = results["encoder_out"]
            encoder_outs = encoder_outs.transpose(0, 1)
    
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
    # sys_prompt = "<|im_start|>system\nYou are a proficient speech recognition assistant. Your duty is to transform speech into accurate text following these guidelines: 1. Transcribe speech to text. 2. Output the transcription directly without any redundant or duplicate content. 3. Never repeat the conversation history text and only output the transcription of the current speech input.<|im_end|>\n"
    sys_prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    pre_prompt_part1 = "<|im_start|>user\nPlease refer to the following conversation history.\n"
    pre_prompt_part2 = "\ntranscribe the following audio into text.\n"
    pre_prompt = pre_prompt_part1 + context + pre_prompt_part2
    post_prompt = "<|im_end|>\n<|im_start|>assistant\n"
    
    sys_embeds = llm_model.model.embed_tokens(tokenizer(sys_prompt, return_tensors='pt').input_ids.to(device=device))
    pre_embeds = llm_model.model.embed_tokens(tokenizer(pre_prompt, return_tensors='pt').input_ids.to(device=device))
    post_embeds = llm_model.model.embed_tokens(tokenizer(post_prompt, return_tensors='pt').input_ids.to(device=device))

    speech_embeds = extract_speech_embeds(wav_path, encoder, projector)
    # print(f'speech_embeds shape: {speech_embeds.shape}', flush=True)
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

def parse_key(key, dataset='magicdata'):
    if dataset == 'hkust':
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
    print(f'id_part: {id_part}, num: {num}', flush=True)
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

        # logger.info(f"GPU {gpu_id}: Loading projector")
        projector = load_projector(ckpt_path.parent / '.hydra' / 'config.yaml', ckpt_path / 'pytorch_model.bin', device)
        # logger.info(f"GPU {gpu_id}: Loading encoder")
        encoder = load_speech_encoder(config['model_config']['encoder_path'], device)
        # logger.info(f"GPU {gpu_id}: Loading LLM")
        llm_model, tokenizer = load_llm(Path(config['model_config']['llm_path']), ckpt_path / 'pytorch_model.bin', device)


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

from typer import Option

def main(
    manifest_path: Path,
    ckpt_path: Path,
    output_path: Path,
    dataset: str = Option('magicdata', help="Dataset type (e.g., hkust, magicdata)"),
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
        id_part, num = parse_key(sample['key'], dataset)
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