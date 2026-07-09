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

sys.path.append('/data/zhengjie/research/SLAM-LLM/src')
sys.path.append('/data/zhengjie/research/fairseq')
os.environ['PYTHONPATH'] = '/data/zhengjie/research/SLAM-LLM/src:/data/zhengjie/research/fairseq:' + os.environ.get('PYTHONPATH', '')

logits_processors = []

"""
    usage:
        CUDA_VISIBLE_DEVICES=0,1,2,3 python decode.py 
            /data/zhengjie/datasets/asr-research-data/MagicData-RAMC-segs/trans/test_abs_context.jsonl 
            2 
            /data/zhengjie/research/SLAM-LLM/models/Qwen2.5-7b-magicdata-linear-steplrwarmupkeep1e-4-whisperlarge-wi-context-20241009/asr_epoch_2_step_2672 
            /data/zhengjie/research/SLAM-LLM/models/Qwen2.5-7b-magicdata-linear-steplrwarmupkeep1e-4-whisperlarge-wi-context-20241009/asr_epoch_2_step_2672/decode_testset_beam4_pred_qwen_pred
"""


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
    return model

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
        if k.startswith('encoder_projector.')
    }
    
    # 加载过滤后的状态字典
    encoder_projector.load_state_dict(filtered_state_dict)
    encoder_projector.to(device=device)
    return encoder_projector


def load_llm(llm_path, device_map):
    llm_model = AutoModelForCausalLM.from_pretrained(llm_path, device_map=device_map)
    tokenizer = AutoTokenizer.from_pretrained(llm_path)

    # define eos token
    eos_token_id = tokenizer.eos_token_id
    eos_token = tokenizer.decode([eos_token_id])
    return llm_model, tokenizer, eos_token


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
        )
        encoder_outs = results["x"]
    else:
        # hubert模型的特征提取
        results = encoder(
            source=audio_raw, 
            padding_mask=1-audio_mask, 
            mask=False,  # 推理时不使用mask
            features_only=True
        )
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

@torch.no_grad()
def extract_text_embeds(text, tokenizer, llm_model):
    device = next(iter(llm_model.parameters())).device
    return llm_model.model.embed_tokens(tokenizer(text, return_tensors='pt').input_ids.to(device=device))


def decode(uttid, wav_path, **kwargs):

    global llm_model, tokenizer, encoder, projector, eos_token
    device = next(iter(llm_model.parameters())).device
    # pre_prompt = "<|im_start|>user\nTranscribe the following audio into text.\n"
    prompt = "USER: Transcribe speech to text. Output the transcription directly without redundant content. Ensure that the output is not duplicated. \n ASSISTANT:"
    prompt_embeds = llm_model.model.embed_tokens(tokenizer(prompt, return_tensors='pt').input_ids.to(device=device))

    speech_embeds = extract_speech_embeds(wav_path, encoder, projector)
    input_embeds = torch.cat([speech_embeds, prompt_embeds], dim=1)
    attention_masks = torch.ones(*input_embeds.shape[:2], dtype=torch.long, device=device)
    
    try:
        with torch.no_grad():
            model_outputs = llm_model.generate(
                inputs_embeds=input_embeds, 
                attention_mask=attention_masks,
                max_new_tokens=256, 
                min_length=1,
                num_beams=4,
                top_p=1.0,
                do_sample=False,
                repetition_penalty=1.5,
                temperature=1.0,
                bos_token_id=tokenizer.bos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                # logits_processor=logits_processors,
                **kwargs
            )
        ret = tokenizer.batch_decode(model_outputs)
        # delete eos token
        ret = [r.replace(eos_token, '') for r in ret]
        print(f'ret: {ret}', flush=True)
    except Exception as e:
        logger.warning(f"Error in decoding {uttid}: {e}")
        ret = [eos_token]
    return uttid, ret


def init(ckpt_path, num_devices):
    _rank = mtp.current_process()._identity[0] - 1
    device = torch.device(f"cuda:{_rank % num_devices}")
    torch.set_default_device(device)

    global encoder, projector, llm_model, tokenizer, logits_processors, eos_token

    ckpt_path = Path(ckpt_path)
    config_path = ckpt_path.parent / '.hydra' / 'config.yaml'
    with config_path.open() as f:
        config = yaml.safe_load(f)
    llm_path = Path(config['model_config']['llm_path'])
    model_path = ckpt_path / 'pytorch_model.bin'
    encoder_path = config['model_config']['encoder_path']


    logger.info(f"Loading projector ...")
    projector = load_projector(config_path, model_path, device)
    logger.info(f"Loading speech encoder ...")
    encoder = load_speech_encoder(encoder_path, device)
    logger.info(f"Loading LLM ...")
    llm_model, tokenizer, eos_token = load_llm(llm_path, device)
    

    # logger.info(f"Loading logits processors ...")
    # logits_processors.append(CodeSwitchGenerationLogitsProcessor(
    #     tokenizer, 
    #     stop_words_ids=[[tokenizer.eos_token_id]],
    #     total_num_tokens=llm_model.lm_head.out_features,
    #     alpha=0.15
    # ))

    logger.info(f"Process {_rank} on {device=} initialized.")



def main(
    manifest_path: Path,
    num_workers_per_device: int,
    ckpt_path: Path,
    output_path: Path,
):
    
    manifest = []
    for line in manifest_path.read_text().splitlines():
        manifest.append(json.loads(line))

    logger.info(f"Loaded {len(manifest)} samples from {manifest_path}")
    num_devices = torch.cuda.device_count()
    num_processes = num_devices * num_workers_per_device
    
    pool = ProcessPoolExecutor(
        max_workers=num_processes,
        initializer=init,
        initargs=(ckpt_path.as_posix(), num_devices)
    )

    futures = []
    for sample in manifest:
        futures.append(pool.submit(decode, sample['key'], sample['source']))

    with output_path.open('w') as f:
        for future in tqdm(as_completed(futures), total=len(futures)):
            uttid, ret = future.result()
            ret = ret[0]
            f.write(f"{uttid}\t{ret}\n")
            f.flush()
    

    pool.shutdown()


if __name__ == '__main__':
    typer.run(main)