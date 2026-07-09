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
    model.eval()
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


def load_llm(llm_path, lora_path, device_map):
    llm_model = AutoModelForCausalLM.from_pretrained(llm_path, device_map=device_map)
    tokenizer = AutoTokenizer.from_pretrained(llm_path)

    # add lora without dropout for eval
    from peft import get_peft_model, LoraConfig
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

@torch.no_grad()
def extract_text_embeds(text, tokenizer, llm_model):
    # for lora
    device = next(iter(llm_model.parameters())).device
    return llm_model.base_model.model.model.embed_tokens(tokenizer(text, return_tensors='pt').input_ids.to(device=device))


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


def decode(uttid, wav_path, pinyin=None, **kwargs):

    global llm_model, tokenizer, encoder, projector
    device = next(iter(llm_model.parameters())).device
    sys_prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    # sys_prompt = f"You are a helpful speech recognition assistant. Your duty is to trancribe speech into corresponding pinyin sequence and text in format of <|pinyin|> pinyin sequence <|txt|> text without any redundant or duplicate content."
    # sys_prompt = "You are a helpful speech recognition assistant. Your duty is to trancribe speech into corresponding pinyin sequence and text in format of <|pinyin|> pinyin sequence <|txt|> text, do not output any redundant or duplicate content."
    # pre_prompt = "<|im_start|>user\nTranscribe the following audio into text.\n"
    # pre_prompt = "<|im_start|>user\nPlease transcribe the following audio into text.\n \n"
    pre_prompt = "<|im_start|>user\nPlease transcribe the following audio into text and extract name entity in format of Text: text transcription Name Entity: name entity. Audio: \n"
    # pre_prompt = "<|im_start|>user\nPlease transcribe the following audio into pinyin sequence.\n"
    # pre_prompt = f"Please transcribe the following audio into pinyin sequence and text with pinyin sequence assist {pinyin}. \n"
    # pre_prompt = f"Please transcribe the following audio into pinyin sequence and text.\n"
    # pre_prompt = f"Please transcribe the following audio into pinyin sequence and text successively in format of pinyin sequence <|txt|> text.\n"
    # print(f"pre_prompt: {pre_prompt}")
    # pre_prompt = "<|im_start|>user\nPlease transcribe the following audio into pinyin sequence and text in format of Pinyin: pinyin sequence Text: text transcription. Audio: \n"
    # pre_prompt = "<|im_start|>user\nPlease transcribe the following audio into transcription in format of text with pinyin like this: Text with pinyin: 今 jīn 晚 wǎn. Audio: \n"

    #改格式
    post_prompt = "<|im_end|>\n<|im_start|>assistant\n"
    # 原先实验的格式错误
    # post_prompt = "<|im_start|>assistant\n"
    # for lora
    sys_embeds = llm_model.base_model.model.model.embed_tokens(tokenizer(sys_prompt, return_tensors='pt').input_ids.to(device=device))
    pre_embeds = llm_model.base_model.model.model.embed_tokens(tokenizer(pre_prompt, return_tensors='pt').input_ids.to(device=device))
    post_embeds = llm_model.base_model.model.model.embed_tokens(tokenizer(post_prompt, return_tensors='pt').input_ids.to(device=device))
    eos_embeds = llm_model.base_model.model.model.embed_tokens(tokenizer('<|im_end|>\n', return_tensors='pt').input_ids.to(device=device))

    speech_embeds = extract_speech_embeds(wav_path, encoder, projector)
    input_embeds = torch.cat([sys_embeds, pre_embeds, speech_embeds, post_embeds], dim=1)
    attention_masks = torch.ones(*input_embeds.shape[:2], dtype=torch.long, device=device)
    
    try:
        with torch.no_grad():
            model_outputs = llm_model.generate(
                inputs_embeds=input_embeds, 
                attention_mask=attention_masks,
                stopping_criteria=[StopOnTokens(stop_token_ids=[151643,151645])],
                repetition_penalty=10.0,
                max_new_tokens=256, 
                min_length=1,
                num_beams=4,
                top_p=1.0,
                do_sample=False,
                temperature=0.1,
                pad_token_id=151645,
                eos_token_id=151645,
                # logits_processor=logits_processors,
                **kwargs
            )
        ret = tokenizer.batch_decode(model_outputs)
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
    encoder_path = config['model_config']['encoder_path']


    logger.info(f"Loading projector ...")
    projector = load_projector(config_path, model_path, device)
    logger.info(f"Loading speech encoder ...")
    encoder = load_speech_encoder(encoder_path, device)
    logger.info(f"Loading LLM ...")
    llm_model, tokenizer = load_llm(llm_path, model_path, device)
    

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
        if 'decode_pinyin' in sample:
            futures.append(pool.submit(decode, sample['key'], sample['source'], sample['decode_pinyin']))
        elif 'pinyin' in sample:
            # print(f"sample['pinyin']: {sample['pinyin']}", flush=True)
            futures.append(pool.submit(decode, sample['key'], sample['source'], sample['pinyin']))
        else:
            futures.append(pool.submit(decode, sample['key'], sample['source']))

    with output_path.open('w') as f:
        for future in tqdm(as_completed(futures), total=len(futures)):
            uttid, ret = future.result()
            ret = ret[0][:-10]
            f.write(f"{uttid}\t{ret}\n")
            f.flush()
    

    pool.shutdown()


if __name__ == '__main__':
    typer.run(main)