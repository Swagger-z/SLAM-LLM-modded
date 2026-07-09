import sys
import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import yaml
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.stopping_criteria import StoppingCriteria

# --- 环境设置 (复用你的环境配置) ---
import warnings
warnings.filterwarnings("ignore")
sys.path.append('/data/zhengjie/research/SLAM-LLM/src')
sys.path.append('/data/zhengjie/research/fairseq')
os.environ['PYTHONPATH'] = '/data/zhengjie/research/SLAM-LLM/src:/data/zhengjie/research/fairseq:' + os.environ.get('PYTHONPATH', '')
# 设置字体以支持中文显示 (如果系统有SimHei或其他中文字体)
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial'] 
plt.rcParams['axes.unicode_minus'] = False

# --- 核心分析函数 ---

def get_probability_matrix(logits_list):
    """将生成的 logits 转换为概率矩阵和对应的 token"""
    probs_list = []
    topk_indices_list = []
    topk_probs_list = []
    
    for step_logits in logits_list:
        # step_logits shape: [batch_size, vocab_size] -> 取 batch 0
        step_probs = F.softmax(step_logits[0], dim=-1)
        
        # 获取 Top-5
        topk_probs, topk_indices = torch.topk(step_probs, k=5)
        
        # 转为 numpy
        topk_probs_list.append(topk_probs.cpu().numpy())
        topk_indices_list.append(topk_indices.cpu().numpy())
        
    return np.array(topk_probs_list), np.array(topk_indices_list)

def plot_decode_process(title, tokens, topk_probs, topk_indices, tokenizer):
    """绘制解码过程的热力图"""
    steps = len(tokens)
    if steps == 0:
        print(f"Skipping plot for {title}: No tokens generated.")
        return

    # 准备 Y 轴标签 (Top 1 - Top 5)
    y_labels = [f"Rank {i+1}" for i in range(5)]
    
    # 准备 X 轴标签 (当前步实际选中的 Token)
    x_labels = [f"{i}\n{t}" for i, t in enumerate(tokens)]
    
    # 准备标注文本 (Top K 的 Token 文本)
    annot_text = []
    for t_step in range(len(topk_indices)):
        step_text = []
        for rank in range(5):
            idx = topk_indices[t_step][rank]
            prob = topk_probs[t_step][rank]
            token_str = tokenizer.decode([idx]).strip()
            # 截断过长的 token 以免挤压图片
            if len(token_str) > 6: token_str = token_str[:5] + "."
            step_text.append(f"{token_str}\n{prob:.2f}")
        annot_text.append(step_text)
    annot_text = np.array(annot_text).T # 转置以匹配 heatmap (Rank x Step)

    # 数据矩阵转置 (Rank x Step)
    data_matrix = topk_probs.T

    plt.figure(figsize=(max(12, steps * 0.8), 6))
    sns.heatmap(data_matrix, annot=annot_text, fmt="", cmap="YlGnBu", 
                xticklabels=x_labels, yticklabels=y_labels, cbar_kws={'label': 'Probability'})
    plt.title(title, fontsize=16)
    plt.xlabel("Generation Step (Actual Chosen Token)", fontsize=12)
    plt.ylabel("Candidate Probability Rank", fontsize=12)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()
    # 保存图片
    safe_title = title.replace(" ", "_").replace(".", "p").replace("=", "-")
    plt.savefig(f"vis_{safe_title}.png")
    print(f"Saved visualization to vis_{safe_title}.png")
    plt.close()

class StopOnTokens(StoppingCriteria):
    def __init__(self, stop_token_ids):
        self.stop_token_ids = set(stop_token_ids)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        ret = [(len(set(input_ids[i].tolist()) & self.stop_token_ids) > 0) for i in range(input_ids.size(0))]
        return torch.BoolTensor(ret).to(device=input_ids.device, dtype=torch.bool)

# --- 主程序逻辑 ---

def run_analysis(
    wav_path, 
    ckpt_path, 
    hotwords_path, # 如果不需要可以传 None
    target_text="" # 真实文本，用于对比
):
    from decode_llama3 import load_models, extract_speech_embeds, extract_text_embeds # 假设文件名
    
    device = "cuda:0"
    config_path = Path(ckpt_path).parent / '.hydra' / 'config.yaml'
    with open(config_path) as f:
        config = yaml.safe_load(f)
        
    print(f"Loading models from {ckpt_path}...")
    encoder, projector, llm_model, tokenizer = load_models(ckpt_path, config, device)
    
    # 2. 准备输入 Embeddings
    # Llama-3 Template
    bos = "<|begin_of_text|>"
    start_header = "<|start_header_id|>"
    end_header = "<|end_header_id|>"
    eot = "<|eot_id|>"
    
    sys_str = f"{bos}{start_header}system{end_header}\n\nYou are an automatic speech recognition assistant. Transcribe the audio into text verbatim.{eot}"
    user_str = f"{start_header}user{end_header}\n\nPlease transcribe the following audio into text.\n"
    assist_str = f"{eot}{start_header}assistant{end_header}\n\n"
    
    sys_embeds = extract_text_embeds(sys_str, tokenizer, llm_model, lora=False)
    user_embeds = extract_text_embeds(user_str, tokenizer, llm_model, lora=False)
    assist_embeds = extract_text_embeds(assist_str, tokenizer, llm_model, lora=False)
    speech_embeds = extract_speech_embeds(wav_path, encoder, projector)
    
    input_embeds = torch.cat([sys_embeds, user_embeds, speech_embeds, assist_embeds], dim=1)
    attention_mask = torch.ones(*input_embeds.shape[:2], dtype=torch.long, device=device)
    
    stop_ids = [128001, 128009] # Llama-3 EOS/EOT

    # 3. 定义实验组
    experiments = [
        {
            "name": "Exp1_Greedy_Baseline",
            "kwargs": {
                "num_beams": 1, 
                "repetition_penalty": 1.0, 
                "do_sample": False
            }
        },
        {
            "name": "Exp2_Greedy_Penalty_1.2",
            "kwargs": {
                "num_beams": 1, 
                "repetition_penalty": 1.2, 
                "do_sample": False
            }
        },
        # 注意：Beam Search 的 scores 较难直接通过简单的 heatmap 可视化（因为涉及多个 beam），
        # 这里我们主要看生成的文本和最终结果
        {
            "name": "Exp3_Beam4_Penalty_1.0",
            "kwargs": {
                "num_beams": 4, 
                "repetition_penalty": 1.0, 
                "do_sample": False
            }
        },
        {
            "name": "Exp3_Beam4_Penalty_10.0",
            "kwargs": {
                "num_beams": 4, 
                "repetition_penalty": 10.0, 
                "do_sample": False
            }
        },
        {
            "name": "Exp4_Greedy_NoRepeatNgram_5",
            "kwargs": {
                "num_beams": 1, 
                "repetition_penalty": 1.0, 
                "no_repeat_ngram_size": 5,
                "do_sample": False
            }
        }
        {
            "name": "Exp5_Beam4_RepeatNgram_5",
            "kwargs": {
                "num_beams": 1, 
                "repetition_penalty": 10.0, 
                "no_repeat_ngram_size": 5,
                "do_sample": False
            }
        }
    ]
    
    print(f"\nTarget Text (GT): {target_text}")
    print("-" * 60)

    # 4. 运行实验
    for exp in experiments:
        print(f"\nRunning {exp['name']}...")
        
        # 强制设置 Llama-3 的 ID
        gen_kwargs = {
            "max_new_tokens": 30, # 只需要看前30个token就能看出是否循环
            "min_length": 1,
            "pad_token_id": 128001,
            "eos_token_id": stop_ids,
            "stopping_criteria": [StopOnTokens(stop_ids)],
            "return_dict_in_generate": True,
            "output_scores": True, # 关键：输出每一步的 logits
            **exp["kwargs"]
        }
        
        with torch.no_grad():
            outputs = llm_model.generate(
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                **gen_kwargs
            )
        
        # 获取生成的 token IDs
        generated_ids = outputs.sequences[0]
        # 解码文本
        text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        print(f"Result: {text}")
        
        # 可视化 (仅对 Greedy 模式，因为 Beam Search 的 scores 结构不同)
        if exp['kwargs']['num_beams'] == 1:
            # outputs.scores 是一个 tuple，长度为生成步数
            # 每个元素是 tensor [batch_size, vocab_size]
            topk_probs, topk_indices = get_probability_matrix(outputs.scores)
            
            # 把生成的 id 转为 token 字符串列表用于 X 轴
            # 注意：generated_ids 包含 input (如果 inputs_embeds 无法直接反推 id) 
            # 但这里 generate 返回的 sequence 通常只包含新生成的（取决于版本），
            # 或者包含全部。通常 Llama3 generate result 包含全部。
            # 我们只需要新生成的部分。
            
            # 这里的 generated_ids 长度通常等于 input_len + new_tokens
            # 因为我们用的是 inputs_embeds，tokenizer 无法知道 input ids 是什么，
            # 所以 outputs.sequences 可能只包含新生成的，或者全是乱码前缀。
            # 对于 input_embeds 模式，HuggingFace 通常只返回新生成的 tokens。
            
            # 为了安全，我们直接用 scores 的长度来对齐
            num_steps = len(outputs.scores)
            # 取 generated_ids 的最后 num_steps 个
            new_ids = generated_ids[-num_steps:].cpu().tolist()
            new_tokens = [tokenizer.decode([nid]).strip() for nid in new_ids]
            
            plot_decode_process(
                exp['name'], 
                new_tokens, 
                topk_probs, 
                topk_indices, 
                tokenizer
            )

# --- 运行入口 ---
if __name__ == "__main__":
    # 请修改这里的路径
    wav_file = "/path/to/your/looping_audio.wav" 
    ckpt = "/path/to/your/checkpoint/pytorch_model.bin"
    target = "这里填写真实的文本内容"
    
    # 简单的 mock 函数引用，实际运行时你需要确保 context 里能调用到 load_models
    # 如果你在同一个文件里运行，确保把上面的 helper functions 都复制进去
    
    try:
        run_analysis(wav_file, ckpt, None, target)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("请确保你已经将 load_models 等函数正确导入或复制到此脚本中。")