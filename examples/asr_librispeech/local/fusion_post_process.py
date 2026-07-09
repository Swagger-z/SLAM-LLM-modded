# fusion_post_process.py

import re
import argparse
import os
import numpy as np
import torch
import pickle
from pypinyin import pinyin, lazy_pinyin, Style
from Levenshtein import distance as levenshtein_distance
from typing import List, Dict, Tuple, Optional
import math

class FusionPostProcessor:
    """融合拼音编辑距离和声学相似性矩阵的后处理器"""
    
    def __init__(self, 
                 matrix_path: str,
                 char_list_path: str,
                 lambda_0: float = 0.6,
                 beta: float = 0.1,
                 theta_1: float = 3,
                 delta: int = 1,
                 tau: float = 0.7,
                 gamma: float = 0.3,
                 with_tone: bool = False):
        """
        初始化融合后处理器
        
        Args:
            matrix_path: 声学相似性矩阵路径
            char_list_path: 字符列表路径
            lambda_0: 基础权重（拼音方法的权重）
            beta: 权重衰减系数
            theta_1: 拼音编辑距离阈值
            delta: 长度差异阈值
            tau: 融合分数阈值
            gamma: 置信度阈值
            with_tone: 是否使用带声调的拼音
        """
        self.lambda_0 = lambda_0
        self.beta = beta
        self.theta_1 = theta_1
        self.delta = delta
        self.tau = tau
        self.gamma = gamma
        self.with_tone = with_tone
        
        # 加载声学相似性矩阵
        self._load_acoustic_matrix(matrix_path, char_list_path)
        
    def _load_acoustic_matrix(self, matrix_path: str, char_list_path: str):
        """加载声学相似性矩阵和字符列表"""
        if os.path.exists(matrix_path) and os.path.exists(char_list_path):
            # 加载矩阵
            sim_matrix = torch.load(matrix_path)
            self.acoustic_matrix = sim_matrix.numpy()
            
            # 构建完整矩阵（对称化）
            self.full_matrix = self.acoustic_matrix + np.triu(self.acoustic_matrix, k=1).T
            np.fill_diagonal(self.full_matrix, np.diag(self.acoustic_matrix))
            
            # 加载字符列表
            with open(char_list_path, 'rb') as f:
                self.ch_characters = pickle.load(f)
            
            # 建立字符到索引的映射
            self.char_index = {ch: i for i, ch in enumerate(self.ch_characters)}
            
            print(f"成功加载声学相似性矩阵，维度: {self.acoustic_matrix.shape}")
        else:
            print("警告：无法加载声学相似性矩阵，将仅使用拼音方法")
            self.acoustic_matrix = None
            self.ch_characters = None
            self.char_index = None
    
    def get_pinyin_str(self, text: str) -> str:
        """将汉字字符串转换为拼音字符串"""
        if self.with_tone:
            pinyin_list = pinyin(text, style=Style.TONE3, errors='ignore')
        else:
            pinyin_list = pinyin(text, style=Style.NORMAL, errors='ignore')
        return "".join(item[0] for item in pinyin_list)
    
    def compute_pinyin_similarity(self, text1: str, text2: str) -> float:
        """计算拼音相似度分数"""
        pinyin1 = self.get_pinyin_str(text1)
        pinyin2 = self.get_pinyin_str(text2)
        
        max_len = max(len(pinyin1), len(pinyin2))
        if max_len == 0:
            return 0.0
        
        distance = levenshtein_distance(pinyin1, pinyin2)
        # 使用指数函数将距离转换为相似度
        return np.exp(-distance / max_len)
    
    def compute_acoustic_similarity(self, text1: str, text2: str) -> float:
        """计算声学相似度分数"""
        if self.acoustic_matrix is None or len(text1) != len(text2):
            return 0.0
        
        distance = 0.0
        valid_chars = 0
        
        for ch1, ch2 in zip(text1, text2):
            if ch1 in self.char_index and ch2 in self.char_index:
                idx1, idx2 = self.char_index[ch1], self.char_index[ch2]
                distance += self.full_matrix[idx1, idx2]
                valid_chars += 1
            else:
                # 字符不在列表中，使用较大的惩罚值
                distance += 2.0
                valid_chars += 1
        
        if valid_chars == 0:
            return 0.0
        
        # 归一化并转换为相似度
        avg_distance = distance / valid_chars
        return np.exp(-avg_distance / 2.0)  # 2.0是归一化常数
    
    def get_adaptive_weight(self, text_length: int) -> float:
        """根据文本长度计算自适应权重"""
        if text_length <= 2:
            return self.lambda_0
        else:
            # 长度越长，声学相似性权重越高
            return self.lambda_0 * (1 - self.beta * np.log(text_length / 2))
    
    def compute_fusion_score(self, entity: str, hotword: str) -> float:
        """计算融合相似度分数"""
        pinyin_score = self.compute_pinyin_similarity(entity, hotword)
        
        if len(entity) == len(hotword) and self.acoustic_matrix is not None:
            acoustic_score = self.compute_acoustic_similarity(entity, hotword)
            weight = self.get_adaptive_weight(len(entity))
            fusion_score = weight * pinyin_score + (1 - weight) * acoustic_score
        else:
            # 长度不同或无声学矩阵，仅使用拼音分数
            fusion_score = pinyin_score
        
        return fusion_score
    
    def get_candidates(self, entity: str, hotwords: List[str]) -> List[str]:
        """第一阶段：粗筛选候选热词"""
        candidates = []
        entity_pinyin = self.get_pinyin_str(entity)
        print(f"处理实体: {entity}, 拼音: {entity_pinyin}", flush=True)

        for hotword in hotwords:
            if abs(len(entity) - len(hotword)) <= self.delta:
                hotword_pinyin = self.get_pinyin_str(hotword)
                print(f"热词: {hotword}, 拼音: {hotword_pinyin}", flush=True)
                distance = levenshtein_distance(entity_pinyin, hotword_pinyin)
                if distance <= self.theta_1:
                    candidates.append(hotword)
        
        return candidates
    
    def compute_confidence(self, scores: List[Tuple[str, float]]) -> float:
        """计算置信度"""
        if len(scores) < 2:
            return 1.0
        
        best_score = scores[0][1]
        second_score = scores[1][1]
        
        epsilon = 1e-6
        confidence = min(1.0, (best_score - second_score) / (epsilon + second_score))
        
        return confidence
    
    def find_best_match(self, entity: str, hotwords: List[str]) -> Optional[str]:
        """为实体找到最佳匹配的热词"""
        if not entity.strip():
            return None
        
        # 第一阶段：粗筛选
        candidates = self.get_candidates(entity, hotwords)
        if not candidates:
            return None
        print(f"找到 {candidates} 候选热词", flush=True)
        
        # 第二阶段：精细评分
        scores = []
        for candidate in candidates:
            score = self.compute_fusion_score(entity, candidate)
            scores.append((candidate, score))
        
        # 按分数降序排序
        scores.sort(key=lambda x: x[1], reverse=True)
        
        # 检查最佳匹配
        best_hotword, best_score = scores[0]
        
        # 计算置信度
        confidence = self.compute_confidence(scores)
        
        # 决策
        if best_score >= self.tau and confidence >= self.gamma and best_hotword != entity:
            return best_hotword
        
        return None
    
    def process_text(self, text: str, hotwords: List[str]) -> Tuple[str, int]:
        """处理单行文本"""
        entity_pattern = re.compile(r'(<[^>]+>)|(\[[^\]]+\])|(\([^)]+\))')
        
        corrected_text = text
        corrections = 0
        processed_entities = set()
        
        # 查找所有实体
        for match in entity_pattern.finditer(text):
            entity_with_brackets = match.group(0)
            entity_text = entity_with_brackets[1:-1]  # 去除括号
            
            if entity_text in processed_entities:
                continue
            print(f"处理实体: {entity_text}", flush=True)
            # 寻找最佳匹配
            best_match = self.find_best_match(entity_text, hotwords)
            if best_match:
                print(f"实体: {entity_text}, 最佳匹配: {best_match} (分数: {self.compute_fusion_score(entity_text, best_match):.4f}), flush=True")
            
            if best_match:
                # 替换文本中的实体
                corrected_text = corrected_text.replace(entity_text, best_match)
                processed_entities.add(entity_text)
                corrections += 1
        
        return corrected_text, corrections
    
    def process_file(self, input_path: str, hotwords_path: str, output_path: str):
        """处理整个文件"""
        # 读取输入文件
        with open(input_path, 'r', encoding='utf-8') as f:
            lines = [line.rstrip() for line in f.readlines()]
        
        # 读取热词
        with open(hotwords_path, 'r', encoding='utf-8') as f:
            hotwords = [line.strip() for line in f.readlines() if line.strip()]
        
        print(f"开始融合后处理...")
        print(f"拼音风格: {'带声调' if self.with_tone else '无声调'}")
        print(f"基础权重λ₀: {self.lambda_0}, 衰减系数β: {self.beta}")
        print(f"阈值参数: θ₁={self.theta_1}, δ={self.delta}, τ={self.tau}, γ={self.gamma}\n")
        
        # 处理每一行
        corrected_results = []
        total_corrections = 0
        
        for line in lines:
            corrected_line, corrections = self.process_text(line, hotwords)
            corrected_results.append(corrected_line)
            total_corrections += corrections
        
        # 写入输出文件
        with open(output_path, 'w', encoding='utf-8') as f:
            for line in corrected_results:
                f.write(line + '\n')
        
        print(f"处理完成！共修正了 {total_corrections} 个实体")
        print(f"结果已保存到: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="使用融合方法对ASR解码结果进行后处理")
    
    # 文件路径参数
    parser.add_argument("--input", required=True, help="原始解码结果文件路径")
    parser.add_argument("--hotwords", required=True, help="热词文件路径")
    parser.add_argument("--output", required=True, help="修正后的结果输出文件路径")
    parser.add_argument("--matrix", default="similarity_matrix.pt", help="声学相似性矩阵路径")
    parser.add_argument("--char-list", default="cha.pkl", help="字符列表文件路径")
    
    # 算法参数
    parser.add_argument("--lambda0", type=float, default=0.6, help="基础权重（拼音方法的权重）")
    parser.add_argument("--beta", type=float, default=0.1, help="权重衰减系数")
    parser.add_argument("--theta1", type=float, default=3, help="拼音编辑距离阈值")
    parser.add_argument("--delta", type=int, default=1, help="长度差异阈值")
    parser.add_argument("--tau", type=float, default=0.7, help="融合分数阈值")
    parser.add_argument("--gamma", type=float, default=0.3, help="置信度阈值")
    parser.add_argument("--with-tone", action='store_true', help="是否使用带声调的拼音")
    
    args = parser.parse_args()
    
    # 创建融合处理器
    processor = FusionPostProcessor(
        matrix_path=args.matrix,
        char_list_path=args.char_list,
        lambda_0=args.lambda0,
        beta=args.beta,
        theta_1=args.theta1,
        delta=args.delta,
        tau=args.tau,
        gamma=args.gamma,
        with_tone=args.with_tone
    )
    
    # 处理文件
    processor.process_file(args.input, args.hotwords, args.output)


if __name__ == "__main__":
    main()
