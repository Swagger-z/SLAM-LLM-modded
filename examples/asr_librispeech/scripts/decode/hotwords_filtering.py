#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import List, Dict, Set, Optional

import jieba
from pypinyin import lazy_pinyin, Style
import Levenshtein
from tqdm import tqdm


# =============================================================================
# START: Phonetic Similarity Helpers (方案一实现)
# =============================================================================

import unicodedata

# Pinyin声母列表
INITIALS = ['b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h', 'j', 'q', 'x', 'zh', 'ch', 'sh', 'r', 'z', 'c', 's', 'y', 'w']

# 声调符号到数字和基本字母的映射
TONE_MAP = {
    'ā': ('a', 1), 'á': ('a', 2), 'ǎ': ('a', 3), 'à': ('a', 4),
    'ō': ('o', 1), 'ó': ('o', 2), 'ǒ': ('o', 3), 'ò': ('o', 4),
    'ē': ('e', 1), 'é': ('e', 2), 'ě': ('e', 3), 'è': ('e', 4),
    'ī': ('i', 1), 'í': ('i', 2), 'ǐ': ('i', 3), 'ì': ('i', 4),
    'ū': ('u', 1), 'ú': ('u', 2), 'ǔ': ('u', 3), 'ù': ('u', 4),
    'ǖ': ('ü', 1), 'ǘ': ('ü', 2), 'ǚ': ('ü', 3), 'ǜ': ('ü', 4),
    'ń': ('n', 2), 'ň': ('n', 3), 'ǹ': ('n', 4),
}

# 1. 声母相似度 (SIMILARITY_INITIALS)
# 基于发音部位和发音方法的声学相似度规则
SIMILARITY_INITIALS = {
    # -------------------------------------------------------------------------
    # 规则组 1: 卷舌音 vs 平舌音 (Retroflex vs. Alveolar Sibilant)
    # 这是普通话中最常见的混淆，尤其对于南方口音。
    # -------------------------------------------------------------------------
    frozenset(['z', 'zh']): 0.9,  # e.g., "zi" vs "zhi"
    frozenset(['c', 'ch']): 0.9,  # e.g., "ci" vs "chi"
    frozenset(['s', 'sh']): 0.9,  # e.g., "si" vs "shi"

    # -------------------------------------------------------------------------
    # 规则组 2: 鼻音 vs 边音 (Nasal vs. Lateral)
    # 另一组在很多方言中无法区分的音。
    # -------------------------------------------------------------------------
    frozenset(['n', 'l']): 0.9,

    # -------------------------------------------------------------------------
    # 规则组 3: 送气与不送气 (Aspirated vs. Unaspirated)
    # 发音部位完全相同，仅在有无气流上区别，ASR容易混淆。
    # -------------------------------------------------------------------------
    frozenset(['b', 'p']): 0.8,
    frozenset(['d', 't']): 0.8,
    frozenset(['g', 'k']): 0.8,
    frozenset(['j', 'q']): 0.8,
    frozenset(['z', 'c']): 0.8,
    frozenset(['zh', 'ch']): 0.8,

    # -------------------------------------------------------------------------
    # 规则组 4: 唇齿音 vs 舌根音 (Labio-dental vs. Velar)
    # 在某些方言中 f/h 不分。
    # -------------------------------------------------------------------------
    frozenset(['f', 'h']): 0.7,

    # -------------------------------------------------------------------------
    # 规则组 5: 同发音部位的其他混淆
    # 虽然发音方式不同，但因发音部位相近，也可能产生混淆。
    # -------------------------------------------------------------------------
    frozenset(['p', 'm']): 0.6,   # 双唇音 (Bilabial)
    frozenset(['t', 'n']): 0.5,   # 舌尖中音 (Alveolar)
    frozenset(['k', 'h']): 0.6,   # 舌根音 (Velar)
}

# 2. 韵母相似度 (SIMILARITY_FINALS)
# 主要关注前后鼻音和其他易混淆的元音
SIMILARITY_FINALS = {
    # -------------------------------------------------------------------------
    # 规则组 1: 前鼻音 vs 后鼻音 (Alveolar Nasal [-n] vs. Velar Nasal [-ng])
    # 这是韵母中最最常见的混淆。
    # -------------------------------------------------------------------------
    frozenset(['an', 'ang']): 0.9,
    frozenset(['en', 'eng']): 0.9,
    frozenset(['in', 'ing']): 0.9,
    frozenset(['ian', 'iang']): 0.9,
    frozenset(['uan', 'uang']): 0.9,
    frozenset(['un', 'ong']): 0.7, # e.g., "dun" vs "dong"
    frozenset(['ün', 'iong']): 0.7, # e.g., "xun" vs "xiong"

    # -------------------------------------------------------------------------
    # 规则组 2: 元音混淆 (Vowel Confusion)
    # -------------------------------------------------------------------------
    frozenset(['e', 'o']): 0.6,    # e.g., "ge" vs "go"
    frozenset(['i', 'ü']): 0.7,    # e.g., "li" vs "lü"
    frozenset(['ie', 'üe']): 0.8,  # e.g., "lie" vs "lüe"
    frozenset(['ui', 'ei']): 0.7,  # e.g., "dui" vs "dei"
    frozenset(['iu', 'ou']): 0.7,  # e.g., "diu" vs "dou"
}

def parse_pinyin_syllable(syllable: str):
    """
    解析单个带声调的Pinyin音节，返回声母、韵母和声调。
    例如 'cǎi' -> {'initial': 'c', 'final': 'ai', 'tone': 3}
    """
    tone = 5  # 默认为轻声
    syllable_no_tone = []

    # 1. 分离声调
    for char in syllable:
        if char in TONE_MAP:
            base_vowel, tone = TONE_MAP[char]
            syllable_no_tone.append(base_vowel)
        else:
            syllable_no_tone.append(char)
    syllable_no_tone = "".join(syllable_no_tone)

    # 2. 分离声母
    initial = ''
    if syllable_no_tone.startswith('zh') or syllable_no_tone.startswith('ch') or syllable_no_tone.startswith('sh'):
        initial = syllable_no_tone[:2]
    elif syllable_no_tone and syllable_no_tone[0] in INITIALS:
        initial = syllable_no_tone[0]
    
    # 3. 获取韵母
    final = syllable_no_tone[len(initial):]
    
    return {'initial': initial, 'final': final, 'tone': tone}


def phonetic_similarity_score(pinyin_word1: str, pinyin_word2: str):
    """
    计算两个Pinyin词组的声学相似度分数。
    采用声母、韵母加权和惩罚机制。
    """
    syllables1 = pinyin_word1.lower().split()
    syllables2 = pinyin_word2.lower().split()

    if len(syllables1) != len(syllables2):
        return 0.0

    total_score = 0.0
    
    # 定义各部分权重
    W_INITIAL = 0.4
    W_FINAL = 0.5
    W_TONE = 0.1

    for s1, s2 in zip(syllables1, syllables2):
        p1 = parse_pinyin_syllable(s1)
        p2 = parse_pinyin_syllable(s2)

        # 计算声母相似度
        initial_score = 0.0
        if p1['initial'] == p2['initial']:
            initial_score = 1.0
        elif frozenset([p1['initial'], p2['initial']]) in SIMILARITY_INITIALS:
            initial_score = SIMILARITY_INITIALS[frozenset([p1['initial'], p2['initial']])]
        
        # 计算韵母相似度
        final_score = 0.0
        if p1['final'] == p2['final']:
            final_score = 1.0
        elif frozenset([p1['final'], p2['final']]) in SIMILARITY_FINALS:
            final_score = SIMILARITY_FINALS[frozenset([p1['final'], p2['final']])]

        # 计算声调相似度（简单处理，相同为1，不同为0.5）
        tone_score = 1.0 if p1['tone'] == p2['tone'] else 0.5

        # 核心惩罚机制：声母或韵母不匹配，则得分极低。
        # 这里使用乘法，如果声母或韵母得分为0，则整体分数急剧下降。
        syllable_score = (W_INITIAL * initial_score + W_FINAL * final_score) * (W_TONE * tone_score + (1-W_TONE))

        # 另一种更严格的惩罚机制：
        # if initial_score == 0 or final_score == 0:
        #    syllable_score = 0.0
        # else:
        #    syllable_score = (W_INITIAL * initial_score + W_FINAL * final_score) * (W_TONE * tone_score + (1-W_TONE))
        # print(f"Comparing syllables: {s1} vs {s2} => Initial: {p1['initial']} vs {p2['initial']}, Final: {p1['final']} vs {p2['final']}, Tone: {p1['tone']} vs {p2['tone']} => Score: {syllable_score:.4f}")

        total_score += syllable_score

    return total_score / len(syllables1)

# =============================================================================
# END: Phonetic Similarity Helpers
# =============================================================================



# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def is_chinese(text):
    """判断文本是否包含中文字符"""
    pattern = re.compile(r'[\u4e00-\u9fa5]')
    return bool(pattern.search(text))

def text_to_pinyin(text):
    """将中文文本转换为无声调拼音"""
    # return ' '.join(lazy_pinyin(text, style=Style.NORMAL))
    return ' '.join(lazy_pinyin(text, style=Style.TONE))  # 使用带声调的拼音

def build_ngram_index(names, n=2, use_pinyin=False):
    """构建N-Gram倒排索引, 支持拼音处理"""
    index = {}
    for name in names:
        # 如果是中文且需要转拼音
        if use_pinyin and is_chinese(name):
            name_processed = text_to_pinyin(name)
        else:
            name_processed = name.lower()
            
        # 为原始文本和处理后的文本都建立索引
        for i in range(len(name_processed) - n + 1):
            ngram = name_processed[i:i+n]
            index.setdefault(ngram, set()).add(name)
            
    return index

def find_candidate_names(sentence, ngram_index, n=2, use_pinyin=False):
    """通过N-Gram倒排索引找到候选人名，支持拼音处理"""
    candidates = set()
    
    # 如果是中文且需要转拼音
    if use_pinyin and is_chinese(sentence):
        sentence_processed = text_to_pinyin(sentence)
    else:
        sentence_processed = sentence.lower()
        
    for i in range(len(sentence_processed) - n + 1):
        ngram = sentence_processed[i:i+n]
        candidates.update(ngram_index.get(ngram, []))
    
    return candidates

def calculate_similarity_score(name, sentence, length_tolerance=3):
    """
    计算相似度分数（已修改为方案一：基于声学感知的Pinyin匹配）
    """
    max_similarity = 0
    
    # 无论输入是否是中文，都先尝试转为拼音，以便统一处理
    try:
        name_pinyin = to_pinyin(name)
        sentence_pinyin = to_pinyin(sentence)
    except:
        # 如果转换失败（例如输入已经是拼音），则直接使用
        name_pinyin = name
        sentence_pinyin = sentence

    name_words = name_pinyin.split()
    name_length = len(name_words)
    sentence_ngrams = generate_ngrams(sentence_pinyin, name_length)
    
    for ngram in sentence_ngrams:
        # 旧的、不准确的方法:
        # sim = similarity(name_pinyin.lower(), ngram.lower()) 

        # 新的、基于声母韵母加权的方法:
        sim = phonetic_similarity_score(name_pinyin, ngram)
        
        max_similarity = max(max_similarity, sim)
        
    return max_similarity


def score_candidates(candidates, sentence, use_pinyin=False):
    """为候选人名计算得分，支持中英文"""
    scores = {}
    for candidate in candidates:
        score = calculate_similarity_score(candidate, sentence, use_pinyin=use_pinyin)
        scores[candidate] = score
    return scores

def process_hotwords(infer_sentence, biaswords, common_words_5k=None, word_num=15, 
                    probability_threshold=0.95, filter_infer_sentence_few=False, first=1):
    """高性能优化的热词过滤函数"""
    is_chinese_text = is_chinese(infer_sentence)
    use_pinyin = is_chinese_text
    
    # 1. 预先计算热词的拼音并过滤常用词，避免重复转换
    filtered_hotwords = {}
    hotword_pinyin_map = {}
    
    # 直接匹配阶段 - 这是新增的部分
    direct_match_candidates = []
    for hw in biaswords:
        # 热词在句子中直接出现，优先保留，跳过常用词过滤
        if hw in infer_sentence:
            direct_match_candidates.append(hw)
            if use_pinyin and is_chinese(hw):
                hw_pinyin = text_to_pinyin(hw)
                hotword_pinyin_map[hw] = hw_pinyin
                filtered_hotwords[hw] = hw_pinyin
            else:
                filtered_hotwords[hw] = hw.lower()
            continue  # 直接匹配的热词必须保留
            
        # 常用词过滤
        # if common_words_5k and hw in common_words_5k:
        #     continue
        
        if use_pinyin and is_chinese(hw):
            hw_pinyin = text_to_pinyin(hw)
            hotword_pinyin_map[hw] = hw_pinyin
            filtered_hotwords[hw] = hw_pinyin
        else:
            filtered_hotwords[hw] = hw.lower()
    
    # 记录直接匹配的候选词，确保它们有最高分数
    candidates_scores = {hw: 1.0 for hw in direct_match_candidates}
    
    # 2. 预先计算句子的拼音
    if use_pinyin:
        infer_pinyin = text_to_pinyin(infer_sentence)
    else:
        infer_pinyin = infer_sentence.lower()
    
    # 3. 使用更高效的匹配策略
    candidates = []
    candidates_scores = {}
    
    # 4. 分析热词表中词的长度范围
    if is_chinese_text:
        hw_lengths = [len(hw) for hw in filtered_hotwords.keys() if is_chinese(hw)]
        min_len = min(hw_lengths) if hw_lengths else 1
        max_len = min(max(hw_lengths) if hw_lengths else 10, 10)  # 限制最大长度防止过度计算
    else:
        hw_lengths = [len(hw.split()) for hw in filtered_hotwords.keys() if not is_chinese(hw)]
        min_len = min(hw_lengths) if hw_lengths else 1
        max_len = min(max(hw_lengths) if hw_lengths else 5, 5)
    
    # 5. 使用字典加速去重
    seen_candidates = set()
    
    # 6. 优化的匹配逻辑，减少循环层级和比较次数
    # 按热词长度分组，避免对每个n-gram都比较所有热词
    hotwords_by_length = {}
    for hw, hw_text in filtered_hotwords.items():
        if is_chinese_text and is_chinese(hw):
            hw_len = len(hw)
        else:
            hw_len = len(hw.split())
        
        if hw_len not in hotwords_by_length:
            hotwords_by_length[hw_len] = []
        hotwords_by_length[hw_len].append((hw, hw_text))
    
    # 对句子中所有可能的n-gram只检查匹配长度的热词
    if is_chinese_text:
        # 中文处理：直接生成字符级n-gram
        for n in range(min_len, max_len + 1):
            if n not in hotwords_by_length:
                continue
                
            for i in range(len(infer_sentence) - n + 1):
                ngram = infer_sentence[i:i+n]
                if use_pinyin:
                    ngram_pinyin = text_to_pinyin(ngram)
                else:
                    ngram_pinyin = ngram
                
                for hw, hw_pinyin in hotwords_by_length[n]:
                    # sim = Levenshtein.ratio(ngram_pinyin, hw_pinyin)
                    sim = phonetic_similarity_score(ngram_pinyin, hw_pinyin)
                    if sim > probability_threshold and hw not in seen_candidates:
                        candidates.append(hw)
                        candidates_scores[hw] = sim
                        seen_candidates.add(hw)
    else:
        # 英文处理：词级n-gram
        words = infer_sentence.split()
        for n in range(min_len, max_len + 1):
            if n not in hotwords_by_length:
                continue
                
            for i in range(len(words) - n + 1):
                ngram = " ".join(words[i:i+n])
                ngram_lower = ngram.lower()
                
                for hw, hw_lower in hotwords_by_length[n]:
                    # sim = Levenshtein.ratio(ngram_lower, hw_lower)
                    sim = phonetic_similarity_score(ngram_lower, hw_lower)
                    if sim > probability_threshold and hw not in seen_candidates:
                        candidates.append(hw)
                        candidates_scores[hw] = sim
                        seen_candidates.add(hw)
    
    # 7. 高效排序和选择
    if not filter_infer_sentence_few:
        # 整体排序 - 使用已经计算的得分
        sorted_candidates = sorted(candidates, key=lambda hw: candidates_scores.get(hw, 0), reverse=True)
        keys_list = sorted_candidates[:word_num]
    else:
        # 分词与整句结合
        keys_list = []
        scores = {}
        
        # 整句匹配
        if use_pinyin:
            for hw in candidates:
                hw_pinyin = hotword_pinyin_map.get(hw, text_to_pinyin(hw))
                # score = Levenshtein.ratio(infer_pinyin, hw_pinyin)
                score = phonetic_similarity_score(infer_pinyin, hw_pinyin)
                scores[hw] = score
        else:
            for hw in candidates:
                # score = Levenshtein.ratio(infer_pinyin, hw.lower())
                score = phonetic_similarity_score(infer_pinyin, hw.lower())
                scores[hw] = score
        
        sorted_items = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        direct_matches = [item[0] for item in sorted_items[:first*2]]
        keys_list.extend(direct_matches)
        
        # 分词匹配（仅处理较少的候选词）
        if use_pinyin:
            for word in list(jieba.cut(infer_sentence)):
                if len(word) <= 1:
                    continue
                    
                word_pinyin = text_to_pinyin(word)
                word_scores = {}
                
                for hw in candidates:
                    hw_pinyin = hotword_pinyin_map.get(hw, text_to_pinyin(hw))
                    # score = Levenshtein.ratio(word_pinyin, hw_pinyin)
                    score = phonetic_similarity_score(word_pinyin, hw_pinyin)
                    word_scores[hw] = score
                
                sorted_items = sorted(word_scores.items(), key=lambda item: item[1], reverse=True)
                keys_list.extend([item[0] for item in sorted_items[:first]])
        else:
            for word in infer_sentence.split():
                word_scores = {}
                for hw in candidates:
                    # score = Levenshtein.ratio(word.lower(), hw.lower())
                    score = phonetic_similarity_score(word.lower(), hw.lower())
                    word_scores[hw] = score
                
                sorted_items = sorted(word_scores.items(), key=lambda item: item[1], reverse=True)
                keys_list.extend([item[0] for item in sorted_items[:first]])
        
        # 高效去重并限制数量
        seen = set()
        unique_list = []
        for hw in keys_list:
            if hw not in seen and len(unique_list) < word_num:
                seen.add(hw)
                unique_list.append(hw)
        keys_list = unique_list
    
    # 添加直接完全匹配检测
    for hotword in biaswords:
        if hotword in infer_sentence:  # 直接字符串匹配
            candidates.append(hotword)
            candidates_scores[hotword] = 1.0  # 给予最高分

    # 后续再进行拼音相似度匹配
    return keys_list


def process_hotwords_with_debug(infer_sentence, biaswords, common_words_5k=None, word_num=15, 
                         probability_threshold=0.95, filter_infer_sentence_few=False, first=1,
                         debug=False, target_words=None):
    """带详细调试信息的热词过滤函数"""
    if debug:
        print("\n===== 热词处理详细过程 =====")
        print(f"输入句子: {infer_sentence}")
        print(f"热词数量: {len(biaswords)}")
        if target_words:
            print(f"目标热词: {target_words}")
        print(f"参数: 相似度阈值={probability_threshold}, 最大热词数={word_num}, 每词保留数={first}, 分词模式={filter_infer_sentence_few}")
    
    is_chinese_text = is_chinese(infer_sentence)
    use_pinyin = is_chinese_text
    
    if debug:
        print(f"语言判断: {'中文' if is_chinese_text else '英文'}, 使用拼音: {use_pinyin}")
    
    # 预先计算热词的拼音并过滤常用词
    filtered_hotwords = {}
    hotword_pinyin_map = {}
    
    # 直接匹配的热词列表
    direct_match_candidates = []
    
    for hw in biaswords:
        # 热词在句子中直接出现，优先保留，跳过常用词过滤
        if hw in infer_sentence:
            direct_match_candidates.append(hw)
            if use_pinyin and is_chinese(hw):
                hw_pinyin = text_to_pinyin(hw)
                hotword_pinyin_map[hw] = hw_pinyin
                filtered_hotwords[hw] = hw_pinyin
            else:
                filtered_hotwords[hw] = hw.lower()
            
            if debug and hw in target_words:
                print(f"直接匹配到目标热词: '{hw}'")
                
            continue  # 直接匹配的热词必须保留
        
        # 常用词过滤    
        # if common_words_5k and hw in common_words_5k:
        #     print(f"过滤常用词: '{hw}'") if debug else None
        #     continue
        
        if use_pinyin and is_chinese(hw):
            hw_pinyin = text_to_pinyin(hw)
            hotword_pinyin_map[hw] = hw_pinyin
            filtered_hotwords[hw] = hw_pinyin
        else:
            filtered_hotwords[hw] = hw.lower()
    
    if debug:
        print(f"过滤常用词后的热词数量: {len(filtered_hotwords)}")
        
        # 如果有目标热词，打印它们的预处理结果
        if target_words:
            print("目标热词信息:")
            for word in target_words:
                if word in filtered_hotwords:
                    print(f"  - {word}: {filtered_hotwords[word]}")
                else:
                    print(f"  - {word}: 不在过滤后的热词中")
        
        if direct_match_candidates:
            print(f"直接匹配到的热词: {direct_match_candidates}")
    
    # 预先计算句子的拼音
    if use_pinyin:
        infer_pinyin = text_to_pinyin(infer_sentence)
        if debug:
            print(f"句子拼音: {infer_pinyin}")
    else:
        infer_pinyin = infer_sentence.lower()
    
    # 使用更高效的匹配策略
    candidates = list(direct_match_candidates)  # 从直接匹配开始
    candidates_scores = {hw: 1.0 for hw in direct_match_candidates}  # 直接匹配得分1.0
    
    # 分析热词表中词的长度范围
    if is_chinese_text:
        hw_lengths = [len(hw) for hw in filtered_hotwords.keys() if is_chinese(hw)]
        min_len = min(hw_lengths) if hw_lengths else 1
        max_len = min(max(hw_lengths) if hw_lengths else 10, 10)
    else:
        hw_lengths = [len(hw.split()) for hw in filtered_hotwords.keys() if not is_chinese(hw)]
        min_len = min(hw_lengths) if hw_lengths else 1
        max_len = min(max(hw_lengths) if hw_lengths else 5, 5)
    
    if debug:
        print(f"热词长度范围: {min_len}-{max_len}")
    
    # 使用字典加速去重
    seen_candidates = set(direct_match_candidates)  # 已经处理过的直接匹配
    
    # 按热词长度分组
    hotwords_by_length = {}
    for hw, hw_text in filtered_hotwords.items():
        if is_chinese_text and is_chinese(hw):
            hw_len = len(hw)
        else:
            hw_len = len(hw.split())
        
        if hw_len not in hotwords_by_length:
            hotwords_by_length[hw_len] = []
        hotwords_by_length[hw_len].append((hw, hw_text))
    
    # 特别关注目标热词
    if debug and target_words:
        print("目标热词长度分组:")
        for word in target_words:
            if is_chinese_text and is_chinese(word):
                word_len = len(word)
            else:
                word_len = len(word.split())
            print(f"  - {word}: 长度={word_len}, 在长度分组中: {word_len in hotwords_by_length}")
    
    # 对句子中所有可能的n-gram只检查匹配长度的热词
    if is_chinese_text:
        # 中文处理：直接生成字符级n-gram
        for n in range(min_len, max_len + 1):
            if n not in hotwords_by_length:
                continue
                
            if debug:
                print(f"处理长度为{n}的中文n-gram:")
                if target_words:
                    target_words_in_group = [hw for hw, _ in hotwords_by_length[n] if hw in target_words]
                    if target_words_in_group:
                        print(f"  该长度下的目标热词: {target_words_in_group}")
            
            for i in range(len(infer_sentence) - n + 1):
                ngram = infer_sentence[i:i+n]
                if use_pinyin:
                    ngram_pinyin = text_to_pinyin(ngram)
                else:
                    ngram_pinyin = ngram
                
                # 调试特定位置的n-gram
                if debug and target_words:
                    for target in target_words:
                        if len(target) == n:
                            target_pinyin = hotword_pinyin_map.get(target, text_to_pinyin(target))
                            # sim = Levenshtein.ratio(ngram_pinyin, target_pinyin)
                            sim = phonetic_similarity_score(ngram_pinyin, target_pinyin)
                            print(f"  n-gram '{ngram}'(拼音:{ngram_pinyin}) 与目标热词 '{target}'(拼音:{target_pinyin}) 的相似度: {sim:.4f}")
                            if sim > 0.7:  # 使用较低阈值来展示近似匹配
                                print(f"  n-gram '{ngram}'(拼音:{ngram_pinyin}) 与目标热词 '{target}'(拼音:{target_pinyin}) 的相似度: {sim:.4f}")
                
                for hw, hw_pinyin in hotwords_by_length[n]:
                    # sim = Levenshtein.ratio(ngram_pinyin, hw_pinyin)
                    sim = phonetic_similarity_score(ngram_pinyin, hw_pinyin)
                    
                    # 如果是目标热词，始终打印相似度
                    if debug and hw in target_words and sim > 0.7:
                        print(f"    n-gram '{ngram}' 与热词 '{hw}' 的相似度: {sim:.4f}, 阈值: {probability_threshold}")
                    
                    if sim > probability_threshold and hw not in seen_candidates:
                        candidates.append(hw)
                        candidates_scores[hw] = sim
                        seen_candidates.add(hw)
                        
                        if debug and hw in target_words:
                            print(f"    ✓ 添加目标热词 '{hw}' 到候选列表, 相似度: {sim:.4f}")
    
    if debug:
        print(f"相似度匹配后的候选热词数量: {len(candidates)}")
        if target_words:
            found = [hw for hw in candidates if hw in target_words]
            print(f"候选中的目标热词: {found}")
    
    # 高效排序和选择
    if not filter_infer_sentence_few:
        # 整体排序
        sorted_candidates = sorted(candidates, key=lambda hw: candidates_scores.get(hw, 0), reverse=True)
        keys_list = sorted_candidates[:word_num]
        
        if debug:
            print("整体排序模式:")
            print(f"  排序后的前{min(5, len(sorted_candidates))}个候选: {sorted_candidates[:5]}")
            if target_words:
                for target in target_words:
                    if target in sorted_candidates:
                        rank = sorted_candidates.index(target) + 1
                        print(f"  目标热词 '{target}' 排名: {rank}, 得分: {candidates_scores.get(target, 0):.4f}")
                    else:
                        print(f"  目标热词 '{target}' 未在排序列表中")
    else:
        # 分词与整句结合
        keys_list = []
        scores = {}
        
        # 整句匹配
        if use_pinyin:
            for hw in candidates:
                hw_pinyin = hotword_pinyin_map.get(hw, text_to_pinyin(hw))
                # score = Levenshtein.ratio(infer_pinyin, hw_pinyin)
                score = phonetic_similarity_score(infer_pinyin, hw_pinyin)
                scores[hw] = score
        else:
            for hw in candidates:
                # score = Levenshtein.ratio(infer_pinyin, hw.lower())
                score = phonetic_similarity_score(infer_pinyin, hw.lower())
                scores[hw] = score
        
        sorted_items = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        direct_matches = [item[0] for item in sorted_items[:first*2]]
        keys_list.extend(direct_matches)
        
        if debug:
            print("整句匹配:")
            print(f"  前{min(5, len(sorted_items))}个整句匹配结果: {sorted_items[:5]}")
            if target_words:
                for target in target_words:
                    if target in scores:
                        print(f"  目标热词 '{target}' 整句匹配分数: {scores.get(target, 0):.4f}")
        
        # 分词匹配
        if use_pinyin:
            if debug:
                print("分词匹配:")
                print(f"  句子分词结果: {list(jieba.cut(infer_sentence))}")
            
            for word in list(jieba.cut(infer_sentence)):
                if len(word) <= 1:
                    continue
                    
                word_pinyin = text_to_pinyin(word)
                word_scores = {}
                
                if debug and target_words:
                    print(f"  处理分词 '{word}'(拼音:{word_pinyin}):")
                
                for hw in candidates:
                    hw_pinyin = hotword_pinyin_map.get(hw, text_to_pinyin(hw))
                    score = Levenshtein.ratio(word_pinyin, hw_pinyin)
                    # score = phonetic_similarity_score(hw, text_to_pinyin(word))
                    word_scores[hw] = score
                    
                    if debug and hw in target_words and score > 0.7:
                        print(f"    与目标热词 '{hw}' 的相似度: {score:.4f}")
                
                sorted_items = sorted(word_scores.items(), key=lambda item: item[1], reverse=True)
                first_few = [item[0] for item in sorted_items[:first]]
                keys_list.extend(first_few)
                
                if debug and target_words:
                    for target in target_words:
                        if target in first_few:
                            print(f"    ✓ 分词 '{word}' 匹配到目标热词 '{target}'")

        
        # 高效去重并限制数量
        seen = set()
        unique_list = []
        for hw in keys_list:
            if hw not in seen and len(unique_list) < word_num:
                seen.add(hw)
                unique_list.append(hw)
        keys_list = unique_list
        
        if debug:
            print(f"去重后的热词列表: {unique_list}")
            if target_words:
                for target in target_words:
                    if target in unique_list:
                        print(f"目标热词 '{target}' 在最终列表中")
                    else:
                        print(f"目标热词 '{target}' 不在最终列表中")
    
    return keys_list


# def find_relevant_hotwords(text: str, hotwords: List[str]) -> List[str]:
#     """找出文本中出现的相关热词，增强匹配逻辑"""
#     relevant_hotwords = []
    
#     # 1. 完全匹配
#     for hotword in hotwords:
#         if hotword in text:
#             relevant_hotwords.append(hotword)
    
#     # 2. 部分词匹配（针对多词热词）
#     for hotword in hotwords:
#         if hotword in relevant_hotwords:
#             continue  # 已经通过完全匹配找到
            
#         words = re.split(r'\s+', hotword)
#         if len(words) > 1:
#             matches = sum(1 for word in words if word in text)
#             if matches >= len(words) * 0.7:  # 70%的词匹配
#                 relevant_hotwords.append(hotword)
    
#     # 3. 编辑距离匹配（处理拼写变体）
#     if is_chinese(text):
#         text_pinyin = text_to_pinyin(text)
#         for hotword in hotwords:
#             if hotword in relevant_hotwords:
#                 continue
                
#             if is_chinese(hotword):
#                 hw_pinyin = text_to_pinyin(hotword)
#                 if hw_pinyin in text_pinyin:
#                     relevant_hotwords.append(hotword)
    
#     return relevant_hotwords



def load_common_words(path: str) -> Set[str]:
    """加载常用词表"""
    common_words = set()
    if path and os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word:
                    common_words.add(word)
        logger.info(f"加载了 {len(common_words)} 个常用词")
    return common_words

def load_ctc_results(path: str) -> Dict[str, str]:
    """加载CTC解码结果"""
    ctc_results = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                uttid = parts[0]
                text = parts[1]
                ctc_results[uttid] = text
            elif len(parts) == 1:
                uttid = parts[0]
                ctc_results[uttid] = ""
                print(f"blank line: {line}")
    logger.info(f"加载了 {len(ctc_results)} 条CTC解码结果")
    return ctc_results

def load_manifest(path: str) -> List[Dict]:
    """加载测试集清单"""
    manifest = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line.strip())
            manifest.append(item)
    logger.info(f"加载了 {len(manifest)} 条测试样本")
    return manifest

def load_hotwords(path: str) -> List[str]:
    """加载原始热词列表"""
    with open(path, 'r', encoding='utf-8') as f:
        hotwords = [line.strip() for line in f if line.strip()]
    logger.info(f"加载了 {len(hotwords)} 个原始热词")
    return hotwords

def find_relevant_hotwords(text: str, hotwords: List[str], use_pinyin=False) -> List[str]:
    """找出文本中出现的相关热词，直接使用文本包含判断"""
    relevant_hotwords = []
    for hotword in hotwords:
        if hotword in text:
            relevant_hotwords.append(hotword)
    return relevant_hotwords

def process_all_data(manifest, ctc_results, hotwords, common_words=None, 
                    word_num=15, threshold=0.95, per_word_mode=False, first=1):
    """处理所有数据并生成结果"""
    results = {}
    for sample in tqdm(manifest, desc="处理样本"):
        uttid = sample['key']
        target = sample.get('target', '')
        
        if uttid not in ctc_results:
            logger.warning(f"跳过 {uttid}: 未找到CTC结果")
            continue
            
        infer_sentence = ctc_results[uttid]
        
        # 找到参考文本中的相关热词
        relevant_hotwords = find_relevant_hotwords(target, hotwords)
        
        # 过滤热词
        filtered_hotwords = process_hotwords(
            infer_sentence, 
            hotwords,
            common_words_5k=common_words,
            word_num=word_num,
            probability_threshold=threshold,
            filter_infer_sentence_few=per_word_mode,
            first=first
        )
        
        # 打印确认结果
        if relevant_hotwords and uttid in ['CTS-CN-F2F-2019-11-15-82_342_ASR', 'CTS-CN-F2F-2019-11-15-82_370_ASR']:
            print(f"\n特殊样本 {uttid}:")
            print(f"ASR结果: {infer_sentence}")
            print(f"相关热词: {relevant_hotwords}")
            print(f"返回热词: {filtered_hotwords}")
        
        # ... 结果记录 ...

def main():
    parser = argparse.ArgumentParser(description='测试热词过滤功能')
    parser.add_argument('--manifest_path', type=str, help='测试集清单路径')
    parser.add_argument('--ctc_results_path', type=str, required=True, help='CTC解码结果路径')
    parser.add_argument('--hotwords_path', type=str, required=True, help='热词列表路径')
    parser.add_argument('--common_words_path', type=str, default=None, help='常用词表路径')
    parser.add_argument('--output_path', type=str, default='filtered_hotwords.json', help='输出路径')
    parser.add_argument('--word_num', type=int, default=15, help='每个样本最多保留的热词数量')
    parser.add_argument('--threshold', type=float, default=0.95, help='相似度阈值')
    parser.add_argument('--first', type=int, default=1, help='每个词保留的候选词数量')
    parser.add_argument('--per_word_mode', action='store_true', help='为每个词单独计算相似度')
    # 新增调试单条数据的参数
    parser.add_argument('--debug_utt', type=str, default=None, help='单独处理并调试指定的utterance ID')
    parser.add_argument('--direct_text', type=str, default=None, help='直接输入文本进行热词过滤，无需使用manifest')
    args = parser.parse_args()

    # 加载数据
    assert args.manifest_path is not None or args.direct_text is not None, "必须提供manifest_path或direct_text"
    ctc_results = load_ctc_results(args.ctc_results_path)
    hotwords = load_hotwords(args.hotwords_path)
    common_words = load_common_words(args.common_words_path) if args.common_words_path else None


        # 直接处理文本的模式
    if args.direct_text:
        print(f"直接处理文本: {args.direct_text}")
        target_text = "受伤了杜兰特这种联盟顶级的得分能手还有汤普森这种联盟的顶级三d球员"
        target_words = find_relevant_hotwords(target_text, hotwords)
        filtered_hotwords = process_hotwords_with_debug(
            infer_sentence=args.direct_text,
            biaswords=hotwords,
            common_words_5k=common_words,
            word_num=args.word_num,
            probability_threshold=args.threshold,
            filter_infer_sentence_few=args.per_word_mode,
            first=args.first,
            debug=True,
            target_words=target_words
        )
        return

    # 处理单条数据(调试模式)
    if args.debug_utt:
        manifest = load_manifest(args.manifest_path)
        ctc_results = load_ctc_results(args.ctc_results_path)
        
        # 查找指定的utterance
        target_sample = None
        for sample in manifest:
            if sample['key'] == args.debug_utt:
                target_sample = sample
                break
        
        if not target_sample:
            logger.error(f"未找到指定的utterance ID: {args.debug_utt}")
            return
        
        uttid = target_sample['key']
        target = target_sample.get('target', '')
        
        if uttid not in ctc_results:
            logger.error(f"在CTC结果中未找到该utterance: {uttid}")
            return
            
        infer_sentence = ctc_results[uttid]
        
        print(f"\n===== 单条数据调试 =====")
        print(f"Utterance ID: {uttid}")
        print(f"ASR识别结果: {infer_sentence}")
        print(f"参考文本: {target}")
        
        # 查找相关热词
        relevant_hotwords = find_relevant_hotwords(target, hotwords)
        print(f"相关热词: {relevant_hotwords}")
        
        # 使用带调试信息的热词过滤
        filtered_hotwords = process_hotwords_with_debug(
            infer_sentence=infer_sentence,
            biaswords=hotwords,
            common_words_5k=common_words,
            word_num=args.word_num,
            probability_threshold=args.threshold,
            filter_infer_sentence_few=args.per_word_mode,
            first=args.first,
            debug=True,
            target_words=relevant_hotwords
        )
        
        # 检查结果并打印最终返回值
        found_relevant = [hw for hw in relevant_hotwords if hw in filtered_hotwords]
        
        print(f"\n===== 最终结果 =====")
        print(f"过滤后的热词: {filtered_hotwords}")
        print(f"找到的相关热词: {found_relevant}")
        print(f"召回率: {len(found_relevant)}/{len(relevant_hotwords)} = {len(found_relevant)/len(relevant_hotwords)*100:.2f}%" if relevant_hotwords else "0%")
        
        # 新增：确保直接打印结果
        print("\n最终返回的热词(实际使用值):", end=" ")
        for hw in filtered_hotwords:
            print(f"'{hw}'", end=" ")
        print("\n")
        
        return

    manifest = load_manifest(args.manifest_path) if args.manifest_path else None

    # 计数器
    processed = 0
    chinese_count = 0
    english_count = 0
    total_hotwords = 0
    total_relevant_found = 0
    total_relevant_hotwords = 0

    start_time = time.time()

    # 提前打开输出文件
    output_file = open(args.output_path, 'w', encoding='utf-8')
    output_file.write('{\n')  # 开始 JSON 对象
    
    decode_path = os.path.splitext(args.output_path)[0] + ".decode_ready.json"
    decode_file = open(decode_path, 'w', encoding='utf-8')
    decode_file.write('{\n')  # 开始 JSON 对象
    
    # 处理每个样本
    total_samples = len(manifest)
    
    for i, sample in enumerate(tqdm(manifest, desc="过滤热词")):
        uttid = sample['key']
        target = sample.get('target', '')
        
        if uttid in ctc_results:
            infer_sentence = ctc_results[uttid]
            
            # 判断语言类型
            is_chinese_text = is_chinese(infer_sentence)
            if is_chinese_text:
                chinese_count += 1
            else:
                english_count += 1
            
            # 找出相关热词
            relevant_hotwords = find_relevant_hotwords(target, hotwords)
            total_relevant_hotwords += len(relevant_hotwords)
            
            # 使用热词过滤功能
            filtered_hotwords = process_hotwords(
                infer_sentence=infer_sentence,
                biaswords=hotwords,
                common_words_5k=common_words,
                word_num=args.word_num,
                probability_threshold=args.threshold,
                filter_infer_sentence_few=args.per_word_mode,
                first=args.first
            )
            
            # 检查过滤结果是否包含相关热词
            found_relevant = []
            for hw in relevant_hotwords:
                if hw in filtered_hotwords:
                    found_relevant.append(hw)
            
            has_relevant = len(found_relevant) > 0
            total_relevant_found += len(found_relevant)
            
            result = {
                "original_text": infer_sentence,
                "target": target,
                "is_chinese": is_chinese_text,
                "filtered_hotwords": filtered_hotwords,
                "hotwords_count": len(filtered_hotwords),
                "relevant_hotwords": relevant_hotwords,
                "found_relevant_hotwords": found_relevant,
                "has_relevant_hotwords": has_relevant,
                "relevant_count": len(relevant_hotwords),
                "found_relevant_count": len(found_relevant)
            }
            
            # 写入主详细结果文件
            output_file.write(f'  "{uttid}": {json.dumps(result, ensure_ascii=False)}')
            if i < total_samples - 1:
                output_file.write(',\n')
            else:
                output_file.write('\n')
            
            # 写入解码格式文件
            decode_file.write(f'  "{uttid}": {json.dumps(filtered_hotwords, ensure_ascii=False)}')
            if i < total_samples - 1:
                decode_file.write(',\n')
            else:
                decode_file.write('\n')
            
            total_hotwords += len(filtered_hotwords)
            processed += 1

    # 关闭 JSON 对象并关闭文件
    output_file.write('}\n')
    output_file.close()
    
    decode_file.write('}\n')
    decode_file.close()

    # 统计信息
    elapsed = time.time() - start_time
    
    logger.info(f"处理完成，共处理 {processed} 个样本")
    logger.info(f"中文样本: {chinese_count}, 英文样本: {english_count}")
    logger.info(f"平均每个样本过滤后保留热词数量: {total_hotwords/processed:.2f}")
    logger.info(f"总相关热词数量: {total_relevant_hotwords}")
    logger.info(f"找到的相关热词数量: {total_relevant_found}")
    logger.info(f"相关热词召回率: {total_relevant_found/total_relevant_hotwords*100:.2f}%" if total_relevant_hotwords > 0 else "相关热词召回率: 0%")
    logger.info(f"处理耗时: {elapsed:.2f}秒，平均每样本 {(elapsed/processed)*1000:.2f}毫秒")
    
    logger.info(f"结果已保存到 {args.output_path}")
    logger.info(f"解码格式结果已保存到 {decode_path}")

if __name__ == "__main__":
    main()