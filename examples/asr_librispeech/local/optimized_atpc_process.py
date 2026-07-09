import re
import torch
import numpy as np
import pickle
import argparse
from typing import List, Dict, Tuple, Optional

class ASRPostProcessor:
    """
    一个用于ASR后处理的类。
    - NER模式: 针对命名实体进行修正。
    - 全局模式: 严格按照原始的 sub_sequence 缓存查找逻辑，对全局文本进行修正。
    """

    def __init__(self, matrix_path: str, char_list_path: str, hotwords_path: str):
        """
        初始化处理器，加载所有必需的数据文件，并构建sub_sequence缓存。
        """
        print("Initializing ASR Post-Processor...")
        self.full_matrix, self.ch_characters, self.char_index = self._load_pronunciation_data(matrix_path, char_list_path)
        self.hotwords = self._load_hotwords(hotwords_path)
        self.sub_sequence = self._build_sub_sequence_cache()
        print("✅ Sub-sequence cache built successfully. The processor is ready.")

    def _load_pronunciation_data(self, matrix_path: str, char_list_path: str) -> Tuple[np.ndarray, List[str], Dict[str, int]]:
        """加载发音相似度矩阵和字符列表。"""
        print("Loading similarity matrix and character list...")
        sim_matrix = torch.load(matrix_path).numpy()
        full_matrix = sim_matrix + np.triu(sim_matrix, k=1).T
        np.fill_diagonal(full_matrix, np.diag(sim_matrix))
        with open(char_list_path, 'rb') as f:
            ch_characters = pickle.load(f)
        char_index = {ch: i for i, ch in enumerate(ch_characters)}
        return full_matrix, ch_characters, char_index

    def _load_hotwords(self, path: str) -> List[str]:
        print(f"Loading hotwords from {path}...")
        with open(path, "r", encoding="utf-8") as f:
            hotwords = [line.strip() for line in f if line.strip()]
        return hotwords

    def _build_sub_sequence_cache(self) -> Dict[str, Tuple[np.ndarray, List[str]]]:
        print("Building sub-sequence pronunciation cache...")
        results = {}
        rows, _ = self.full_matrix.shape

        for i in range(rows):
            # 使用归一化的发音距离
            sim_seq = self.full_matrix[i] / self.full_matrix[i, i]
            sorted_indices = np.argsort(sim_seq)
            sorted_distances = sim_seq[sorted_indices]
            
            # 关键的硬阈值过滤
            less_than_indices = sorted_indices[sorted_distances < 1.07]
            less_than_distances = sorted_distances[sorted_distances < 1.07]
            results[i] = (less_than_distances, less_than_indices)

        sub_sequence_cache = {}
        for char_idx, (values, indices) in results.items():
            word_ch = self.ch_characters[char_idx]
            sorted_chs = [self.ch_characters[i] for i in indices]
            sub_sequence_cache[word_ch] = (values, sorted_chs)
            
        return sub_sequence_cache

    def _clean_text(self, text: str) -> str:
        text = text.replace('<unk>', '')
        text = re.sub(r"[，。？！]", " ", text)
        text = re.sub(r'([\u4e00-\u9fa5])', r' \1 ', text)
        text = re.sub(r"[()<>\[\]]", "", text)
        text = re.sub(r'(?<=[a-zA-Z])(?=[\u4e00-\u9fa5])', ' ', text)
        return " ".join(text.split())
    
    def _clean_entity(self, entity: str) -> str:
        """清理实体字符串，去除两端特殊字符。"""
        assert len(entity) >= 2, "Entity must be at least 2 characters long."
        entity = entity[1:-2]

    def _parse_input_file(self, file_path: str) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
        utt2text, utt2entity = {}, {}
        print(f"Parsing input file: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                utt = parts[0]
                raw_text = line.split(maxsplit=1)[1]
                if 'Text:' in raw_text:
                    text_part = raw_text.split('Text:', 1)[1].split('Name Entity:')[0]
                    utt2text[utt] = self._clean_text(text_part).split()
                if 'Name Entity:' in line:
                    entity_part = line.split('Name Entity:')[-1].strip()
                    utt2entity[utt] = [e.strip().replace(" ", "")[1:-1] for e in entity_part.split(',') if e.strip()] if entity_part else []
                else:
                    utt2entity[utt] = []
        return utt2text, utt2entity
    
    def _parse_input_file_without_entities(self, file_path: str) -> Dict[str, List[str]]:
        """解析不包含实体的输入文件。"""
        utt2text = {}
        print(f"Parsing input file without entities: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts: continue
                utt = parts[0]
                raw_text = line.split(maxsplit=1)[1]
                utt2text[utt] = raw_text.strip()
        return utt2text

    
    def _get_word_similarity_score(self, word1: str, word2: str) -> float:
        if len(word1) != len(word2): return float('inf')
        
        sim_score = 0
        for ch1, ch2 in zip(word1, word2):
            if ch2 not in self.sub_sequence: return float('inf')
            
            distances, sorted_characters = self.sub_sequence[ch2]
            
            if ch1 in sorted_characters:
                char_idx_in_list = sorted_characters.index(ch1)
                sim_score += distances[char_idx_in_list]
            else:
                return float('inf') # 不匹配
        
        return sim_score / len(word1) if len(word1) > 0 else 0
    

    def _global_postprocess_original_logic(self, utt: str, content: List[str]) -> Tuple[str, int, int]:
        content_str = ''.join(content)
        sub_results = []
        for hotword in self.hotwords:
            hotword_len = len(hotword)
            if len(content_str) < hotword_len: continue
            for i in range(len(content_str) - hotword_len + 1):
                segment = content_str[i : i + hotword_len]
                score = self._get_word_similarity_score(segment, hotword)
                if score != float('inf'):
                    sub_results.append((score, i, hotword))
        
        sorted_sub_results = sorted(sub_results, key=lambda x: x[0])
        final_content = list(content_str)
        replace_count = 0
        is_modified = [False] * len(final_content)
        for score, start_pos, replacement_str in sorted_sub_results:
            end_pos = start_pos + len(replacement_str)
            if any(is_modified[start_pos:end_pos]): continue
            original_segment = "".join(final_content[start_pos:end_pos])
            if original_segment != replacement_str and score < 0.25:
                print(f"[{utt}] Global replace: '{original_segment}' -> '{replacement_str}' (score: {score:.4f})")
                final_content[start_pos:end_pos] = list(replacement_str)
                replace_count += 1
                for k in range(start_pos, end_pos): is_modified[k] = True
        
        final_text = "".join(final_content)
        same_count += 1 if final_text == content_str else 0
        return final_text, replace_count, same_count

    def _get_raw_distance_from_matrix(self, word1: str, word2: str) -> float:
        """为 NER 模式服务：直接从 full_matrix 计算原始距离，完全复现原始逻辑。"""
        if len(word1) != len(word2): return float('inf')
        distance = 0
        for ch1, ch2 in zip(word1, word2):
            if ch1 in self.char_index and ch2 in self.char_index:
                idx1, idx2 = self.char_index[ch1], self.char_index[ch2]
                distance += self.full_matrix[idx1, idx2]
            else:
                return float('inf')
        return distance

    def _ner_specific_postprocess(self, utt: str, content: List[str], entities: List[str]) -> Tuple[str, int, int]:
        """NER 模式，现在调用正确的、基于原始矩阵的计分函数。"""
        current_content = ''.join(content)
        replace_count, same_count = 0, 0
        for entity in entities:
            candidates = [hw for hw in self.hotwords if len(hw) == len(entity)]
            if not candidates: continue
            
            # 使用正确的计分函数
            closest_hotword = min(candidates, key=lambda hw: self._get_raw_distance_from_matrix(entity, hw))
            raw_distance = self._get_raw_distance_from_matrix(entity, closest_hotword)
            
            if closest_hotword:
                # 归一化发生在判断阈值时，与原始逻辑一致
                normalized_distance = raw_distance / len(closest_hotword)
                if normalized_distance < 0.25:
                    current_content = current_content.replace(entity, closest_hotword)
                    if entity == closest_hotword:
                        same_count += 1
                    else:
                        replace_count += 1
                        # 输出的 distance 现在是原始距离值
                        print(f"Replacing entity {entity} with closest hotword {closest_hotword} in {utt} with distance: {raw_distance}")
        return current_content, replace_count, same_count

    def process(self, input_path: str, output_path: str, mode: str = 'ner'):
        """对输入文件执行后处理。"""
        if mode not in ['ner', 'global']:
            raise ValueError("Mode must be either 'ner' or 'global'")
        
        if mode == 'ner':
            utt2text, utt2entity = self._parse_input_file(input_path)
        else:  # mode == 'global'
            utt2text = self._parse_input_file_without_entities(input_path)
            utt2entity = {}
        total_replace, total_same = 0, 0
        
        with open(output_path, "w", encoding="utf-8") as subfile:
            for utt, content in utt2text.items():
                entities = utt2entity.get(utt, [])
                
                if mode == 'ner' and entities:
                    final_text, rep_count, same_count = self._ner_specific_postprocess(utt, content, entities)
                else: # mode == 'global'
                    final_text, rep_count, same_count = self._global_postprocess_original_logic(utt, content)
                
                subfile.write(f'{utt} {final_text}\n')
                total_replace += rep_count
                total_same += same_count
                
        print(f"\nProcessing finished for mode: '{mode}'")
        print(f"Total replacements made: {total_replace}")
        print(f"Total identical matches (or no change): {total_same}")

# ======================================================================
# 【关键】程序主入口 (MAIN EXECUTION BLOCK)
# ======================================================================
def main():
    """
    解析命令行参数并启动ASR后处理程序。
    """
    parser = argparse.ArgumentParser(
        description="ASR Post-processing script based on pronunciation similarity. [Final Corrected Version]",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--matrix_path", type=str, required=True, help="Path to the similarity matrix file (.pt).")
    parser.add_argument("--char_list_path", type=str, required=True, help="Path to the character list file (.pkl).")
    parser.add_argument("--hotwords_path", type=str, required=True, help="Path to the hotwords file (.txt).")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input file with ASR results.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save the processed output.")
    parser.add_argument(
        "--mode", 
        type=str, 
        choices=['ner', 'global'], 
        default='ner', 
        help="Processing mode:\n"
             "  'ner'    - for NER-specific correction.\n"
             "  'global' - for whole text correction using the original sub-sequence logic."
    )
    
    args = parser.parse_args()

    # 实例化处理器
    processor = ASRPostProcessor(
        matrix_path=args.matrix_path,
        char_list_path=args.char_list_path,
        hotwords_path=args.hotwords_path
    )
    
    # 运行处理流程
    processor.process(
        input_path=args.input_file,
        output_path=args.output_file,
        mode=args.mode
    )

if __name__ == "__main__":
    main()