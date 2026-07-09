from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor
import time
import os

client = OpenAI(api_key="sk-5d9d0e6ae55142388ef70cb9a9ab0daf", base_url="https://api.deepseek.com")


def extract_pinyin_and_text_hybrid(decode_file_path):
    # for hybrid output like 你 nǐ 我 wǒ
    decode_results = {}
    with open(decode_file_path, "r") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        parts = line.split('\t')
        if len(parts) != 2:
            print(f"Warning, line {i}: {line} is not valid")
            continue
            
        uttid = parts[0]
        content = parts[1].replace('Text with pinyin:', '').strip()
        
        # 分离拼音和汉字
        tokens = content.split()
        pinyin = []
        text = []
        
        for i in range(0, len(tokens), 2):
            if i + 1 >= len(tokens):
                break
            pinyin.append(tokens[i])
            text.append(tokens[i + 1])
        
        # convert list to str
        pinyin = " ".join(pinyin)
        text = "".join(text)
        decode_results[uttid] = (pinyin, text)
    return decode_results


def extract_text(decode_file_path):
    # for sequence output like nǐ wǒ 你我
    decode_results = {}
    with open(decode_file_path, "r") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        parts = line.split('\t')
        if len(parts) != 3:
            print(f"Warning, line {i}: {line} is not valid")
            continue
            
        uttid = parts[0]
        text = parts[2].strip()
        
        decode_results[uttid] = text

    return decode_results


def remove_tone_marks(pinyin_str):
    tone_marks = {
        'ā': 'a', 'á': 'a', 'ǎ': 'a', 'à': 'a',
        'ē': 'e', 'é': 'e', 'ě': 'e', 'è': 'e',
        'ī': 'i', 'í': 'i', 'ǐ': 'i', 'ì': 'i',
        'ō': 'o', 'ó': 'o', 'ǒ': 'o', 'ò': 'o',
        'ū': 'u', 'ú': 'u', 'ǔ': 'u', 'ù': 'u',
        'ǖ': 'v', 'ǘ': 'v', 'ǚ': 'v', 'ǜ': 'v', 'ü': 'v'
    }
    for tone, normal in tone_marks.items():
        pinyin_str = pinyin_str.replace(tone, normal)
        pinyin_str = ' ' + pinyin_str + ' '
    return pinyin_str

def get_word_pos(word):
    import jieba.posseg as pseg
    words = list(pseg.cut(word))
    return words[0].flag if words else None

def replace_hotwords(hotwords_wi_pinyin, decode_results):
    # fuzzy match hotwords in decode_results
    from pypinyin import pinyin as pypinyin, Style
    hotwords_wi_text = {}
    
    for uttid, text in decode_results.items():
        pinyin = pypinyin(text, style=Style.NORMAL)
        pinyin = ' ' + ' '.join([p[0] for p in pinyin]) + ' '
        # 收集当前句子中所有匹配的热词
        orignal_text = text
        matched_hotwords = []
        for pinyin_seq, hotword in hotwords_wi_pinyin:
            pinyin_seq = ' ' + pinyin_seq + ' '
            if pinyin_seq in remove_tone_marks(pinyin):
                if get_word_pos(hotword) == get_word_pos(text):
                    matched_hotwords.append(hotword)
                    # 获取原文中的对应字符，并全部替换为热词
                    char_len = len(hotword)
                    segments = []
                    i = 0
                    while i < len(text):
                        if i + char_len <= len(text) and get_word_pos(text[i:i+char_len]) == get_word_pos(hotword):
                            segments.append(hotword)
                            i += char_len
                        else:
                            segments.append(text[i])
                            i += 1
                    text = ''.join(segments)
                else:
                    print(f"Warning, {uttid}: {text} and {hotword} have different pos")
        
        if matched_hotwords:  # 如果有匹配的热词
            hotwords_wi_text[uttid] = (orignal_text, pinyin, matched_hotwords, text)
        else:
            hotwords_wi_text[uttid] = (orignal_text, pinyin, [], text)

    return hotwords_wi_text


def main():
    decode_file_path = "/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_4_step_372/deepseek_0shot_postprocess.txt"
    stage = 2

    if not os.path.exists(decode_file_path):
        print(f"file {decode_file_path} not exists, skip")
        raise ValueError(f"file {decode_file_path} not exists, skip")

    decode_results = extract_text(decode_file_path)

    if stage == 2:
        hotwords_path = '/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/hotwords.txt'
        with open(hotwords_path, "r") as f:
            hotwords = f.readlines()
        hotwords = [hotword.strip() for hotword in hotwords]
        from pypinyin import pinyin, Style
        hotwords_wi_pinyin = []
        for hotword in hotwords:
            pinyin_seq = pinyin(hotword, style=Style.NORMAL)
            pinyin_seq = ' '.join([p[0] for p in pinyin_seq])
            hotwords_wi_pinyin.append((pinyin_seq, hotword))
        
        hotwords_wi_text = replace_hotwords(hotwords_wi_pinyin, decode_results)
        print(f"hotwords_wi_text: {hotwords_wi_text}")
        output_path = f"/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_4_step_372/deepseek_and_hotwords_postprocess.txt"
        with open(output_path, "w") as f:
            for uttid, (orignal_text, pinyin, hotwords, text) in hotwords_wi_text.items():
                f.write(f"{uttid}\t{orignal_text}\t{text}\t{pinyin}\t{hotwords}\n")

if __name__ == "__main__":
    main()