from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor
import time
import os
from concurrent.futures import as_completed
import json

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


def extract_pinyin_and_text_seq(decode_file_path):
    # for sequence output like nǐ wǒ 你我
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
        if 'Pinyin:' in content and 'Text:' in content:
            pinyin = content.split('Text:')[0].replace('Pinyin:', '').strip()
            text = content.split('Text:')[1].strip()
        
        decode_results[uttid] = (pinyin, text)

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


def extract_hotwords(hotwords_wi_pinyin, decode_results):
    # fuzzy match hotwords in decode_results
    hotwords_wi_text = {}
    
    for uttid, (pinyin, text) in decode_results.items():
        # 收集当前句子中所有匹配的热词
        matched_hotwords = []
        for pinyin_seq, hotword in hotwords_wi_pinyin:
            pinyin_seq = ' ' + pinyin_seq + ' '
            if pinyin_seq in remove_tone_marks(pinyin):
                matched_hotwords.append(hotword)
        
        if matched_hotwords:  # 如果有匹配的热词
            hotwords_wi_text[uttid] = (text, pinyin, matched_hotwords)
        else:
            hotwords_wi_text[uttid] = (text, pinyin, [])

    return hotwords_wi_text


def extract_gt_hotwords(hotwords_wi_pinyin, jsonl_path):
    # extract hotwords from jsonl file
    import json
    from pypinyin import pinyin as pypinyin, Style 
    hotwords_wi_text = {}
    with open(jsonl_path, "r") as f:
        for line in f:
            data = json.loads(line)
            text = data["target"]
            # 把函数名改为 pypinyin
            py = pypinyin(text, style=Style.NORMAL)
            py = ' ' + ' '.join([p[0] for p in py]) + ' '
            uttid = data["key"]
            matched_hotwords = []
            for pinyin_seq, hotword in hotwords_wi_pinyin:
                pinyin_seq = ' ' + pinyin_seq + ' '
                if pinyin_seq in py:
                    matched_hotwords.append(hotword)
            if matched_hotwords:
                hotwords_wi_text[uttid] = (text, py, matched_hotwords)
            else:
                hotwords_wi_text[uttid] = (text, py, [])

    return hotwords_wi_text


def incontext_examples(num=0):
    examples = [
        "Pinyin_sequence: cài xú kūn fēng bō hòu shǒu cì lòu miàn, Chinese_characters: 蔡旭昆风波后首次漏面, result: 蔡徐坤风波后首次露面",
        "Pinyin_sequence: tā men jīn nián de shōu rù shì èr líng líng yī yì yī, Chinese_characters: 他们今年的收入是二零零一亿一, result: 他们今年的收入是二零零一亿一",
        "Pinyin_sequence: wǒ sān xīn de fā xìn xié hěn kuài a, Chinese_characters: 我三心的发信鞋很快啊, result: 我三星的发信息也很快呀",
        "Pinyin_sequence: xiàn méi yǒu méi yǒu xiàn zhì, Chinese_characters: 限没有有没有限制, result: 限没有没有限制",
        "Pinyin_sequence: zhè yě bú shì a, Chinese_characters: 这也不错啊, result: 这也不是啊",
    ]
    examples = [
        "Pinyin_sequence: cài xú kūn fēng bō hòu shǒu cì lòu miàn, Chinese_characters: 蔡旭昆风波后他首次漏面, 1.Delete the Chinese characters that have no corresponding pinyin 他. 2.Correct the homophones errors in Chinese characters according to the Pinyin sequence cài xú kūn 蔡旭昆 to 蔡徐坤. 3. output the result: 蔡徐坤风波后首次露面",
        "Pinyin_sequence: tā men jīn nián de shōu rù shì èr líng líng yī yì yī, Chinese_characters: 他们今年的收入是二零一亿一, 1.Complete the corresponding Chinese characters of the deleted pinyin “líng” 零 2.Correct the homophones errors in Chinese characters according to the Pinyin sequence. 3. output the result: 他们今年的收入是二零零一亿一",
        "Pinyin_sequence: wǒ sān xīn de fā xìn xié hěn kuài a, Chinese_characters: 我三心的发信鞋很快啊, 1. Completely corresponds to the pinyin sequence 2.Correct the homophones errors in Chinese characters according to the Pinyin sequence sān xīn 三心 to 三星, xìn xié 新鞋 to 信息. 3. output the result: 我三星的发信息也很快呀",
        "Pinyin_sequence: xiàn méi yǒu méi yǒu xiàn zhì, Chinese_characters: 限没有有没有限制, 1.Delete the Chinese characters that have no corresponding pinyin 有. 2.Correct the homophones errors in Chinese characters according to the Pinyin sequence. 3. output the result: 限没有没有限制",
        "Pinyin_sequence: zhè yě bú shì a, Chinese_characters: 这也不错啊, 1.Substitute the Chinese characters that have no corresponding pinyin shì 错 to 是. 2.Correct the homophones errors in Chinese characters according to the Pinyin sequence. 3. output the result: 这也不是啊",
    ]
    if num == 0:
        return ""
    elif num == 1:
        incontext = "for example\n" + examples[0] + ",\n"
        return incontext
    elif num == 5:
        incontext = "for example,\n" + ",\n".join(examples)
    return incontext


def process_single_item(item, num=0, use_hotwords=False, show_prompt=False):
    prompt_template1 = """
Correct the homophones errors in Chinese characters according to the Pinyin sequence, do not output any content except for the corrected Chinese characters.
{incontext}
Pinyin sequence: {Pinyin_sequence}, Chinese characters: {Chinese_characters}
    """
    prompt_template2 = """
Correct the homophones errors in Chinese characters according to the Pinyin sequence.
{incontext}
Pinyin sequence: {Pinyin_sequence}, Chinese characters: {Chinese_characters}
    """
    prompt_template3 = """请先根据所给的拼音纠正汉字中的同音词错误,然后再根据所给热词表纠正与原文中汉字词性相同且拼音相同的词,如果热词表为[],即没有相关热词,注意不要给出任何其他信息，只输出最终的纠正文本.
{incontext}
拼音: {Pinyin_sequence}, 汉字: {Chinese_characters}, 热词表: {hotwords}
    """
    prompt_template4 = """
请根据所给的拼音和多轮对话上下文纠正汉字中的同音词和近音词错误,注意不要给出任何其他信息，只输出最终的纠正文本.
{incontext}
拼音: {Pinyin_sequence}, 汉字: {Chinese_characters}
    """
    prompt_template5 = """
请根据所给的拼音纠正自然对话语音识别转录文本中的错误,注意自然对话中会频繁出现嗯呃哦之类的语气词以及磕巴误读等情况，不要给出任何其他信息，不用修改语气词，只输出最终的纠正文本.
{incontext}
拼音: {Pinyin_sequence}, 转录文本: {Chinese_characters}
    """
    prompt_template6 = """
Let's think step by step,:
1. Check whether the Chinese characters completely correspond to the pinyin. If not, correct the Chinese characters according to the pinyin.
2. Correct the homophones errors in Chinese characters according to the Pinyin sequence.
3. Do not output any content except for the corrected Chinese characters.
{incontext}
Pinyin sequence: {Pinyin_sequence}, Chinese characters: {Chinese_characters}
    """
    prompt_template7 = """
Correct the homophones errors in Chinese characters, do not output any content except for the corrected Chinese characters.
{incontext}
Chinese characters: {Chinese_characters}
    """
    prompt_template8 = """
Let's think step by step,:
1. Check whether the Chinese characters completely correspond to the pinyin. If not, correct the Chinese characters according to the pinyin.
2. Correct the homophones errors in Chinese characters according to the Pinyin sequence.
3. Correct the hotwords errors in Chinese characters according to the Pinyin sequence and part of speech with the given hotwords list.
4. Do not output any content except for the corrected Chinese characters.
{incontext}
Pinyin sequence: {Pinyin_sequence}, Chinese characters: {Chinese_characters}, hotwords: {hotwords}
    """


    if use_hotwords:
        uttid, (text, pinyin, hotwords) = item
        # incontext = "例如, " + """拼音: zai chao yang qu bai zi wan yang guang jia yuan xiao qu yu hai, 汉字: 在朝阳区百子湾阳光嘉园小区遇害, 热词表: 阳光嘉园 玉海, 阳光嘉园和阳光嘉园相同，无需修改，遇害和玉海词性不同, 因此纠正后文本: 在朝阳区百子湾阳光嘉园小区遇害"""
        incontext=''
        message = prompt_template8.format(Pinyin_sequence=pinyin, incontext=incontext, Chinese_characters=text, hotwords=hotwords)
    else:
        uttid, (pinyin, text) = item
        incontext = incontext_examples(num)
        message = prompt_template6.format(Pinyin_sequence=pinyin, incontext=incontext, Chinese_characters=text)
        # message = prompt_template7.format(incontext=incontext, Chinese_characters=text)
    

    # print(f"message: \n{message}", flush=True)

    # message = [
    #     {"role": "system", "content": "You are a helpful assistant"},
    #     {"role": "user", "content": message},
    # ]
    # message = [
    #     {"role": "system", "content": "You are a helpful speech chat assistant that can correct speech recognition errors in Chinese characters according to the given pinyin sequence."},
    #     {"role": "user", "content": message},
    # ]

    message = [
        {"role": "system", "content": "You are a helpful speech chat assistant that can correct speech recognition errors in Chinese characters."},
        {"role": "user", "content": message},
    ]
    # print(f"message: \n{message}", flush=True)
    if show_prompt:
        print(f"message: \n{message}", flush=True)
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=message,
            max_tokens=512,
            temperature=1.3,
            stream=False
        )
        corrected_text = response.choices[0].message.content
        return uttid, text, corrected_text
    except Exception as e:
        print(f"Error processing {uttid}: {e}")
        return uttid, text, text  # 出错时返回原文本

def process_conversation_item(item, num=0, use_hotwords=False, show_prompt=False):
    # print(f"process conversation item: {item}", flush=True)
    prompt_template1 = """
Correct the homophones errors in Chinese characters according to the Pinyin sequence, do not output any content except for the corrected Chinese characters.
{incontext}
Pinyin sequence: {Pinyin_sequence}, Chinese characters: {Chinese_characters}
    """
    prompt_template2 = """
Correct the homophones errors in Chinese characters according to the Pinyin sequence.
{incontext}
Pinyin sequence: {Pinyin_sequence}, Chinese characters: {Chinese_characters}
    """
    prompt_template3 = """请先根据所给的拼音纠正语音识别转录文本中的错误,然后再根据所给热词表纠正与原文中汉字词性相同且拼音相同的词,如果热词表为[],即没有相关热词,注意不要给出任何其他信息，只输出最终的纠正文本.
{incontext}
拼音: {Pinyin_sequence}, 汉字: {Chinese_characters}, 热词表: {hotwords}
    """
    prompt_template4 = """
请根据所给的拼音和多轮对话上下文语境纠正语音识别转录文本中的错误,注意不要给出任何其他信息，只输出最终的纠正文本.
{incontext}
拼音: {Pinyin_sequence}, 汉字: {Chinese_characters}
    """
    prompt_template5 = """
请根据拼音和对话上下文语境纠正自然对话语音识别转录文本中的错误,注意自然对话中会频繁出现嗯呃哦之类的语气词以及磕巴误读等情况,注意不用修改语气词,只替换不删除，最终输出只包含纠正后的汉字文本,每条转录文本一行，无需输出任何额外信息
{incontext}
输入:\n{input}
    """

    prompt_template6 = """
让我们一步一步根据拼音纠正语音识别转录文本中的错误, 1.根据上下文语境得出对话主题, 2.在对话主题下根据拼音纠正文本错误。注意只对转录文本进行同音字和近音字替换处理，最终输出只包含纠正后的汉字文本,每条转录文本一行，无需输出任何额外信息
{incontext}
输入:\n{input}
    """

    prompt_template7 = """
请根据对话上下文语境纠正自然对话语音识别转录文本中的错误,纠正逻辑为：第一步，根据对话上下文语境得出对话主题，第二步在对话主题的语境下纠正文本错误。注意自然对话中会频繁出现嗯呃哦之类的语气词以及磕巴误读等情况,注意不用修改语气词,只替换不删除，最终输出只包含纠正后的汉字文本,每条转录文本一行，无需输出任何额外信息
{incontext}
输入:\n{input}
    """


    if use_hotwords:
        uttid, (text, pinyin, hotwords) = item
        incontext = "例如, " + """拼音: zai chao yang qu bai zi wan yang guang jia yuan xiao qu yu hai, 汉字: 在朝阳区百子湾阳光嘉园小区遇害, 热词表: 阳光嘉园 玉海, 阳光嘉园和阳光嘉园相同，无需修改，遇害和玉海词性不同, 因此纠正后文本: 在朝阳区百子湾阳光嘉园小区遇害"""
        message = prompt_template3.format(Pinyin_sequence=pinyin, incontext=incontext, Chinese_characters=text, hotwords=hotwords)
    else:
        # uttid, (pinyin, text) = item
        incontext = incontext_examples(num)
        user_input = format_message(item, py=True)
        # print(f"user_input: {user_input}", flush=True)
        message = prompt_template6.format(input=user_input, incontext=incontext)
    # print(f"message: \n{message}", flush=True)

    message = [
        {"role": "system", "content": "You are a helpful speech chat assistant that can correct speech recognition errors in Chinese characters according to the given pinyin sequence."},
        {"role": "user", "content": message},
    ]
    # print(f"message: \n{message}", flush=True)

    if show_prompt:
        print(f"message: \n{message}", flush=True)

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=message,
            max_tokens=512,
            temperature=1.3,
            stream=False
        )


        corrected_texts = response.choices[0].message.content
        
        print(f"corrected_texts: {corrected_texts}", flush=True)
        
        # corrected_texts = corrected_texts.split("\n")
        results = '\n'.join([itm[0] + '\t' + itm[1] + '\t' + itm[2] for itm in item]) + '\n' + corrected_texts
        # for i, itm in enumerate(item):
        #     uttid, pinyin, text = itm
        #     # corrected_text = corrected_texts[i]
        #     results.append((uttid, text, corrected_text))
        print(f"results: {results}", flush=True)
        return results
        # return uttid, text, corrected_text
    except Exception as e:
        print(f"Error processing {item}: {e}", flush=True)
        return None  # 出错时返回原文本


def deepseek_zeroshot(decode_results, output_path, max_workers=64, num=0, use_hotwords=False):
    # 打开文件用于写入
    with open(output_path, "w") as f:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}  # 使用dict来跟踪futures
            
            for item in decode_results.items():
                future = executor.submit(process_single_item, item, num=num, use_hotwords=use_hotwords)
                futures[future] = item  # 保存对应的item以便错误处理
            
            # 实时获取并写入结果
            for future in as_completed(futures):
                try:
                    uttid, original_text, corrected_text = future.result()
                    f.write(f"{uttid}\t{original_text}\t{corrected_text}\n")
                    f.flush()  # 确保实时写入磁盘
                except Exception as e:
                    item = futures[future]
                    print(f"Error processing {item}: {e}")


def sort_conversation(decode_results, dataset='hkust'):
    # 按对话ID分组
    if dataset == 'hkust':
        conversation_items = {}
        for item in decode_results:
            # print(item)
            uttid, pinyin, text = item.strip().split("\t")
            conversation_id = uttid.split('-')[0]
            start_time = int(uttid.split('-')[2])  # 获取起始时间
            
            if conversation_id not in conversation_items:
                conversation_items[conversation_id] = []
            conversation_items[conversation_id].append((uttid, start_time, pinyin, text))
    
    # AISHELL按对话ID分组
    elif dataset ==  'aishell':
        conversation_items = {}
        for item in decode_results:
            # print(item)
            uttid, pinyin, text = item.strip().split("\t")
            print(uttid)
            conversation_id = uttid.split('W')[0]
            start_time = int(uttid.split('W')[1])  # 获取起始时间
            
            if conversation_id not in conversation_items:
                conversation_items[conversation_id] = []
            conversation_items[conversation_id].append((uttid, start_time, pinyin, text))
    elif dataset == 'magicdata':
        conversation_items = {}
        for item in decode_results:
            # print(item)
            uttid, pinyin, text = item.strip().split("\t")
            # print(uttid)
            conversation_id = uttid.split('_')[0]
            start_time = int(uttid.split('_')[1])  # 获取起始时间
            
            if conversation_id not in conversation_items:
                conversation_items[conversation_id] = []
            conversation_items[conversation_id].append((uttid, start_time, pinyin, text))
    else:
        raise ValueError(f"dataset {dataset} not supported")

    # 按时间排序并分片
    conversation_segments = []
    for conv_id, turns in conversation_items.items():
        # 按起始时间排序
        turns.sort(key=lambda x: x[1])
        
        # 每10轮为一组，最后一组即使不足20条也保留
        for i in range(0, len(turns), 10):
            segment = turns[i:i+10]  # 如果不足20条，会返回剩余的所有条目
            # 重新组织格式：[(text, pinyin), ...]
            formatted_segment = [(t[0], t[2], t[3]) for t in segment]
            if formatted_segment:  # 确保片段非空
                conversation_segments.append(formatted_segment)
    
    return conversation_segments


def format_message(items, py=True):
    input = ""
    # print(f"items: {items}", flush=True)
    if py == True:
        for item in items:
            # print(f"item: {item}", flush=True)
            uttid, pinyin, text = item
            input += pinyin + ', ' + text + '\n'
    else:
        for item in items:
            # print(f"item: {item}", flush=True)
            uttid, pinyin, text = item
            input += text + '\n'
    return input


def deepseek_zeroshot_conversation(conversation_segments, output_path, max_workers=64, num=0, use_hotwords=False, show_prompt=False):
    # 打开文件用于写入
    with open(output_path, "w") as f:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}  # 使用dict来跟踪futures
            
            for items in conversation_segments:
                future = executor.submit(process_conversation_item, items, num=num, use_hotwords=use_hotwords, show_prompt=show_prompt)
                futures[future] = items
            
            # 实时获取并写入结果
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result:  # 确保结果不为None
                        # 直接写入结果，不需要额外处理
                        f.write(result + "\n")
                        f.flush()  # 确保实时写入磁盘
                except Exception as e:
                    items = futures[future]
                    print(f"Error processing conversation segment: {e}")


def main():
    # decode_file_path = "/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-hybridoutput-from-stage1-20250116/asr_epoch_4_step_372/decode_dev_pinyin_and_text_rp1_beam4_wi_stopcriteria"
    # decode_file_path = "/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_2_step_2410/decode_test_rp10_beam4_wi_stopcriteria_sorted"
    # decode_file_path = "/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_2_step_2410/decode_dev_rp10_beam4_wi_stopcriteria_sorted"
    
    # conversation
    # decode_file_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_4_step_372/decode_test_pinyin_and_text_rp1_beam4_wi_stopcriteria_conversation'
    # single
    # decode_file_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_4_step_372/decode_test_pinyin_and_text_rp1_beam4_wi_stopcriteria'
    # decode_file_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-hybridoutput-from-stage1-20250116/asr_epoch_4_step_372/decode_test_pinyin_and_text_rp1_beam4_wi_stopcriteria'
    # decode_file_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-hybridoutput-from-stage1-20250116/asr_epoch_4_step_372/decode_dev_pinyin_and_text_rp1_beam4_wi_stopcriteria'
    # decode_file_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_4_step_372/decode_dev_pinyin_and_text_rp1_beam4_wi_stopcriteria'
    # decode_file_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-hubertlarge-finetune-stage3-lora-hybridoutput-from-stage1-20250117/asr_epoch_2_step_1039/decode_test_rp10_beam4_wi_stopcriteria'
    # decode_file_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-magicdata-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-scratch-20250128/asr_epoch_3_step_2912/decode_test_rp1_beam4_wi_stopcriteria'



    stage = 1
    icl_num = 0
    # output_path = f"/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-hubertlarge-finetune-stage3-lora-hybridoutput-from-stage1-20250117/asr_epoch_2_step_1039/deepseek_{icl_num}shot_postprocess_conversation.txt"
    # output_path = f"/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_2_step_2410/deepseek_{icl_num}shot_postprocess_conversation3.txt"
    # output_path = f"/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_2_step_2410/deepseek_0shot_dev_postprocess_conversation2.txt"
    # output_path = f"/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_4_step_372/deepseek_0shot_test_postprocess_wi_cot_wi_hotwords.txt"
    # output_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-hybridoutput-from-stage1-20250116/asr_epoch_4_step_372/deepseek_0shot_test_postprocess_cot.txt'
    # output_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-hybridoutput-from-stage1-20250116/asr_epoch_4_step_372/deepseek_0shot_dev_postprocess_cot.txt'
    # output_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_4_step_372/deepseek_0shot_dev_postprocess_cot.txt'
    # output_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-hkust-linear-hubertlarge-finetune-stage3-lora-hybridoutput-from-stage1-20250117/asr_epoch_2_step_1039/deepseek_0shot_test_postprocess_cot.txt'
    output_path = '/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-magicdata-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-scratch-20250128/asr_epoch_3_step_2912/deepseek_0shot_test_postprocess_cot_conversation.txt'

    # check file exists
    # if not os.path.exists(output_path):
    #     print(f"file {output_path} not exists, skip")
    #     raise ValueError(f"file {output_path} not exists, skip")
    # if not os.path.exists(decode_file_path):
    #     print(f"file {decode_file_path} not exists, skip")
    #     raise ValueError(f"file {decode_file_path} not exists, skip")

    # decode_results = extract_pinyin_and_text_seq(decode_file_path)
    # decode_results = extract_pinyin_and_text_hybrid(decode_file_path)

    # print(f"some examples: {list(decode_results.items())[:5]}")
    # print(f"post processed result\n")
    # print(process_single_item(list(decode_results.items())[-1], num=icl_num, show_prompt=True))
    # print(process_single_item(list(decode_results.items())[0], num=icl_num, show_prompt=True))
    # print(process_single_item(list(decode_results.items())[100], num=icl_num, show_prompt=True))

    # conversation
    decode_file_path = "/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-magicdata-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-scratch-20250128/asr_epoch_3_step_2912/decode_test_rp1_beam4_wi_stopcriteria_sorted"
    with open(decode_file_path, "r") as f:
        decode_results = f.readlines()
    conversation_segments = sort_conversation(decode_results, dataset='magicdata')
    print(f"conversation_segments: {conversation_segments[-2]}")
    # print(process_conversation_item(conversation_segments[-2], num=icl_num, show_prompt=True))

    # test json
    # 尝试格式化并打印
    prompt_template6 = """让我们一步一步根据拼音纠正语音识别转录文本中的错误, 1.根据上下文语境得出对话主题, 2.在对话主题下根据拼音纠正文本错误。注意只对转录文本进行同音字和近音字替换处理，最终输出只包含纠正后的汉字文本,每条转录文本一行，无需输出任何额外信息
{incontext}
输入:\n{input}
"""
    user_input = format_message(conversation_segments[-2])
    incontext = ""
    message = prompt_template6.format(incontext=incontext, input=user_input)
    message = [
        {"role": "system", "content": "You are a helpful speech chat assistant that can correct speech recognition errors in Chinese characters."},
        {"role": "user", "content": message},
    ]
    print(f"message: {message}", flush=True)
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=message,
            temperature=0.7,
            max_tokens=1024
        )
    except Exception as e:
        print(f"API调用失败: {str(e)}")
        # 打印详细错误信息
        print(f"Response status: {e.response.status_code if hasattr(e, 'response') else 'N/A'}")
        print(f"Response content: {e.response.content if hasattr(e, 'response') else 'N/A'}")
        return

    # 打印原始响应
    print("Raw response:", response)
    print("Response type:", type(response))

    corrected_texts = response.choices[0].message.content
    print(corrected_texts)

    
    if stage == 2:
        # deepseek_zeroshot(decode_results, output_path, max_workers=64)
        # deepseek_zeroshot(decode_results, output_path, max_workers=64, use_hotwords=True)
        deepseek_zeroshot_conversation(conversation_segments, output_path, max_workers=64, num=icl_num, show_prompt=False)

    if stage == 3:
        jsonl_path = "/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/aishell_test_pinyin.jsonl"
        hotwords_wi_pinyin = []
        hotwords_path = '/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/hotwords.txt'
        with open(hotwords_path, "r") as f:
            hotwords = f.readlines()
        hotwords = [hotword.strip() for hotword in hotwords]
        from pypinyin import pinyin, Style
        for hotword in hotwords:
            pinyin_seq = pinyin(hotword, style=Style.NORMAL)
            pinyin_seq = ' '.join([p[0] for p in pinyin_seq])
            hotwords_wi_pinyin.append((pinyin_seq, hotword))
        
        hotwords_gt_wi_text = extract_gt_hotwords(hotwords_wi_pinyin, jsonl_path)
        # print(f"hotwords_gt_wi_text: {hotwords_gt_wi_text}")
        output_path = "/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/test_gt_wi_pinyin_hotwords.txt"
        with open(output_path, "w") as f:
            for uttid, (text, pinyin, hotwords) in hotwords_gt_wi_text.items():
                f.write(f"{uttid}\t{text}\t{pinyin}\t{hotwords}\n")

        hotwords_wi_text = extract_hotwords(hotwords_wi_pinyin, decode_results)
        # print(f"hotwords_wi_text: {hotwords_wi_text}")
        output_path = "/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/test_temp_wi_pinyin_hotwords.txt"
        with open(output_path, "w") as f:
            for uttid, (text, pinyin, hotwords) in hotwords_wi_text.items():
                f.write(f"{uttid}\t{text}\t{pinyin}\t{hotwords}\n")

        # output_path = "/data/zhengjie/research/SLAM-LLM/models/SLAM-CoT-ASR/Qwen2-7b-aishell-linear-hubertlarge-finetune-stage3-lora-sequenceoutput-from-stage1-20250116/asr_epoch_4_step_372/deepseek_0shot_and_hotwords_postprocess_2ndtry.txt"
        # print(process_single_item(list(hotwords_wi_text.items())[100], num=icl_num, show_prompt=True, use_hotwords=True))
        deepseek_zeroshot(hotwords_wi_text, output_path, max_workers=64, num=icl_num, use_hotwords=True)



    if stage == 4:

        # test_example
        prompt_template3 = """请先根据所给的拼音纠正汉字中的同音词错误,然后再根据所给热词表纠正与原文中汉字词性相同且拼音相同的词,注意不要给出任何其他信息，只输出最终的纠正文本.
{incontext}
拼音: {Pinyin_sequence}, 汉字: {Chinese_characters}, 热词表: {hotwords}
        """
        # test_example = "BAC009S0916W0304	美的家用空调事业部总裁吴文新表示	měi dì jiā yòng kōng tiáo shì yè bù zǒng cái wú wén xīn biǎo shì	wú wén xīn 吴文新  wú wén 吴雯"
        # test_example = "BAC009S0764W0419	阮经天和徐玮宁交往八年屡传婚讯	ruǎn jīng tiān hé xú wěi níng jiāo wǎng bā nián lǚ chuán hūn xùn	ruǎn jīng tiān 阮经天 xú wěi níng 许玮甯"
        test_example = "BAC009S0764W0357	不符程度和跑步速度大约下降了百分之二十	bù fú cháng dù hé pǎo bù sù dù dà yuē xià jiàng le bǎi fēn zhī èr shí	[]"
        # test_example = "BAC009S0907W0145	全国共有管理中心一百个	quan guo gong you guan li zhong xin yi bai ge	钟欣"
        # test_example = "BAC009S0906W0224	建设水产遗传育种中心和原良种场	jian she shui chan yi chuan yu zhong zhong xin he yuan liang zhong chang	钟欣"
        # test_example = "BAC009S0765W0466	在朝阳区百子湾阳光嘉园小区遇害	 zai chao yang qu bai zi wan yang guang jia yuan xiao qu yu hai 	阳光嘉园 玉海"
        uttid, text, pinyin, hotwords = test_example.split("\t")
        # incontext = "例如, " + """拼音: zai chao yang qu bai zi wan yang guang jia yuan xiao qu yu hai, 汉字: 在朝阳区百子湾阳光嘉园小区遇害, 热词表: 阳光嘉园 玉海, 阳光嘉园和阳光嘉园相同，无需修改，遇害和玉海词性不同, 因此纠正后文本: 在朝阳区百子湾阳光嘉园小区遇害"""
        incontext = "例如, " + """拼音: zai chao yang qu bai zi wan yang guang jia yuan xiao qu yu hai, 汉字: 在朝阳区百子湾阳光嘉园小区遇害, 热词表: 阳光嘉园 玉海, 输出: 在朝阳区百子湾阳光嘉园小区遇害"""
        message = prompt_template3.format(Pinyin_sequence=pinyin, incontext=incontext, Chinese_characters=text, hotwords=hotwords)
        print(f"message: \n{message}", flush=True)
        message = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": message},
        ]
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=message,
            max_tokens=512,
            temperature=1.3,
            stream=False
        )
        corrected_text = response.choices[0].message.content
        print(f"uttid: {uttid}, text: {text}, corrected_text: {corrected_text}")


if __name__ == "__main__":
    main()