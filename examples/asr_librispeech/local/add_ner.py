import json

def replace_target_with_txt(input_txt, input_jsonl, output_jsonl):
    # 读取txt文件,建立id到文本的映射
    id_to_text = {}
    with open(input_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            id_str, text = line.split(" ", 1)
            id_str = id_str.strip()
            text = text.strip()
            print(id_str, text)
            id_to_text[id_str] = text

    # 读取jsonl并替换target
    output_lines = []
    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            id_str = data["key"]
            if id_str in id_to_text:
                data["target"] = id_to_text[id_str]
            output_lines.append(json.dumps(data, ensure_ascii=False))

    # 写入新文件
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for line in output_lines:
            f.write(line + "\n")

if __name__ == "__main__":
    subsets = ['train', 'dev', 'test']
    for s in subsets:
        ner_transcript = f"/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/AISHELL-NER/data/aishell_ner_transcript.{s}.txt"
        input_jsonl = f"/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/aishell_{s}.jsonl"
        ner_jsonl = f"/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/aishell_{s}_with_ner.jsonl"
        replace_target_with_txt(ner_transcript, input_jsonl, ner_jsonl)
        print(f"write ner jsonl into {ner_jsonl} successful")

