import json
import argparse
from pathlib import Path

def convert_jsonl_with_context(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        for line in infile:
            input_data = json.loads(line.strip())
            
            output_data = {
                "key": input_data["key"],
                "pieces": [
                    {
                        "type": "text",
                        "is_target": False,
                        "text": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                    },
                    {
                        "type": "text",
                        "is_target": False,
                        # "text": f"<|im_start|>user\nPlease refer to the following conversation history.\n{input_data['context']}\ntranscribe the following audio into text.\n"
                        "text": f"<|im_start|>user\nPlease refer to the following conversation history.\n{input_data['context']}\ntranscribe the following audio into pinyin sequence.\n"
                    },
                    {
                        "type": "speech",
                        "is_target": False,
                        "path": input_data["source"]
                    },
                    {
                        "type": "text",
                        "is_target": False,
                        "text": "<|im_end|>\n"
                    },
                    {
                        "type": "text",
                        "is_target": False,
                        "text": "<|im_start|>assistant\n"
                    },
                    {
                        "type": "text",
                        "is_target": True,
                        "text": input_data["target"]
                    },
                    {
                        "type": "text",
                        "is_target": True,
                        "text": "<|im_end|>\n"
                    }
                ]
            }
            
            json.dump(output_data, outfile, ensure_ascii=False)
            outfile.write('\n')

def convert_jsonl_without_context(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        for line in infile:
            input_data = json.loads(line.strip())
            # target = input_data["pinyin"] + " <|txt|> " + input_data["target"]
            # target = input_data["target"]
            target = input_data["pinyin"]
            
            output_data = {
                "key": input_data["key"],
                "pieces": [
                    {
                        "type": "text",
                        "is_target": False,
                        "text": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                    },
                    {
                        "type": "text",
                        "is_target": False,
                        # "text": f"<|im_start|>user\nPlease transcribe the following audio into text.\n"
                        "text": f"<|im_start|>user\nPlease transcribe the following audio into pinyin sequence.\n"
                        # "text": f"<|im_start|>user\nPlease transcribe the following audio into pinyin sequence and text with pinyin sequence assist {input_data['pinyin']}.\n"
                        # "text": f"<|im_start|>user\nPlease transcribe the following audio into pinyin sequence and text.\n"
                    },
                    {
                        "type": "speech",
                        "is_target": False,
                        "path": input_data["source"]
                    },
                    {
                        "type": "text",
                        "is_target": False,
                        "text": "<|im_end|>\n"
                    },
                    {
                        "type": "text",
                        "is_target": False,
                        "text": "<|im_start|>assistant\n"
                    },
                    {
                        "type": "text",
                        "is_target": True,
                        # "text": input_data["target"]
                        # "text": input_data["pinyin"]
                        "text": target
                    },
                    {
                        "type": "text",
                        "is_target": True,
                        "text": "<|im_end|>\n"
                    }
                ]
            }
            
            json.dump(output_data, outfile, ensure_ascii=False)
            outfile.write('\n')



def main():
    parser = argparse.ArgumentParser(description="Convert JSONL file format")
    parser.add_argument("input_file", help="Path to the input JSONL file")
    parser.add_argument("output_file", help="Path to the output JSONL file")
    parser.add_argument("with_context", type=str, default="True", help="是否在输出中包含上下文")
    args = parser.parse_args()
    print(f"是否包含上下文: {args.with_context}")
    if args.with_context == "True":
        convert_jsonl_with_context(args.input_file, args.output_file)
    else:
        convert_jsonl_without_context(args.input_file, args.output_file)
    print(f"Conversion complete. Output written to {args.output_file}")

if __name__ == "__main__":
    main()