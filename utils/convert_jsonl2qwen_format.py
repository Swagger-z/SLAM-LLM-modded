import json
import argparse
import sys

def transform_jsonl(input_file, output_file):
    try:
        with open(input_file, 'r', encoding='utf-8') as infile, open(output_file, 'w', encoding='utf-8') as outfile:
            for line in infile:
                # Parse the input JSON
                input_data = json.loads(line.strip())
                
                # Replace newlines with spaces in the context
                context = input_data['context'].replace('\n', ' ')
                
                # Create the new structure
                output_data = {
                    "key": input_data["key"],
                    "pieces": [
                        {"type": "text", "is_target": False, "text": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"},
                        {"type": "text", "is_target": False, "text": f"<|im_start|>user\nPlease refer to the following conversation history.\n{context}\ntranscribe the following audio into text.\n"},
                        {"type": "speech", "is_target": False, "path": input_data["source"]},
                        {"type": "text", "is_target": False, "text": "<|im_end|>\n"},
                        {"type": "text", "is_target": False, "text": "<|im_start|>assistant\n"},
                        {"type": "text", "is_target": True, "text": input_data["target"]},
                        {"type": "text", "is_target": True, "text": "<|im_end|>\n"}
                    ]
                }
                
                # Write the transformed JSON to the output file
                json.dump(output_data, outfile, ensure_ascii=False)
                outfile.write('\n')
        print(f"Transformation complete. Output written to {output_file}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Transform JSONL data format")
    parser.add_argument("input_file", help="Path to the input JSONL file")
    parser.add_argument("output_file", help="Path to the output JSONL file")
    
    args = parser.parse_args()
    
    transform_jsonl(args.input_file, args.output_file)

if __name__ == "__main__":
    main()
