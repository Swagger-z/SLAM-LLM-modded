import json
import argparse

def convert_jsonl(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as infile, open(output_file, 'w', encoding='utf-8') as outfile:
        for line in infile:
            data = json.loads(line.strip())
            
            # Find the index of the user message
            user_index = next(i for i, piece in enumerate(data['pieces']) if piece['type'] == 'text' and piece['text'].startswith('<|im_start|>user'))
            
            # Remove the conversation history from the user message
            data['pieces'][user_index]['text'] = '<|im_start|>user\nPlease transcribe the following audio into text.\n'
            
            # Write the modified data to the output file
            json.dump(data, outfile, ensure_ascii=False)
            outfile.write('\n')

def main():
    parser = argparse.ArgumentParser(description='Convert JSONL file format')
    parser.add_argument('input_file', help='Path to the input JSONL file')
    parser.add_argument('output_file', help='Path to the output JSONL file')
    
    args = parser.parse_args()
    
    convert_jsonl(args.input_file, args.output_file)
    print(f"Conversion complete. Output saved to {args.output_file}")

if __name__ == '__main__':
    main()
