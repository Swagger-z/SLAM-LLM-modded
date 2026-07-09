# remove lines not start with id
import sys
import os
import argparse

# id_format = 'CTS-CN-F2F'
id_format = '2004'

def remove_lines_not_start_with_id(input_path, output_path):
    with open(input_path, 'r', encoding='utf-8') as file:
        lines = file.readlines()

    with open(output_path, 'w', encoding='utf-8') as file:
        for line in lines:
            if line.startswith(id_format):
                file.write(line)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=str)
    parser.add_argument("output_path", type=str)
    args = parser.parse_args()
    remove_lines_not_start_with_id(args.input_path, args.output_path)

