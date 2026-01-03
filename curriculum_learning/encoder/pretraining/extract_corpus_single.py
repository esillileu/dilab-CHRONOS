import json
import os
import random
from tqdm import tqdm
from argparse import ArgumentParser

def ensure_dir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    return dir_path

parser = ArgumentParser()
# 단일 JSONL 파일 경로
parser.add_argument('--input_file', required=True, type=str, help='Input JSONL file path')
# 텍스트 파일을 저장할 출력 디렉토리
parser.add_argument('--output_dir', required=True, type=str)
args = parser.parse_args()

# 출력 디렉토리 생성
ensure_dir(args.output_dir)

# 출력 파일명: selected_corpus_1.txt (기존 hop 1과 동일하게)
output_file_name = "selected_corpus_1.txt"
output_path = os.path.join(args.output_dir, output_file_name)

print(f"Processing: {args.input_file} -> {output_path}")

# 전체 데이터를 모아서 섞을 리스트
all_temp = []

# 파일 쓰기 모드 열기
with open(output_path, "w", encoding="utf-8") as h:
    with open(args.input_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Processing", ncols=100):
            try:
                temp = json.loads(line)
                
                # Title과 Abstract를 공백으로 결합
                content = temp["title"] + " " + temp["abstract"]
                
                h.write(content + "\n")
                all_temp.append(content)
            except Exception as e:
                print(f"Error parsing line: {e}")

# 전체 데이터 셔플 및 저장 (random_all_corpus.txt)
print("Shuffling and saving all corpus...")
random.shuffle(all_temp)

all_output_path = os.path.join(args.output_dir, "random_all_corpus.txt")
with open(all_output_path, "w", encoding="utf-8") as g:
    for s in all_temp:
        g.write(s + "\n")

print("Done.")