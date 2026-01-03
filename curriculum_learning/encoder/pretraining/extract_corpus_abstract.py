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
# 입력 JSONL 파일들이 위치한 디렉토리 (예: .../title_abstract/)
parser.add_argument('--input_dir', required=True, type=str)
# 텍스트 파일들을 저장할 출력 디렉토리 (예: ./raw_data/hop5_yeargap10_topk5/)
parser.add_argument('--output_dir', required=True, type=str)
# 처리할 Hop의 총 개수 (기본값: 5)
parser.add_argument('--num_hops', default=5, type=int)
args = parser.parse_args()

# 출력 디렉토리 생성
ensure_dir(args.output_dir)

# 전체 데이터를 모아서 섞을 리스트
all_temp = []

# Hop 별로 순회 (0부터 num_hops-1 까지)
for i in range(args.num_hops):
    
    # 입력 파일명: hop_{i}_enriched.jsonl
    # input_file_name = f"hop_{i}_enriched.jsonl"
    input_file_name = f"hop_{i}_abstract.jsonl"
    input_path = os.path.join(args.input_dir, input_file_name)
    
    # 출력 파일명: selected_corpus_{i+1}.txt (1부터 시작하도록 인덱스 조정)
    output_file_name = "selected_corpus_%d.txt" % (i + 1)
    output_path = os.path.join(args.output_dir, output_file_name)

    print(f"Processing: {input_path} -> {output_path}")

    # 개별 Hop 파일 쓰기 모드 열기
    h = open(output_path, "w", encoding="utf-8")

    with open(input_path, "r", encoding="utf-8") as f:
        x = f.readlines()
        for s in tqdm(x, ncols=100, desc=f"Hop {i}"):
            try:
                temp = json.loads(s)
                
                # 원본 로직 유지: Title과 Abstract를 단순 결합
                # (주의: 원본 코드에 공백 추가 로직이 없었으므로 그대로 유지함)
                content = temp["title"] + temp["abstract"]
                
                h.write(content + "\n")
                all_temp.append(content)
            except Exception as e:
                print(f"Error parsing line in {input_file_name}: {e}")

    h.close()

# 전체 데이터 셔플 및 저장 (random_all_corpus.txt)
print("Shuffling and saving all corpus...")
random.shuffle(all_temp)

all_output_path = os.path.join(args.output_dir, "random_all_corpus.txt")
g = open(all_output_path, "w", encoding="utf-8")

for s in all_temp:
    g.write(s + "\n")

g.close()
print("Done.")