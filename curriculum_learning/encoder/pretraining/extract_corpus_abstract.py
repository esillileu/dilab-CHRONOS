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
parser.add_argument('--input_dir', required=True, type=str)
parser.add_argument('--output_dir', required=True, type=str)
parser.add_argument('--num_hops', default=5, type=int)
args = parser.parse_args()

ensure_dir(args.output_dir)

all_temp = []

for i in range(args.num_hops):
    
    # input_file_name = f"hop_{i}_enriched.jsonl"
    input_file_name = f"hop_{i}_abstract.jsonl"
    input_path = os.path.join(args.input_dir, input_file_name)
    
    output_file_name = "selected_corpus_%d.txt" % (i + 1)
    output_path = os.path.join(args.output_dir, output_file_name)

    print(f"Processing: {input_path} -> {output_path}")

    h = open(output_path, "w", encoding="utf-8")

    with open(input_path, "r", encoding="utf-8") as f:
        x = f.readlines()
        for s in tqdm(x, ncols=100, desc=f"Hop {i}"):
            try:
                temp = json.loads(s)
                
                content = temp["title"] + temp["abstract"]
                
                h.write(content + "\n")
                all_temp.append(content)
            except Exception as e:
                print(f"Error parsing line in {input_file_name}: {e}")

    h.close()

print("Shuffling and saving all corpus...")
random.shuffle(all_temp)

all_output_path = os.path.join(args.output_dir, "random_all_corpus.txt")
g = open(all_output_path, "w", encoding="utf-8")

for s in all_temp:
    g.write(s + "\n")

g.close()
print("Done.")
