import json
import os
import random
from tqdm import tqdm
from argparse import ArgumentParser

def ensure_dir(dir_path: str) -> str:
    os.makedirs(dir_path, exist_ok=True)
    return dir_path

def safe_get(d: dict, key: str, default: str = "") -> str:
    v = d.get(key, default)
    if v is None:
        return default
    return str(v)

parser = ArgumentParser()
parser.add_argument('--input_dir', required=True, type=str,
                    help='Directory containing hop_{i}_abstract.jsonl files')
parser.add_argument('--output_dir', required=True, type=str,
                    help='Output directory for selected_corpus_{i}.txt and random_all_corpus.txt')
parser.add_argument('--num_hops', default=5, type=int,
                    help='Number of hops (expects hop_0..hop_{num_hops-1})')
parser.add_argument('--sep', default="", type=str,
                    help='Separator inserted between title and abstract (default: legacy empty string)')
parser.add_argument('--shuffle_all', action='store_true',
                    help='Also write shuffled random_all_corpus.txt (default: off)')
parser.add_argument('--seed', default=42, type=int)
args = parser.parse_args()

ensure_dir(args.output_dir)
random.seed(args.seed)

all_temp = []

for i in range(args.num_hops):
    # input_file_name = f"hop_{i}_enriched.jsonl"
    input_file_name = f"hop_{i}_abstract.jsonl" # hop_0_abstract
    input_path = os.path.join(args.input_dir, input_file_name)

    output_file_name = f"selected_corpus_{i+1}.txt"
    output_path = os.path.join(args.output_dir, output_file_name)

    print(f"Processing: {input_path} -> {output_path}")

    with open(output_path, "w", encoding="utf-8") as h:
        with open(input_path, "r", encoding="utf-8") as f:
            for s in tqdm(f, ncols=100, desc=f"Hop {i}"):
                try:
                    temp = json.loads(s)
                    title = safe_get(temp, "title", "")
                    abstract = safe_get(temp, "abstract", "")
                    # legacy behavior was `title + abstract` (sep="")
                    content = (title + args.sep + abstract).strip()
                    if not content:
                        continue
                    h.write(content + "\n")
                    if args.shuffle_all:
                        all_temp.append(content)
                except Exception as e:
                    print(f"Error parsing line in {input_file_name}: {e}")

if args.shuffle_all:
    print("Shuffling and saving all corpus...")
    random.shuffle(all_temp)
    all_output_path = os.path.join(args.output_dir, "random_all_corpus.txt")
    with open(all_output_path, "w", encoding="utf-8") as g:
        for s in all_temp:
            g.write(s + "\n")
    print("Done.")
