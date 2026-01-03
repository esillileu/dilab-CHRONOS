import os
import json
import pickle
from argparse import ArgumentParser
from typing import List
from tqdm import tqdm
from transformers import AutoTokenizer

def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path

def flush_shard(shard_blocks: List[List[int]], out_path: str):
    obj = {
        "input_ids": shard_blocks,
        "concept_positions": [[] for _ in range(len(shard_blocks))],
    }
    with open(out_path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

parser = ArgumentParser()
parser.add_argument("--input_file", required=True, type=str, help="Normalized text file (1 doc per line)")
parser.add_argument("--output_folder", required=True, type=str, help="Folder to write train_data.pkl (or shards)")
parser.add_argument("--tokenizer_name_or_path", required=True, type=str,
                    help="HF model id or local tokenizer path (e.g., meta-llama/Llama-3.2-1B)")
parser.add_argument("--hf_token", default=os.environ.get("HF_TOKEN", ""), type=str,
                    help="Hugging Face access token (or set env HF_TOKEN). Leave empty if not needed.")
parser.add_argument("--seq_len", default=1024, type=int)
parser.add_argument("--bos_mode", default="start", choices=["none", "start", "per_doc"],
                    help="Insert BOS token: none | start(only at very beginning) | per_doc(before each line)")
parser.add_argument("--eos_between_lines", action="store_true",
                    help="Append EOS after each line/document")
parser.add_argument("--drop_remainder", action="store_true",
                    help="Drop the last incomplete block (recommended). If off, pad with EOS to seq_len.")
parser.add_argument("--shard_size", default=0, type=int,
                    help="If >0, write multiple shard pickles with this many blocks each.")
parser.add_argument("--save_stats", action="store_true", help="Also write train_stats.json")
args = parser.parse_args()

ensure_dir(args.output_folder)

tok = AutoTokenizer.from_pretrained(
    args.tokenizer_name_or_path,
    use_fast=True,
    token=(args.hf_token or None)
)
# Llama tokenizers often have no pad_token; set for safety (doesn't affect fixed-length blocks)
if tok.pad_token_id is None and tok.eos_token_id is not None:
    tok.pad_token = tok.eos_token

bos_id = tok.bos_token_id
eos_id = tok.eos_token_id
if args.bos_mode != "none" and bos_id is None:
    raise ValueError("bos_mode is enabled but tokenizer has no bos_token_id")
if args.eos_between_lines and eos_id is None:
    raise ValueError("eos_between_lines is enabled but tokenizer has no eos_token_id")

buffer: List[int] = []
blocks: List[List[int]] = []
shard_blocks: List[List[int]] = []
manifest = []

num_lines = 0
num_tokens_in = 0
num_blocks = 0

def maybe_emit_blocks():
    global buffer, num_blocks
    while len(buffer) >= args.seq_len:
        block = buffer[:args.seq_len]
        del buffer[:args.seq_len]
        if args.shard_size > 0:
            shard_blocks.append(block)
            if len(shard_blocks) >= args.shard_size:
                shard_idx = len(manifest)
                shard_name = f"train_data_shard{shard_idx:03d}.pkl"
                shard_path = os.path.join(args.output_folder, shard_name)
                flush_shard(shard_blocks, shard_path)
                manifest.append(shard_name)
                shard_blocks.clear()
        else:
            blocks.append(block)
        num_blocks += 1

# Initialize BOS if requested
if args.bos_mode == "start":
    buffer.append(bos_id)

with open(args.input_file, "r", encoding="utf-8", errors="ignore") as fin:
    for line in tqdm(fin, ncols=100, desc="tokenize+chunk"):
        s = line.rstrip("\n")
        if not s:
            continue
        num_lines += 1

        if args.bos_mode == "per_doc":
            buffer.append(bos_id)

        ids = tok.encode(s, add_special_tokens=False)
        num_tokens_in += len(ids)
        buffer.extend(ids)

        if args.eos_between_lines:
            buffer.append(eos_id)

        maybe_emit_blocks()

# Handle remainder
if buffer:
    if args.drop_remainder:
        buffer = []
    else:
        # pad with EOS to full length
        pad_id = eos_id if eos_id is not None else (tok.pad_token_id or 0)
        if len(buffer) < args.seq_len:
            buffer.extend([pad_id] * (args.seq_len - len(buffer)))
        # emit one last block
        if args.shard_size > 0:
            shard_blocks.append(buffer[:args.seq_len])
        else:
            blocks.append(buffer[:args.seq_len])
        num_blocks += 1

# Flush last shard
if args.shard_size > 0 and shard_blocks:
    shard_idx = len(manifest)
    shard_name = f"train_data_shard{shard_idx:03d}.pkl"
    shard_path = os.path.join(args.output_folder, shard_name)
    flush_shard(shard_blocks, shard_path)
    manifest.append(shard_name)
    shard_blocks.clear()

# Write final output
if args.shard_size > 0:
    # train_data.pkl becomes a lightweight manifest
    out_obj = {
        "format": "sharded_pkl_v1",
        "seq_len": args.seq_len,
        "tokenizer_name_or_path": args.tokenizer_name_or_path,
        "bos_mode": args.bos_mode,
        "eos_between_lines": bool(args.eos_between_lines),
        "drop_remainder": bool(args.drop_remainder),
        "shards": manifest,
    }
    out_path = os.path.join(args.output_folder, "train_data.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(out_obj, f, protocol=pickle.HIGHEST_PROTOCOL)
else:
    out_obj = {
        "input_ids": blocks,
        "concept_positions": [[] for _ in range(len(blocks))],
    }
    out_path = os.path.join(args.output_folder, "train_data.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(out_obj, f, protocol=pickle.HIGHEST_PROTOCOL)

if args.save_stats:
    stats = {
        "num_lines": num_lines,
        "num_tokens_in": num_tokens_in,
        "num_blocks": num_blocks,
        "seq_len": args.seq_len,
        "tokenizer_name_or_path": args.tokenizer_name_or_path,
        "bos_mode": args.bos_mode,
        "eos_between_lines": bool(args.eos_between_lines),
        "drop_remainder": bool(args.drop_remainder),
        "sharded": bool(args.shard_size > 0),
        "num_shards": len(manifest) if args.shard_size > 0 else 0,
    }
    with open(os.path.join(args.output_folder, "train_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

print(f"[tokenize+chunk] lines={num_lines} tokens_in={num_tokens_in} blocks={num_blocks}")
print(f"[tokenize+chunk] wrote: {out_path}")
