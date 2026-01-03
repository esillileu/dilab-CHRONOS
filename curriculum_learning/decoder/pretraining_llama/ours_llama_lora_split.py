import os
import json
import math
import pickle
import random
import time
from pathlib import Path
from argparse import ArgumentParser
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch.utils.data import IterableDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    set_seed,
    get_linear_schedule_with_warmup,
)


def ensure_dir(dir_path: str) -> str:
    Path(dir_path).mkdir(parents=True, exist_ok=True)
    return dir_path


def _load_pickle(pkl_path: str) -> Dict[str, Any]:
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def _load_json(json_path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(json_path):
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _is_sharded(obj: Any) -> bool:
    return isinstance(obj, dict) and obj.get("format") == "sharded_pkl_v1"


def _set_module_requires_grad(module: Optional[torch.nn.Module], flag: bool) -> None:
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad = flag


def _trainable_param_count(model: torch.nn.Module) -> Tuple[int, int]:
    trainable, total = 0, 0
    for p in model.parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total


def _load_tokenizer(model_name: str, cache_dir: str, hf_token: Optional[str]) -> Any:
    # transformers compatibility: newer uses token=..., older uses use_auth_token=...
    try:
        tok = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            use_fast=True,
            token=hf_token,
        )
    except TypeError:
        tok = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            use_fast=True,
            use_auth_token=hf_token,
        )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def _load_model(
    model_name: str,
    cache_dir: str,
    hf_token: Optional[str],
    torch_dtype: Optional[torch.dtype],
) -> Any:
    # Flash Attention이 사용 가능한지 확인 (패키지 설치 여부 + GPU 호환성)
    use_flash = False
    try:
        import flash_attn
        use_flash = True
        print(">>> [System] Flash Attention 2 is enabled!")
    except ImportError as e:
        print(f">>> [System] Flash Attention 2 failed to load: {e}")
        print(">>> [System] Using default attention.")

    attn_impl = "flash_attention_2" if use_flash else "sdpa"
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            torch_dtype=torch_dtype,
            token=hf_token,
            attn_implementation=attn_impl
        )
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            torch_dtype=torch_dtype,
            use_auth_token=hf_token,
            attn_implementation=attn_impl
        )


def _maybe_resize_embeddings(model: Any, tokenizer: Any) -> Tuple[bool, int, int]:
    old_vs = int(model.get_input_embeddings().weight.shape[0])
    new_vs = int(len(tokenizer))
    if new_vs != old_vs:
        model.resize_token_embeddings(new_vs)
        return True, old_vs, new_vs
    return False, old_vs, new_vs


def count_blocks_for_hop(hop_dir: str, train_pkl_path: str) -> int:
    """Count number of fixed-length blocks for a hop.

    Prefer train_stats.json if present (created by llama_tokenize_chunk.py),
    otherwise count by reading pickle(s).
    """
    stats = _load_json(os.path.join(hop_dir, "train_stats.json"))
    if stats and isinstance(stats.get("num_blocks"), int):
        return int(stats["num_blocks"])

    obj = _load_pickle(train_pkl_path)
    if _is_sharded(obj):
        total = 0
        for shard_rel in obj.get("shards", []):
            shard_path = os.path.join(hop_dir, shard_rel)
            shard_obj = _load_pickle(shard_path)
            total += len(shard_obj.get("input_ids", []))
        return total

    return len(obj.get("input_ids", []))


class HopBlocksIterableDataset(IterableDataset):
    """Streams fixed-length blocks from train_data.pkl.

    Supports both:
    - non-sharded train_data.pkl: {"input_ids": List[List[int]], ...}
    - sharded manifest: {"format":"sharded_pkl_v1","shards":[...], ...}
    """

    def __init__(
        self,
        train_pkl_path: str,
        shuffle: bool = True,
        seed: int = 42,
        expected_seq_len: Optional[int] = None,
    ):
        super().__init__()
        self.train_pkl_path = train_pkl_path
        self.shuffle = shuffle
        self.seed = seed
        self.expected_seq_len = expected_seq_len

    def __iter__(self) -> Iterator[torch.Tensor]:
        hop_dir = os.path.dirname(self.train_pkl_path)
        obj = _load_pickle(self.train_pkl_path)

        rng = random.Random(self.seed)

        if _is_sharded(obj):
            shard_paths = [os.path.join(hop_dir, s) for s in obj.get("shards", [])]
            if self.shuffle:
                rng.shuffle(shard_paths)

            for shard_idx, shard_path in enumerate(shard_paths):
                shard_obj = _load_pickle(shard_path)
                blocks = list(shard_obj.get("input_ids", []))
                if self.shuffle:
                    random.Random(self.seed + 13 + shard_idx).shuffle(blocks)
                for b in blocks:
                    if self.expected_seq_len is not None and len(b) != self.expected_seq_len:
                        raise ValueError(
                            f"Unexpected seq_len in {shard_path}: got {len(b)}, expected {self.expected_seq_len}. "
                            f"(Re-run tokenization with --seq_len {self.expected_seq_len} and --drop_remainder.)"
                        )
                    yield torch.tensor(b, dtype=torch.long)
        else:
            blocks = list(obj.get("input_ids", []))
            if self.shuffle:
                rng.shuffle(blocks)
            for b in blocks:
                if self.expected_seq_len is not None and len(b) != self.expected_seq_len:
                    raise ValueError(
                        f"Unexpected seq_len in {self.train_pkl_path}: got {len(b)}, expected {self.expected_seq_len}. "
                        f"(Re-run tokenization with --seq_len {self.expected_seq_len} and --drop_remainder.)"
                    )
                yield torch.tensor(b, dtype=torch.long)


class CombinedHopDataset(IterableDataset):
    """Combine multiple hop datasets into one, optionally shuffling hop order.
    
    Each hop's blocks are already shuffled internally by HopBlocksIterableDataset.
    This class chains all hops and optionally shuffles the hop order.
    """
    def __init__(
        self, 
        hop_datasets: List[HopBlocksIterableDataset], 
        shuffle_hops: bool = True,
        seed: int = 42
    ):
        super().__init__()
        self.datasets = hop_datasets
        self.shuffle_hops = shuffle_hops
        self.seed = seed
    
    def __iter__(self) -> Iterator[torch.Tensor]:
        datasets = list(self.datasets)
        if self.shuffle_hops:
            rng = random.Random(self.seed)
            rng.shuffle(datasets)
        
        for ds in datasets:
            yield from ds


def collate_fixedlen(batch: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
    input_ids = torch.stack(batch, dim=0)
    # fixed-length blocks with drop_remainder => no padding
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    no_decay_keys = ("bias", "LayerNorm.weight", "layernorm.weight", "norm.weight")
    decay_params, no_decay_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in no_decay_keys):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), eps=1e-6)


def main() -> None:
    parser = ArgumentParser()

    # Backbone
    parser.add_argument("--model_name", default="meta-llama/Llama-3.2-1B", type=str)
    parser.add_argument(
        "--hf_token",
        default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN"),
        type=str,
        help="HuggingFace access token (meta-llama models are often gated).",
    )
    parser.add_argument("--cache_dir", default="./cache", type=str)

    # Training sizes
    parser.add_argument("--seq_len", default=1024, type=int)
    parser.add_argument("--micro_batch_size", default=2, type=int)
    parser.add_argument("--global_batch_size", default=2, type=int)

    # Optim
    parser.add_argument("--lr", default=3e-5, type=float)
    parser.add_argument("--weight_decay", default=1e-2, type=float)
    parser.add_argument("--warmup_ratio", default=0.048, type=float)

    # Curriculum
    parser.add_argument("--data_path", required=True, type=str, help="Root dir that contains {hop}/train_data.pkl")
    parser.add_argument("--curriculum_num", default=3, type=int)
    parser.add_argument("--num_epochs", default=1, type=int)
    
    # Combined mode (NEW)
    parser.add_argument(
        "--combine_all_hops",
        action="store_true",
        help="Combine all hops into one dataset and train with global shuffling (non-curriculum baseline)"
    )
    parser.add_argument(
        "--shuffle_hop_order",
        action="store_true",
        default=True,
        help="When --combine_all_hops is True, shuffle the order of hops each epoch (default: True)"
    )

    # LoRA (optional)
    parser.add_argument("--use_lora", action="store_true", help="Enable LoRA (PEFT) for continual pre-training")
    parser.add_argument("--lora_target", default="attn_mlp", choices=["attn", "attn_mlp"], type=str)
    parser.add_argument("--lora_r", default=16, type=int)
    parser.add_argument("--lora_alpha", default=32, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument(
        "--train_embeddings",
        action="store_true",
        help="(LoRA) Also train token embeddings / lm_head. Auto-enabled if tokenizer vocab differs from model.",
    )

    # Logging / saving
    parser.add_argument("--model_save_path", required=True, type=str)
    parser.add_argument("--log_interval", default=200, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument(
        "--resume_from",
        default=None,
        type=str,
        help="Path to a .pt full state_dict checkpoint (loaded BEFORE applying LoRA).",
    )
    parser.add_argument(
        "--resume_lora_adapter",
        default=None,
        type=str,
        help="Path to a .pt adapter-only checkpoint (loaded AFTER applying LoRA).",
    )
    parser.add_argument(
        "--run_name",
        default="",
        type=str,
        help="Optional run name prefix for TensorBoard comment and checkpoint filenames.",
    )

    # Saving knobs
    parser.add_argument("--save_adapter_only", action="store_true", default=True)
    parser.add_argument("--no_save_adapter_only", action="store_false", dest="save_adapter_only")
    parser.add_argument("--save_merged_final", action="store_true", default=True)
    parser.add_argument("--no_save_merged_final", action="store_false", dest="save_merged_final")
    parser.add_argument("--export_hf_final", action="store_true", default=True)
    parser.add_argument("--no_export_hf_final", action="store_false", dest="export_hf_final")
    
    # Stacked LoRA support: save adapter without merging for downstream SFT
    parser.add_argument(
        "--no_merge_final",
        action="store_true",
        default=False,
        help="Save LoRA adapter without merging into base weights (for Stacked LoRA in SFT)"
    )

    # Precision / memory
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")

    args = parser.parse_args()

    if args.global_batch_size % args.micro_batch_size != 0:
        raise ValueError("global_batch_size must be divisible by micro_batch_size")
    if args.global_batch_size < args.micro_batch_size:
        raise ValueError("global_batch_size must be >= micro_batch_size")

    args.model_save_path = ensure_dir(args.model_save_path)
    if args.cache_dir:
        args.cache_dir = ensure_dir(args.cache_dir)

    set_seed(args.seed)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_tag = args.run_name.strip().replace(" ", "_")

    writer = SummaryWriter(
        comment=(
            f" || LLAMA_seq{args.seq_len} || mb{args.micro_batch_size}_gb{args.global_batch_size}_lr{args.lr} || {run_tag}"
        )
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_autocast = device.type == "cuda" and (args.bf16 or args.fp16)
    autocast_dtype = torch.bfloat16 if args.bf16 else torch.float16
    torch_dtype = autocast_dtype if use_autocast else None

    if (args.model_name.startswith("meta-llama/") or "meta-llama" in args.model_name) and not args.hf_token:
        print("[warn] HF token is not set. meta-llama models are often gated; set HF_TOKEN if you hit 401/403.")

    tokenizer = _load_tokenizer(args.model_name, args.cache_dir, args.hf_token)
    model = _load_model(args.model_name, args.cache_dir, args.hf_token, torch_dtype=torch_dtype)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    resized, old_vs, new_vs = _maybe_resize_embeddings(model, tokenizer)
    if resized:
        print(f"[tokenizer] vocab mismatch: model={old_vs}, tokenizer={new_vs}. resized token embeddings -> {new_vs}.")
        if args.use_lora and not args.train_embeddings:
            print("[tokenizer] Auto-enabling --train_embeddings because embeddings were resized.")
            args.train_embeddings = True

    # Resume full weights BEFORE LoRA
    if args.resume_from:
        sd = torch.load(args.resume_from, map_location="cpu")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[resume] loaded full checkpoint: {args.resume_from}")
        if missing:
            print(f"[resume] missing keys: {len(missing)}")
        if unexpected:
            print(f"[resume] unexpected keys: {len(unexpected)}")

    # Apply LoRA if requested
    save_adapter_state = None
    lora_cfg_dict: Optional[Dict[str, Any]] = None
    if args.use_lora:
        try:
            from peft import LoraConfig, get_peft_model, TaskType, get_peft_model_state_dict
        except Exception as e:
            raise RuntimeError("peft is required for --use_lora. Install with: pip install peft") from e

        if args.lora_target == "attn":
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        else:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_cfg)

        # Optional: also train embeddings / lm_head
        if args.train_embeddings:
            _set_module_requires_grad(model.get_input_embeddings(), True)
            _set_module_requires_grad(model.get_output_embeddings(), True)

        # Resume adapter-only AFTER LoRA
        if args.resume_lora_adapter:
            ad = torch.load(args.resume_lora_adapter, map_location="cpu")
            missing, unexpected = model.load_state_dict(ad, strict=False)
            print(f"[resume] loaded adapter checkpoint: {args.resume_lora_adapter}")
            if missing:
                print(f"[resume] (adapter) missing keys: {len(missing)}")
            if unexpected:
                print(f"[resume] (adapter) unexpected keys: {len(unexpected)}")

        tr, tt = _trainable_param_count(model)
        print(
            f"[lora] enabled: target={args.lora_target} r={args.lora_r} alpha={args.lora_alpha} dropout={args.lora_dropout}"
        )
        print(f"[lora] trainable params: {tr:,} / {tt:,} ({tr/tt*100:.2f}%)")

        save_adapter_state = lambda m: get_peft_model_state_dict(m)
        lora_cfg_dict = {
            "target": args.lora_target,
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": target_modules,
            "train_embeddings": bool(args.train_embeddings),
        }

    model.to(device)
    model.train()

    optimizer = build_optimizer(model, args.lr, args.weight_decay)

    # Total steps: sum over hops (batches) * epochs
    epoch_steps = 0
    for hop in range(args.curriculum_num, 0, -1):
        hop_dir = os.path.join(args.data_path, str(hop))
        train_pkl = os.path.join(hop_dir, "train_data.pkl")
        n_blocks = count_blocks_for_hop(hop_dir, train_pkl)
        epoch_steps += n_blocks // args.global_batch_size

    total_steps = epoch_steps * args.num_epochs
    print(f"total_steps={total_steps} (epoch_steps={epoch_steps}, epochs={args.num_epochs})")

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and args.fp16))
    grad_accum = args.global_batch_size // args.micro_batch_size

    lm_loss_sum = 0.0
    num_logged = 0
    last_log_time = time.time()

    iteration = 0

    def _ckpt_prefix() -> str:
        base = f"ours_llama_seq{args.seq_len}_mb{args.micro_batch_size}_gb{args.global_batch_size}_lr{args.lr}"
        if args.use_lora:
            base += f"_lora{args.lora_target}_r{args.lora_r}_a{args.lora_alpha}"
        
        # Add training mode indicator
        if args.combine_all_hops:
            base += "_combined"
        else:
            base += "_curriculum"
        
        if run_tag:
            base = f"{run_tag}_{base}"
        return base

    pbar = tqdm(total=total_steps, initial=0, desc="Training", ncols=100, dynamic_ncols=True)
    
    # ============ Training Mode Selection ============
    if args.combine_all_hops:
        print("=" * 80)
        print("Training mode: COMBINED (all hops merged, non-curriculum baseline)")
        print(f"  - Total hops: {args.curriculum_num}")
        print(f"  - Shuffle hop order: {args.shuffle_hop_order}")
        print(f"  - Epochs: {args.num_epochs}")
        print("=" * 80)
        
        # ============ Combined Mode Training ============
        for epoch in range(args.num_epochs):
            # Create dataset for all hops
            hop_datasets = []
            for hop in range(args.curriculum_num, 0, -1):
                hop_dir = os.path.join(args.data_path, str(hop))
                train_pkl = os.path.join(hop_dir, "train_data.pkl")
                
                # Each hop gets different seed per epoch
                ds_seed = args.seed + epoch * 1000 + hop
                ds = HopBlocksIterableDataset(
                    train_pkl,
                    shuffle=True,
                    seed=ds_seed,
                    expected_seq_len=args.seq_len
                )
                hop_datasets.append(ds)
            
            # Combine all hops
            combined_seed = args.seed + epoch * 10000
            combined_ds = CombinedHopDataset(
                hop_datasets,
                shuffle_hops=args.shuffle_hop_order,
                seed=combined_seed
            )
            
            # DataLoader
            dataloader = DataLoader(
                combined_ds,
                batch_size=args.global_batch_size,
                drop_last=True,
                collate_fn=collate_fixedlen,
                num_workers=0,
                pin_memory=(device.type == "cuda"),
            )
            
            # Training loop
            for batch in dataloader:
                iteration += 1
                if iteration > total_steps:
                    break
                
                step_input_ids = batch["input_ids"].to(device, non_blocking=True)
                step_attention = batch["attention_mask"].to(device, non_blocking=True)
                
                optimizer.zero_grad(set_to_none=True)
                step_loss_value = 0.0
                
                for j in range(grad_accum):
                    mb = args.micro_batch_size
                    mb_input = step_input_ids[j * mb : (j + 1) * mb]
                    mb_attn = step_attention[j * mb : (j + 1) * mb]
                    
                    if use_autocast:
                        with torch.cuda.amp.autocast(dtype=autocast_dtype):
                            out = model(input_ids=mb_input, attention_mask=mb_attn, labels=mb_input)
                            loss = out.loss / grad_accum
                    else:
                        out = model(input_ids=mb_input, attention_mask=mb_attn, labels=mb_input)
                        loss = out.loss / grad_accum
                    
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    
                    step_loss_value += float(loss.detach().cpu())
                
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                
                lm_loss_sum += step_loss_value
                num_logged += 1
                
                pbar.update(1)
                
                if iteration % args.log_interval == 0:
                    now = time.time()
                    dt = max(1e-6, now - last_log_time)
                    avg_loss = lm_loss_sum / (num_logged + 1e-8)
                    toks = num_logged * args.global_batch_size * args.seq_len
                    writer.add_scalar("Loss/LM_loss", avg_loss, iteration)
                    writer.add_scalar("Loss/LR", optimizer.param_groups[0]["lr"], iteration)
                    writer.add_scalar("Speed/tokens_per_sec", toks / dt, iteration)
                    try:
                        ppl = math.exp(min(20.0, avg_loss))
                        writer.add_scalar("Loss/PPL", ppl, iteration)
                    except OverflowError:
                        pass
                    pbar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "ppl": f"{ppl:.2f}",
                        "lr": f"{optimizer.param_groups[0]['lr']:.2e}"
                    })
                    
                    lm_loss_sum = 0.0
                    num_logged = 0
                    last_log_time = now
            
            # Save checkpoint after each epoch
            prefix = _ckpt_prefix()
            if args.use_lora and args.save_adapter_only:
                file_name = f"{prefix}_step{iteration:06d}_epoch{epoch+1}of{args.num_epochs}_adapter.pt"
                ckpt_path = os.path.join(args.model_save_path, file_name)
                print(f"\nsave adapter checkpoint: {ckpt_path}")
                torch.save(save_adapter_state(model), ckpt_path)  # type: ignore[misc]
                
                meta = {
                    "base_model": args.model_name,
                    "seq_len": args.seq_len,
                    "micro_batch_size": args.micro_batch_size,
                    "global_batch_size": args.global_batch_size,
                    "lr": args.lr,
                    "step": iteration,
                    "epoch": epoch + 1,
                    "num_epochs": args.num_epochs,
                    "mode": "combined",
                    "lora": lora_cfg_dict,
                }
                with open(ckpt_path.replace(".pt", ".json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)
            else:
                file_name = f"{prefix}_step{iteration:06d}_epoch{epoch+1}of{args.num_epochs}.pt"
                ckpt_path = os.path.join(args.model_save_path, file_name)
                print(f"\nsave model checkpoint: {ckpt_path}")
                torch.save(model.state_dict(), ckpt_path)
            
            if iteration >= total_steps:
                break
    
    else:
        # ============ Curriculum Mode Training (Original) ============
        print("=" * 80)
        print("Training mode: CURRICULUM (hop-by-hop, reverse chronological)")
        print(f"  - Total hops: {args.curriculum_num}")
        print(f"  - Epochs: {args.num_epochs}")
        print("=" * 80)
        
        while iteration < total_steps:
            for hop in range(args.curriculum_num, 0, -1):
                hop_dir = os.path.join(args.data_path, str(hop))
                train_pkl = os.path.join(hop_dir, "train_data.pkl")
                
                ds_seed = args.seed + (iteration // max(epoch_steps, 1)) * 1000 + hop
                dataset = HopBlocksIterableDataset(
                    train_pkl,
                    shuffle=True,
                    seed=ds_seed,
                    expected_seq_len=args.seq_len
                )
                dataloader = DataLoader(
                    dataset,
                    batch_size=args.global_batch_size,
                    drop_last=True,
                    collate_fn=collate_fixedlen,
                    num_workers=0,
                    pin_memory=(device.type == "cuda"),
                )
                
                for batch in dataloader:
                    iteration += 1
                    if iteration > total_steps:
                        break
                    
                    step_input_ids = batch["input_ids"].to(device, non_blocking=True)
                    step_attention = batch["attention_mask"].to(device, non_blocking=True)
                    
                    optimizer.zero_grad(set_to_none=True)
                    step_loss_value = 0.0
                    
                    for j in range(grad_accum):
                        mb = args.micro_batch_size
                        mb_input = step_input_ids[j * mb : (j + 1) * mb]
                        mb_attn = step_attention[j * mb : (j + 1) * mb]
                        
                        if use_autocast:
                            with torch.cuda.amp.autocast(dtype=autocast_dtype):
                                out = model(input_ids=mb_input, attention_mask=mb_attn, labels=mb_input)
                                loss = out.loss / grad_accum
                        else:
                            out = model(input_ids=mb_input, attention_mask=mb_attn, labels=mb_input)
                            loss = out.loss / grad_accum
                        
                        if scaler.is_enabled():
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()
                        
                        step_loss_value += float(loss.detach().cpu())
                    
                    if scaler.is_enabled():
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    scheduler.step()
                    
                    lm_loss_sum += step_loss_value
                    num_logged += 1
                    
                    pbar.update(1)
                    
                    if iteration % args.log_interval == 0:
                        now = time.time()
                        dt = max(1e-6, now - last_log_time)
                        avg_loss = lm_loss_sum / (num_logged + 1e-8)
                        toks = num_logged * args.global_batch_size * args.seq_len
                        writer.add_scalar("Loss/LM_loss", avg_loss, iteration)
                        writer.add_scalar("Loss/LR", optimizer.param_groups[0]["lr"], iteration)
                        writer.add_scalar("Speed/tokens_per_sec", toks / dt, iteration)
                        writer.add_scalar("Training/current_hop", hop, iteration)
                        try:
                            ppl = math.exp(min(20.0, avg_loss))
                            writer.add_scalar("Loss/PPL", ppl, iteration)
                        except OverflowError:
                            pass
                        pbar.set_postfix({
                            "hop": f"{hop}/{args.curriculum_num}",
                            "loss": f"{avg_loss:.4f}",
                            "ppl": f"{ppl:.2f}",
                            "lr": f"{optimizer.param_groups[0]['lr']:.2e}"
                        })
                        
                        lm_loss_sum = 0.0
                        num_logged = 0
                        last_log_time = now
                
                # Save after finishing this hop
                prefix = _ckpt_prefix()
                if args.use_lora and args.save_adapter_only:
                    file_name = f"{prefix}_step{iteration:06d}_hop{hop}of{args.curriculum_num}_adapter.pt"
                    ckpt_path = os.path.join(args.model_save_path, file_name)
                    print(f"\nsave adapter checkpoint: {ckpt_path}")
                    torch.save(save_adapter_state(model), ckpt_path)  # type: ignore[misc]
                    
                    meta = {
                        "base_model": args.model_name,
                        "seq_len": args.seq_len,
                        "micro_batch_size": args.micro_batch_size,
                        "global_batch_size": args.global_batch_size,
                        "lr": args.lr,
                        "step": iteration,
                        "hop": hop,
                        "curriculum_num": args.curriculum_num,
                        "mode": "curriculum",
                        "lora": lora_cfg_dict,
                    }
                    with open(ckpt_path.replace(".pt", ".json"), "w", encoding="utf-8") as f:
                        json.dump(meta, f, ensure_ascii=False, indent=2)
                else:
                    file_name = f"{prefix}_step{iteration:06d}_hop{hop}of{args.curriculum_num}.pt"
                    ckpt_path = os.path.join(args.model_save_path, file_name)
                    print(f"\nsave model checkpoint: {ckpt_path}")
                    torch.save(model.state_dict(), ckpt_path)
                
                if iteration >= total_steps:
                    break
            
            if iteration >= total_steps:
                break
    
    pbar.close()
    
    # Final save/export
    final_dir = os.path.join(args.model_save_path, "final_model")
    ensure_dir(final_dir)
    
    if args.use_lora:
        if args.no_merge_final:
            # === Stacked LoRA mode: Save adapter separately (no merge) ===
            print("[final] Saving LoRA adapter WITHOUT merging (for Stacked LoRA in SFT)...")
            
            # Save PEFT adapter (creates adapter_config.json, adapter_model.safetensors, etc.)
            model.save_pretrained(final_dir, safe_serialization=False)
            tokenizer.save_pretrained(final_dir)
            
            # Save metadata for downstream SFT
            cpt_meta = {
                "base_model": args.model_name,
                "adapter_type": "cpt_lora",
                "lora_config": lora_cfg_dict,
                "seq_len": args.seq_len,
                "training_mode": "combined" if args.combine_all_hops else "curriculum",
                "curriculum_num": args.curriculum_num,
                "num_epochs": args.num_epochs,
                "total_steps": total_steps,
            }
            meta_path = os.path.join(final_dir, "cpt_meta.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(cpt_meta, f, ensure_ascii=False, indent=2)
            print(f"[final] Saved adapter to: {final_dir}")
            print(f"[final] Metadata saved to: {meta_path}")
            
        elif args.save_merged_final:
            # === Merge mode: Merge adapter into base weights ===
            print("[final] merging LoRA adapters into base model...")
            model_cpu = model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                merged = model_cpu.merge_and_unload()  # type: ignore[attr-defined]
            except Exception as e:
                raise RuntimeError("Failed to merge LoRA adapters. Ensure peft is installed and model is a PeftModel.") from e
            
            merged_pt = os.path.join(args.model_save_path, f"{_ckpt_prefix()}_merged_final.pt")
            print(f"[final] save merged full state_dict: {merged_pt}")
            torch.save(merged.state_dict(), merged_pt)
            
            if args.export_hf_final:
                print(f"[final] export HF folder (merged) -> {final_dir}")
                merged.save_pretrained(final_dir, safe_serialization=False)
                tokenizer.save_pretrained(final_dir)
        else:
            if args.export_hf_final:
                print(f"[final] export HF folder (adapter) -> {final_dir}")
                model.save_pretrained(final_dir, safe_serialization=False)
                tokenizer.save_pretrained(final_dir)
    else:
        # No LoRA case
        if args.export_hf_final:
            print(f"[final] export HF folder -> {final_dir}")
            model.save_pretrained(final_dir, safe_serialization=False)
            tokenizer.save_pretrained(final_dir)
    
    writer.close()


if __name__ == "__main__":
    main()
