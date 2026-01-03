"""
Main script for Llama SFT (Supervised Fine-Tuning) on MatSciNLP.

Features:
- Stacked LoRA support (CPT LoRA frozen + SFT LoRA trainable)
- Fixed train/test split with test_size parameter
- Full fine-tuning or LoRA fine-tuning options

Usage Examples:
    # Full fine-tuning (baseline)
    python main_llama_sft.py --load_weight meta-llama/Llama-3.2-1B --train_size 0.2

    # Stacked LoRA (recommended for CHRONOS)
    python main_llama_sft.py \
        --load_weight meta-llama/Llama-3.2-1B \
        --cpt_adapter_path ./outputs/cpt_lora/final_model \
        --use_lora_sft \
        --train_size 0.2 --test_size 0.2

    # Single LoRA (no CPT adapter)
    python main_llama_sft.py \
        --load_weight meta-llama/Llama-3.2-1B \
        --use_lora_sft \
        --train_size 0.2
"""

import argparse
import logging
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer
from tensorboardX import SummaryWriter

# Local imports
from model_llama_lora import (
    LlamaForMatSciSFT,
    get_sft_lora_target_modules,
    print_trainable_parameters,
)
from utils_llama_lora import (
    build_dataloader_llama,
    LlamaDataset,
    DEFAULT_DIR_PATH,
)


# ============================================================================
# Output Path Utilities (기존 main_llama_g.py 방식 유지)
# ============================================================================

def get_log_txt_path(load_weight: str, cpt_adapter_path: str = None, default: str = "temp_sy_llama.txt") -> Path:
    """
    기존 방식 유지: 모델 경로 기반으로 결과 파일 경로 결정
    
    - Base 모델 (meta-llama/...): ./temp_sy_llama.txt
    - CPT 모델: 모델 폴더 내 {폴더명}.txt
    - Stacked LoRA: CPT adapter 폴더 내 {폴더명}_sft.txt
    """
    # Stacked LoRA 모드: CPT adapter 경로 기준
    if cpt_adapter_path:
        p = Path(cpt_adapter_path).expanduser()
        if p.name == "final_model":
            folder = p.parent
        else:
            folder = p
        return folder / f"{folder.name}_sft.txt"
    
    # Base 모델 (HuggingFace 경로)
    if not load_weight or load_weight.startswith("meta-llama/") or "/" not in load_weight:
        return Path(default)
    
    # 로컬 CPT 모델
    p = Path(load_weight).expanduser()
    if p.name == "final_model":
        folder = p.parent
    else:
        folder = p
    return folder / f"{folder.name}.txt"


# ============================================================================
# Optional Dependencies
# ============================================================================

try:
    import Levenshtein
    def _lev_distance(a: str, b: str) -> int:
        return Levenshtein.distance(a, b)
except ImportError:
    def _lev_distance(a: str, b: str) -> int:
        """Simple DP Levenshtein distance."""
        n, m = len(a), len(b)
        if n == 0:
            return m
        if m == 0:
            return n
        prev = list(range(m + 1))
        for i, ca in enumerate(a, 1):
            cur = [i] + [0] * m
            for j, cb in enumerate(b, 1):
                cost = 0 if ca == cb else 1
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            prev = cur
        return prev[m]

try:
    from sklearn.metrics import f1_score
except ImportError:
    f1_score = None
    print("[Warning] sklearn not available, f1_score will not work")


# ============================================================================
# Logger Setup
# ============================================================================

def setup_logger(name: str, log_dir: str = "./log_dir", level=logging.INFO) -> logging.Logger:
    """Setup logger with console and file output."""
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    log_file = os.path.join(log_dir, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


# ============================================================================
# Evaluation Utilities
# ============================================================================

def most_similar_answer(a: str, answer_set: List[str]) -> str:
    """Find most similar answer from the answer set using Levenshtein distance."""
    a = a.strip().replace(' ', '')
    if a in answer_set:
        return a
    dis = [_lev_distance(a, x) for x in answer_set]
    idx = np.argmin(dis)
    return answer_set[idx]


def decoding(true: List[str], pred: List[str], qtype: List[int], res_dict: Dict) -> tuple:
    """Decode predictions and ground truth for metric computation."""
    y_true = defaultdict(list)
    y_pred = defaultdict(list)
    
    for x, y, t in zip(true, pred, qtype):
        x = x.lower()
        y = y.lower()
        t = int(t)
        
        if t == 0:  # NER
            answer_map = res_dict['t_type_dict']
            answer_set = res_dict['t_type_set']
            y_true['ner'].append(answer_map[x.strip().replace(' ', '')])
            y_pred['ner'].append(answer_map[most_similar_answer(y, answer_set)])
        
        elif t == 1:  # Paragraph Classification
            answer_map = res_dict['pc_type_dict']
            answer_set = res_dict['pc_type_set']
            y_true['pc'].append(answer_map[x.strip().replace(' ', '')])
            y_pred['pc'].append(answer_map[most_similar_answer(y, answer_set)])
        
        elif t == 2:  # Relation Classification
            answer_map = res_dict['r_type_dict']
            answer_set = res_dict['r_type_set']
            y_true['re'].append(answer_map[x.strip().replace(' ', '')])
            y_pred['re'].append(answer_map[most_similar_answer(y, answer_set)])
        
        elif t == 3:  # Event Extraction
            x = x.strip().replace(' ', '')
            y = y.strip().replace(' ', '')
            
            if len(x) == 0 and len(y) == 0:
                y_pred['arg'].append(1)
            elif len(x) == 0:
                y_pred['arg'].append(0)
            elif len(y) == 0:
                answer_map = res_dict['e_role_dict']
                answer_set = res_dict['e_role_set']
                tmp_x = x.split(',')
                for a in tmp_x:
                    true_role = a.split(':')[1]
                    y_pred['arg'].append(0)
                    y_true['ee'].append(answer_map[true_role.strip().replace(' ', '')])
                    y_pred['ee'].append(answer_map[most_similar_answer(' ', answer_set)])
            else:
                tmp_x = x.split(',')
                tmp_y = y.split(',')
                answer_map = res_dict['e_role_dict']
                answer_set = res_dict['e_role_set']
                
                if len(tmp_x) == len(tmp_y):
                    pass
                elif len(tmp_x) < len(tmp_y):
                    tmp_y = tmp_y[:len(tmp_x)]
                else:
                    tmp_y = tmp_y + [':'] * (len(tmp_x) - len(tmp_y))
                
                for a, b in zip(tmp_x, tmp_y):
                    try:
                        true_arg, true_role = a.split(':')
                        pred_arg, pred_role = b.split(':')
                        y_pred['arg'].append(1 if true_arg == pred_arg else 0)
                        y_true['ee'].append(answer_map[true_role.strip().replace(' ', '')])
                        y_pred['ee'].append(answer_map[most_similar_answer(pred_role, answer_set)])
                    except:
                        true_arg, true_role = a.split(':')
                        y_pred['arg'].append(0)
                        y_true['ee'].append(answer_map[true_role.strip().replace(' ', '')])
                        y_pred['ee'].append(answer_map[most_similar_answer(' ', answer_set)])
        
        elif t == 4:  # Synthesis Action Retrieval
            answer_map = res_dict['sar_dict']
            answer_set = res_dict['sar_set']
            y_true['sar'].append(answer_map[x.strip().replace(' ', '')])
            y_pred['sar'].append(answer_map[most_similar_answer(y, answer_set)])
        
        elif t == 5:  # Sentence Classification
            answer_map = res_dict['sc_type_dict']
            answer_set = res_dict['sc_type_set']
            y_true['sc'].append(answer_map[x.strip().replace(' ', '')])
            y_pred['sc'].append(answer_map[most_similar_answer(y, answer_set)])
        
        elif t == 6:  # Slot Filling
            answer_map = res_dict['sf_type_dict']
            answer_set = res_dict['sf_type_set']
            y_true['sf'].append(answer_map[x.strip().replace(' ', '')])
            y_pred['sf'].append(answer_map[most_similar_answer(y, answer_set)])
    
    return y_true, y_pred


def compute_metrics(labels: List[int], preds: List[int]) -> tuple:
    """Compute micro and macro F1 scores."""
    if len(labels) == 0:
        return 0.0, 0.0
    micro_f1 = f1_score(labels, preds, average='micro')
    macro_f1 = f1_score(labels, preds, average='macro')
    return micro_f1, macro_f1


# ============================================================================
# Training and Evaluation Functions
# ============================================================================

def train_epoch(
    model: LlamaForMatSciSFT,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    writer: SummaryWriter,
    logger: logging.Logger,
    log_interval: int = 50,
    grad_accum: int = 1,
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    cur_loss = 0.0
    start_time = time.time()
    
    optimizer.zero_grad(set_to_none=True)
    
    for step, batch in enumerate(tqdm(dataloader, desc=f"Train Epoch {epoch}")):
        loss, _ = model(batch)
        
        # Gradient accumulation
        loss_scaled = loss / max(1, grad_accum)
        loss_scaled.backward()
        
        if (step + 1) % max(1, grad_accum) == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        
        total_loss += loss.item()
        cur_loss += loss.item()
        
        global_step = (epoch - 1) * len(dataloader) + step
        writer.add_scalar("Loss/train", loss.item(), global_step)
        
        if step % log_interval == 0 and step > 0:
            avg_loss = cur_loss / log_interval
            ppl = np.exp(min(avg_loss, 20))  # Overflow prevention
            elapsed = time.time() - start_time
            logger.info(f'train | epoch={epoch} batch={step} loss={avg_loss:.4f} ppl={ppl:.2f} time={elapsed:.2f}s')
            cur_loss = 0.0
            start_time = time.time()
    
    # Handle remaining gradients
    if len(dataloader) % max(1, grad_accum) != 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    
    return total_loss / len(dataloader)


# def evaluate(
#     model: LlamaForMatSciSFT,
#     dataloader: DataLoader,
#     res_dict: Dict,
#     tokenizer: Any,
#     logger: logging.Logger,
#     args: argparse.Namespace,
#     log_path: Optional[str] = None,
# ) -> Dict[str, tuple]:
#     """Evaluate model on test set."""
#     model.eval()
#     logger.info("Starting Evaluation (Generation)...")
    
#     if log_path is None:
#         log_path = "./eval_results.txt"
    
#     y_true = defaultdict(list)
#     y_pred = defaultdict(list)
    
#     with torch.no_grad():
#         for batch in tqdm(dataloader, desc="Eval"):
#             # Generate
#             generated_ids = model.generate(batch, max_new_tokens=args.max_new_tokens)
#             decoded_outputs = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            
#             # Parse answers
#             pred_texts = []
#             for text in decoded_outputs:
#                 if "### Response:" in text:
#                     ans = text.split("### Response:")[-1].strip()
#                 else:
#                     ans = text.strip()
#                 pred_texts.append(ans)
            
#             real_ans = batch['raw_ans']
#             qtype = batch['qtype'].numpy().tolist()
            
#             # Decode for metrics
#             decode_true, decode_pred = decoding(real_ans, pred_texts, qtype, res_dict)
            
#             for key in decode_true:
#                 y_true[key] += decode_true[key]
#             for key in decode_pred:
#                 y_pred[key] += decode_pred[key]
    
#     # Compute and log metrics
#     results = {}
#     with open(log_path, "a", encoding="utf-8") as f:
#         f.write(f"\nEvaluation at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
#         f.write(f"Args: {args}\n")
        
#         for key in y_true:
#             micro, macro = compute_metrics(y_true[key], y_pred[key])
#             results[key] = (micro, macro)
#             log_str = f'task={key} micro-f1={micro:.4f} macro-f1={macro:.4f}'
#             logger.info(log_str)
#             f.write(log_str + "\n")
    
#     return results

def evaluate(
    model: LlamaForMatSciSFT,
    dataloader: DataLoader,
    res_dict: Dict,
    tokenizer: Any,
    logger: logging.Logger,
    args: argparse.Namespace,
    log_path: Optional[str] = None,
) -> Dict[str, tuple]:
    """Evaluate model on test set."""
    model.eval()
    logger.info("Starting Evaluation (Generation)...")
    
    if log_path is None:
        log_path = "./eval_results.txt"
    
    y_true = defaultdict(list)
    y_pred = defaultdict(list)
    
    start_time = time.time()
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Eval"):
            # Generate
            generated_ids = model.generate(batch, max_new_tokens=args.max_new_tokens)
            decoded_outputs = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            
            # Parse answers
            pred_texts = []
            for text in decoded_outputs:
                if "### Response:" in text:
                    ans = text.split("### Response:")[-1].strip()
                else:
                    ans = text.strip()
                pred_texts.append(ans)
            
            real_ans = batch['raw_ans']
            qtype = batch['qtype'].numpy().tolist()
            
            # Decode for metrics
            decode_true, decode_pred = decoding(real_ans, pred_texts, qtype, res_dict)
            
            for key in decode_true:
                y_true[key] += decode_true[key]
            for key in decode_pred:
                y_pred[key] += decode_pred[key]
    
    elapsed_time = time.time() - start_time
    
    # Compute metrics
    task_scores = {}
    for key in y_true:
        micro, macro = compute_metrics(y_true[key], y_pred[key])
        task_scores[key] = (micro, macro)
        logger.info(f'task = {key} micro-f1 = {micro:.4f} macro-f1 = {macro:.4f}')
    
    # Build settings string for report
    current_time = time.strftime("%Y-%m-%d %H:%M:%S")
    separator = "=" * 80
    
    # Determine model mode for settings
    if args.cpt_adapter_path:
        mode = "StackedLoRA"
        model_info = args.cpt_adapter_path
    elif args.use_lora_sft:
        mode = "LoRA_SFT"
        model_info = args.load_weight
    else:
        mode = "FullFT"
        model_info = args.load_weight
    
    # LoRA settings string
    if args.use_lora_sft or args.cpt_adapter_path:
        lora_info = f", SFT_LoRA(r={args.sft_lora_r}, α={args.sft_lora_alpha}, target={args.sft_lora_target})"
    else:
        lora_info = ""
    
    # Write to file
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n{separator}\n")
        f.write(f"[EVALUATION REPORT] Date: {current_time}\n")
        f.write(f"Model       : {model_info}\n")
        f.write(f"Settings    : Mode={mode}, Epoch={args.epoch}, Batch={args.batch_size}, LR={args.lr}, "
                f"Train={args.train_size}, Test={args.test_size or 'remaining'}{lora_info}\n")
        f.write(f"{'-' * 80}\n")
        
        # Per-task results
        for key in task_scores:
            micro, macro = task_scores[key]
            f.write(f"Task: {key:<15} | Micro-F1: {micro:.4f} | Macro-F1: {macro:.4f}\n")
        
        # Excel format output
        ORDER = ["ner", "re", "ee", "pc", "sar", "sc", "sf"]
        
        micro_vals = []
        macro_vals = []
        
        for task in ORDER:
            if task in task_scores:
                mi, ma = task_scores[task]
                micro_vals.append(mi)
                macro_vals.append(ma)
            else:
                micro_vals.append(0.0)
                macro_vals.append(0.0)
        
        # Overall average
        if len(micro_vals) > 0:
            overall_micro = sum(micro_vals) / len(micro_vals)
            overall_macro = sum(macro_vals) / len(macro_vals)
        else:
            overall_micro = 0.0
            overall_macro = 0.0
        
        fmt = lambda x: f"{x:.3f}"
        
        micro_row = [fmt(v) for v in micro_vals + [overall_micro]]
        macro_row = [fmt(v) for v in macro_vals + [overall_macro]]
        
        f.write(f"\n[Excel Format Data (Tab-separated)]\n")
        f.write("\t".join(micro_row) + "\n")
        f.write("\t".join(macro_row) + "\n")
        f.write(f"{separator}\n\n")
    
    # Console output
    logger.info(f"Evaluation completed in {elapsed_time:.2f}s")
    print("\n" + "=" * 20 + " [Excel Format Output] " + "=" * 20)
    print("\t".join(micro_row))
    print("\t".join(macro_row))
    print("=" * 63 + "\n")
    
    return task_scores

# ============================================================================
# Argument Parser
# ============================================================================

def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Llama SFT for MatSciNLP with Stacked LoRA support")
    
    # Model paths
    parser.add_argument('--load_weight', type=str, required=True,
                        help="Path to base model or merged model")
    parser.add_argument('--cpt_adapter_path', type=str, default=None,
                        help="Path to CPT LoRA adapter (enables Stacked LoRA)")
    
    # LoRA configuration
    parser.add_argument('--use_lora_sft', action='store_true',
                        help='Use LoRA for SFT (recommended with CPT adapter)')
    parser.add_argument('--sft_lora_target', type=str, default='attn',
                        choices=['attn', 'attn_mlp'],
                        help='SFT LoRA target modules: attn (default) or attn_mlp')
    parser.add_argument('--sft_lora_r', type=int, default=16,
                        help='SFT LoRA rank')
    parser.add_argument('--sft_lora_alpha', type=int, default=32,
                        help='SFT LoRA alpha')
    parser.add_argument('--sft_lora_dropout', type=float, default=0.05,
                        help='SFT LoRA dropout')
    
    # Training hyperparameters
    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--eval_batch_size', type=int, default=None,
                        help='Batch size for evaluation (default: same as train)')
    parser.add_argument('--epoch', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--log_interval', type=int, default=50)
    parser.add_argument('--grad_accum', type=int, default=1,
                        help='Gradient accumulation steps')
    
    # Data configuration
    parser.add_argument('--train_size', type=float, default=0.01,
                        help='Training data ratio')
    parser.add_argument('--test_size', type=float, default=None,
                        help='Fixed test set ratio (e.g., 0.2). If None, use remaining data.')
    parser.add_argument('--setting', type=str, default='low_resource',
                        choices=['low_resource', 'ood'])
    parser.add_argument('--explanation_type', type=str, default='schema')
    parser.add_argument('--even_split', action='store_true')
    
    # Generation / Evaluation
    parser.add_argument('--max_new_tokens', type=int, default=64,
                        help='Max tokens to generate for the answer')
    parser.add_argument('--eval_each_epoch', action='store_true',
                        help='Run evaluation after every epoch')
    
    # System
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gradient_checkpointing', action='store_true',
                        help='Enable gradient checkpointing to save GPU memory')
    parser.add_argument('--use_flash_attention', action='store_true', default=True)
    parser.add_argument('--no_flash_attention', dest='use_flash_attention', action='store_false')
    
    # Output (optional override - 기본값은 기존처럼 모델 경로 기반)
    parser.add_argument('--run_name', type=str, default='',
                        help='Name for this run (used in logging)')
    
    return parser.parse_args()


# ============================================================================
# Main
# ============================================================================

def main():
    args = get_args()
    
    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Setup directories
    os.makedirs('./log_dir', exist_ok=True)
    
    # Setup logger
    logger = setup_logger('MatSciNLP_SFT', './log_dir')
    logger.info(f"Args: {args}")
    
    # Determine run name
    if args.run_name:
        run_name = args.run_name
    elif args.cpt_adapter_path:
        run_name = "stacked_lora"
    elif args.use_lora_sft:
        run_name = "lora_sft"
    else:
        run_name = "full_ft"
    
    # Setup tokenizers
    tokenizer_path = args.load_weight
    if args.cpt_adapter_path:
        # Try to get tokenizer from CPT adapter path first
        if os.path.exists(os.path.join(args.cpt_adapter_path, "tokenizer.json")):
            tokenizer_path = args.cpt_adapter_path
    
    logger.info(f"Loading tokenizer from: {tokenizer_path}")
    
    tokenizer_train = AutoTokenizer.from_pretrained(tokenizer_path)
    tokenizer_train.pad_token = tokenizer_train.eos_token
    tokenizer_train.padding_side = "right"
    tokenizer_train.truncation_side = "right"
    
    tokenizer_eval = AutoTokenizer.from_pretrained(tokenizer_path)
    tokenizer_eval.pad_token = tokenizer_eval.eos_token
    tokenizer_eval.padding_side = "left"  # For stable generation
    tokenizer_eval.truncation_side = "right"
    
    # Build dataloaders (DATA_DIR은 utils_llama_sft.py에 하드코딩됨 - 기존 방식 유지)
    logger.info("Building dataloaders...")
    train_loader, test_loader, res_dict = build_dataloader_llama(
        args,
        tokenizer_train,
        tokenizer_eval,
        test_size=args.test_size,
    )
    
    # Adjust eval batch size if specified
    eval_batch = args.eval_batch_size or args.batch_size
    if eval_batch != args.batch_size:
        test_data = test_loader.dataset.data
        test_loader = DataLoader(
            LlamaDataset(test_data),
            batch_size=eval_batch,
            shuffle=False
        )
        logger.info(f"Eval batch size adjusted to: {eval_batch}")
    
    # Build SFT LoRA config
    sft_lora_config = None
    if args.use_lora_sft or args.cpt_adapter_path:
        sft_lora_config = {
            "r": args.sft_lora_r,
            "alpha": args.sft_lora_alpha,
            "dropout": args.sft_lora_dropout,
            "target_modules": get_sft_lora_target_modules(args.sft_lora_target),
        }
        logger.info(f"SFT LoRA config: {sft_lora_config}")
    
    # Initialize model
    logger.info("Initializing model...")
    model = LlamaForMatSciSFT(
        model_path=args.load_weight,
        vocab_size=len(tokenizer_train),
        use_flash_attention=args.use_flash_attention,
        cpt_adapter_path=args.cpt_adapter_path,
        use_lora_sft=args.use_lora_sft,
        sft_lora_config=sft_lora_config,
    )
    
    # Print parameter info
    print_trainable_parameters(model.model)
    
    # Setup config
    if getattr(model.model.config, "pad_token_id", None) is None:
        model.model.config.pad_token_id = tokenizer_eval.pad_token_id
    if getattr(model.model.config, "eos_token_id", None) is None:
        model.model.config.eos_token_id = tokenizer_eval.eos_token_id
    
    # # Gradient checkpointing
    # if args.gradient_checkpointing:
    #     if hasattr(model.model, "gradient_checkpointing_enable"):
    #         model.model.gradient_checkpointing_enable()
    #         model.model.config.use_cache = False
    #         logger.info("Gradient checkpointing enabled")

    # Gradient checkpointing
    if args.gradient_checkpointing:
        if hasattr(model.model, "gradient_checkpointing_enable"):
            model.model.gradient_checkpointing_enable()
            model.model.config.use_cache = False
            
            # [Fix] LoRA + Gradient Checkpointing 사용 시 입력에 requires_grad=True 강제 설정 필요
            if hasattr(model.model, "enable_input_require_grads"):
                model.model.enable_input_require_grads()
            else:
                def make_inputs_require_grad(module, input, output):
                    output.requires_grad_(True)
                model.model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
                
            logger.info("Gradient checkpointing enabled (with enable_input_require_grads)")
    
    # Setup optimizer
    trainable_params = model.get_trainable_params()
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr)
    logger.info(f"Optimizer initialized with {len(trainable_params)} parameter groups")
    
    # Setup tensorboard (./runs/ 디렉토리에 저장)
    writer = SummaryWriter(
        log_dir=f"./runs/{run_name}_{args.setting}_{args.train_size}_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    
    # 결과 저장 경로 설정 (기존 방식: 모델 경로 기반)
    log_path = get_log_txt_path(args.load_weight, args.cpt_adapter_path)
    logger.info(f"Results will be saved to: {log_path}")
    
    # Training loop
    logger.info("=" * 60)
    logger.info("Starting Training")
    logger.info(f"  Mode: {run_name}")
    logger.info(f"  Epochs: {args.epoch}")
    logger.info(f"  Train size: {args.train_size}")
    logger.info(f"  Test size: {args.test_size}")
    logger.info(f"  Batch size: {args.batch_size}")
    logger.info(f"  Learning rate: {args.lr}")
    logger.info("=" * 60)
    
    for epoch in range(1, args.epoch + 1):
        avg_loss = train_epoch(
            model, train_loader, optimizer, epoch,
            writer, logger, args.log_interval, args.grad_accum
        )
        logger.info(f"Epoch {epoch} completed. Average loss: {avg_loss:.4f}")
        
        if args.eval_each_epoch:
            logger.info(f"Running evaluation for epoch {epoch}...")
            evaluate(model, test_loader, res_dict, tokenizer_eval, logger, args, log_path)
    
    # Final evaluation
    if not args.eval_each_epoch:
        logger.info("Running final evaluation...")
        results = evaluate(model, test_loader, res_dict, tokenizer_eval, logger, args, log_path)
    
    # Cleanup
    writer.close()
    logger.info("Training completed!")


if __name__ == "__main__":
    main()
