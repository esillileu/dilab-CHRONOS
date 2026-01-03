"""
Model wrapper for Llama SFT (Supervised Fine-Tuning) on MatSciNLP.
Supports:
- Standard Llama model loading
- Stacked LoRA (CPT LoRA frozen + SFT LoRA trainable)
- Flash Attention 2
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================================
# Stacked LoRA Model Creation
# ============================================================================

def load_cpt_metadata(cpt_adapter_path: str) -> Dict[str, Any]:
    """Load CPT metadata from adapter directory."""
    meta_path = os.path.join(cpt_adapter_path, "cpt_meta.json")
    
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    
    # Fallback: try to infer from adapter_config.json
    config_path = os.path.join(cpt_adapter_path, "adapter_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            adapter_config = json.load(f)
            return {
                "base_model": adapter_config.get("base_model_name_or_path", "meta-llama/Llama-3.2-1B"),
                "adapter_type": "cpt_lora",
            }
    
    raise FileNotFoundError(
        f"Neither cpt_meta.json nor adapter_config.json found in {cpt_adapter_path}"
    )


def create_stacked_lora_model(
    base_model_name: str,
    cpt_adapter_path: str,
    sft_lora_config: Dict[str, Any],
    torch_dtype: Optional[torch.dtype] = None,
    use_flash_attention: bool = True,
    device: str = "cuda",
) -> Tuple[nn.Module, List[torch.nn.Parameter]]:
    """
    Create a Stacked LoRA model: CPT LoRA (frozen) + SFT LoRA (trainable).
    
    Args:
        base_model_name: HuggingFace model name (e.g., "meta-llama/Llama-3.2-1B")
        cpt_adapter_path: Path to CPT LoRA adapter directory
        sft_lora_config: Configuration dict for SFT LoRA
            - r: LoRA rank
            - alpha: LoRA alpha
            - dropout: LoRA dropout
            - target_modules: List of module names to apply LoRA
        torch_dtype: Model dtype (default: bf16 if supported, else fp16)
        use_flash_attention: Whether to use Flash Attention 2
        device: Device to load model on
    
    Returns:
        model: PEFT model with stacked LoRA adapters
        trainable_params: List of trainable parameters (SFT LoRA only)
    """
    try:
        from peft import PeftModel, LoraConfig, get_peft_model
    except ImportError:
        raise RuntimeError("peft is required for Stacked LoRA. Install with: pip install peft")
    
    # Determine dtype
    if torch_dtype is None:
        torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    
    # Check Flash Attention availability
    attn_implementation = _get_attn_implementation(use_flash_attention)
    
    print(f"[StackedLoRA] Loading base model: {base_model_name}")
    print(f"[StackedLoRA]   dtype: {torch_dtype}")
    print(f"[StackedLoRA]   attention: {attn_implementation or 'sdpa'}")
    
    # 1. Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        attn_implementation=attn_implementation,
    )
    
    # 2. Load CPT LoRA adapter
    print(f"[StackedLoRA] Loading CPT adapter from: {cpt_adapter_path}")
    model = PeftModel.from_pretrained(
        base_model,
        cpt_adapter_path,
        adapter_name="cpt",
    )
    
    # 3. Freeze CPT LoRA parameters
    cpt_frozen_count = 0
    for name, param in model.named_parameters():
        # Freeze all LoRA parameters from CPT adapter
        if "lora" in name.lower() and "cpt" in name.lower():
            param.requires_grad = False
            cpt_frozen_count += 1
    
    print(f"[StackedLoRA] Frozen {cpt_frozen_count} CPT LoRA parameter tensors")
    
    # 4. Add SFT LoRA adapter
    sft_config = LoraConfig(
        r=sft_lora_config.get("r", 16),
        lora_alpha=sft_lora_config.get("alpha", 32),
        lora_dropout=sft_lora_config.get("dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=sft_lora_config.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
    )
    
    model.add_adapter("sft", sft_config)
    model.set_adapter("sft")
    
    # 5. Ensure only SFT LoRA is trainable
    sft_trainable_count = 0
    for name, param in model.named_parameters():
        if "sft" in name.lower() and "lora" in name.lower():
            param.requires_grad = True
            sft_trainable_count += 1
        elif "lora" in name.lower():
            # Double-check CPT LoRA is frozen
            param.requires_grad = False
    
    print(f"[StackedLoRA] SFT LoRA trainable parameter tensors: {sft_trainable_count}")
    
    # 6. Collect trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)
    
    print(f"[StackedLoRA] Trainable params: {trainable_count:,} / {total_params:,} "
          f"({trainable_count/total_params*100:.2f}%)")
    
    # Move to device
    model = model.to(device)
    model.train()
    
    # Disable cache for training
    model.config.use_cache = False
    
    return model, trainable_params


def _get_attn_implementation(use_flash_attention: bool) -> Optional[str]:
    """Check and return appropriate attention implementation."""
    if not use_flash_attention or not torch.cuda.is_available():
        return None
    
    try:
        import flash_attn
        compute_cap = torch.cuda.get_device_capability(0)
        
        if compute_cap[0] >= 8:  # Ampere+
            print(f"[Model] ✅ Flash Attention 2 ENABLED (GPU: {torch.cuda.get_device_name(0)})")
            return "flash_attention_2"
        else:
            print(f"[Model] ⚠️ Flash Attention requires Ampere+ GPU, using SDPA fallback")
            return None
    except ImportError:
        print(f"[Model] ⚠️ Flash Attention not installed, using SDPA fallback")
        return None
    except Exception as e:
        print(f"[Model] ⚠️ Flash Attention check failed: {e}, using SDPA fallback")
        return None


# ============================================================================
# Model Wrapper Class
# ============================================================================

class LlamaForMatSciSFT(nn.Module):
    """
    Wrapper for Llama models in MatSciNLP SFT.
    
    Supports:
    - Standard model loading (Full fine-tuning)
    - LoRA fine-tuning (single adapter)
    - Stacked LoRA (CPT adapter frozen + SFT adapter trainable)
    """
    
    def __init__(
        self,
        model_path: str,
        vocab_size: Optional[int] = None,
        torch_dtype: Optional[torch.dtype] = None,
        use_flash_attention: bool = True,
        # Stacked LoRA options
        cpt_adapter_path: Optional[str] = None,
        use_lora_sft: bool = False,
        sft_lora_config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the model wrapper.
        
        Args:
            model_path: Path to base model or merged model
            vocab_size: Vocabulary size (for potential resizing)
            torch_dtype: Model dtype
            use_flash_attention: Whether to use Flash Attention 2
            cpt_adapter_path: Path to CPT LoRA adapter (for Stacked LoRA)
            use_lora_sft: Whether to use LoRA for SFT
            sft_lora_config: Configuration for SFT LoRA
        """
        super().__init__()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_peft_model = False
        self.trainable_params = None
        
        # Determine dtype
        if torch_dtype is None:
            torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        
        if cpt_adapter_path is not None:
            # === Stacked LoRA Mode ===
            print("[Model] Initializing Stacked LoRA model...")
            
            # Load CPT metadata to get base model name
            cpt_meta = load_cpt_metadata(cpt_adapter_path)
            base_model_name = cpt_meta.get("base_model", model_path)
            
            print(f"[Model] Base model from CPT: {base_model_name}")
            
            # Default SFT LoRA config
            if sft_lora_config is None:
                sft_lora_config = {
                    "r": 16,
                    "alpha": 32,
                    "dropout": 0.05,
                    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                }
            
            self.model, self.trainable_params = create_stacked_lora_model(
                base_model_name=base_model_name,
                cpt_adapter_path=cpt_adapter_path,
                sft_lora_config=sft_lora_config,
                torch_dtype=torch_dtype,
                use_flash_attention=use_flash_attention,
                device=str(self.device),
            )
            self.is_peft_model = True
            
        elif use_lora_sft:
            # === Single LoRA Mode (no CPT adapter) ===
            print("[Model] Initializing single LoRA model...")
            
            attn_impl = _get_attn_implementation(use_flash_attention)
            
            base_model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                attn_implementation=attn_impl,
            )
            
            # Resize embeddings if needed
            if vocab_size is not None and vocab_size != base_model.config.vocab_size:
                print(f"[Model] Resizing embeddings: {base_model.config.vocab_size} -> {vocab_size}")
                base_model.resize_token_embeddings(vocab_size)
            
            # Apply LoRA
            try:
                from peft import LoraConfig, get_peft_model
            except ImportError:
                raise RuntimeError("peft is required for LoRA. Install with: pip install peft")
            
            if sft_lora_config is None:
                sft_lora_config = {
                    "r": 16,
                    "alpha": 32,
                    "dropout": 0.05,
                    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                }
            
            lora_config = LoraConfig(
                r=sft_lora_config.get("r", 16),
                lora_alpha=sft_lora_config.get("alpha", 32),
                lora_dropout=sft_lora_config.get("dropout", 0.05),
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=sft_lora_config.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            )
            
            self.model = get_peft_model(base_model, lora_config)
            self.model = self.model.to(self.device)
            self.is_peft_model = True
            
            # Collect trainable params
            self.trainable_params = [p for p in self.model.parameters() if p.requires_grad]
            
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_count = sum(p.numel() for p in self.trainable_params)
            print(f"[Model] LoRA trainable params: {trainable_count:,} / {total_params:,} "
                  f"({trainable_count/total_params*100:.2f}%)")
            
        else:
            # === Standard Mode (Full Fine-tuning) ===
            print(f"[Model] Loading standard model from: {model_path}")
            
            attn_impl = _get_attn_implementation(use_flash_attention)
            
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                attn_implementation=attn_impl,
            ).to(self.device)
            
            # Resize embeddings if needed
            if vocab_size is not None and vocab_size != self.model.config.vocab_size:
                print(f"[Model] Resizing embeddings: {self.model.config.vocab_size} -> {vocab_size}")
                self.model.resize_token_embeddings(vocab_size)
        
        # Disable cache for training
        self.model.config.use_cache = False
        
        # Ensure pad_token_id is set
        if getattr(self.model.config, "pad_token_id", None) is None:
            if getattr(self.model.config, "eos_token_id", None) is not None:
                self.model.config.pad_token_id = self.model.config.eos_token_id
    
    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for training."""
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["labels"].to(self.device)
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        
        return outputs.loss, outputs.logits
    
    @torch.no_grad()
    def generate(
        self,
        batch: Dict[str, torch.Tensor],
        max_new_tokens: int = 64
    ) -> torch.Tensor:
        """Generate text for evaluation."""
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        
        pad_id = getattr(self.model.config, "pad_token_id", None)
        eos_id = getattr(self.model.config, "eos_token_id", None)
        
        if pad_id is None and eos_id is not None:
            pad_id = eos_id
        
        return self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
    
    def get_trainable_params(self) -> List[torch.nn.Parameter]:
        """Get list of trainable parameters."""
        if self.trainable_params is not None:
            return self.trainable_params
        return [p for p in self.model.parameters() if p.requires_grad]
    
    def train(self, mode: bool = True):
        """Set training mode."""
        self.model.train(mode)
        return self
    
    def eval(self):
        """Set evaluation mode."""
        self.model.eval()
        return self
    
    def parameters(self):
        """Return model parameters."""
        return self.model.parameters()
    
    def named_parameters(self):
        """Return named parameters."""
        return self.model.named_parameters()
    
    def state_dict(self):
        """Return state dict."""
        return self.model.state_dict()
    
    def load_state_dict(self, state_dict, strict=True):
        """Load state dict."""
        return self.model.load_state_dict(state_dict, strict=strict)


# ============================================================================
# Utility Functions
# ============================================================================

def get_sft_lora_target_modules(target: str = "attn") -> List[str]:
    """
    Get target modules for SFT LoRA based on configuration.
    
    Args:
        target: "attn" for attention only, "attn_mlp" for attention + MLP
    
    Returns:
        List of module names to apply LoRA
    """
    if target == "attn":
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    elif target == "attn_mlp":
        return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    else:
        raise ValueError(f"Unknown LoRA target: {target}. Use 'attn' or 'attn_mlp'")


def print_trainable_parameters(model: nn.Module, verbose: bool = False):
    """Print trainable parameter statistics."""
    trainable_params = 0
    all_params = 0
    
    for name, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            if verbose:
                print(f"  [trainable] {name}: {param.shape}")
    
    print(f"Trainable params: {trainable_params:,} / {all_params:,} "
          f"({100 * trainable_params / all_params:.2f}%)")
