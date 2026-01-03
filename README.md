# CHRONOS: Chronology-Grounded Continued Pre-training

Official implementation of **CHRONOS: Chronology-Grounded Continued Pre-training for Language Model Adaptation to Materials Science** (Submitted to ACL 2026).

## 📖 Abstract
**CHRONOS** adapts Large Language Models (LLMs) to the materials science domain by explicitly considering the cumulative nature of scientific knowledge. We propose:
1.  **Chronological Data Construction:** Tracing citation networks to build a time-aware corpus.
2.  **Curriculum Learning Scheme:** Progressively training models from foundational knowledge (past) to recent discoveries (present).

## 📂 Repository Structure
```text
├── data_constructor/               # Data collection & Preprocessing
│   ├── chronological_data_constructor/  # Citation-based hop collection
│   └── random_constructor/              # Baseline random collection
│
├── curriculum_learning/            # Main Training & Model Code
│   ├── encoder/                    # Encoder Models (SciBERT)
│   │   ├── cls/, ner/, matscinlp/  # Downstream tasks
│   │   └── pretraining/            # Masked Language Modeling (MLM)
│   │
│   └── decoder/                    # Decoder Models (Llama-3.2-1B)
│       ├── MaScQA/                 # QA Task Evaluation
│       ├── matscinlp_llama/        # MatSciNLP Evaluation
│       └── pretraining_llama/      # Causal Language Modeling (CLM)
│
├── scripts/                        # Execution Shell Scripts
│   ├── run_encoder_*.sh            # Scripts for Encoder experiments
│   └── run_decoder_*.sh            # Scripts for Decoder experiments
│
└── requirements.txt                # Python Dependencies

```

## 🛠️ Installation

```bash
# Clone the repository
git clone [https://github.com/silky37/CHRONOS.git](https://github.com/silky37/CHRONOS.git)
cd CHRONOS

# Install dependencies
pip install -r requirements.txt

```

## 🚀 Usage

### 1. Data Construction

Construct the chronological dataset using citation networks.

```bash
python data_constructor/chronological_data_constructor/abstract_collector.py

```

### 2. Encoder Experiments (SciBERT)

```bash
# Pre-training
bash scripts/run_encoder_pretrain.sh

# Downstream Evaluation (NER, Classification)
bash scripts/run_encoder_matscinlp.sh

```

### 3. Decoder Experiments (Llama-3.2-1B)

```bash
# Continued Pre-training (CPT) with LoRA
bash scripts/run_decoder_pretrain.sh

# Evaluation on MaScQA & MatSciNLP
bash scripts/run_decoder_mascqa.sh
bash scripts/run_decoder_matscinlp.sh

```

## 📜 Citation

If you use this code or dataset, please cite our paper:

```bibtex
@article{chronos2026,
  title={CHRONOS: Chronology-Grounded Continued Pre-training for Language Model Adaptation to Materials Science},
  author={Anonymous},
  journal={Submitted to ACL},
  year={2026}
}

```
