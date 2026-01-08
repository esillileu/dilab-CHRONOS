#!/usr/bin/env python3
"""
MaScQA   (   )
Llama-3.2-1B Base / CPT  
"""

import json
import re
import argparse
import os
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================================
# ============================================================================

ZERO_SHOT_PROMPT = """Solve the following question. Write the correct answer inside a list at the end.

{question_text}

Answer:"""

COT_PROMPT = """Solve the following question with highly detailed step-by-step explanation. Write the correct answer inside a list at the end.

{question_text}

Answer:"""

# ============================================================================
# ============================================================================

def load_model(model_path, device='auto'):
    """
        (HF Hub  )
    """
    print(f"\n{'='*80}")
    print(f" : {model_path}")
    print(f"{'='*80}")
    
    hf_token = os.environ.get('HF_TOKEN', None)
    if hf_token:
        print(f"✓ HF_TOKEN ")
    
    print("\n ...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        token=hf_token,
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"✓ pad_token : {tokenizer.pad_token}")
    
    print("\n ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        token=hf_token,
        trust_remote_code=True
    )
    
    model.eval()
    
    print(f"\n✓   ")
    print(f"  - : {type(model).__name__}")
    print(f"  - Device: {next(model.parameters()).device}")
    print(f"  - Dtype: {next(model.parameters()).dtype}")
    
    if torch.cuda.is_available():
        memory_allocated = torch.cuda.memory_allocated() / 1024**3
        memory_reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"  - GPU  : {memory_allocated:.2f} GB")
        print(f"  - GPU  : {memory_reserved:.2f} GB")
    
    return model, tokenizer

# ============================================================================
# ============================================================================

def generate_response(model, tokenizer, prompt, max_new_tokens=512, temperature=1.0):
    """
       (  )
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    prompt_length = inputs['input_ids'].shape[1]
    response_ids = outputs[0][prompt_length:]
    response = tokenizer.decode(response_ids, skip_special_tokens=True)
    
    return response.strip()

# ============================================================================
# ============================================================================

def extract_answer(response, question_type):
    """
       (  )
    """
    list_patterns = [
        r'\[([^\]]+)\]',           # [answer]
        r'answer:\s*\[([^\]]+)\]',  # answer: [A]
        r'\[answer:\s*([^\]]+)\]',  # [answer: A]
    ]
    
    for pattern in list_patterns:
        matches = re.findall(pattern, response, re.IGNORECASE)
        if matches:
            answer = matches[-1].strip()
            return normalize_answer(answer, question_type)
    
    answer_patterns = [
        r'answer is:?\s*([A-D]|\d+\.?\d*)',
        r'correct answer is:?\s*([A-D]|\d+\.?\d*)',
        r'the answer:\s*([A-D]|\d+\.?\d*)',
    ]
    
    for pattern in answer_patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            return normalize_answer(match.group(1), question_type)
    
    lines = [l.strip() for l in response.strip().split('\n') if l.strip()]
    if lines:
        last_line = lines[-1]
        
        if question_type in ['MCQ', 'MATCH', 'MCQN']:
            match = re.search(r'\b([A-D])\b', last_line)
            if match:
                return match.group(1).upper()
        
        if question_type == 'NUM':
            match = re.search(r'-?\d+\.?\d*', last_line)
            if match:
                return match.group(0)
    
    if question_type in ['MCQ', 'MATCH', 'MCQN']:
        matches = re.findall(r'\b([A-D])\b', response)
        if matches:
            return matches[-1].upper()
    elif question_type == 'NUM':
        matches = re.findall(r'-?\d+\.?\d*', response)
        if matches:
            return matches[-1]
    
    return ""

def normalize_answer(answer, question_type):
    """ """
    answer = answer.strip()
    
    if question_type in ['MCQ', 'MATCH', 'MCQN']:
        match = re.search(r'([A-D])', answer.upper())
        if match:
            return match.group(1)
    elif question_type == 'NUM':
        match = re.search(r'-?\d+\.?\d*', answer)
        if match:
            return match.group(0)
    
    return answer.upper() if question_type != 'NUM' else answer

# ============================================================================
# ============================================================================

def check_answer(predicted, correct_answer, question_type):
    """
      (   )
    """
    if not predicted or correct_answer is None:
        return False
    
    if isinstance(correct_answer, dict) and correct_answer.get('type') == 'special':
        return True
    
    if isinstance(correct_answer, dict) and correct_answer.get('parse_error'):
        return 'MANUAL_CHECK'
    
    if isinstance(correct_answer, dict) and correct_answer.get('type') == 'or_range':
        try:
            pred_val = float(predicted)
            for range_obj in correct_answer['ranges']:
                if range_obj['min'] <= pred_val <= range_obj['max']:
                    return True
            return False
        except (ValueError, TypeError):
            return False
    
    if question_type in ['MCQ', 'MATCH', 'MCQN']:
        if isinstance(correct_answer, dict):
            if correct_answer['type'] == 'single':
                return predicted.upper() == correct_answer['value'].upper()
            elif correct_answer['type'] == 'multiple':
                pred_set = set(predicted.upper().replace(',', '').replace(' ', ''))
                correct_set = set(''.join(correct_answer['values']))
                return pred_set == correct_set
        else:
            return predicted.upper() == str(correct_answer).upper()
    
    elif question_type == 'NUM':
        try:
            pred_val = float(predicted)
            
            if isinstance(correct_answer, dict):
                if correct_answer['type'] == 'range':
                    return correct_answer['min'] <= pred_val <= correct_answer['max']
                elif correct_answer['type'] == 'exact':
                    return abs(pred_val - correct_answer['value']) <= 0.5
            else:
                return abs(pred_val - float(correct_answer)) <= 0.5
        except (ValueError, TypeError):
            return False
    
    return False

# ============================================================================
# ============================================================================

def evaluate(model, tokenizer, data, prompt_type='zero_shot'):
    """
      
    """
    results = {
        'predictions': [],
        'correct': 0,
        'total': 0,
        'manual_check': 0,
        'by_type': {
            'MCQ': {'correct': 0, 'total': 0},
            'MATCH': {'correct': 0, 'total': 0},
            'MCQN': {'correct': 0, 'total': 0},
            'NUM': {'correct': 0, 'total': 0}
        },
        'by_category': {}
    }
    
    questions = data['questions']
    
    print(f"\n{'='*80}")
    print(f" : {len(questions)} ")
    print(f"{'='*80}\n")
    
    for idx, q in enumerate(tqdm(questions, desc=" ")):
        q_id = q['question_id']
        q_type = q['question_type']
        q_text = q['question_text']
        category = q['category']
        correct_answer = q['correct_answer']
        
        if prompt_type == 'zero_shot':
            prompt = ZERO_SHOT_PROMPT.format(question_text=q_text)
        else:  # cot
            prompt = COT_PROMPT.format(question_text=q_text)
        
        try:
            response = generate_response(model, tokenizer, prompt)
        except Exception as e:
            print(f"\n⚠️  Error at {q_id}: {e}")
            response = ""
        
        predicted = extract_answer(response, q_type)
        
        is_correct = check_answer(predicted, correct_answer, q_type)
        
        result = {
            'question_id': q_id,
            'question_type': q_type,
            'category': category,
            'predicted': predicted,
            'correct_answer': correct_answer,
            'is_correct': is_correct,
            'response': response[:200] + '...' if len(response) > 200 else response
        }
        results['predictions'].append(result)
        
        results['total'] += 1
        results['by_type'][q_type]['total'] += 1
        
        if category not in results['by_category']:
            results['by_category'][category] = {'correct': 0, 'total': 0}
        results['by_category'][category]['total'] += 1
        
        if is_correct == 'MANUAL_CHECK':
            results['manual_check'] += 1
        elif is_correct:
            results['correct'] += 1
            results['by_type'][q_type]['correct'] += 1
            results['by_category'][category]['correct'] += 1
    
    return results

# ============================================================================
# ============================================================================

def calculate_metrics(results):
    """
      
    """
    evaluable = results['total'] - results['manual_check']
    overall_accuracy = results['correct'] / evaluable if evaluable > 0 else 0.0
    
    type_accuracy = {}
    for q_type, stats in results['by_type'].items():
        if stats['total'] > 0:
            type_accuracy[q_type] = stats['correct'] / stats['total']
        else:
            type_accuracy[q_type] = 0.0
    
    category_accuracy = {}
    for category, stats in results['by_category'].items():
        if stats['total'] > 0:
            category_accuracy[category] = stats['correct'] / stats['total']
        else:
            category_accuracy[category] = 0.0
    
    metrics = {
        'overall_accuracy': overall_accuracy,
        'correct': results['correct'],
        'total': evaluable,
        'manual_check': results['manual_check'],
        'type_accuracy': type_accuracy,
        'category_accuracy': category_accuracy,
        'by_type_stats': results['by_type'],
        'by_category_stats': results['by_category']
    }
    
    return metrics

# ============================================================================
# ============================================================================

def save_results(metrics, results, config, output_file='results.txt'):
    """
        
    """
    output_path = Path(output_file)
    
    is_new_file = not output_path.exists()
    
    with open(output_path, 'a', encoding='utf-8') as f:
        if is_new_file:
            f.write("=" * 80 + "\n")
            f.write("MaScQA  \n")
            f.write("=" * 80 + "\n\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write(f" : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("[ ]\n")
        f.write(f": {config['model_path']}\n")
        f.write(f" : {config['prompt_type']}\n")
        f.write(f": {config['data_path']}\n")
        f.write(f"Temperature: {config.get('temperature', 1.0)}\n")
        f.write(f"Max tokens: {config.get('max_tokens', 512)}\n")
        f.write("\n")
        
        f.write("[ ]\n")
        f.write(f" : {metrics['overall_accuracy']:.4f} ({metrics['overall_accuracy']*100:.2f}%)\n")
        f.write(f": {metrics['correct']} / {metrics['total']}\n")
        if metrics['manual_check'] > 0:
            f.write(f"  : {metrics['manual_check']}\n")
        f.write("\n")
        
        f.write("[  ]\n")
        for q_type in ['MCQ', 'MATCH', 'MCQN', 'NUM']:
            if q_type in metrics['type_accuracy']:
                acc = metrics['type_accuracy'][q_type]
                stats = metrics['by_type_stats'][q_type]
                f.write(f"  {q_type:10s}: {acc:.4f} ({acc*100:6.2f}%) "
                       f"[{stats['correct']}/{stats['total']}]\n")
        f.write("\n")
        
        f.write("[  (Top 5)]\n")
        sorted_categories = sorted(
            metrics['category_accuracy'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        for category, acc in sorted_categories[:5]:
            stats = metrics['by_category_stats'][category]
            f.write(f"  {category:30s}: {acc:.4f} ({acc*100:6.2f}%) "
                   f"[{stats['correct']}/{stats['total']}]\n")
        f.write("\n")
        
        f.write("[ ]\n")
        baselines = {
            'GPT-4-CoT': 0.6262,
            'GPT-4': 0.6138,
            'GPT-3.5-CoT': 0.3785,
            'GPT-3.5': 0.3831,
            'LLaMA-70B-CoT': 0.2400
        }
        
        your_acc = metrics['overall_accuracy']
        for model, acc in sorted(baselines.items(), key=lambda x: x[1], reverse=True):
            diff = your_acc - acc
            symbol = "↑" if diff > 0 else "↓"
            f.write(f"  {model:20s}: {acc:.4f} ({acc*100:6.2f}%)  "
                   f"{symbol} {abs(diff):.4f} ({abs(diff)*100:6.2f}%)\n")
        
        f.write("\n" + "=" * 80 + "\n\n")
    
    print(f"\n✅  : {output_path}")

# ============================================================================
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='MaScQA  (   )'
    )
    parser.add_argument('--model', required=True,
                       help='Model path (HF Hub or local)')
    parser.add_argument('--data', default='mascqa_complete.json',
                       help='Dataset path')
    parser.add_argument('--prompt_type', choices=['zero_shot', 'cot'],
                       default='zero_shot',
                       help='Prompting method')
    parser.add_argument('--output', default='results.txt',
                       help='Output file (append mode)')
    parser.add_argument('--max_tokens', type=int, default=512,
                       help='Max new tokens')
    parser.add_argument('--temperature', type=float, default=1.0,
                       help='Sampling temperature')
    parser.add_argument('--device', default='auto',
                       help='Device placement')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 80)
    print("MaScQA  ")
    print("=" * 80)
    print(f"\n:")
    print(f"  - : {args.model}")
    print(f"  - : {args.data}")
    print(f"  - : {args.prompt_type}")
    print(f"  - : {args.output}")
    
    model, tokenizer = load_model(args.model, args.device)
    
    print(f"\n{'='*80}")
    print(f" : {args.data}")
    print(f"{'='*80}")
    
    with open(args.data, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"\n✓   ")
    print(f"  -  : {len(data['questions'])}")
    
    results = evaluate(model, tokenizer, data, args.prompt_type)
    
    print(f"\n{'='*80}")
    print(" ")
    print(f"{'='*80}")
    
    metrics = calculate_metrics(results)
    
    print(f"\n{'='*80}")
    print(" !")
    print(f"{'='*80}")
    print(f"\n🎯  : {metrics['overall_accuracy']:.4f} ({metrics['overall_accuracy']*100:.2f}%)")
    print(f"   : {metrics['correct']} / {metrics['total']}")
    
    print(f"\n :")
    for q_type in ['MCQ', 'MATCH', 'MCQN', 'NUM']:
        if q_type in metrics['type_accuracy']:
            acc = metrics['type_accuracy'][q_type]
            print(f"  {q_type:10s}: {acc*100:6.2f}%")
    
    config = {
        'model_path': args.model,
        'data_path': args.data,
        'prompt_type': args.prompt_type,
        'temperature': args.temperature,
        'max_tokens': args.max_tokens
    }
    
    save_results(metrics, results, config, args.output)
    
    print(f"\n✅  !")
    print(f" : {args.output}")

if __name__ == "__main__":
    main()
