#!/usr/bin/env python3
"""
MaScQA 평가 스크립트 (논문 기반 정확한 구현)
Llama-3.2-1B Base / CPT 모델 평가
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
# 프롬프트 템플릿 (논문과 동일)
# ============================================================================

ZERO_SHOT_PROMPT = """Solve the following question. Write the correct answer inside a list at the end.

{question_text}

Answer:"""

COT_PROMPT = """Solve the following question with highly detailed step-by-step explanation. Write the correct answer inside a list at the end.

{question_text}

Answer:"""


# ============================================================================
# 모델 로딩
# ============================================================================

def load_model(model_path, device='auto'):
    """
    모델 및 토크나이저 로드 (HF Hub 또는 로컬)
    """
    print(f"\n{'='*80}")
    print(f"모델 로딩: {model_path}")
    print(f"{'='*80}")
    
    # HF_TOKEN 환경변수 확인
    hf_token = os.environ.get('HF_TOKEN', None)
    if hf_token:
        print(f"✓ HF_TOKEN 감지됨")
    
    # 토크나이저 로드
    print("\n토크나이저 로딩...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        token=hf_token,
        trust_remote_code=True
    )
    
    # pad_token 설정
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"✓ pad_token 설정: {tokenizer.pad_token}")
    
    # 모델 로드
    print("\n모델 로딩...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        token=hf_token,
        trust_remote_code=True
    )
    
    model.eval()
    
    # 모델 정보
    print(f"\n✓ 모델 로드 완료")
    print(f"  - 타입: {type(model).__name__}")
    print(f"  - Device: {next(model.parameters()).device}")
    print(f"  - Dtype: {next(model.parameters()).dtype}")
    
    # GPU 메모리 정보
    if torch.cuda.is_available():
        memory_allocated = torch.cuda.memory_allocated() / 1024**3
        memory_reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"  - GPU 메모리 할당: {memory_allocated:.2f} GB")
        print(f"  - GPU 메모리 예약: {memory_reserved:.2f} GB")
    
    return model, tokenizer


# ============================================================================
# 추론
# ============================================================================

def generate_response(model, tokenizer, prompt, max_new_tokens=512, temperature=1.0):
    """
    모델 응답 생성 (논문과 동일한 설정)
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=False,  # Greedy decoding (논문 기본 설정)
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # 프롬프트 제거
    prompt_length = inputs['input_ids'].shape[1]
    response_ids = outputs[0][prompt_length:]
    response = tokenizer.decode(response_ids, skip_special_tokens=True)
    
    return response.strip()


# ============================================================================
# 답안 추출 (논문 기반)
# ============================================================================

def extract_answer(response, question_type):
    """
    응답에서 답안 추출 (논문의 규칙 적용)
    """
    # 1. 리스트 형식 찾기: [A], [B], [123], [42.5]
    list_patterns = [
        r'\[([^\]]+)\]',           # [answer]
        r'answer:\s*\[([^\]]+)\]',  # answer: [A]
        r'\[answer:\s*([^\]]+)\]',  # [answer: A]
    ]
    
    for pattern in list_patterns:
        matches = re.findall(pattern, response, re.IGNORECASE)
        if matches:
            answer = matches[-1].strip()  # 마지막 매치 사용
            return normalize_answer(answer, question_type)
    
    # 2. "answer is X" 패턴
    answer_patterns = [
        r'answer is:?\s*([A-D]|\d+\.?\d*)',
        r'correct answer is:?\s*([A-D]|\d+\.?\d*)',
        r'the answer:\s*([A-D]|\d+\.?\d*)',
    ]
    
    for pattern in answer_patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            return normalize_answer(match.group(1), question_type)
    
    # 3. 마지막 줄에서 추출
    lines = [l.strip() for l in response.strip().split('\n') if l.strip()]
    if lines:
        last_line = lines[-1]
        
        # MCQ 타입: A, B, C, D 찾기
        if question_type in ['MCQ', 'MATCH', 'MCQN']:
            match = re.search(r'\b([A-D])\b', last_line)
            if match:
                return match.group(1).upper()
        
        # NUM 타입: 숫자 찾기
        if question_type == 'NUM':
            match = re.search(r'-?\d+\.?\d*', last_line)
            if match:
                return match.group(0)
    
    # 4. 전체 응답에서 마지막 옵션/숫자 찾기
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
    """답안 정규화"""
    answer = answer.strip()
    
    if question_type in ['MCQ', 'MATCH', 'MCQN']:
        # 옵션 답안
        match = re.search(r'([A-D])', answer.upper())
        if match:
            return match.group(1)
    elif question_type == 'NUM':
        # 숫자 답안
        match = re.search(r'-?\d+\.?\d*', answer)
        if match:
            return match.group(0)
    
    return answer.upper() if question_type != 'NUM' else answer


# ============================================================================
# 정답 확인 (논문 기반)
# ============================================================================

def check_answer(predicted, correct_answer, question_type):
    """
    정답 확인 (논문의 판정 규칙 적용)
    """
    if not predicted or correct_answer is None:
        return False
    
    # 특수 케이스: MARKS TO ALL
    if isinstance(correct_answer, dict) and correct_answer.get('type') == 'special':
        return True  # 모두 정답 처리
    
    # 파싱 에러 케이스
    if isinstance(correct_answer, dict) and correct_answer.get('parse_error'):
        return 'MANUAL_CHECK'  # 수동 확인 필요
    
    # OR 조건 처리 (G-META-21-42)
    if isinstance(correct_answer, dict) and correct_answer.get('type') == 'or_range':
        try:
            pred_val = float(predicted)
            for range_obj in correct_answer['ranges']:
                if range_obj['min'] <= pred_val <= range_obj['max']:
                    return True
            return False
        except (ValueError, TypeError):
            return False
    
    # MCQ/MATCH/MCQN: 단일 또는 복수 정답
    if question_type in ['MCQ', 'MATCH', 'MCQN']:
        if isinstance(correct_answer, dict):
            if correct_answer['type'] == 'single':
                # 단일 정답
                return predicted.upper() == correct_answer['value'].upper()
            elif correct_answer['type'] == 'multiple':
                # 복수 정답: 모든 정답 포함해야 함
                pred_set = set(predicted.upper().replace(',', '').replace(' ', ''))
                correct_set = set(''.join(correct_answer['values']))
                return pred_set == correct_set
        else:
            return predicted.upper() == str(correct_answer).upper()
    
    # NUM: 범위 또는 단일값
    elif question_type == 'NUM':
        try:
            pred_val = float(predicted)
            
            if isinstance(correct_answer, dict):
                if correct_answer['type'] == 'range':
                    # 범위 답안
                    return correct_answer['min'] <= pred_val <= correct_answer['max']
                elif correct_answer['type'] == 'exact':
                    # 단일값: ±0.5 허용 (논문 명시)
                    return abs(pred_val - correct_answer['value']) <= 0.5
            else:
                # 직접 비교
                return abs(pred_val - float(correct_answer)) <= 0.5
        except (ValueError, TypeError):
            return False
    
    return False


# ============================================================================
# 평가 실행
# ============================================================================

def evaluate(model, tokenizer, data, prompt_type='zero_shot'):
    """
    전체 평가 실행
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
    print(f"평가 시작: {len(questions)}개 질문")
    print(f"{'='*80}\n")
    
    for idx, q in enumerate(tqdm(questions, desc="평가 진행")):
        q_id = q['question_id']
        q_type = q['question_type']
        q_text = q['question_text']
        category = q['category']
        correct_answer = q['correct_answer']
        
        # 프롬프트 생성
        if prompt_type == 'zero_shot':
            prompt = ZERO_SHOT_PROMPT.format(question_text=q_text)
        else:  # cot
            prompt = COT_PROMPT.format(question_text=q_text)
        
        # 응답 생성
        try:
            response = generate_response(model, tokenizer, prompt)
        except Exception as e:
            print(f"\n⚠️  Error at {q_id}: {e}")
            response = ""
        
        # 답안 추출
        predicted = extract_answer(response, q_type)
        
        # 정답 확인
        is_correct = check_answer(predicted, correct_answer, q_type)
        
        # 결과 저장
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
        
        # 통계 업데이트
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
# 메트릭 계산
# ============================================================================

def calculate_metrics(results):
    """
    최종 메트릭 계산
    """
    # 전체 정확도 (수동 확인 제외)
    evaluable = results['total'] - results['manual_check']
    overall_accuracy = results['correct'] / evaluable if evaluable > 0 else 0.0
    
    # 타입별 정확도
    type_accuracy = {}
    for q_type, stats in results['by_type'].items():
        if stats['total'] > 0:
            type_accuracy[q_type] = stats['correct'] / stats['total']
        else:
            type_accuracy[q_type] = 0.0
    
    # 카테고리별 정확도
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
# 결과 저장
# ============================================================================

def save_results(metrics, results, config, output_file='results.txt'):
    """
    결과를 텍스트 파일에 누적 저장
    """
    output_path = Path(output_file)
    
    # 파일 존재 여부 확인
    is_new_file = not output_path.exists()
    
    with open(output_path, 'a', encoding='utf-8') as f:
        # 새 파일이면 헤더 추가
        if is_new_file:
            f.write("=" * 80 + "\n")
            f.write("MaScQA 평가 결과\n")
            f.write("=" * 80 + "\n\n")
        
        # 구분선
        f.write("\n" + "=" * 80 + "\n")
        f.write(f"평가 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")
        
        # 실험 설정
        f.write("[실험 설정]\n")
        f.write(f"모델: {config['model_path']}\n")
        f.write(f"프롬프트 타입: {config['prompt_type']}\n")
        f.write(f"데이터셋: {config['data_path']}\n")
        f.write(f"Temperature: {config.get('temperature', 1.0)}\n")
        f.write(f"Max tokens: {config.get('max_tokens', 512)}\n")
        f.write("\n")
        
        # 핵심 결과
        f.write("[핵심 결과]\n")
        f.write(f"전체 정확도: {metrics['overall_accuracy']:.4f} ({metrics['overall_accuracy']*100:.2f}%)\n")
        f.write(f"정답: {metrics['correct']} / {metrics['total']}\n")
        if metrics['manual_check'] > 0:
            f.write(f"수동 확인 필요: {metrics['manual_check']}\n")
        f.write("\n")
        
        # 타입별 정확도
        f.write("[질문 타입별 정확도]\n")
        for q_type in ['MCQ', 'MATCH', 'MCQN', 'NUM']:
            if q_type in metrics['type_accuracy']:
                acc = metrics['type_accuracy'][q_type]
                stats = metrics['by_type_stats'][q_type]
                f.write(f"  {q_type:10s}: {acc:.4f} ({acc*100:6.2f}%) "
                       f"[{stats['correct']}/{stats['total']}]\n")
        f.write("\n")
        
        # 카테고리별 정확도 (Top 5)
        f.write("[카테고리별 정확도 (Top 5)]\n")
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
        
        # 비교 (논문 베이스라인)
        f.write("[베이스라인 비교]\n")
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
    
    print(f"\n✅ 결과 저장: {output_path}")


# ============================================================================
# 메인
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='MaScQA 평가 (논문 기반 정확한 구현)'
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
    print("MaScQA 평가 시작")
    print("=" * 80)
    print(f"\n설정:")
    print(f"  - 모델: {args.model}")
    print(f"  - 데이터: {args.data}")
    print(f"  - 프롬프트: {args.prompt_type}")
    print(f"  - 출력: {args.output}")
    
    # 1. 모델 로드
    model, tokenizer = load_model(args.model, args.device)
    
    # 2. 데이터 로드
    print(f"\n{'='*80}")
    print(f"데이터 로딩: {args.data}")
    print(f"{'='*80}")
    
    with open(args.data, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"\n✓ 데이터 로드 완료")
    print(f"  - 총 질문: {len(data['questions'])}")
    
    # 3. 평가 실행
    results = evaluate(model, tokenizer, data, args.prompt_type)
    
    # 4. 메트릭 계산
    print(f"\n{'='*80}")
    print("메트릭 계산")
    print(f"{'='*80}")
    
    metrics = calculate_metrics(results)
    
    # 5. 결과 출력
    print(f"\n{'='*80}")
    print("평가 완료!")
    print(f"{'='*80}")
    print(f"\n🎯 전체 정확도: {metrics['overall_accuracy']:.4f} ({metrics['overall_accuracy']*100:.2f}%)")
    print(f"   정답: {metrics['correct']} / {metrics['total']}")
    
    print(f"\n타입별 정확도:")
    for q_type in ['MCQ', 'MATCH', 'MCQN', 'NUM']:
        if q_type in metrics['type_accuracy']:
            acc = metrics['type_accuracy'][q_type]
            print(f"  {q_type:10s}: {acc*100:6.2f}%")
    
    # 6. 결과 저장
    config = {
        'model_path': args.model,
        'data_path': args.data,
        'prompt_type': args.prompt_type,
        'temperature': args.temperature,
        'max_tokens': args.max_tokens
    }
    
    save_results(metrics, results, config, args.output)
    
    print(f"\n✅ 평가 완료!")
    print(f"결과 파일: {args.output}")


if __name__ == "__main__":
    main()