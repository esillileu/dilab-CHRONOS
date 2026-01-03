#!/usr/bin/env python3
"""
MaScQA 통합 데이터셋 생성 + 수동 보정
mascqa-eval.json + all_questions.xlsx → mascqa_complete.json

입력:
    - mascqa-eval.json
    - scoresheets/all_questions.xlsx

출력:
    - mascqa_complete.json

사용법:
    python prepare_dataset.py
"""

import pandas as pd
import json
import re
from datetime import datetime
from pathlib import Path


# ============================================================================
# 입출력 경로 설정
# ============================================================================

JSON_PATH = 'mascqa-eval.json'
EXCEL_PATH = 'scoresheets/all_questions.xlsx'
OUTPUT_PATH = 'mascqa_complete.json'


# ============================================================================
# 데이터 파싱 함수
# ============================================================================

def parse_answer(answer, question_type):
    """
    정답을 파싱하여 표준 형식으로 변환
    
    Returns:
        dict or str: 파싱된 정답
    """
    if pd.isna(answer):
        return None
    
    answer_str = str(answer).strip()
    
    # 특수 케이스: "MARKS TO ALL"
    if 'marks to all' in answer_str.lower():
        return {
            'type': 'special',
            'value': 'MARKS_TO_ALL',
            'original': answer_str,
            'note': 'All students receive full marks'
        }
    
    if question_type == 'NUM':
        # NUM 타입: 범위 또는 단일값
        
        # 콜론 구분자 체크
        if ' : ' in answer_str or ':' in answer_str:
            parts = answer_str.split(':')
            if len(parts) == 2:
                try:
                    min_val = float(parts[0].strip())
                    max_val = float(parts[1].strip())
                    return {
                        'type': 'range',
                        'min': min_val,
                        'max': max_val,
                        'original': answer_str,
                        'separator': 'colon'
                    }
                except ValueError:
                    pass
        
        # to/TO 구분자 체크 (T0 오타 포함)
        if re.search(r'\s*(?:to|TO|T0)\s*', answer_str):
            normalized = re.sub(r'\s+T0\s+', ' TO ', answer_str)
            parts = re.split(r'\s*(?:to|TO)\s*', normalized)
            
            if len(parts) == 2:
                try:
                    min_val = float(parts[0].strip())
                    max_val = float(parts[1].strip())
                    
                    if min_val > max_val:
                        print(f"⚠️  Warning: min > max in {answer_str}")
                    
                    return {
                        'type': 'range',
                        'min': min_val,
                        'max': max_val,
                        'original': answer_str,
                        'separator': 'to'
                    }
                except ValueError as e:
                    return {
                        'type': 'range',
                        'original': answer_str,
                        'parse_error': True,
                        'error_message': str(e)
                    }
        
        # 단일값
        try:
            value = float(answer_str)
            return {
                'type': 'exact',
                'value': value,
                'original': answer_str
            }
        except ValueError:
            return {
                'type': 'exact',
                'original': answer_str,
                'parse_error': True,
                'error_message': f'Cannot convert to float: {answer_str}'
            }
    
    elif question_type in ['MCQS', 'MATCH', 'MCQS-NUM']:
        # MCQ 타입: 단일 또는 복수 정답
        if ',' in answer_str:
            answers = [ans.strip().upper() for ans in answer_str.split(',')]
            return {
                'type': 'multiple',
                'values': answers,
                'original': answer_str
            }
        else:
            return {
                'type': 'single',
                'value': answer_str.upper(),
                'original': answer_str
            }
    
    return answer_str


def extract_options(question_text):
    """질문 텍스트에서 옵션 추출"""
    if '(A)' not in question_text:
        return None
    
    options = {}
    option_letters = ['A', 'B', 'C', 'D']
    
    for i, opt in enumerate(option_letters):
        pattern = f'({opt})'
        if pattern not in question_text:
            continue
        
        start_idx = question_text.find(pattern)
        start_content = start_idx + len(pattern)
        
        end_idx = len(question_text)
        for next_opt in option_letters[i+1:]:
            next_pattern = f'({next_opt})'
            next_pos = question_text.find(next_pattern, start_content)
            if next_pos != -1:
                end_idx = next_pos
                break
        
        option_content = question_text[start_content:end_idx].strip()
        options[opt] = option_content
    
    return options if options else None


def map_qstr_to_type(qstr):
    """qstr을 표준 question_type으로 매핑"""
    mapping = {
        'MCQS': 'MCQ',
        'MATCH': 'MATCH',
        'MCQS-NUM': 'MCQN',
        'NUM': 'NUM'
    }
    return mapping.get(qstr, qstr)


def create_category_mapping(json_data, df):
    """Excel TOPIC과 JSON category 매핑 생성"""
    excel_topics = set(df['TOPIC'].dropna().unique())
    json_categories = set(json_data.keys())
    
    mapping = {}
    
    # 정확히 일치
    for topic in excel_topics:
        if topic in json_categories:
            mapping[topic] = topic
    
    # 부분 매칭
    for topic in excel_topics:
        if topic in mapping:
            continue
        
        topic_lower = topic.lower()
        for category in json_categories:
            category_lower = category.lower()
            
            if topic_lower in category_lower or category_lower in topic_lower:
                mapping[topic] = category
                break
            
            topic_words = set(topic_lower.split())
            category_words = set(category_lower.split())
            if topic_words & category_words:
                mapping[topic] = category
                break
    
    return mapping


# ============================================================================
# 메인 생성 함수
# ============================================================================

def create_complete_dataset():
    """통합 데이터셋 생성"""
    
    print("=" * 80)
    print("MaScQA 통합 데이터셋 생성")
    print("=" * 80)
    
    # 1. 데이터 로드
    print("\n[1/7] 데이터 로드 중...")
    
    json_path = Path(JSON_PATH)
    excel_path = Path(EXCEL_PATH)
    
    if not json_path.exists():
        print(f"❌ 파일 없음: {json_path}")
        return None
    
    if not excel_path.exists():
        print(f"❌ 파일 없음: {excel_path}")
        return None
    
    with open(json_path, 'r', encoding='utf-8') as f:
        json_data = json.load(f)
    
    df = pd.read_excel(excel_path)
    
    print(f"  JSON 카테고리: {len(json_data)}")
    print(f"  Excel 질문: {len(df)}")
    
    # 2. 정답 딕셔너리 생성
    print("\n[2/7] 정답 파싱 중...")
    
    answers_dict = {}
    parse_errors = []
    special_cases = []
    
    for _, row in df.iterrows():
        qid = row['Question Info']
        answer = row['Correct Answer']
        q_type = row['Question Type']
        
        parsed_answer = parse_answer(answer, q_type)
        answers_dict[qid] = parsed_answer
        
        if isinstance(parsed_answer, dict):
            if parsed_answer.get('type') == 'special':
                special_cases.append((qid, answer, q_type))
            elif parsed_answer.get('parse_error'):
                parse_errors.append((qid, answer, q_type, parsed_answer.get('error_message', 'Unknown')))
    
    print(f"  파싱된 정답: {len(answers_dict)}")
    
    if special_cases:
        print(f"  ℹ️  특수 케이스: {len(special_cases)}개")
        for qid, answer, q_type in special_cases:
            print(f"    {qid} [{q_type}]: {answer}")
    
    if parse_errors:
        print(f"  ⚠️  파싱 에러: {len(parse_errors)}개")
        for qid, answer, q_type, error_msg in parse_errors:
            print(f"    {qid} [{q_type}]: {answer}")
    
    # 3. 카테고리 매핑
    print("\n[3/7] 카테고리 매핑 중...")
    
    category_mapping = create_category_mapping(json_data, df)
    print(f"  매핑된 카테고리: {len(category_mapping)}")
    
    # 4. 통합 데이터셋 생성
    print("\n[4/7] 통합 데이터셋 생성 중...")
    
    complete_dataset = {
        'metadata': {
            'total_questions': 0,
            'source': 'GATE 2012-2022 (XE-C Materials Science, MT Metallurgical Engineering)',
            'categories': len(json_data),
            'created_date': datetime.now().isoformat(),
            'description': 'MaScQA: Materials Science Question Answering Dataset'
        },
        'questions': []
    }
    
    matched_count = 0
    
    for category, cat_data in json_data.items():
        qids = cat_data['qids']
        qstrs = cat_data['qstr']
        qtexts = cat_data['questions']
        num_words = cat_data['num_words']
        
        for idx, qid in enumerate(qids):
            correct_answer = answers_dict.get(qid)
            if correct_answer is not None:
                matched_count += 1
            
            q_text = qtexts[idx]
            q_type = map_qstr_to_type(qstrs[idx])
            options = extract_options(q_text)
            
            parts = qid.split('-')
            year = int(parts[2]) if len(parts) >= 3 else None
            exam_type = parts[1] if len(parts) >= 2 else None
            
            question = {
                'question_id': qid,
                'question_type': q_type,
                'category': category,
                'question_text': q_text,
                'options': options,
                'correct_answer': correct_answer,
                'num_words': num_words[idx],
                'year': year,
                'exam_type': exam_type
            }
            
            complete_dataset['questions'].append(question)
    
    complete_dataset['metadata']['total_questions'] = len(complete_dataset['questions'])
    
    print(f"  총 질문: {len(complete_dataset['questions'])}")
    print(f"  정답 매칭: {matched_count}/{len(complete_dataset['questions'])}")
    
    return complete_dataset, parse_errors


# ============================================================================
# 수동 보정
# ============================================================================

def apply_manual_corrections(dataset, parse_errors):
    """파싱 에러 수동 보정"""
    
    if not parse_errors:
        print("\n[5/7] 수동 보정: 필요 없음")
        return dataset
    
    print(f"\n[5/7] 수동 보정 중... ({len(parse_errors)}개)")
    
    for q in dataset['questions']:
        # G-META-20-22: 48O → 480
        if q['question_id'] == 'G-META-20-22':
            q['correct_answer'] = {
                'type': 'range',
                'min': 480.0,
                'max': 494.0,
                'original': '48O TO 494',
                'note': 'Manually corrected: 48O → 480'
            }
            print(f"  ✓ {q['question_id']}: 48O → 480")
        
        # G-META-21-42: OR 조건
        elif q['question_id'] == 'G-META-21-42':
            q['correct_answer'] = {
                'type': 'or_range',
                'ranges': [
                    {'min': 0.90, 'max': 0.94},
                    {'min': -0.94, 'max': -0.90}
                ],
                'original': '0.90 TO 0.94 OR -0.94 TO -0.90',
                'note': 'Multiple valid ranges (OR condition)'
            }
            print(f"  ✓ {q['question_id']}: OR 조건 처리")
    
    return dataset


# ============================================================================
# 저장 및 검증
# ============================================================================

def save_dataset(dataset):
    """데이터셋 저장"""
    
    print("\n[6/7] 저장 중...")
    
    output_path = Path(OUTPUT_PATH)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    
    print(f"  저장 완료: {output_path}")
    print(f"  파일 크기: {output_path.stat().st_size / 1024:.1f} KB")


def print_summary(dataset):
    """요약 출력"""
    
    print("\n[7/7] 최종 요약")
    print("=" * 80)
    
    questions = dataset['questions']
    
    # 타입별 통계
    type_counts = {}
    for q in questions:
        q_type = q['question_type']
        type_counts[q_type] = type_counts.get(q_type, 0) + 1
    
    print(f"\n총 질문 수: {len(questions)}")
    print(f"\n타입별 분포:")
    for q_type, count in sorted(type_counts.items()):
        pct = (count / len(questions)) * 100
        print(f"  {q_type:10s}: {count:4d} ({pct:5.1f}%)")
    
    # 정답 통계
    has_answer = sum(1 for q in questions if q['correct_answer'] is not None)
    print(f"\n정답 유무:")
    print(f"  정답 있음: {has_answer}/{len(questions)} ({has_answer/len(questions)*100:.1f}%)")


# ============================================================================
# 메인
# ============================================================================

def main():
    """메인 실행"""
    
    print("\nMaScQA 데이터셋 준비 시작")
    print(f"현재 디렉토리: {Path.cwd()}\n")
    
    # 데이터셋 생성
    result = create_complete_dataset()
    
    if result is None:
        print("\n❌ 데이터셋 생성 실패")
        return
    
    dataset, parse_errors = result
    
    # 수동 보정 적용
    dataset = apply_manual_corrections(dataset, parse_errors)
    
    # 저장
    save_dataset(dataset)
    
    # 요약
    print_summary(dataset)
    
    print("\n" + "=" * 80)
    print("✅ 완료!")
    print("=" * 80)
    print(f"\n생성된 파일: {OUTPUT_PATH}")
    print(f"\n다음 단계:")
    print(f"  python evaluate_mascqa.py --model MODEL_PATH --prompt_type zero_shot")


if __name__ == "__main__":
    main()