#!/usr/bin/env python3
"""
MaScQA 데이터 분석 스크립트
정답 형식, edge case, 매칭 이슈 등을 모두 파악

입력:
    - mascqa-eval.json
    - scoresheets/all_questions.xlsx

출력:
    - 터미널 출력 (분석 리포트)

사용법:
    python analyze_data.py
"""

import pandas as pd
import json
import re
from pathlib import Path
from collections import Counter, defaultdict


# ============================================================================
# 입출력 경로 설정
# ============================================================================

EXCEL_PATH = 'scoresheets/all_questions.xlsx'
JSON_PATH = 'mascqa-eval.json'


# ============================================================================
# 분석 함수들
# ============================================================================

def analyze_answer_formats(excel_path):
    """정답 형식 상세 분석"""
    
    print("=" * 80)
    print("MaScQA 데이터 분석")
    print("=" * 80)
    
    df = pd.read_excel(excel_path)
    
    print(f"\n기본 정보:")
    print(f"  파일: {excel_path}")
    print(f"  총 질문 수: {len(df)}")
    print(f"  컬럼: {df.columns.tolist()}")
    
    # 질문 타입별 분포
    print(f"\n질문 타입 분포:")
    type_counts = df['Question Type'].value_counts()
    for qtype, count in type_counts.items():
        pct = (count / len(df)) * 100
        print(f"  {qtype:10s}: {count:4d} ({pct:5.1f}%)")
    
    # 카테고리 분포
    print(f"\n카테고리 분포:")
    topic_counts = df['TOPIC'].value_counts()
    for topic, count in topic_counts.items():
        print(f"  {topic:30s}: {count:3d}")
    
    # NUM 타입 정답 분석
    print("\n" + "=" * 80)
    print("NUM 타입 정답 형식 분석")
    print("=" * 80)
    
    num_df = df[df['Question Type'] == 'NUM']
    print(f"총 NUM 질문: {len(num_df)}")
    
    # 범위 vs 단일값
    range_pattern = r'(to|TO|:)'
    range_answers = num_df[num_df['Correct Answer'].astype(str).str.contains(range_pattern, na=False, regex=True)]
    single_answers = num_df[~num_df['Correct Answer'].astype(str).str.contains(range_pattern, na=False, regex=True)]
    
    print(f"\n범위 답안: {len(range_answers)}")
    print(f"단일값 답안: {len(single_answers)}")
    
    print(f"\n범위 답안 샘플 (10개):")
    for _, row in range_answers.head(10).iterrows():
        print(f"  {row['Question Info']:20s} → {row['Correct Answer']}")
    
    # 범위 구분자 분석
    print(f"\n범위 구분자 분석:")
    to_lower = range_answers[range_answers['Correct Answer'].astype(str).str.contains(' to ', na=False)]
    to_upper = range_answers[range_answers['Correct Answer'].astype(str).str.contains(' TO ', na=False)]
    colon = range_answers[range_answers['Correct Answer'].astype(str).str.contains(':', na=False)]
    print(f"  'to' (소문자): {len(to_lower)}")
    print(f"  'TO' (대문자): {len(to_upper)}")
    print(f"  ':' (콜론): {len(colon)}")
    
    # MCQ/MATCH/MCQN 타입 정답 분석
    print("\n" + "=" * 80)
    print("MCQ/MATCH/MCQN 타입 정답 형식 분석")
    print("=" * 80)
    
    mcq_types = df[df['Question Type'].isin(['MCQS', 'MATCH', 'MCQS-NUM'])]
    
    # 복수 정답 (쉼표 포함)
    multi_answer = mcq_types[mcq_types['Correct Answer'].astype(str).str.contains(',', na=False)]
    single_answer = mcq_types[~mcq_types['Correct Answer'].astype(str).str.contains(',', na=False)]
    
    print(f"단일 정답: {len(single_answer)}")
    print(f"복수 정답: {len(multi_answer)}")
    
    print(f"\n복수 정답 샘플:")
    for _, row in multi_answer.head(10).iterrows():
        print(f"  {row['Question Info']:20s} [{row['Question Type']:10s}] → {row['Correct Answer']}")
    
    # 특수 케이스
    print("\n" + "=" * 80)
    print("특수 케이스 분석")
    print("=" * 80)
    
    # MARKS TO ALL
    marks_to_all = df[df['Correct Answer'].astype(str).str.contains('marks to all', case=False, na=False)]
    print(f"\nMARKS TO ALL: {len(marks_to_all)}")
    for _, row in marks_to_all.iterrows():
        print(f"  {row['Question Info']:20s} [{row['Question Type']:10s}] → {row['Correct Answer']}")
    
    # 음수 답안
    negative = num_df[num_df['Correct Answer'].astype(str).str.contains('-', na=False)]
    print(f"\n음수 답안: {len(negative)}")
    for _, row in negative.head(5).iterrows():
        print(f"  {row['Question Info']:20s} → {row['Correct Answer']}")
    
    return df


def check_question_id_matching(excel_path, json_path):
    """Excel과 JSON 간 질문 ID 매칭 확인"""
    
    print("\n" + "=" * 80)
    print("질문 ID 매칭 확인")
    print("=" * 80)
    
    df = pd.read_excel(excel_path)
    excel_qids = set(df['Question Info'].tolist())
    
    with open(json_path, 'r') as f:
        json_data = json.load(f)
    
    json_qids = set()
    for category, cat_data in json_data.items():
        json_qids.update(cat_data['qids'])
    
    print(f"\nExcel 질문 수: {len(excel_qids)}")
    print(f"JSON 질문 수: {len(json_qids)}")
    
    matched = excel_qids & json_qids
    excel_only = excel_qids - json_qids
    json_only = json_qids - excel_qids
    
    print(f"\n매칭된 질문: {len(matched)} ({len(matched)/len(excel_qids)*100:.1f}%)")
    
    if excel_only:
        print(f"Excel에만 있는 질문: {len(excel_only)}")
        for qid in list(excel_only)[:5]:
            print(f"  {qid}")
    
    if json_only:
        print(f"JSON에만 있는 질문: {len(json_only)}")
        for qid in list(json_only)[:5]:
            print(f"  {qid}")
    
    # 카테고리 매칭
    print("\n" + "=" * 80)
    print("카테고리 매칭 확인")
    print("=" * 80)
    
    excel_topics = set(df['TOPIC'].dropna().unique())
    json_categories = set(json_data.keys())
    
    print(f"\nExcel TOPIC 수: {len(excel_topics)}")
    print(f"JSON category 수: {len(json_categories)}")
    
    # 정확히 일치하는 카테고리
    exact_match = excel_topics & json_categories
    print(f"완전 일치: {len(exact_match)}/{len(excel_topics)}")
    
    return matched, excel_only, json_only


def analyze_edge_cases(excel_path):
    """특수 케이스 및 edge case 분석"""
    
    print("\n" + "=" * 80)
    print("Edge Case 상세 분석")
    print("=" * 80)
    
    df = pd.read_excel(excel_path)
    
    # 빈 정답
    null_answers = df[df['Correct Answer'].isna()]
    print(f"\n정답 없는 질문: {len(null_answers)}")
    
    # NUM 타입 비숫자 정답
    num_df = df[df['Question Type'] == 'NUM']
    non_numeric_num = []
    
    for _, row in num_df.iterrows():
        answer = str(row['Correct Answer'])
        # 숫자, 점, 쉼표, 마이너스, to/TO, 콜론, 공백, OR만 허용
        if not re.match(r'^[\d.,\-\s:toTOR]+$', answer):
            non_numeric_num.append(row)
    
    print(f"\nNUM 타입 특수 정답: {len(non_numeric_num)}")
    if non_numeric_num:
        print("샘플:")
        for row in non_numeric_num[:10]:
            print(f"  {row['Question Info']:20s} → '{row['Correct Answer']}'")


# ============================================================================
# 메인
# ============================================================================

def main():
    """메인 분석 실행"""
    
    # 경로 확인
    excel_path = Path(EXCEL_PATH)
    json_path = Path(JSON_PATH)
    
    if not excel_path.exists():
        print(f"❌ Excel 파일을 찾을 수 없습니다: {excel_path}")
        print(f"\n현재 디렉토리: {Path.cwd()}")
        return
    
    if not json_path.exists():
        print(f"❌ JSON 파일을 찾을 수 없습니다: {json_path}")
        print(f"\n현재 디렉토리: {Path.cwd()}")
        return
    
    print("MaScQA 데이터셋 상세 분석 시작\n")
    
    # 1. 정답 형식 분석
    df = analyze_answer_formats(excel_path)
    
    # 2. ID 매칭 확인
    matched, excel_only, json_only = check_question_id_matching(excel_path, json_path)
    
    # 3. Edge case 분석
    analyze_edge_cases(excel_path)
    
    print("\n" + "=" * 80)
    print("분석 완료")
    print("=" * 80)
    print(f"\n다음 단계:")
    print(f"  python prepare_dataset.py")


if __name__ == "__main__":
    main()