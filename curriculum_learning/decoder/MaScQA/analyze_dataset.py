#!/usr/bin/env python3
"""
MaScQA   
 , edge case,     

:
    - mascqa-eval.json
    - scoresheets/all_questions.xlsx

:
    -   ( )

:
    python analyze_data.py
"""

import pandas as pd
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

# ============================================================================
# ============================================================================

EXCEL_PATH = 'scoresheets/all_questions.xlsx'
JSON_PATH = 'mascqa-eval.json'

# ============================================================================
# ============================================================================

def analyze_answer_formats(excel_path):
    """   """
    
    print("=" * 80)
    print("MaScQA  ")
    print("=" * 80)
    
    df = pd.read_excel(excel_path)
    
    print(f"\n :")
    print(f"  : {excel_path}")
    print(f"    : {len(df)}")
    print(f"  : {df.columns.tolist()}")
    
    print(f"\n  :")
    type_counts = df['Question Type'].value_counts()
    for qtype, count in type_counts.items():
        pct = (count / len(df)) * 100
        print(f"  {qtype:10s}: {count:4d} ({pct:5.1f}%)")
    
    print(f"\n :")
    topic_counts = df['TOPIC'].value_counts()
    for topic, count in topic_counts.items():
        print(f"  {topic:30s}: {count:3d}")
    
    print("\n" + "=" * 80)
    print("NUM    ")
    print("=" * 80)
    
    num_df = df[df['Question Type'] == 'NUM']
    print(f" NUM : {len(num_df)}")
    
    range_pattern = r'(to|TO|:)'
    range_answers = num_df[num_df['Correct Answer'].astype(str).str.contains(range_pattern, na=False, regex=True)]
    single_answers = num_df[~num_df['Correct Answer'].astype(str).str.contains(range_pattern, na=False, regex=True)]
    
    print(f"\n : {len(range_answers)}")
    print(f" : {len(single_answers)}")
    
    print(f"\n   (10):")
    for _, row in range_answers.head(10).iterrows():
        print(f"  {row['Question Info']:20s} → {row['Correct Answer']}")
    
    print(f"\n  :")
    to_lower = range_answers[range_answers['Correct Answer'].astype(str).str.contains(' to ', na=False)]
    to_upper = range_answers[range_answers['Correct Answer'].astype(str).str.contains(' TO ', na=False)]
    colon = range_answers[range_answers['Correct Answer'].astype(str).str.contains(':', na=False)]
    print(f"  'to' (): {len(to_lower)}")
    print(f"  'TO' (): {len(to_upper)}")
    print(f"  ':' (): {len(colon)}")
    
    print("\n" + "=" * 80)
    print("MCQ/MATCH/MCQN    ")
    print("=" * 80)
    
    mcq_types = df[df['Question Type'].isin(['MCQS', 'MATCH', 'MCQS-NUM'])]
    
    multi_answer = mcq_types[mcq_types['Correct Answer'].astype(str).str.contains(',', na=False)]
    single_answer = mcq_types[~mcq_types['Correct Answer'].astype(str).str.contains(',', na=False)]
    
    print(f" : {len(single_answer)}")
    print(f" : {len(multi_answer)}")
    
    print(f"\n  :")
    for _, row in multi_answer.head(10).iterrows():
        print(f"  {row['Question Info']:20s} [{row['Question Type']:10s}] → {row['Correct Answer']}")
    
    print("\n" + "=" * 80)
    print("  ")
    print("=" * 80)
    
    # MARKS TO ALL
    marks_to_all = df[df['Correct Answer'].astype(str).str.contains('marks to all', case=False, na=False)]
    print(f"\nMARKS TO ALL: {len(marks_to_all)}")
    for _, row in marks_to_all.iterrows():
        print(f"  {row['Question Info']:20s} [{row['Question Type']:10s}] → {row['Correct Answer']}")
    
    negative = num_df[num_df['Correct Answer'].astype(str).str.contains('-', na=False)]
    print(f"\n : {len(negative)}")
    for _, row in negative.head(5).iterrows():
        print(f"  {row['Question Info']:20s} → {row['Correct Answer']}")
    
    return df

def check_question_id_matching(excel_path, json_path):
    """Excel JSON   ID  """
    
    print("\n" + "=" * 80)
    print(" ID  ")
    print("=" * 80)
    
    df = pd.read_excel(excel_path)
    excel_qids = set(df['Question Info'].tolist())
    
    with open(json_path, 'r') as f:
        json_data = json.load(f)
    
    json_qids = set()
    for category, cat_data in json_data.items():
        json_qids.update(cat_data['qids'])
    
    print(f"\nExcel  : {len(excel_qids)}")
    print(f"JSON  : {len(json_qids)}")
    
    matched = excel_qids & json_qids
    excel_only = excel_qids - json_qids
    json_only = json_qids - excel_qids
    
    print(f"\n : {len(matched)} ({len(matched)/len(excel_qids)*100:.1f}%)")
    
    if excel_only:
        print(f"Excel  : {len(excel_only)}")
        for qid in list(excel_only)[:5]:
            print(f"  {qid}")
    
    if json_only:
        print(f"JSON  : {len(json_only)}")
        for qid in list(json_only)[:5]:
            print(f"  {qid}")
    
    print("\n" + "=" * 80)
    print("  ")
    print("=" * 80)
    
    excel_topics = set(df['TOPIC'].dropna().unique())
    json_categories = set(json_data.keys())
    
    print(f"\nExcel TOPIC : {len(excel_topics)}")
    print(f"JSON category : {len(json_categories)}")
    
    exact_match = excel_topics & json_categories
    print(f" : {len(exact_match)}/{len(excel_topics)}")
    
    return matched, excel_only, json_only

def analyze_edge_cases(excel_path):
    """   edge case """
    
    print("\n" + "=" * 80)
    print("Edge Case  ")
    print("=" * 80)
    
    df = pd.read_excel(excel_path)
    
    null_answers = df[df['Correct Answer'].isna()]
    print(f"\n  : {len(null_answers)}")
    
    num_df = df[df['Question Type'] == 'NUM']
    non_numeric_num = []
    
    for _, row in num_df.iterrows():
        answer = str(row['Correct Answer'])
        if not re.match(r'^[\d.,\-\s:toTOR]+$', answer):
            non_numeric_num.append(row)
    
    print(f"\nNUM   : {len(non_numeric_num)}")
    if non_numeric_num:
        print(":")
        for row in non_numeric_num[:10]:
            print(f"  {row['Question Info']:20s} → '{row['Correct Answer']}'")

# ============================================================================
# ============================================================================

def main():
    """  """
    
    excel_path = Path(EXCEL_PATH)
    json_path = Path(JSON_PATH)
    
    if not excel_path.exists():
        print(f"❌ Excel    : {excel_path}")
        print(f"\n : {Path.cwd()}")
        return
    
    if not json_path.exists():
        print(f"❌ JSON    : {json_path}")
        print(f"\n : {Path.cwd()}")
        return
    
    print("MaScQA    \n")
    
    df = analyze_answer_formats(excel_path)
    
    matched, excel_only, json_only = check_question_id_matching(excel_path, json_path)
    
    analyze_edge_cases(excel_path)
    
    print("\n" + "=" * 80)
    print(" ")
    print("=" * 80)
    print(f"\n :")
    print(f"  python prepare_dataset.py")

if __name__ == "__main__":
    main()
