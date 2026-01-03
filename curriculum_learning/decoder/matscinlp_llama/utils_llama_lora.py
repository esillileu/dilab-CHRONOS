"""
Unified utilities for Llama SFT (Supervised Fine-Tuning) on MatSciNLP.
Combines functionality from utils.py and utils_llama_g.py with:
- Stacked LoRA support
- Fixed train/test split with seed
- test_size parameter support
"""

import pandas as pd
import numpy as np
import torch
import json
import os
import random
from typing import Dict, List, Optional, Tuple, Any
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


# ============================================================================
# Constants
# ============================================================================

QUESTION_TYPE_DICT = {'ner': 0, 'pc': 1, 'rc': 2, 'ee': 3, 'sar': 4, 'sc': 5, 'sf': 6}
DEFAULT_SAMPLE_NUM = 2

# Default dataset directory - can be overridden via argument
dir_path = './dataset'

# ============================================================================
# Dataset Class
# ============================================================================

class LlamaDataset(Dataset):
    """Simple dataset wrapper for tokenized Llama data."""
    
    def __init__(self, data_list: List[Dict]):
        self.data = data_list
    
    def __getitem__(self, idx: int) -> Dict:
        return self.data[idx]
    
    def __len__(self) -> int:
        return len(self.data)


# ============================================================================
# Data Loading Functions (from utils.py)
# ============================================================================

def load_matscholar(explanation: int = 0, res_dict: Dict = None, dir_path: str = DEFAULT_DIR_PATH) -> Tuple:
    path = f'{dir_path}/matscholar.json'
    df = pd.read_json(path, orient='split')
    text_list, question_list, answer_list, qtype_list = [], [], [], []
    tokens = df['tokens'].tolist()
    labels = df['labels'].tolist()
    explanation_type = res_dict['explanation_type']
    
    exp_sent, exp_token, exp_label = '', '', ''
    if explanation_type == 'example':
        idx = random.randint(0, len(labels) - 1)
        exp_sent = tokens[idx]
        ann = labels[idx]
        for k, v in ann.items():
            if v != "O":
                exp_token, exp_label = k, v
                break
    
    for text, ann in zip(tokens, labels):
        for k, v in ann.items():
            if v != "O":
                text_list.append(text)
                if explanation == 0:
                    question_list.append(f'named entity recognition \t {k}')
                else:
                    if explanation_type == 'choice':
                        candidates = res_dict['t_type_set']
                        exp_text = 'choices : ' + ','.join(candidates)
                        question_list.append(f'named entity recognition \t {k}. {exp_text}')
                    elif explanation_type == 'schema':
                        question_list.append(f'named entity recognition \t {k}. schema: <entity type>')
                    elif explanation_type == 'example':
                        candidates = res_dict['t_type_set']
                        exp_text = 'choices : ' + ','.join(candidates)
                        question_list.append(
                            f'named entity recognition \t {k}.  1. schema: <entity type> 2. choices {exp_text}. '
                            f'3. example: text: {exp_sent} named entity recognition \t {exp_token} answer: {exp_label}'
                        )
                    else:
                        raise ValueError('invalid explanation type')
                answer_list.append(v)
                qtype_list.append(QUESTION_TYPE_DICT['ner'])
    
    return (text_list, question_list, answer_list, qtype_list)


def load_sofc_token(explanation: int = 0, res_dict: Dict = None, dir_path: str = DEFAULT_DIR_PATH) -> Tuple:
    path = f'{dir_path}/sofc_token.json'
    df = pd.read_json(path, orient='split')
    text_list, question_list, answer_list, qtype_list = [], [], [], []
    tokens = df['tokens'].tolist()
    token_labels = df['token_labels'].tolist()
    slot_labels = df['slot_labels'].tolist()
    explanation_type = res_dict['explanation_type']
    
    exp_sent, exp_token, exp_slot = '', '', ''
    exp_token_label, exp_slot_label = '', ''
    
    if explanation_type == 'example':
        idx = random.randint(0, len(slot_labels) - 1)
        exp_sent = ' '.join(tokens[idx])
        for t, l, s in zip(tokens[idx], token_labels[idx], slot_labels[idx]):
            if l == "O" or s == "O":
                continue
            exp_token, exp_token_label = t, l
            exp_slot, exp_slot_label = t, s
            break
    
    for token, label, slot in zip(tokens, token_labels, slot_labels):
        text = ' '.join(token)
        for t, l, s in zip(token, label, slot):
            if l != "O":
                text_list.append(text)
                if explanation == 0:
                    question_list.append(f'named entity recognition \t {t}')
                else:
                    if explanation_type == 'choice':
                        candidates = res_dict['t_type_set']
                        exp_text = 'choices : ' + ','.join(candidates)
                        question_list.append(f'named entity recognition \t {t}. {exp_text}')
                    elif explanation_type == 'schema':
                        question_list.append(f'named entity recognition \t {t}. schema: <entity type>')
                    elif explanation_type == 'example':
                        candidates = res_dict['t_type_set']
                        exp_text = 'choices : ' + ','.join(candidates)
                        question_list.append(
                            f'named entity recognition \t {t}.  1. schema: <entity type> 2. choices {exp_text}. '
                            f'3. example: text: {exp_sent} named entity recognition \t {exp_token} answer: {exp_token_label}'
                        )
                    else:
                        raise ValueError('invalid explanation type')
                answer_list.append(l)
                qtype_list.append(QUESTION_TYPE_DICT['ner'])
            
            if s != "O":
                text_list.append(text)
                if explanation == 0:
                    question_list.append(f'slot filling \t {t}')
                else:
                    if explanation_type == 'choice':
                        candidates = res_dict['sf_type_set']
                        exp_text = 'choices : ' + ','.join(candidates)
                        question_list.append(f'slot filling \t {t}. {exp_text}')
                    elif explanation_type == 'schema':
                        question_list.append(f'slot filling \t {t}. schema: <slot text>')
                    elif explanation_type == 'example':
                        candidates = res_dict['sf_type_set']
                        exp_text = 'choices : ' + ','.join(candidates)
                        question_list.append(
                            f'slot filling \t {t}.  1. schema: <slot text> 2. choices {exp_text}. '
                            f'3. example: text: {exp_sent} slot filling \t {exp_token} answer: {exp_token_label}'
                        )
                    else:
                        raise ValueError('invalid explanation type')
                answer_list.append(s)
                qtype_list.append(QUESTION_TYPE_DICT['sf'])
    
    return (text_list, question_list, answer_list, qtype_list)


def load_synthesis_procedures(explanation: int = 0, res_dict: Dict = None, dir_path: str = DEFAULT_DIR_PATH) -> Tuple:
    path = f'{dir_path}/synthesis_procedures.json'
    with open(path) as f:
        data_dict = json.load(f)
    items = data_dict['data']
    text_list, question_list, answer_list, qtype_list = [], [], [], []
    explanation_type = res_dict['explanation_type']
    
    exp_text, exp_entity_name, exp_entity_type = '', '', ''
    exp_args, exp_relation_type = [], ''
    exp_event_struc, exp_trigger = [], ''
    
    if explanation_type == 'example' and len(items) > 0:
        idx = random.randint(0, len(items) - 1)
        item = items[idx]
        exp_text = item['text']
        for key, value in item['t_span_dict'].items():
            l, r = value[0], value[1]
            exp_entity_name = exp_text[l:r]
            exp_entity_type = item['t_type_dict'][key]
            break
        for key, value in item['r_args_dict'].items():
            exp_args = []
            for e in value:
                if e[0] == 'T':
                    l, r = item['t_span_dict'][e]
                else:
                    l, r = item['t_span_dict'][item['e_trig_dict'][e]]
                exp_args.append(exp_text[l:r].replace(',', ''))
            exp_relation_type = item['r_type_dict'][key]
            break
        for key, value in item['e_trig_dict'].items():
            exp_event_struc = []
            l, r = item['t_span_dict'][value]
            exp_trigger = exp_text[l:r]
            for arg in item['e_args_dict'][key]:
                l, r = item['t_span_dict'][arg[1]]
                exp_event_struc.append(
                    str(exp_text[l:r]).replace(',', '').replace(':', '') + ":" +
                    str(arg[0]).replace(',', '').replace(':', '')
                )
            if len(exp_event_struc) == 0:
                exp_event_struc.append('none:none')
            break
    
    for item in items:
        text = item['text']
        # NER
        for key, value in item['t_span_dict'].items():
            l, r = value[0], value[1]
            entity_name = text[l:r]
            entity_type = item['t_type_dict'][key]
            text_list.append(text)
            if explanation == 0:
                question_list.append(f'named entity recognition:{entity_name}')
            else:
                if explanation_type == 'choice':
                    candidates = res_dict['t_type_set']
                    exp_t = 'choices : ' + ','.join(candidates)
                    question_list.append(f'named entity recognition \t {entity_name}. {exp_t}')
                elif explanation_type == 'schema':
                    question_list.append(f'named entity recognition \t {entity_name}. schema: <entity type>')
                elif explanation_type == 'example':
                    candidates = res_dict['t_type_set']
                    exp_t = 'choices : ' + ','.join(candidates)
                    question_list.append(
                        f'named entity recognition \t {entity_name}.  1. schema: <entity type> 2. choices {exp_t}. '
                        f'3. example: {exp_text} named entity recognition \t {exp_entity_name} answer: {exp_entity_type}'
                    )
                else:
                    raise ValueError('invalid explanation type')
            answer_list.append(entity_type)
            qtype_list.append(QUESTION_TYPE_DICT['ner'])
        
        # Relation Classification
        for key, value in item['r_args_dict'].items():
            args = []
            for e in value:
                if e[0] == 'T':
                    l, r = item['t_span_dict'][e]
                else:
                    l, r = item['t_span_dict'][item['e_trig_dict'][e]]
                args.append(text[l:r].replace(',', ''))
            relation_type = item['r_type_dict'][key]
            text_list.append(text)
            if explanation == 0:
                question_list.append('relation classification' + '\t' + ','.join(args))
            else:
                if explanation_type == 'choice':
                    candidates = res_dict['r_type_set']
                    exp_t = ' choices : ' + ','.join(candidates)
                    question_list.append('relation classification' + '\t' + ','.join(args) + exp_t)
                elif explanation_type == 'schema':
                    question_list.append('relation classification' + '\t' + ','.join(args) + ' schema: <relation type>')
                elif explanation_type == 'example':
                    candidates = res_dict['r_type_set']
                    exp_t = ' choices : ' + ','.join(candidates)
                    try:
                        question_list.append(
                            f'relation classification\t{",".join(args)} 1. schema: <relation type> 2. choices{exp_t} '
                            f'3. example: {exp_text} relation classification \t {exp_args[0]} {exp_args[1]} answer: {exp_relation_type}'
                        )
                    except:
                        question_list.append(
                            f'relation classification\t{",".join(args)} 1. schema: <relation type> 2. choices{exp_t}'
                        )
                else:
                    raise ValueError('invalid explanation type')
            answer_list.append(relation_type)
            qtype_list.append(QUESTION_TYPE_DICT['rc'])
        
        # Event Extraction
        for key, value in item['e_trig_dict'].items():
            event_struc = []
            l, r = item['t_span_dict'][value]
            trigger = text[l:r]
            for arg in item['e_args_dict'][key]:
                l, r = item['t_span_dict'][arg[1]]
                event_struc.append(
                    str(text[l:r]).replace(',', '').replace(':', '') + ":" +
                    str(arg[0]).replace(',', '').replace(':', '')
                )
            text_list.append(text)
            if explanation == 0:
                question_list.append('event extraction' + '\t' + trigger)
            else:
                if explanation_type == 'choice':
                    candidates = res_dict['e_role_set']
                    exp_t = ' choices : ' + ','.join(candidates)
                    question_list.append('event extraction' + '\t' + trigger + exp_t)
                elif explanation_type == 'schema':
                    schema = '. schema: argument mask:role mask'
                    question_list.append('event extraction' + '\t' + trigger + schema)
                elif explanation_type == 'example':
                    candidates = res_dict['e_role_set']
                    exp_t = ' choices : ' + ','.join(candidates)
                    question_list.append(
                        f'event extraction \t {trigger}. 1. schema: argument mask:role mask 2. {exp_t}. '
                        f'3. example: {exp_text} event extraction \t {exp_trigger} answer: {",".join(exp_event_struc)}'
                    )
                else:
                    raise ValueError('invalid explanation type')
            if len(event_struc) == 0:
                event_struc.append('none:none')
            answer_list.append(','.join(event_struc))
            qtype_list.append(QUESTION_TYPE_DICT['ee'])
    
    return (text_list, question_list, answer_list, qtype_list)


def load_sc_comics(explanation: int = 0, res_dict: Dict = None, dir_path: str = DEFAULT_DIR_PATH) -> Tuple:
    path = f'{dir_path}/sc_comics.json'
    with open(path) as f:
        data_dict = json.load(f)
    items = data_dict['data']
    text_list, question_list, answer_list, qtype_list = [], [], [], []
    explanation_type = res_dict['explanation_type']
    
    exp_text, exp_entity_name, exp_entity_type = '', '', ''
    exp_args, exp_relation_type = [], ''
    exp_event_struc, exp_trigger = [], ''
    
    if explanation_type == 'example' and len(items) > 0:
        idx = random.randint(0, len(items) - 1)
        item = items[idx]
        exp_text = item['text']
        for key, value in item['t_span_dict'].items():
            l, r = value[0], value[1]
            exp_entity_name = exp_text[l:r]
            exp_entity_type = item['t_type_dict'][key]
            break
        for key, value in item['r_args_dict'].items():
            exp_args = []
            for e in value:
                if e[0] == 'T':
                    l, r = item['t_span_dict'][e]
                else:
                    l, r = item['t_span_dict'][item['e_trig_dict'][e]]
                exp_args.append(exp_text[l:r].replace(',', ''))
            exp_relation_type = item['r_type_dict'][key]
            break
        for key, value in item['e_trig_dict'].items():
            exp_event_struc = []
            l, r = item['t_span_dict'][value]
            exp_trigger = exp_text[l:r]
            for arg in item['e_args_dict'][key]:
                l, r = item['t_span_dict'][arg[1]]
                exp_event_struc.append(
                    str(exp_text[l:r]).replace(',', '').replace(':', '') + ":" +
                    str(arg[0]).replace(',', '').replace(':', '')
                )
            if len(exp_event_struc) == 0:
                exp_event_struc.append('none:none')
            break
    
    for item in items:
        text = item['text']
        # NER
        for key, value in item['t_span_dict'].items():
            l, r = value[0], value[1]
            entity_name = text[l:r]
            entity_type = item['t_type_dict'][key]
            text_list.append(text)
            if explanation == 0:
                question_list.append(f'named entity recognition:{entity_name}')
            else:
                if explanation_type == 'choice':
                    candidates = res_dict['t_type_set']
                    exp_t = 'choices : ' + ','.join(candidates)
                    question_list.append(f'named entity recognition \t {entity_name}. {exp_t}')
                elif explanation_type == 'schema':
                    question_list.append(f'named entity recognition \t {entity_name}. schema: <entity type>')
                elif explanation_type == 'example':
                    candidates = res_dict['t_type_set']
                    exp_t = 'choices : ' + ','.join(candidates)
                    question_list.append(
                        f'named entity recognition \t {entity_name}. 1. schema: <entity type> 2. {exp_t}. '
                        f'3. example: {exp_text} named entity recognition \t {exp_entity_name} answer: {exp_entity_type}'
                    )
                else:
                    raise ValueError('invalid explanation type')
            answer_list.append(entity_type)
            qtype_list.append(QUESTION_TYPE_DICT['ner'])
        
        # Relation Classification
        for key, value in item['r_args_dict'].items():
            args = []
            for e in value:
                if e[0] == 'T':
                    l, r = item['t_span_dict'][e]
                else:
                    l, r = item['t_span_dict'][item['e_trig_dict'][e]]
                args.append(text[l:r].replace(',', ''))
            relation_type = item['r_type_dict'][key]
            text_list.append(text)
            if explanation == 0:
                question_list.append('relation classification' + '\t' + ','.join(args))
            else:
                if explanation_type == 'choice':
                    candidates = res_dict['r_type_set']
                    exp_t = ' choices : ' + ','.join(candidates)
                    question_list.append('relation classification' + '\t' + ','.join(args) + exp_t)
                elif explanation_type == 'schema':
                    question_list.append('relation classification' + '\t' + ','.join(args) + ' schema: <relation type>')
                elif explanation_type == 'example':
                    candidates = res_dict['r_type_set']
                    exp_t = ' choices : ' + ','.join(candidates)
                    try:
                        question_list.append(
                            f'relation classification\t{",".join(args)} 1. schema: <relation type> 2. choices{exp_t} '
                            f'3. example: {exp_text} relation classification \t {exp_args[0]} {exp_args[1]} answer: {exp_relation_type}'
                        )
                    except:
                        question_list.append(
                            f'relation classification\t{",".join(args)} 1. schema: <relation type> 2. choices{exp_t}'
                        )
                else:
                    raise ValueError('invalid explanation type')
            answer_list.append(relation_type)
            qtype_list.append(QUESTION_TYPE_DICT['rc'])
        
        # Event Extraction
        for key, value in item['e_trig_dict'].items():
            event_struc = []
            l, r = item['t_span_dict'][value]
            trigger = text[l:r]
            for arg in item['e_args_dict'][key]:
                l, r = item['t_span_dict'][arg[1]]
                event_struc.append(
                    str(text[l:r]).replace(',', '').replace(':', '') + ":" +
                    str(arg[0]).replace(',', '').replace(':', '')
                )
            text_list.append(text)
            if explanation == 0:
                question_list.append('event extraction' + '\t' + trigger)
            else:
                if explanation_type == 'choice':
                    candidates = res_dict['e_role_set']
                    exp_t = ' choices : ' + ','.join(candidates)
                    question_list.append('event extraction' + '\t' + trigger + exp_t)
                elif explanation_type == 'schema':
                    schema = '. schema: argument mask:role mask'
                    question_list.append('event extraction' + '\t' + trigger + schema)
                elif explanation_type == 'example':
                    candidates = res_dict['e_role_set']
                    exp_t = ' choices : ' + ','.join(candidates)
                    question_list.append(
                        f'event extraction \t {trigger}. 1. schema: argument mask:role mask 2. {exp_t}. '
                        f'3. example: {exp_text} event extraction \t {exp_trigger} answer: {",".join(exp_event_struc)}'
                    )
                else:
                    raise ValueError('invalid explanation type')
            if len(event_struc) == 0:
                event_struc.append('none:none')
            answer_list.append(','.join(event_struc))
            qtype_list.append(QUESTION_TYPE_DICT['ee'])
    
    return (text_list, question_list, answer_list, qtype_list)


def load_glass(explanation: int = 0, res_dict: Dict = None, dir_path: str = DEFAULT_DIR_PATH) -> Tuple:
    path = f'{dir_path}/glass_non_glass.json'
    df = pd.read_json(path, orient='split')
    text_list, question_list, answer_list, qtype_list = [], [], [], []
    
    # [수정됨] 기존 utils.py와 동일하게 'Abstract', 'Label' 컬럼 사용
    texts = df['Abstract'].tolist()
    labels = df['Label'].tolist()
    
    explanation_type = res_dict['explanation_type']
    
    exp_text, exp_label = '', ''
    if explanation_type == 'example':
        idx = random.randint(0, len(texts) - 1)
        exp_text = texts[idx]
        exp_label = 'yes' if labels[idx] == 1 else 'no'
    
    for text, label in zip(texts, labels):
        label_str = 'yes' if label == 1 else 'no'
        text_list.append(text)
        if explanation == 0:
            question_list.append('sentence classification')
        else:
            if explanation_type == 'choice':
                question_list.append('sentence classification. choices: yes,no')
            elif explanation_type == 'schema':
                question_list.append('sentence classification. schema: yes or no')
            elif explanation_type == 'example':
                question_list.append(
                    f'sentence classification. 1. schema: yes or no. 2. choices: yes,no. '
                    f'3. example: {exp_text} sentence classification answer: {exp_label}'
                )
            else:
                raise ValueError('invalid explanation type')
        answer_list.append(label_str)
        qtype_list.append(QUESTION_TYPE_DICT['sc'])
    
    return (text_list, question_list, answer_list, qtype_list)


def load_re(explanation: int = 0, res_dict: Dict = None, dir_path: str = DEFAULT_DIR_PATH) -> Tuple:
    # [Fix] JSON Lines 파일이므로 read_json 대신 줄 단위 처리가 필요함
    path = f'{dir_path}/structured_re.json'
    with open(path, "r", encoding="utf-8") as f:
        data = f.read().strip().split('\n')
        
    text_list, question_list, answer_list, qtype_list = [], [], [], []
    explanation_type = res_dict['explanation_type']
    
    exp_text, exp_span, exp_label = '', '', ''
    if explanation_type == 'example':
        idx = random.randint(0, len(data) - 1)
        line = data[idx]
        j = json.loads(line)
        exp_text = j['sentText']
        # 예시 생성을 위한 첫 번째 관계 추출
        if j['relationMentions']:
            rel = j['relationMentions'][0]
            exp_span = f"{rel['arg1Text']},{rel['arg2Text']}"
            exp_label = rel['relText']
    
    for line in data:
        j = json.loads(line)
        text = j['sentText']
        for rel in j['relationMentions']:
            args = [rel['arg1Text'], rel['arg2Text']]
            answer = rel['relText']
            
            text_list.append(text)
            if explanation == 0:
                question_list.append('relation classification' + '\t' + ','.join(args))
            else:
                if explanation_type == 'choice':
                    candidates = res_dict['r_type_set']
                    exp_t = ' choices : ' + ','.join(candidates)
                    question_list.append('relation classification' + '\t' + ','.join(args) + exp_t)
                elif explanation_type == 'schema':
                    question_list.append('relation classification' + '\t' + ','.join(args) + ' schema: <relation type>')
                elif explanation_type == 'example':
                    candidates = res_dict['r_type_set']
                    exp_t = ' choices : ' + ','.join(candidates)
                    try:
                        question_list.append(
                            f'relation classification\t{",".join(args)} 1. schema: <relation type> 2. choices{exp_t} '
                            f'3. example: {exp_text} relation classification \t {exp_span} answer: {exp_label}'
                        )
                    except:
                        # 예시가 제대로 생성되지 않은 경우 fallback
                        question_list.append(
                            f'relation classification\t{",".join(args)} 1. schema: <relation type> 2. choices{exp_t}'
                        )
                else:
                    raise ValueError('invalid explanation type')
            answer_list.append(answer)
            qtype_list.append(QUESTION_TYPE_DICT['rc'])
    
    return (text_list, question_list, answer_list, qtype_list)


def load_synthesis_actions(explanation: int = 0, res_dict: Dict = None, dir_path: str = DEFAULT_DIR_PATH) -> Tuple:
    # [Fix] 일반 JSON 포맷이므로 pd.read_json(orient='split') 대신 json.load 사용
    path = f'{dir_path}/synthesis_actions.json'
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    text_list, question_list, answer_list, qtype_list = [], [], [], []
    explanation_type = res_dict['explanation_type']
    
    exp_sent, exp_token, exp_label = '', '', ''
    if explanation_type == 'example':
        idx = random.randint(0, len(data) - 1)
        j = data[idx]
        exp_sent = j['sentence']
        for ann in j['annotations']:
            token = ann['token']
            tag = ann['tag']
            if len(tag) > 0:
                exp_token = token
                exp_label = tag
                break
    
    for j in data:
        text = j['sentence']
        for ann in j['annotations']:
            token = ann['token']
            tag = ann['tag']
            if len(tag) == 0:
                continue
            
            text_list.append(text)
            if explanation == 0:
                question_list.append(f'synthesis action retrieval \t {token}')
            else:
                if explanation_type == 'choice':
                    candidates = res_dict['sar_set']
                    exp_t = 'choices : ' + ','.join(candidates)
                    question_list.append(f'synthesis action retrieval \t {token}. {exp_t}')
                elif explanation_type == 'schema':
                    question_list.append(f'synthesis action retrieval \t {token}. schema: <action type>')
                elif explanation_type == 'example':
                    candidates = res_dict['sar_set']
                    exp_t = 'choices : ' + ','.join(candidates)
                    question_list.append(
                        f'synthesis action retrieval \t {token}. 1. schema: <action type> 2. {exp_t}. '
                        f'3. example: {exp_sent} synthesis action retrieval \t {exp_token} answer: {exp_label}'
                    )
                else:
                    raise ValueError('invalid explanation type')
            answer_list.append(tag)
            qtype_list.append(QUESTION_TYPE_DICT['sar'])
    
    return (text_list, question_list, answer_list, qtype_list)


def load_sofc_sent(explanation: int = 0, res_dict: Dict = None, dir_path: str = DEFAULT_DIR_PATH) -> Tuple:
    path = f'{dir_path}/sofc_sent.json'
    df = pd.read_json(path, orient='split')
    text_list, question_list, answer_list, qtype_list = [], [], [], []
    
    # [수정됨] 기존 utils.py와 동일하게 'sents', 'sent_labels' 컬럼 사용
    sents = df['sents'].tolist()
    labels = df['sent_labels'].tolist()
    
    explanation_type = res_dict['explanation_type']
    
    exp_sent, exp_label = '', ''
    if explanation_type == 'example':
        idx = random.randint(0, len(sents) - 1)
        exp_sent = sents[idx]
        exp_label = 'yes' if labels[idx] == 1 else 'no'
    
    for sent, label in zip(sents, labels):
        label_str = 'yes' if label == 1 else 'no'
        text_list.append(sent)
        if explanation == 0:
            question_list.append('paragraph classification')
        else:
            if explanation_type == 'choice':
                question_list.append('paragraph classification. choices: yes,no')
            elif explanation_type == 'schema':
                question_list.append('paragraph classification. schema: yes or no')
            elif explanation_type == 'example':
                question_list.append(
                    f'paragraph classification. 1. schema: yes or no. 2. choices: yes,no. '
                    f'3. example: {exp_sent} paragraph classification answer: {exp_label}'
                )
            else:
                raise ValueError('invalid explanation type')
        answer_list.append(label_str)
        qtype_list.append(QUESTION_TYPE_DICT['pc'])
    
    return (text_list, question_list, answer_list, qtype_list)


# ============================================================================
# Data Formatting Functions
# ============================================================================

def format_data(
    datasets: List[str],
    tasks: List[int],
    explanation: int = 1,
    res_dict: Dict = None,
    lower: bool = True,
    dir_path: str = DEFAULT_DIR_PATH
) -> pd.DataFrame:
    """Load and format all datasets into a single DataFrame."""
    processed_data = {'texts': [], 'questions': [], 'answers': [], 'qtypes': []}
    
    dataset_loaders = {
        'matscholar.json': load_matscholar,
        'sofc_token.json': load_sofc_token,
        'synthesis_procedures.json': load_synthesis_procedures,
        'sc_comics.json': load_sc_comics,
        'glass_non_glass.json': load_glass,
        'structured_re.json': load_re,
        'synthesis_actions.json': load_synthesis_actions,
        'sofc_sent.json': load_sofc_sent,
    }
    
    for dataset in datasets:
        if dataset in dataset_loaders:
            text_list, question_list, answer_list, qtype_list = dataset_loaders[dataset](
                explanation, res_dict, dir_path
            )
            processed_data['texts'] += text_list
            processed_data['questions'] += question_list
            processed_data['answers'] += answer_list
            processed_data['qtypes'] += qtype_list
            print(f'[Data] {dataset}: {len(text_list)} samples loaded')
    
    df = pd.DataFrame(processed_data)
    df = df.loc[df['qtypes'].isin(tasks)]
    
    if lower:
        df['texts'] = df['texts'].apply(lambda x: x.lower())
        df['questions'] = df['questions'].apply(lambda x: x.lower())
        df['answers'] = df['answers'].apply(lambda x: x.lower())
    
    return df


def get_res_dict(df: pd.DataFrame) -> Dict:
    """Build result dictionary with answer mappings for each task type."""
    res_dict = {}
    
    for qtype in df['qtypes'].unique():
        tmp_df = df[df.qtypes == qtype]
        
        if qtype == 0:  # NER
            answer_set = [x.lower().strip().replace(' ', '') for x in tmp_df['answers'].unique()]
            answer_map = dict(zip(answer_set, list(range(len(answer_set)))))
            res_dict['t_type_set'] = answer_set
            res_dict['t_type_dict'] = answer_map
        
        elif qtype == 1:  # Paragraph Classification
            res_dict['pc_type_dict'] = {'yes': 1, 'no': 0}
            res_dict['pc_type_set'] = ['yes', 'no']
        
        elif qtype == 2:  # Relation Classification
            answer_set = [x.lower().strip().replace(' ', '') for x in tmp_df['answers'].unique()]
            answer_map = dict(zip(answer_set, list(range(len(answer_set)))))
            res_dict['r_type_set'] = answer_set
            res_dict['r_type_dict'] = answer_map
        
        elif qtype == 3:  # Event Extraction
            answers = tmp_df['answers'].tolist()
            unique_types = set()
            for answer in answers:
                for args in answer.split(','):
                    unique_types.add(args.split(':')[1])
            answer_set = [x.lower().strip().replace(' ', '') for x in unique_types]
            answer_map = dict(zip(answer_set, list(range(len(answer_set)))))
            res_dict['e_role_set'] = answer_set
            res_dict['e_role_dict'] = answer_map
        
        elif qtype == 4:  # Synthesis Action Retrieval
            answer_set = [x.lower().strip().replace(' ', '') for x in tmp_df['answers'].unique()]
            answer_map = dict(zip(answer_set, list(range(len(answer_set)))))
            res_dict['sar_set'] = answer_set
            res_dict['sar_dict'] = answer_map
        
        elif qtype == 5:  # Sentence Classification
            res_dict['sc_type_dict'] = {'yes': 1, 'no': 0}
            res_dict['sc_type_set'] = ['yes', 'no']
        
        elif qtype == 6:  # Slot Filling
            answer_set = [x.lower().strip().replace(' ', '') for x in tmp_df['answers'].unique()]
            answer_map = dict(zip(answer_set, list(range(len(answer_set)))))
            res_dict['sf_type_set'] = answer_set
            res_dict['sf_type_dict'] = answer_map
    
    return res_dict


# ============================================================================
# Data Splitting Functions (Enhanced with test_size support)
# ============================================================================

def split_data_fixed(
    df: pd.DataFrame,
    train_size: float,
    test_size: Optional[float] = None,
    seed: int = 42,
    stratify_by_qtype: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data with fixed seed for reproducibility.
    
    Args:
        df: Input DataFrame
        train_size: Ratio of data for training (e.g., 0.2 = 20%)
        test_size: Ratio of data for testing (e.g., 0.2 = 20%)
                   If None, use all remaining data after train split
        seed: Random seed for reproducibility
        stratify_by_qtype: Whether to stratify split by question type
    
    Returns:
        train_df, test_df
    
    Example:
        train_size=0.2, test_size=0.2 → 20% train, 20% test, 60% unused
        train_size=0.2, test_size=None → 20% train, 80% test
    """
    np.random.seed(seed)
    random.seed(seed)
    
    if stratify_by_qtype:
        train_dfs, test_dfs = [], []
        
        for qtype in df['qtypes'].unique():
            tmp_df = df[df.qtypes == qtype].reset_index(drop=True)
            n = len(tmp_df)
            
            # Shuffle indices with fixed seed
            indices = np.random.permutation(n)
            
            n_train = max(1, int(n * train_size))
            
            if test_size is not None:
                n_test = max(1, int(n * test_size))
                train_indices = indices[:n_train]
                test_indices = indices[n_train:n_train + n_test]
            else:
                train_indices = indices[:n_train]
                test_indices = indices[n_train:]
            
            train_dfs.append(tmp_df.iloc[train_indices])
            test_dfs.append(tmp_df.iloc[test_indices])
            
            print(f'[Split] qtype={qtype}: total={n}, train={len(train_indices)}, test={len(test_indices)}')
        
        train_df = pd.concat(train_dfs, ignore_index=True)
        test_df = pd.concat(test_dfs, ignore_index=True)
    else:
        n = len(df)
        indices = np.random.permutation(n)
        
        n_train = int(n * train_size)
        
        if test_size is not None:
            n_test = int(n * test_size)
            train_indices = indices[:n_train]
            test_indices = indices[n_train:n_train + n_test]
        else:
            train_indices = indices[:n_train]
            test_indices = indices[n_train:]
        
        train_df = df.iloc[train_indices].reset_index(drop=True)
        test_df = df.iloc[test_indices].reset_index(drop=True)
    
    return train_df, test_df


def split_data(
    df: pd.DataFrame,
    setting: str = 'low_resource',
    train_size: float = 0.05,
    even_split: bool = False,
    test_size: Optional[float] = None,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data according to setting (compatible with original utils.py).
    
    Enhanced with:
    - test_size parameter for fixed test set ratio
    - seed parameter for reproducibility
    
    Args:
        df: Input DataFrame
        setting: 'low_resource' or 'ood'
        train_size: Training data ratio
        even_split: Whether to split evenly across answer types
        test_size: If provided, use fixed test ratio (new feature)
        seed: Random seed for reproducibility
    
    Returns:
        train_df, test_df
    """
    # If test_size is provided, use the new fixed split logic
    if test_size is not None:
        print(f'[Split] Using fixed split: train={train_size}, test={test_size}, seed={seed}')
        return split_data_fixed(df, train_size, test_size, seed, stratify_by_qtype=True)
    
    # Otherwise, use original split logic for backward compatibility
    np.random.seed(seed)
    random.seed(seed)
    
    train_df, test_df = None, None
    
    if setting == 'ood':
        train_df_list, test_df_list = [], []
        for qtype in df['qtypes'].unique():
            tmp_df = df[df.qtypes == qtype]
            print(f'qtype = {qtype} datasize = {len(tmp_df)}')
            
            if qtype in [0, 2, 4, 6]:
                unique_answers = list(tmp_df['answers'].unique())
                train_answers, test_answers = train_test_split(
                    unique_answers, train_size=train_size, random_state=seed
                )
                train_df_list.append(tmp_df.loc[tmp_df['answers'].isin(train_answers)])
                test_df_list.append(tmp_df.loc[tmp_df['answers'].isin(test_answers)])
            elif qtype == 3:
                answers = tmp_df['answers'].tolist()
                unique_types = set()
                for answer in answers:
                    for args in answer.split(','):
                        unique_types.add(args.split(':')[1])
                train_answers, test_answers = train_test_split(
                    list(unique_types), train_size=train_size, random_state=seed
                )
                
                def isin_train(x):
                    for args in x.split(','):
                        if args.split(':')[1] in train_answers:
                            return True
                    return False
                
                def isin_test(x):
                    for args in x.split(','):
                        if args.split(':')[1] in test_answers:
                            return True
                    return False
                
                train_df_list.append(tmp_df.loc[tmp_df['answers'].apply(isin_train)])
                test_df_list.append(tmp_df.loc[tmp_df['answers'].apply(isin_test)])
            else:
                tmp_train_df, tmp_test_df = train_test_split(
                    tmp_df, train_size=train_size, random_state=seed
                )
                train_df_list.append(tmp_train_df)
                test_df_list.append(tmp_test_df)
        
        train_df = pd.concat(train_df_list, ignore_index=True)
        test_df = pd.concat(test_df_list, ignore_index=True)
    
    elif setting == 'low_resource':
        if not even_split:
            train_df_list, test_df_list = [], []
            for qtype in df['qtypes'].unique():
                tmp_df = df[df.qtypes == qtype]
                tmp_train_df, tmp_test_df = train_test_split(
                    tmp_df, train_size=train_size, random_state=seed
                )
                train_df_list.append(tmp_train_df)
                test_df_list.append(tmp_test_df)
                print(f'qtype = {qtype} datasize = {len(tmp_df)}')
            train_df = pd.concat(train_df_list, ignore_index=True)
            test_df = pd.concat(test_df_list, ignore_index=True)
        else:
            train_df_list, test_df_list = [], []
            for qtype in df['qtypes'].unique():
                tmp_df = df[df.qtypes == qtype]
                if qtype in [0, 1, 2, 4, 5, 6]:
                    unique_answers = list(tmp_df['answers'].unique())
                    for answer in unique_answers:
                        tmp_df_2 = tmp_df.loc[tmp_df['answers'] == answer]
                        if len(tmp_df_2) * train_size > 1:
                            tmp_train_df, tmp_test_df = train_test_split(
                                tmp_df_2, train_size=train_size, random_state=seed
                            )
                        else:
                            tmp_train_df, tmp_test_df = train_test_split(
                                tmp_df_2, train_size=DEFAULT_SAMPLE_NUM, random_state=seed
                            )
                        train_df_list.append(tmp_train_df)
                        test_df_list.append(tmp_test_df)
                else:
                    answers = tmp_df['answers'].tolist()
                    unique_types = set()
                    for answer in answers:
                        for args in answer.split(','):
                            unique_types.add(args.split(':')[1])
                    
                    def is_type(x, unique_type):
                        for args in x.split(','):
                            if args.split(':')[1] == unique_type:
                                return True
                        return False
                    
                    for unique_type in unique_types:
                        tmp_df_2 = tmp_df.loc[tmp_df['answers'].apply(lambda x: is_type(x, unique_type))]
                        if len(tmp_df_2) * train_size > 1:
                            tmp_train_df, tmp_test_df = train_test_split(
                                tmp_df_2, train_size=train_size, random_state=seed
                            )
                        else:
                            tmp_train_df, tmp_test_df = train_test_split(
                                tmp_df_2, train_size=DEFAULT_SAMPLE_NUM, random_state=seed
                            )
                        train_df_list.append(tmp_train_df)
                        test_df_list.append(tmp_test_df)
            
            train_df = pd.concat(train_df_list, ignore_index=True)
            test_df = pd.concat(test_df_list, ignore_index=True)
    else:
        raise ValueError(f'Invalid setting: {setting}')
    
    return train_df, test_df


# ============================================================================
# Tokenization Functions (for Llama)
# ============================================================================

PROMPT_TEMPLATE = "### Instruction:\n{question}\n\n### Input:\n{text}\n\n### Response:\n"


def tokenize_llama(
    df: pd.DataFrame,
    max_length: int = 512,
    tokenizer: Any = None,
    is_train: bool = True
) -> List[Dict]:
    """
    Tokenize dataframe for Llama instruction tuning.
    
    Assumes tokenizer padding_side is already set by caller:
    - Train: right padding
    - Eval: left padding
    """
    dataset = []
    dropped_too_long = 0
    dropped_no_answer = 0
    
    texts = df['texts'].tolist()
    questions = df['questions'].tolist()
    answers = df['answers'].tolist()
    qtypes = df['qtypes'].tolist()
    
    for t, q, a, qtype in zip(texts, questions, answers, qtypes):
        prompt_text = PROMPT_TEMPLATE.format(question=q, text=t)
        target_text = f"{a}{tokenizer.eos_token}"
        
        if is_train:
            # === Training data (Right Padding) ===
            full_text = prompt_text + target_text
            
            # 1. Length check
            encoded_full = tokenizer(full_text, truncation=False)
            if len(encoded_full['input_ids']) > max_length:
                dropped_too_long += 1
                continue
            
            # 2. Apply padding
            encoded = tokenizer(
                full_text,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            
            input_ids = encoded['input_ids'][0]
            attention_mask = encoded['attention_mask'][0]
            labels = input_ids.clone()
            
            # 3. Label Masking
            prompt_encoded = tokenizer(prompt_text, truncation=False)
            prompt_len = len(prompt_encoded['input_ids'])
            
            if prompt_len < len(labels):
                labels[:prompt_len] = -100
            else:
                dropped_too_long += 1
                continue
            
            # Mask padding tokens
            labels[input_ids == tokenizer.pad_token_id] = -100
            
            # Check if any answer tokens remain
            if int((labels != -100).sum().item()) == 0:
                dropped_no_answer += 1
                continue
            
            dataset.append({
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'labels': labels,
                'qtype': qtype,
                'raw_ans': a
            })
        else:
            # === Evaluation data (Left Padding) ===
            encoded = tokenizer(
                prompt_text,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            
            dataset.append({
                'input_ids': encoded['input_ids'][0],
                'attention_mask': encoded['attention_mask'][0],
                'qtype': qtype,
                'raw_ans': a
            })
    
    if is_train and (dropped_too_long or dropped_no_answer):
        print(f"[tokenize_llama] Dropped: too_long={dropped_too_long}, no_answer={dropped_no_answer}")
    
    return dataset


# ============================================================================
# DataLoader Builder
# ============================================================================

def build_dataloader_llama(
    args: Any,
    tokenizer_train: Any,
    tokenizer_eval: Any,
    test_size: Optional[float] = None,
) -> Tuple[DataLoader, DataLoader, Dict]:
    """
    Build train and test dataloaders for Llama SFT.
    
    Args:
        args: Argument namespace with train_size, batch_size, etc.
        tokenizer_train: Tokenizer for training (right padding)
        tokenizer_eval: Tokenizer for evaluation (left padding)
        test_size: Optional fixed test set ratio
    
    Returns:
        train_loader, test_loader, res_dict
    
    Note:
        DATA_DIR is hardcoded in DEFAULT_DIR_PATH (기존 방식 유지)
    """
    datasets = [
        'matscholar.json', 'sofc_token.json', 'synthesis_procedures.json',
        'sc_comics.json', 'glass_non_glass.json', 'structured_re.json',
        'synthesis_actions.json', 'sofc_sent.json'
    ]
    tasks = [0, 1, 2, 3, 4, 5, 6]
    
    # 1. Load and format data (DEFAULT_DIR_PATH 사용 - 기존 방식)
    res_dict = {'explanation_type': args.explanation_type}
    df = format_data(datasets, tasks, explanation=True, res_dict=res_dict, lower=True, dir_path=DEFAULT_DIR_PATH)
    
    # Update res_dict with answer mappings
    res_dict = get_res_dict(df)
    res_dict['tokenizer'] = tokenizer_eval
    
    # 2. Split data
    seed = getattr(args, 'seed', 42)
    train_df, test_df = split_data(
        df,
        setting=args.setting,
        train_size=args.train_size,
        even_split=args.even_split,
        test_size=test_size,
        seed=seed
    )
    
    print(f'[Data] Train samples: {len(train_df)} | Test samples: {len(test_df)}')
    if test_size is not None:
        unused = len(df) - len(train_df) - len(test_df)
        print(f'[Data] Unused samples: {unused} ({unused/len(df)*100:.1f}%)')
    
    # 3. Tokenization
    train_data = tokenize_llama(train_df, args.max_length, tokenizer_train, is_train=True)
    test_data = tokenize_llama(test_df, args.max_length, tokenizer_eval, is_train=False)
    
    # 4. DataLoaders
    train_loader = DataLoader(
        LlamaDataset(train_data),
        batch_size=args.batch_size,
        shuffle=True
    )
    test_loader = DataLoader(
        LlamaDataset(test_data),
        batch_size=args.batch_size,
        shuffle=False
    )
    
    return train_loader, test_loader, res_dict