import pandas as pd
import numpy as np
import torch, json, os, time
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import AutoModel
from model import LanguageModel
from utils_eval import * 
import Levenshtein
from collections import defaultdict
import argparse
import datetime
import json
from logger import setup_logger
import logging
from tensorboardX import SummaryWriter
from transformers import AutoModelForTokenClassification
from transformers import AutoConfig, AutoModel, BertForMaskedLM
from transformers import BertConfig
from tqdm import tqdm
from pathlib import Path
import random

class Args(object):
    def __init__(self):
        super().__init__()
        parser = argparse.ArgumentParser()
        parser.add_argument('--max_length', default=512, type=float)
        parser.add_argument('--hidden_dim', default=768, type=int)
        parser.add_argument('--batch_size', default=2, type=int)
        parser.add_argument('--n_heads', default=8, type=int)
        parser.add_argument('--num_decoder_layer', default=3, type=int)
        
        # [변경] Probing은 수렴이 빠르므로 5 Epoch 정도면 충분 (속도 향상)
        parser.add_argument('--epoch', default=5, type=int) 
        
        parser.add_argument('--lr', default=2e-5, type=float)
        parser.add_argument('--log_interval', default=100, type=int)
        parser.add_argument('--explanation', default=True, action='store_true')
        parser.add_argument('--setting', default='low_resource', type=str)
        
        # [변경] 학습 데이터 비율 20% 고정
        parser.add_argument('--train_size', default=0.01, type=float) 
        # [추가] 평가 데이터 비율 20% 고정
        parser.add_argument('--test_size', default=0.99, type=float)
        
        parser.add_argument('--basemodel', default='bert', type=str)
        parser.add_argument('--explanation_type', default='schema', type=str)
        parser.add_argument('--even_split', default=False, action='store_true')
        parser.add_argument('--load_weight', default=None, type=str)
        
        # [변경] 평가용 스크립트이므로 기본값을 True로 설정 (실수 방지)
        parser.add_argument('--freeze_encoder', default=True, action='store_true', help='Freeze encoder parameters for linear probing')

        self.args = parser.parse_args()
        print('parse args = ', self.args)

        def to_json(self):
            return json.dumps(self, default=lambda o: o.__dict__)

args = Args().args

# 전역 변수 설정
MAX_LENGTH = args.max_length
HIDDEN_DIM = args.hidden_dim
BATCH_SIZE = args.batch_size
N_HEADS    = args.n_heads
NUM_DECODER_LAYER = args.num_decoder_layer
EPOCH = args.epoch
LR = args.lr
LOG_INTERVAL = args.log_interval
EXPLANATION = args.explanation
SETTING = args.setting
TRAIN_SIZE = args.train_size
TEST_SIZE = args.test_size
BASE_MODEL = args.basemodel
EXPLANATION_TYPE = args.explanation_type
EVEN_SPLIT = args.even_split
FREEZE_ENCODER = args.freeze_encoder # 주의: argparse 구조에 따라 args.freeze_encoder 일수도 있음. 안전하게 확인.

param_list = [MAX_LENGTH, HIDDEN_DIM, BATCH_SIZE, N_HEADS, NUM_DECODER_LAYER, EPOCH, LR, LOG_INTERVAL, EXPLANATION, SETTING, TRAIN_SIZE, BASE_MODEL, EXPLANATION_TYPE, EVEN_SPLIT]

logger_name = '_'.join([str(x) for x in param_list])
logger = logging.getLogger('MultiTaskPromptLearning')
logger.info('params = {}'.format('_'.join([str(x) for x in param_list])))

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

print('using device:', device)

def get_log_txt_path(load_weight: str, default: str = "temp.txt") -> Path:
    if not load_weight:
        return Path(default)
    p = Path(load_weight).expanduser()
    folder = p.parent
    return folder / f"{folder.name}_eval_log.txt" # 로그 파일명 구분

writer = SummaryWriter()

def most_similar_answer(a, answer_set):
    a = a.strip().replace(' ', '')
    if(a in answer_set):
        return a
    dis = [Levenshtein.distance(a, x) for x in answer_set]
    idx = np.argmin(dis)
    return answer_set[idx]

def decoding(true, pred, qtype, res_dict):
    y_true = defaultdict(list)
    y_pred = defaultdict(list)
    
    for x,y,t in zip(true,pred,qtype):
        x = x.lower()
        y = y.lower()
        t = int(t)
        if (t==0):
            answer_map = res_dict['t_type_dict']
            answer_set = res_dict['t_type_set']
            y_true['ner'].append(answer_map[x.strip().replace(' ', '')])
            y_pred['ner'].append(answer_map[most_similar_answer(y,answer_set)])
        if (t==1):
            answer_map = res_dict['pc_type_dict']
            answer_set = res_dict['pc_type_set']
            y_true['pc'].append(answer_map[x.strip().replace(' ', '')])
            y_pred['pc'].append(answer_map[most_similar_answer(y,answer_set)])
        if (t==2):
            answer_map = res_dict['r_type_dict']
            answer_set = res_dict['r_type_set']
            y_true['re'].append(answer_map[x.strip().replace(' ', '')])
            y_pred['re'].append(answer_map[most_similar_answer(y,answer_set)])
        if (t==3):
            x = x.strip().replace(' ', '')
            y = y.strip().replace(' ', '')
            if (len(x)==0 and len(y)==0):
                y_pred['arg'].append(1)
            elif (len(x)==0):
                y_pred['arg'].append(0)
            elif (len(y)==0):
                answer_map = res_dict['e_role_dict']
                answer_set = res_dict['e_role_set']
                tmp_x = x.split(',')
                for a in tmp_x:
                    true_role = a.split(':')[1]
                    y_pred['arg'].append(0)
                    y_true['ee'].append(answer_map[true_role.strip().replace(' ', '')])
                    y_pred['ee'].append(answer_map[most_similar_answer(' ',answer_set)])
            else:
                tmp_x = x.split(',')
                tmp_y = y.split(',')
                answer_map = res_dict['e_role_dict']
                answer_set = res_dict['e_role_set']
                if(len(tmp_x)==len(tmp_y)):
                    pass
                elif(len(tmp_x)<len(tmp_y)):
                    tmp_y = tmp_y[0:len(tmp_x)]
                else:
                    tmp_y = tmp_y + [':']*(len(tmp_x)-len(tmp_y))
                for a,b in zip(tmp_x,tmp_y):
                    try:
                        true_arg,true_role = a.split(':')
                        pred_arg,pred_role = b.split(':')
                        if (true_arg==pred_arg):
                            y_pred['arg'].append(1)
                        else:
                            y_pred['arg'].append(0)
                        y_true['ee'].append(answer_map[true_role.strip().replace(' ', '')])
                        y_pred['ee'].append(answer_map[most_similar_answer(pred_role,answer_set)])
                    except:
                        true_arg,true_role = a.split(':')
                        y_pred['arg'].append(0)
                        y_true['ee'].append(answer_map[true_role.strip().replace(' ', '')])
                        y_pred['ee'].append(answer_map[most_similar_answer(' ',answer_set)])
        if (t==4):
            answer_map = res_dict['sar_dict']
            answer_set = res_dict['sar_set']
            y_true['sar'].append(answer_map[x.strip().replace(' ', '')])
            y_pred['sar'].append(answer_map[most_similar_answer(y,answer_set)])
        if (t==5):
            answer_map = res_dict['sc_type_dict']
            answer_set = res_dict['sc_type_set']
            y_true['sc'].append(answer_map[x.strip().replace(' ', '')])
            y_pred['sc'].append(answer_map[most_similar_answer(y,answer_set)])
        if (t==6):
            answer_map = res_dict['sf_type_dict']
            answer_set = res_dict['sf_type_set']
            y_true['sf'].append(answer_map[x.strip().replace(' ', '')])
            y_pred['sf'].append(answer_map[most_similar_answer(y,answer_set)])
    return y_true, y_pred

def calc_loss(criterion, output, tgt, vocab_size):
    output = output.contiguous().view(-1, vocab_size)
    tgt = tgt.contiguous().view(-1)
    loss = criterion(output, tgt)
    return loss

def metric(labels, preds):
    assert len(labels) == len(preds)
    if (len(labels) == 0):
        return 0, 0
    micro_f1 = f1_score(labels, preds, average='micro')
    macro_f1 = f1_score(labels, preds, average='macro')
    return micro_f1, macro_f1

# def test0(model, dataloader, criterion, vocab_size, res_dict):
#     model.eval()
#     log_path = get_log_txt_path(args.load_weight)
#     f = open(log_path, "a", encoding="utf-8")

#     total_loss = 0
#     all_start_time = time.time()
#     matscibert_tokenizer = res_dict['tokenizer']
#     y_true = defaultdict(list)
#     y_pred = defaultdict(list)
    
#     with torch.no_grad():
#         for k, batch in enumerate(tqdm(dataloader, desc="Testing")):
#             answers = batch['answers']['input_ids'].to(device)
#             batch['answers']['input_ids'] = batch['answers']['input_ids'][:, :-1]
#             output = model(batch)
            
#             preds = torch.argmax(output, dim=-1)

#             loss = calc_loss(criterion=criterion, output=output, tgt=answers[:, 1:], vocab_size=vocab_size)
#             total_loss += loss
            
#             real_ans = matscibert_tokenizer.batch_decode(answers, skip_special_tokens=True)
#             pred_ans = matscibert_tokenizer.batch_decode(preds, skip_special_tokens=True)

#             qtype = batch['qtype'].numpy().tolist()
#             decode_true, decode_pred = decoding(real_ans, pred_ans, qtype, res_dict)
#             for key in decode_true:
#                 y_true[key] += decode_true[key]
#             for key in decode_pred:
#                 y_pred[key] += decode_pred[key]

#     avg_loss = total_loss / len(dataloader)
#     ppl = np.exp(avg_loss.item())
#     all_end_time = time.time()
    
#     logger.info('test | loss = {} ppl = {} time = {}'.format(avg_loss.item(), ppl, all_end_time - all_start_time))
#     f.write(f"EVALUATION: {args.load_weight}\n") # 로그에 EVALUATION 명시
#     for key in y_true:
#         micro, macro = metric(y_true[key], y_pred[key])
#         logger.info('task = {} micro-f1 = {} macro-f1 = {}'.format(key, micro, macro))
#         print('task = {} micro-f1 = {} macro-f1 = {}'.format(key, micro, macro))
#         f.write('task = {} micro-f1 = {} macro-f1 = {} \n'.format(key, micro, macro))
#     f.close()

def test(model, dataloader, criterion, vocab_size, res_dict):
    model.eval()
    log_path = get_log_txt_path(args.load_weight)
    f = open(log_path, "a", encoding="utf-8")

    total_loss = 0
    all_start_time = time.time()
    matscibert_tokenizer = res_dict['tokenizer']
    y_true = defaultdict(list)
    y_pred = defaultdict(list)
    
    with torch.no_grad():
        for k, batch in enumerate(tqdm(dataloader, desc="Testing")):
            answers = batch['answers']['input_ids'].to(device)
            batch['answers']['input_ids'] = batch['answers']['input_ids'][:, :-1]
            output = model(batch)
            
            preds = torch.argmax(output, dim=-1)

            loss = calc_loss(criterion=criterion, output=output, tgt=answers[:, 1:], vocab_size=vocab_size)
            total_loss += loss
            
            real_ans = matscibert_tokenizer.batch_decode(answers, skip_special_tokens=True)
            pred_ans = matscibert_tokenizer.batch_decode(preds, skip_special_tokens=True)

            qtype = batch['qtype'].numpy().tolist()
            decode_true, decode_pred = decoding(real_ans, pred_ans, qtype, res_dict)
            for key in decode_true:
                y_true[key] += decode_true[key]
            for key in decode_pred:
                y_pred[key] += decode_pred[key]

    avg_loss = total_loss / len(dataloader)
    ppl = np.exp(avg_loss.item())
    all_end_time = time.time()
    
    logger.info('test | loss = {} ppl = {} time = {}'.format(avg_loss.item(), ppl, all_end_time - all_start_time))
    
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    separator = "=" * 80
    
    f.write(f"\n{separator}\n")
    f.write(f"[EVALUATION REPORT] Date: {current_time}\n")
    f.write(f"Checkpoint  : {args.load_weight}\n")
    # [수정됨] DecLayer 정보 추가
    f.write(f"Settings    : Epoch={EPOCH}, Batch={BATCH_SIZE}, LR={LR}, Train={TRAIN_SIZE}, Test={TEST_SIZE}, Frozen={args.freeze_encoder}, DecLayer={NUM_DECODER_LAYER}\n")
    f.write(f"{'-' * 80}\n")
    
    task_scores = {}
    
    for key in y_true:
        micro, macro = metric(y_true[key], y_pred[key])
        task_scores[key] = (micro, macro) 
        
        logger.info('task = {} micro-f1 = {} macro-f1 = {}'.format(key, micro, macro))
        print('task = {} micro-f1 = {} macro-f1 = {}'.format(key, micro, macro))
        
        f.write(f"Task: {key:<15} | Micro-F1: {micro:.4f} | Macro-F1: {macro:.4f}\n")
        
    # --- Excel Copy-Paste Format Output ---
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
            
    if len(micro_vals) > 0:
        overall_micro = sum(micro_vals) / len(micro_vals)
        overall_macro = sum(macro_vals) / len(macro_vals)
    else:
        overall_micro = 0.0
        overall_macro = 0.0
        
    fmt = lambda x: f"{x:.3f}"
    
    micro_row = [fmt(v) for v in micro_vals + [overall_micro]]
    macro_row = [fmt(v) for v in macro_vals + [overall_macro]]
    
    print("\n" + "="*20 + " [Excel Format Output] " + "="*20)
    print("\t".join(micro_row))
    print("\t".join(macro_row))
    print("="*63 + "\n")
    
    f.write(f"\n[Excel Format Data (Tab-separated)]\n")
    f.write("\t".join(micro_row) + "\n")
    f.write("\t".join(macro_row) + "\n")

    f.write(f"{separator}\n\n")
    f.close()
    
def train(model, dataloader, criterion, vocab_size, optimizer, res_dict, show=True):
    model.train()
    
    total_loss = 0
    cur_loss   = 0
    all_start_time = time.time()
    start_time = time.time()
    matscibert_tokenizer = res_dict['tokenizer']
    y_true = defaultdict(list)
    y_pred = defaultdict(list)
    
    for k, batch in enumerate(tqdm(dataloader, desc="Training")):
        answers = batch['answers']['input_ids'].to(device)
        batch['answers']['input_ids'] = batch['answers']['input_ids'][:, :-1]
        output = model(batch)
        
        preds = torch.argmax(output, dim=-1)
        
        loss = calc_loss(criterion=criterion, output=output, tgt=answers[:, 1:], vocab_size=vocab_size)

        total_loss += loss
        cur_loss += loss
        writer.add_scalar("Loss/train", loss, EPOCH)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        
        real_ans = matscibert_tokenizer.batch_decode(answers, skip_special_tokens=True)
        pred_ans = matscibert_tokenizer.batch_decode(preds, skip_special_tokens=True)

        qtype = batch['qtype'].numpy().tolist()
        decode_true, decode_pred = decoding(real_ans, pred_ans, qtype, res_dict)
        for key in decode_true:
            y_true[key] += decode_true[key]
        for key in decode_pred:
            y_pred[key] += decode_pred[key]
        
        if k % LOG_INTERVAL == 0 and k > 0:
            cur_loss = cur_loss / LOG_INTERVAL
            ppl = np.exp(cur_loss.item())
            end_time = time.time()
            logger.info('train | batch = {} loss = {} ppl = {} time = {}'.format(k, cur_loss.item(), ppl, end_time - start_time))
            for key in y_true:
                micro, macro = metric(y_true[key], y_pred[key])
                logger.info('task = {} micro-f1 = {} macro-f1 = {}'.format(key, micro, macro))
            if (show is True):
                logger.info(f'real_ans = {real_ans[0]}')
                logger.info(f'pred_ans = {pred_ans[0]}')
            cur_loss = 0
            start_time = time.time()

    avg_loss = total_loss / len(dataloader)
    ppl = np.exp(avg_loss.item())
    all_end_time = time.time()
    logger.info('train | loss = {} ppl = {} time = {}'.format(avg_loss.item(), ppl, all_end_time - all_start_time))
    for key in y_true:
        micro, macro = metric(y_true[key], y_pred[key])
        logger.info('task = {} micro-f1 = {} macro-f1 = {}'.format(key, micro, macro))

if __name__ == "__main__":
    # === [중요] 재현성을 위한 Seed 고정 ===
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Global Random Seed set to {SEED}")
    # ==========================================

    train_loader, test_loader, pad_idx, vocab_size, res_dict = build_dataloader(
        MAX_LENGTH, BATCH_SIZE, explanation=EXPLANATION, setting=SETTING, 
        train_size=TRAIN_SIZE, base_model=BASE_MODEL, explanation_type=EXPLANATION_TYPE, 
        even_split=EVEN_SPLIT, test_size=TEST_SIZE
    )
    
    params = dict()
    params['max_seq_length'] = MAX_LENGTH
    params['vocab_size'] = vocab_size
    params['hidden_dim'] = HIDDEN_DIM
    
    # 모델 로드 로직 (MELT 기준)
    if (BASE_MODEL == 'melt'):
        config_kwargs = {'revision': "main", 'use_auth_token': None}
        model_name_temp = 'm3rg-iitd/matscibert'
        config = AutoConfig.from_pretrained(model_name_temp, **config_kwargs)
        
        # Load the base structure
        params['encoder'] = AutoModel.from_pretrained(model_name_temp, config=config)
        
        # Load Weights from Checkpoint
        model_name = args.load_weight
        if model_name:
            print(f">>> Loading Checkpoint: {model_name}")
            # strict=False는 헤더 불일치 등을 무시하기 위함이나, Encoder 가중치는 들어감
            params['encoder'].load_state_dict(torch.load(model_name), strict=False)
        else:
            print("!!! WARNING: No load_weight provided. Evaluation will be random! !!!")

    else:
        # 다른 모델(bert 등)을 쓸 경우를 위해 기존 로직 유지
        if (BASE_MODEL == 'scibert'):
            params['encoder'] = AutoModel.from_pretrained('allenai/scibert_scivocab_uncased')
        elif (BASE_MODEL == 'bert'):
            params['encoder'] = AutoModel.from_pretrained('google-bert/bert-base-uncased')
        elif (BASE_MODEL == 'dsp'):
             # ... dsp 관련 로직 ...
             pass
    
    decoder_layer = nn.TransformerDecoderLayer(d_model=HIDDEN_DIM, nhead=N_HEADS, batch_first=True)
    params['decoder'] = nn.TransformerDecoder(decoder_layer, num_layers=NUM_DECODER_LAYER)
    model = LanguageModel(params=params)

    # === [중요] Encoder Freezing 로직 ===
    # args.freeze_encoder는 위에서 True로 기본값 설정함
    if args.freeze_encoder: 
        print(">>> [Evaluation Mode] Freezing Encoder Parameters...")
        for param in model.encoder.parameters():
            param.requires_grad = False
    # =================================

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer는 학습 가능한(requires_grad=True) 파라미터만 갱신 (Decoder만 해당)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    
    logger.info(BASE_MODEL)
    
    print(f"\n=== Start Evaluation for {EPOCH} Epochs ===")
    print(f"Train Size: {TRAIN_SIZE}, Test Size: {TEST_SIZE}")
    print(f"Frozen Encoder: {args.freeze_encoder}\n")

    for e in range(1, EPOCH+1):
        logger.info('\n')
        logger.info('TRAINING EPOCH = {}'.format(e))
        print('TRAINING EPOCH = {}'.format(e))
        
        show = True if e > 1 else False
        train(model, train_loader, criterion, vocab_size, optimizer, res_dict, show)
        writer.flush()
        
        if (e == EPOCH):
            test(model, test_loader, criterion, vocab_size, res_dict)
            
        logger.info('ENDING EPOCH = {}'.format(e))
        print('ENDING EPOCH = {}'.format(e))