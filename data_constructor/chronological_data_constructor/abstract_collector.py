import requests
import json
import time
import os
import argparse
import threading
import sqlite3
import random
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import List, Dict, Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from collections import Counter

# ======================================================
# [설정] 상수 및 API 키 설정 (하드코딩)
# ======================================================
CONTACT_EMAIL = "EMAIL"

# API Key Files
S2_API_KEY_FILE = "api_key.txt"
ELSEVIER_API_KEY_FILE = "elsevier_key.txt"
CORE_API_KEY = "KEY"

# DB Path
DB_FILENAME = "shared_abstracts.db"

# Worker Settings
MAX_WORKERS = 10
REQUEST_TIMEOUT = 10.0
# ======================================================
# [Utils] Key Provider & Data Structures
# ======================================================
@dataclass
class ArticleInfo:
    doi: str
    source: str
    title: Optional[str]
    abstract: Optional[str]

class RandomKeyProvider:
    """파일에서 키를 읽어 Random하게 반환 (Load Balancing)"""
    def __init__(self, path: str, name: str):
        self.keys = []
        self.name = name
        try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    self.keys = [line.strip() for line in f if line.strip()]
                print(f"[{name}] Loaded {len(self.keys)} keys.")
            else:
                print(f"[{name}] Key file not found: {path}")
        except Exception as e:
            print(f"[{name}] Error loading keys: {e}")

    def get_key(self) -> Optional[str]:
        if not self.keys: return None
        return random.choice(self.keys)

# Initialize Providers
s2_provider = RandomKeyProvider(S2_API_KEY_FILE, "S2")
elsevier_provider = RandomKeyProvider(ELSEVIER_API_KEY_FILE, "Elsevier")

# ======================================================
# [Database] SQLite Manager (Fixed for Old SQLite)
# ======================================================
class AbstractDB:
    def __init__(self, db_path=DB_FILENAME):
        self.db_path = db_path
        self.lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with self.lock, sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS abstracts (
                    doi TEXT PRIMARY KEY,
                    title TEXT,
                    abstract TEXT,
                    updated_at TIMESTAMP
                )
            """)
            conn.commit()

    def get(self, doi: str) -> Optional[ArticleInfo]:
        """DB에서 조회. Title과 Abstract가 모두 있을 때만 반환"""
        with self.lock, sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("SELECT title, abstract FROM abstracts WHERE doi = ?", (doi,))
            row = cur.fetchone()
            if row:
                title, abstract = row
                return ArticleInfo(doi=doi, source="DB_CACHE", title=title, abstract=abstract)
        return None

    def upsert(self, info: ArticleInfo):
        """
        DB 저장 (구형 SQLite 호환)
        1. INSERT OR IGNORE 시도
        2. UPDATE 시도 (조건: 기존 Abstract가 비어있거나, 새 Abstract가 더 길 때)
        """
        if not info.title and not info.abstract: return
        
        now = datetime.now().isoformat()
        
        with self.lock, sqlite3.connect(self.db_path) as conn:
            # 1. 없으면 삽입
            conn.execute("""
                INSERT OR IGNORE INTO abstracts (doi, title, abstract, updated_at)
                VALUES (?, ?, ?, ?)
            """, (info.doi, info.title, info.abstract, now))
            
            # 2. 있으면 조건부 업데이트
            conn.execute("""
                UPDATE abstracts 
                SET 
                    title = ?, 
                    abstract = ?, 
                    updated_at = ?
                WHERE 
                    doi = ? 
                    AND (abstract IS NULL OR length(?) > length(abstract))
            """, (info.title, info.abstract, now, info.doi, info.abstract))
            conn.commit()

# ======================================================
# [API] Fetch Functions
# ======================================================
def reconstruct_openalex_abstract(idx: Optional[Dict[str, List[int]]]) -> Optional[str]:
    if not idx: return None
    max_pos = 0
    for positions in idx.values():
        if positions: max_pos = max(max_pos, max(positions))
    tokens = [None] * (max_pos + 1)
    for token, positions in idx.items():
        for p in positions:
            if 0 <= p < len(tokens): tokens[p] = token
    text = " ".join(t or "" for t in tokens).strip()
    return text or None

def fetch_openalex(doi: str) -> Optional[ArticleInfo]:
    url = f"https://api.openalex.org/works/https://doi.org/{doi}"
    params = {}
    if CONTACT_EMAIL: params["mailto"] = CONTACT_EMAIL
    try:
        r = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200:
            data = r.json()
            title = data.get("title")
            abstract = reconstruct_openalex_abstract(data.get("abstract_inverted_index"))
            if title or abstract:
                return ArticleInfo(doi, "OpenAlex", title, abstract)
    except: pass
    return None

def fetch_europe_pmc(doi: str) -> Optional[ArticleInfo]:
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {"query": f"doi:{doi}", "format": "json", "resultType": "core"}
    if CONTACT_EMAIL: params["europepmcEmail"] = CONTACT_EMAIL
    try:
        r = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200:
            data = r.json()
            results = (data.get("resultList") or {}).get("result") or []
            if results:
                rec = results[0]
                return ArticleInfo(doi, "EuropePMC", rec.get("title"), rec.get("abstractText"))
    except: pass
    return None

def fetch_elsevier(doi: str) -> Optional[ArticleInfo]:
    api_key = elsevier_provider.get_key()
    if not api_key: return None
    url = f"https://api.elsevier.com/content/abstract/doi/{urllib.parse.quote(doi)}"
    headers = {"X-ELS-APIKey": api_key, "Accept": "application/json"}
    try:
        r = requests.get(url, headers=headers, params={"view": "FULL"}, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200:
            data = r.json()
            core = (data.get("abstracts-retrieval-response") or {}).get("coredata") or {}
            title = core.get("dc:title")
            abstract = core.get("dc:description")
            if title or abstract:
                return ArticleInfo(doi, "Elsevier", title, abstract)
    except: pass
    return None

def fetch_semantic_scholar(doi: str) -> Optional[ArticleInfo]:
    api_key = s2_provider.get_key()
    url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}"
    headers = {"x-api-key": api_key} if api_key else {}
    try:
        r = requests.get(url, headers=headers, params={"fields": "title,abstract"}, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200:
            data = r.json()
            return ArticleInfo(doi, "S2", data.get("title"), data.get("abstract"))
    except: pass
    return None

def fetch_core(doi: str) -> Optional[ArticleInfo]:
    if not CORE_API_KEY: return None
    url = "https://api.core.ac.uk/v3/search/works"
    headers = {"Authorization": f"Bearer {CORE_API_KEY}", "Content-Type": "application/json"}
    try:
        r = requests.post(url, headers=headers, data=json.dumps({"q": f"doi:{doi}", "limit": 1}), timeout=REQUEST_TIMEOUT)
        if r.status_code == 200:
            results = r.json().get("results", [])
            if results:
                return ArticleInfo(doi, "CORE", results[0].get("title"), results[0].get("abstract"))
    except: pass
    return None

def fetch_pubmed(doi: str) -> Optional[ArticleInfo]:
    # 1. Converter
    try:
        conv = requests.get("https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/", 
                            params={"ids": doi, "format": "json"}, timeout=REQUEST_TIMEOUT)
        if conv.status_code != 200: return None
        records = conv.json().get("records", [])
        if not records: return None
        pmid = records[0].get("pmid")
        if not pmid: return None
    except: return None

    # 2. Efetch
    try:
        efetch = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                              params={"db": "pubmed", "id": pmid, "retmode": "xml", "email": CONTACT_EMAIL},
                              timeout=REQUEST_TIMEOUT)
        if efetch.status_code != 200: return None
        root = ET.fromstring(efetch.text)
        title = root.findtext(".//ArticleTitle")
        parts = [el.text for el in root.findall(".//Abstract/AbstractText") if el.text]
        abstract = " ".join(parts).strip() if parts else None
        if title or abstract:
            return ArticleInfo(doi, "PubMed", title, abstract)
    except: pass
    return None

# ======================================================
# [Logic] Main Pipeline
# ======================================================
class AbstractCollector:
    def __init__(self, input_dir):
        self.input_dir = input_dir
        self.output_dir = os.path.join(os.path.dirname(input_dir.rstrip('/')), "abstract")
        self.db = AbstractDB()
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 순서: OpenAlex -> Europe PMC -> Elsevier -> S2 -> CORE -> PubMed
        self.api_pipeline = [
            fetch_openalex,
            fetch_europe_pmc,
            fetch_elsevier,
            fetch_semantic_scholar,
            fetch_core,
            fetch_pubmed
        ]
        
        # Statistics storage
        self.file_stats = []     # [{'file': str, 'success': int, 'failed': int, 'duration': float}]
        self.source_counts = Counter() # {'OpenAlex': 120, 'S2': 50 ...}
        self.total_start_time = time.time()

    def process_doi_pipeline(self, doi: str) -> Optional[ArticleInfo]:
        """
        1. DB Check
        2. API Chain (Length Filter Logic)
        """
        # 1. DB Check
        cached = self.db.get(doi)
        if cached and cached.title and cached.abstract:
            return cached

        # 2. API Pipeline
        best_candidate: Optional[ArticleInfo] = None

        for api_func in self.api_pipeline:
            result = api_func(doi)
            if not result: continue
            
            abs_len = len(result.abstract) if result.abstract else 0
            
            # Case A: 충분히 긴 Abstract 발견 -> 즉시 채택
            if abs_len > 100:
                self.db.upsert(result)
                return result
            
            # Case B: 짧은 Abstract -> 후보군 등록 및 계속 검색
            if best_candidate is None:
                best_candidate = result
            else:
                current_best_len = len(best_candidate.abstract) if best_candidate.abstract else 0
                if abs_len > current_best_len:
                    best_candidate = result
        
        # Loop 종료 후 최선책 선택
        if best_candidate:
            self.db.upsert(best_candidate)
            return best_candidate
            
        return None

    def process_file(self, filename):
        file_start_time = time.time()
        input_path = os.path.join(self.input_dir, filename)
        hop_name = filename.replace(".jsonl", "")
        success_path = os.path.join(self.output_dir, f"{hop_name}_abstract.jsonl")
        failed_path = os.path.join(self.output_dir, f"{hop_name}_failed.jsonl")
        
        print(f"📂 Processing {filename} ...")
        
        tasks = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    tasks.append(json.loads(line))
                except: pass
        
        success_count = 0
        failed_count = 0
        local_source_counter = Counter()
        
        # ThreadPool로 병렬 처리
        with open(success_path, 'w', encoding='utf-8') as f_succ, \
             open(failed_path, 'w', encoding='utf-8') as f_fail:
            
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                future_map = {executor.submit(self.process_doi_pipeline, node.get('doi')): node for node in tasks}
                
                for future in as_completed(future_map):
                    original_node = future_map[future]
                    result_info = None
                    try:
                        result_info = future.result()
                    except: pass

                    # 성공 판별: Title과 Abstract가 모두 있어야 함
                    if result_info and result_info.title and result_info.abstract:
                        original_node['title'] = result_info.title
                        original_node['abstract'] = result_info.abstract
                        original_node['text_source'] = result_info.source
                        f_succ.write(json.dumps(original_node, ensure_ascii=False) + '\n')
                        success_count += 1
                        local_source_counter[result_info.source] += 1
                    else:
                        f_fail.write(json.dumps(original_node, ensure_ascii=False) + '\n')
                        failed_count += 1
                        
                    # 간단한 프로그레스 바
                    if (success_count + failed_count) % 10 == 0:
                        print(f"\r   Progress: {success_count + failed_count}/{len(tasks)} (Succ: {success_count})", end="")

        duration = time.time() - file_start_time
        
        # 통계 저장 (메모리 부담 최소화)
        self.file_stats.append({
            'file': filename,
            'success': success_count,
            'failed': failed_count,
            'duration': duration
        })
        self.source_counts.update(local_source_counter)
        
        print(f"\n   ✅ Finished {filename}: Success {success_count}, Failed {failed_count} ({duration:.1f}s)")

    def generate_report(self):
        """작업 완료 후 통계 리포트 파일 생성"""
        report_path = os.path.join(self.output_dir, "abstract_collection_report.txt")
        total_duration = time.time() - self.total_start_time
        total_success = sum(s['success'] for s in self.file_stats)
        total_failed = sum(s['failed'] for s in self.file_stats)
        total_processed = total_success + total_failed
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write(f"📊 Abstract Collection Report\n")
            f.write(f"   Generated at: {datetime.now().isoformat()}\n")
            f.write(f"   Input Dir:    {self.input_dir}\n")
            f.write("=" * 60 + "\n\n")
            
            # 1. Total Summary
            f.write("[1] Total Summary\n")
            f.write("-" * 30 + "\n")
            f.write(f"   • Files Processed : {len(self.file_stats)}\n")
            f.write(f"   • Total Papers    : {total_processed:,}\n")
            f.write(f"   • Success         : {total_success:,} ({total_success/total_processed*100:.1f}%)\n")
            f.write(f"   • Failed          : {total_failed:,} ({total_failed/total_processed*100:.1f}%)\n")
            f.write(f"   • Total Time      : {total_duration/60:.1f} min\n\n")
            
            # 2. Source Distribution
            f.write("[2] Data Source Distribution\n")
            f.write("-" * 30 + "\n")
            if self.source_counts:
                for src, count in self.source_counts.most_common():
                    f.write(f"   • {src:<15}: {count:,} ({count/total_success*100:.1f}%)\n")
            else:
                f.write("   (No data collected)\n")
            f.write("\n")
            
            # 3. File Statistics
            f.write("[3] File Statistics\n")
            f.write("-" * 80 + "\n")
            f.write(f"{'Filename':<30} | {'Success':<10} | {'Failed':<10} | {'Rate(%)':<8} | {'Time(s)':<10}\n")
            f.write("-" * 80 + "\n")
            
            for stat in self.file_stats:
                total = stat['success'] + stat['failed']
                rate = (stat['success'] / total * 100) if total > 0 else 0
                f.write(f"{stat['file']:<30} | {stat['success']:<10,} | {stat['failed']:<10,} | {rate:<8.1f} | {stat['duration']:<10.1f}\n")
                
        print(f"\n📄 Report generated: {report_path}")

    def run(self):
        # nodes 디렉토리 내 hop_*.jsonl 파일 탐색
        files = sorted([f for f in os.listdir(self.input_dir) if f.startswith("hop_") and f.endswith(".jsonl")])
        print(f"🚀 Found {len(files)} files in {self.input_dir}")
        print(f"💾 Output: {self.output_dir}")
        
        for f in files:
            self.process_file(f)
            
        self.generate_report()
        print("\n🎉 All Abstract Collection Tasks Finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Abstract Collector (Multi-API Pipeline)")
    parser.add_argument("--nodes_dir", required=True, help="Directory containing hop_*.jsonl files")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.nodes_dir):
        print(f"❌ Input directory not found: {args.nodes_dir}")
    else:
        collector = AbstractCollector(args.nodes_dir)
        collector.run()


"""
# 예시: nodes 디렉토리 경로를 인자로 전달
python abstract_collector.py --nodes_dir ./datasets/5-Hop/hop5_yeargap10_topk5/nodes
"""