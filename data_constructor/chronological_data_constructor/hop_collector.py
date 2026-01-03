import requests
import json
import time
import os
import argparse
import threading
import shutil
import sqlite3
from datetime import datetime
from itertools import cycle
from collections import deque
from typing import List, Dict, Tuple, Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

# ======================================================
# [설정] 상수 및 API 설정
# ======================================================
OPENCITATIONS_BASE_URL = "https://opencitations.net/index/coci/api/v1"

# API Base URLs
OPENALEX_BASE_URL = "https://api.openalex.org/works"
CROSSREF_BASE_URL = "https://api.crossref.org/works"
SCOPUS_BASE_URL = "https://api.elsevier.com/content/search/scopus"

# Default Emails (Polite Pool)
DEFAULT_EMAIL = "EMAIL" 

# [핵심] Scopus API Keys (10 Keys for 10 Threads)
SCOPUS_KEYS = [
    "key1",
    "key2",
    "key3",
]

# DB 설정
DB_FILENAME = "shared_metadata.db"

# Worker 설정
MAX_WORKERS_OC = 10       # OpenCitations 병렬 수
MAX_WORKERS_META = 10     # Metadata API 병렬 수 (Scopus Key 개수와 일치)
CHUNK_SIZE = 50           # 논문 처리 청크 크기
BATCH_SIZE = 40           # Metadata API 배치 크기

class ProgressTracker:
    def __init__(self, total: int, description: str):
        self.total = total
        self.desc = description
        self.completed = 0
        self.start_time = time.time()
        self.lock = threading.Lock()
    
    def update(self, n: int = 1):
        with self.lock:
            self.completed += n
            self._print()
            
    def _print(self):
        if self.total == 0: return
        elapsed = time.time() - self.start_time
        percent = (self.completed / self.total) * 100
        bar_len = 25
        filled = int(bar_len * percent / 100)
        bar = '█' * filled + '░' * (bar_len - filled)
        print(f"\r      {self.desc}: [{bar}] {self.completed}/{self.total} ({percent:.1f}%)", end='', flush=True)
    
    def finish(self):
        elapsed = time.time() - self.start_time
        print(f"\r      {self.desc}: ✓ {self.completed}/{self.total} ({elapsed:.1f}s)   ")

# ======================================================
# [Database] SQLite Cache Manager
# ======================================================
class SQLiteCache:
    def __init__(self, db_path=DB_FILENAME):
        self.db_path = db_path
        self.lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with self.lock, sqlite3.connect(self.db_path) as conn:
            # cached_refs: Top 30 자식 논문의 {doi, year, citation_count} 리스트(JSON)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS papers (
                    doi TEXT PRIMARY KEY,
                    year INTEGER,
                    citation_count INTEGER,
                    cached_refs TEXT, 
                    source TEXT,
                    updated_at TIMESTAMP
                )
            """)
            conn.commit()

    def get_metadata_map(self, dois: List[str]) -> Dict[str, Dict]:
        """여러 DOI의 메타데이터(year, cit) 조회"""
        if not dois: return {}
        norm_dois = [d.lower().strip() for d in dois]
        placeholders = ','.join(['?'] * len(norm_dois))
        result = {}
        
        with self.lock, sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(f"SELECT doi, year, citation_count FROM papers WHERE doi IN ({placeholders})", norm_dois)
            for row in cursor:
                result[row[0]] = {'year': row[1], 'citation_count': row[2]}
        return result

    def get_cached_refs(self, doi: str) -> Optional[List[Dict]]:
        """특정 DOI의 캐싱된 Top-30 References 조회"""
        doi = doi.lower().strip()
        with self.lock, sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT cached_refs FROM papers WHERE doi = ?", (doi,))
            row = cursor.fetchone()
            if row and row[0]:
                try:
                    return json.loads(row[0])
                except: return None
        return None

    def upsert_metadata_batch(self, data_list: List[Dict], source: str):
        """API에서 가져온 메타데이터 대량 저장 (INSERT OR IGNORE -> UPDATE)"""
        if not data_list: return
        now = datetime.now().isoformat()
        
        # 1. 메타데이터 업데이트 (year, cit)
        with self.lock, sqlite3.connect(self.db_path) as conn:
            # DOI가 있으면 year/cit 업데이트, 없으면 삽입. cached_refs는 건드리지 않음.
            conn.executemany("""
                INSERT INTO papers (doi, year, citation_count, source, updated_at)
                VALUES (:doi, :year, :citation_count, :source, :updated_at)
                ON CONFLICT(doi) DO UPDATE SET
                    year=excluded.year,
                    citation_count=excluded.citation_count,
                    updated_at=excluded.updated_at
            """, [{'doi': d['doi'], 'year': d['year'], 'citation_count': d['citation_count'], 
                   'source': source, 'updated_at': now} for d in data_list])
            conn.commit()

    def update_cached_refs(self, parent_doi: str, refs: List[Dict]):
        """부모 논문의 cached_refs 필드 업데이트 (JSON 덤프)"""
        parent_doi = parent_doi.lower().strip()
        refs_json = json.dumps(refs)
        now = datetime.now().isoformat()
        with self.lock, sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO papers (doi, cached_refs, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(doi) DO UPDATE SET
                    cached_refs=excluded.cached_refs,
                    updated_at=excluded.updated_at
            """, (parent_doi, refs_json, now))
            conn.commit()

# ======================================================
# [API] Metadata Fetcher (Strategy Pattern)
# ======================================================
class MetadataFetcher:
    def __init__(self, source_type: str, session: requests.Session):
        self.source = source_type
        self.session = session
        
        # Scopus 10개 Key 순환 (Round-Robin)
        self.scopus_key_iter = cycle(SCOPUS_KEYS)
        self.key_lock = threading.Lock()
        
    def fetch_batch(self, batch_dois: List[str]) -> Dict[str, Dict]:
        if self.source == 'openalex':
            return self._fetch_openalex(batch_dois)
        elif self.source == 'crossref':
            return self._fetch_crossref(batch_dois)
        elif self.source == 'scopus':
            return self._fetch_scopus(batch_dois)
        return {}

    def _fetch_openalex(self, batch_dois):
        # OpenAlex: filter=doi:A|doi:B
        formatted = [f"https://doi.org/{d}" if not d.startswith("http") else d for d in batch_dois]
        params = {
            "filter": "doi:" + "|".join(formatted),
            "per-page": len(batch_dois),
            "select": "doi,publication_year,cited_by_count"
        }
        res = {}
        try:
            resp = self.session.get(OPENALEX_BASE_URL, params=params, headers={"User-Agent": f"mailto:{DEFAULT_EMAIL}"}, timeout=20)
            if resp.status_code == 200:
                for item in resp.json().get('results', []):
                    clean_doi = item['doi'].replace("https://doi.org/", "").lower()
                    res[clean_doi] = {'doi': clean_doi, 'year': item.get('publication_year'), 'citation_count': item.get('cited_by_count', 0)}
        except: pass
        return res

    def _fetch_crossref(self, batch_dois):
        # Crossref: filter=doi:A,doi:B
        params = {
            "filter": ",".join([f"doi:{d}" for d in batch_dois]),
            "rows": len(batch_dois),
            "select": "DOI,is-referenced-by-count,issued,created"
        }
        res = {}
        try:
            resp = self.session.get(CROSSREF_BASE_URL, params=params, headers={"User-Agent": f"mailto:{DEFAULT_EMAIL}"}, timeout=20)
            if resp.status_code == 200:
                for item in resp.json().get('message', {}).get('items', []):
                    clean_doi = item['DOI'].lower()
                    year = None
                    try:
                        if 'issued' in item: year = item['issued']['date-parts'][0][0]
                        elif 'created' in item: year = item['created']['date-parts'][0][0]
                    except: pass
                    res[clean_doi] = {'doi': clean_doi, 'year': year, 'citation_count': item.get('is-referenced-by-count', 0)}
        except: pass
        return res

    def _fetch_scopus(self, batch_dois):
        # Scopus: DOI(A) OR DOI(B)
        # Round-Robin Key Selection
        with self.key_lock:
            current_key = next(self.scopus_key_iter)

        query = " OR ".join([f"DOI({d})" for d in batch_dois])
        headers = {"X-ELS-APIKey": current_key, "Accept": "application/json"}
        params = {"query": query, "field": "doi,citedby-count,coverDate", "count": len(batch_dois)}
        
        res = {}
        try:
            resp = self.session.get(SCOPUS_BASE_URL, headers=headers, params=params, timeout=20)
            if resp.status_code == 200:
                for entry in resp.json().get('search-results', {}).get('entry', []):
                    d = entry.get('prism:doi', '').lower()
                    c = entry.get('citedby-count')
                    date = entry.get('prism:coverDate')
                    year = int(date.split('-')[0]) if date else None
                    if d: res[d] = {'doi': d, 'year': year, 'citation_count': int(c) if c else 0}
            elif resp.status_code == 429:
                print(f"\n🛑 [SCOPUS] 429 Quota Exceeded (Key ends in ..{current_key[-4:]}). Stopping process safely.")
                raise StopIteration("Scopus Limit Reached")
        except StopIteration: raise
        except: pass
        return res

# ======================================================
# [Main Logic] Integrated Hop Collector
# ======================================================
class IntegratedHopCollector:
    def __init__(self, args):
        self.args = args
        self.db = SQLiteCache()
        
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=50, pool_maxsize=50, max_retries=1)
        self.session.mount('https://', adapter)
        
        # Fetcher 설정 (API Source만 전달)
        self.metadata_fetcher = MetadataFetcher(args.api_source, self.session)
        
        # 출력 디렉토리
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = "results_resumed" if args.resume else "results"
        self.output_dir = f"{prefix}_{args.api_source}_hop{args.max_hops}_{timestamp}"
        
        os.makedirs(os.path.join(self.output_dir, "nodes"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "edges"), exist_ok=True)
        
        self.visited = {} # {doi: (hop, seed, year, cit)}
        self.current_layer = []
        
        print(f"{'='*70}")
        print(f"🔬 Integrated Hop Collector (SQLite Cached)")
        print(f"   API Source: {args.api_source.upper()}")
        print(f"   DB Path   : {DB_FILENAME}")
        print(f"   Output    : {self.output_dir}")
        if args.api_source == 'scopus':
            print(f"   Scopus Keys: {len(SCOPUS_KEYS)} keys loaded (Round-Robin)")
        print(f"{'='*70}")

    def load_state(self):
        print("📂 Loading State...")
        if self.args.resume:
            self._copy_and_load_full_history()
        else:
            self._load_single_file(self.args.input_file)

    def _load_single_file(self, filepath):
        if not os.path.exists(filepath): raise FileNotFoundError(filepath)
        print(f"   Reading: {filepath}")
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    self._add_to_visited(json.loads(line))
                except: pass
        shutil.copyfile(filepath, os.path.join(self.output_dir, "nodes", os.path.basename(filepath)))
        target = self.args.start_hop - 1
        self.current_layer = [d for d, val in self.visited.items() if val[0] == target]

    def _copy_and_load_full_history(self):
        src_nodes = os.path.dirname(self.args.input_file)
        src_edges = os.path.join(os.path.dirname(src_nodes), "edges")
        
        for d in [src_nodes, src_edges]:
            if not os.path.exists(d): continue
            for fname in sorted(os.listdir(d)):
                if not fname.endswith(".jsonl"): continue
                
                # 복사 대상 폴더 결정
                target_sub = "nodes" if "hop_" in fname and "to" not in fname else "edges"
                shutil.copyfile(os.path.join(d, fname), os.path.join(self.output_dir, target_sub, fname))
                
                # Nodes 파일은 메모리 로드
                if target_sub == "nodes":
                    with open(os.path.join(d, fname), 'r') as f:
                        for line in f:
                            try: self._add_to_visited(json.loads(line))
                            except: pass

        target = self.args.start_hop - 1
        self.current_layer = [d for d, val in self.visited.items() if val[0] == target]
        print(f"✅ Resumed. Known Papers: {len(self.visited):,}, Layer {target} Tasks: {len(self.current_layer):,}")

    def _add_to_visited(self, node):
        doi = node.get("doi", "").lower().strip()
        if doi:
            self.visited[doi] = (node.get("hop"), node.get("seed_doi", doi), node.get("year"), node.get("citation_count", 0))

    # ----------------------------------------------------------------
    # [Core Logic] Smart Fetching (Cache Hit vs Miss)
    # ----------------------------------------------------------------
    def process_hop(self, current_hop):
        next_hop = current_hop + 1
        print(f"\n🌊 Hop {current_hop} → {next_hop} | Tasks: {len(self.current_layer):,}")
        
        node_file = os.path.join(self.output_dir, "nodes", f"hop_{next_hop}.jsonl")
        edge_file = os.path.join(self.output_dir, "edges", f"hop_{current_hop}_to_{next_hop}.jsonl")
        
        # Resume Offset
        start_idx = 0
        if os.path.exists(edge_file):
            try:
                with open(edge_file, 'r') as f:
                    lines = f.readlines()
                    if lines:
                        last_src = json.loads(lines[-1]).get('source')
                        if last_src in self.current_layer:
                            start_idx = self.current_layer.index(last_src) + 1
                            print(f"   ⏩ Skipping {start_idx} completed tasks...")
            except: pass
            
        tasks = self.current_layer[start_idx:]
        chunks = [tasks[i:i+CHUNK_SIZE] for i in range(0, len(tasks), CHUNK_SIZE)]
        
        with open(node_file, 'a', encoding='utf-8') as f_node, \
             open(edge_file, 'a', encoding='utf-8') as f_edge:
            
            prog = ProgressTracker(len(tasks), f"Hop {next_hop}")
            
            for chunk in chunks:
                with ThreadPoolExecutor(max_workers=MAX_WORKERS_OC) as executor:
                    future_map = {executor.submit(self._process_single_parent, p, next_hop): p for p in chunk}
                    
                    for future in as_completed(future_map):
                        try:
                            edge_data, new_nodes = future.result()
                            if edge_data:
                                f_edge.write(json.dumps(edge_data, ensure_ascii=False) + '\n')
                                for node in new_nodes:
                                    if node['doi'] not in self.visited:
                                        self._add_to_visited(node)
                                        f_node.write(json.dumps(node, ensure_ascii=False) + '\n')
                        except StopIteration: return # Scopus Limit Reached
                        except Exception as e: pass
                        prog.update()
            
            prog.finish()

    def _process_single_parent(self, parent_doi, next_hop):
        """
        부모 논문 1개에 대한 처리 (Cache Hit/Miss 로직 포함)
        Return: (EdgeDict, List[NodeDict])
        """
        parent_info = self.visited.get(parent_doi)
        if not parent_info: return None, []
        _, seed_doi, parent_year, _ = parent_info

        # 1. [DB 조회] Cached References 확인
        cached_refs = self.db.get_cached_refs(parent_doi)
        
        top_k_candidates = []
        cache_hit = False
        
        if cached_refs:
            # 캐시가 있으면, 필터링 조건(Year)을 만족하는지 확인
            filtered_cached = []
            for r in cached_refs:
                # r = {'doi':.., 'year':.., 'citation_count':..}
                if self._is_valid_year(parent_year, r.get('year')):
                    filtered_cached.append(r)
            
            # 필터링 후에도 개수가 충분하거나, 캐시가 30개 미만(원본 부족)이면 Hit
            if len(filtered_cached) >= self.args.max_neighbors:
                top_k_candidates = filtered_cached[:self.args.max_neighbors]
                cache_hit = True
            elif len(cached_refs) < 30: 
                top_k_candidates = filtered_cached
                cache_hit = True
        
        # 2. [Cache Miss] API 호출 필요
        raw_ref_count = 0
        if not cache_hit:
            # 2-1. OpenCitations 호출
            oc_url = f"{OPENCITATIONS_BASE_URL}/references/{parent_doi}"
            try:
                resp = self.session.get(oc_url, timeout=10)
                if resp.status_code == 200:
                    refs_data = resp.json()
                    ref_dois = [x['cited'].lower().strip() for x in refs_data if 'cited' in x]
                else:
                    ref_dois = []
            except: ref_dois = []
            
            raw_ref_count = len(ref_dois)
            if not ref_dois: return None, []
            
            # 2-2. Metadata 확보 (DB -> Missing -> API)
            # DB 조회
            existing_meta = self.db.get_metadata_map(ref_dois)
            missing_dois = [d for d in ref_dois if d not in existing_meta]
            
            # API 호출 (Missing 부분만)
            new_meta_map = {}
            if missing_dois:
                batches = [missing_dois[i:i+BATCH_SIZE] for i in range(0, len(missing_dois), BATCH_SIZE)]
                with ThreadPoolExecutor(max_workers=MAX_WORKERS_META) as exc:
                    futures = [exc.submit(self.metadata_fetcher.fetch_batch, b) for b in batches]
                    for f in as_completed(futures):
                        try:
                            batch_res = f.result() # Scopus 429 raises StopIteration
                            new_meta_map.update(batch_res)
                        except StopIteration: raise # Main Loop로 전파
                        except: pass
                
                # DB 저장 (Bulk)
                if new_meta_map:
                    self.db.upsert_metadata_batch(list(new_meta_map.values()), self.args.api_source)
            
            # 전체 메타데이터 병합
            full_meta = {**existing_meta, **new_meta_map} # {doi: {year, cit}}
            
            # 2-3. 정렬 및 Top-30 캐싱
            # 전체 리스트 구성
            all_candidates = []
            for d in ref_dois:
                m = full_meta.get(d, {})
                all_candidates.append({
                    'doi': d,
                    'year': m.get('year'),
                    'citation_count': m.get('citation_count', 0)
                })
            
            # 인용수 내림차순 정렬
            all_candidates.sort(key=lambda x: x['citation_count'], reverse=True)
            
            # Top 30 DB 저장 (캐시 업데이트)
            self.db.update_cached_refs(parent_doi, all_candidates[:30])
            
            # 2-4. 최종 Top-K 선정 (필터링 적용)
            valid_candidates = [c for c in all_candidates if self._is_valid_year(parent_year, c['year'])]
            top_k_candidates = valid_candidates[:self.args.max_neighbors]

        else:
            raw_ref_count = len(top_k_candidates) 

        if not top_k_candidates: return None, []

        # 3. 결과 생성
        edge = {
            "source": parent_doi,
            "raw_ref_count": raw_ref_count,
            "targets": [x['doi'] for x in top_k_candidates],
            "hop": f"{next_hop-1}->{next_hop}"
        }
        
        new_nodes = []
        for child in top_k_candidates:
            new_nodes.append({
                "doi": child['doi'],
                "citation_count": child['citation_count'],
                "year": child['year'],
                "hop": next_hop,
                "seed_doi": seed_doi
            })
            
        return edge, new_nodes

    def _is_valid_year(self, parent_year, child_year):
        if child_year is None: return False
        if self.args.max_year_diff is None: return True
        if parent_year is None: return False 
        return abs(parent_year - child_year) <= self.args.max_year_diff
    
    def generate_final_report(self):
        """
        [Final Step] 결과 디렉토리를 순회하여 통계 리포트 생성
        """
        print("\n📊 Generating Final Statistics Report...")
        report_path = os.path.join(self.output_dir, "collection_report.txt")
        
        # 1. 데이터 집계
        total_papers = 0
        hop_counts = {}       # {hop: count}
        year_counts_per_hop = {} # {hop: {year: count}}
        total_year_counts = {}   # {year: count}
        
        nodes_dir = os.path.join(self.output_dir, "nodes")
        if not os.path.exists(nodes_dir): return

        # 모든 nodes/*.jsonl 파일 순회
        for fname in sorted(os.listdir(nodes_dir)):
            if not fname.endswith(".jsonl"): continue
            
            with open(os.path.join(nodes_dir, fname), 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        node = json.loads(line)
                        hop = node.get('hop')
                        year = node.get('year')
                        
                        # Hop별 카운트
                        hop_counts[hop] = hop_counts.get(hop, 0) + 1
                        total_papers += 1
                        
                        # 연도별 카운트 (None은 'Unknown'으로 처리)
                        y_key = year if year else 'Unknown'
                        
                        # Hop별 연도 분포
                        if hop not in year_counts_per_hop: year_counts_per_hop[hop] = {}
                        year_counts_per_hop[hop][y_key] = year_counts_per_hop[hop].get(y_key, 0) + 1
                        
                        # 전체 연도 분포
                        total_year_counts[y_key] = total_year_counts.get(y_key, 0) + 1
                    except: pass

        # 2. 리포트 작성
        with open(report_path, 'w', encoding='utf-8') as f:
            # [Section 1] 설정 정보
            f.write("="*60 + "\n")
            f.write(f"🔬 Collection Report\n")
            f.write(f"   Generated at: {datetime.now().isoformat()}\n")
            f.write("="*60 + "\n\n")
            
            f.write("[1] Collection Settings\n")
            f.write("-" * 30 + "\n")
            for key, value in vars(self.args).items():
                f.write(f"   • {key:<20}: {value}\n")
            f.write("\n")
            
            # [Section 2] 전체 요약
            f.write("[2] Total Summary\n")
            f.write("-" * 30 + "\n")
            f.write(f"   • Total Papers Collected : {total_papers:,}\n")
            f.write(f"   • Max Hop Reached        : {max(hop_counts.keys()) if hop_counts else 0}\n\n")
            
            # [Section 3] Hop별 상세 통계
            f.write("[3] Statistics by Hop\n")
            f.write("-" * 30 + "\n")
            sorted_hops = sorted(hop_counts.keys())
            
            for h in sorted_hops:
                count = hop_counts[h]
                ratio = (count / total_papers * 100) if total_papers > 0 else 0
                f.write(f"\n   [Hop {h}] Count: {count:,} ({ratio:.1f}%)\n")
                
                # 해당 Hop의 연도 데이터
                y_data = year_counts_per_hop.get(h, {})
                self._write_year_stats(f, y_data)
                
            # [Section 4] 전체 데이터 연도 통계
            f.write("\n" + "="*60 + "\n")
            f.write("[4] Grand Total Year Distribution\n")
            f.write("="*60 + "\n")
            self._write_year_stats(f, total_year_counts)
            
        print(f"✅ Report saved to: {report_path}")

    def _write_year_stats(self, f, year_data):
        """연도별 통계 작성 헬퍼 함수 (고정 구간 & 동적 구간)"""
        valid_years = {k: v for k, v in year_data.items() if isinstance(k, int)}
        unknown_count = year_data.get('Unknown', 0)
        
        # 1) 10년 단위 고정 구간 (Decades)
        f.write("\n      A. Fixed Intervals (Decades)\n")
        f.write("      " + "-"*40 + "\n")
        
        # 구간 정의
        decades = [
            (2020, 2025, "2020s (Seed)"),
            (2010, 2019, "2010s"),
            (2000, 2009, "2000s"),
            (1990, 1999, "1990s"),
            (1980, 1989, "1980s")
        ]
        
        for start, end, label in decades:
            cnt = sum(v for y, v in valid_years.items() if start <= y <= end)
            f.write(f"      • {start}~{end} ({label:<12}): {cnt:,}\n")
        
        # 범위 밖 (Older)
        older_cnt = sum(v for y, v in valid_years.items() if y < 1980)
        if older_cnt > 0:
            f.write(f"      • ~1979 (Older)              : {older_cnt:,}\n")
            
        if unknown_count > 0:
            f.write(f"      • Unknown Year               : {unknown_count:,}\n")

        # 2) Dynamic 구간 (max_year_diff 기준)
        gap = self.args.max_year_diff
        if gap:
            f.write("\n      B. Dynamic Intervals (Gap: {})\n".format(gap))
            f.write("      " + "-"*40 + "\n")
            
            # Seed 구간 고정
            seed_start, seed_end = 2020, 2025
            seed_cnt = sum(v for y, v in valid_years.items() if seed_start <= y <= seed_end)
            f.write(f"      • {seed_start}~{seed_end} (Seed Fixed)   : {seed_cnt:,}\n")
            
            # Dynamic Loop
            # 시작점: 2019부터 gap만큼 내려감
            curr_high = 2019
            min_year = 1980
            
            while curr_high >= min_year:
                curr_low = curr_high - gap + 1
                # 범위가 1980 밑으로 내려가면 1980에서 자름 (혹은 그대로 표기)
                # 여기선 표기대로 출력
                
                cnt = sum(v for y, v in valid_years.items() if curr_low <= y <= curr_high)
                f.write(f"      • {curr_low:>4}~{curr_high:<4}               : {cnt:,}\n")
                
                curr_high = curr_low - 1

    def run(self):
        try:
            self.load_state()
            for h in range(self.args.start_hop, self.args.max_hops + 1):
                self.process_hop(h - 1)
                
                # 다음 Hop 준비
                self.current_layer = [d for d, val in self.visited.items() if val[0] == h]
                if not self.current_layer:
                    print("🛑 No more papers to expand.")
                    break

            # 모든 작업 완료 후 통계 리포트 생성
            self.generate_final_report()
            print("\n🎉 Collection Finished.")

        except KeyboardInterrupt:
            print("\n🛑 Interrupted by user.")
        except StopIteration:
            print("\n🛑 Process stopped due to API Limit.")
        except Exception as e:
            print(f"\n❌ Unexpected Error: {e}")
            import traceback; traceback.print_exc()
    
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Integrated Hop Collector with SQLite Caching")
    parser.add_argument("--input_file", required=True, help="Path to input seed/node file")
    parser.add_argument("--api_source", choices=['openalex', 'crossref', 'scopus'], default='openalex', help="Metadata Source API")
    
    parser.add_argument("--start_hop", type=int, default=1, help="Hop number to generate (e.g., 1 means 0->1)")
    parser.add_argument("--max_hops", type=int, default=2, help="Final hop number")
    parser.add_argument("--max_neighbors", type=int, default=5, help="Top-K neighbors to keep")
    parser.add_argument("--max_year_diff", type=int, default=None, help="Max year difference filter")
    parser.add_argument("--resume", action="store_true", help="Resume from existing results")
    
    args = parser.parse_args()
    
    collector = IntegratedHopCollector(args)
    collector.run()

"""
[사용 예시 (Usage Examples)]

1. 🟢 OpenAlex 사용
   python hop_collector.py --input_file ./seeds/hop_0.jsonl --api_source openalex --start_hop 1 --max_hops 2 --max_neighbors 5


2. 🟣 Scopus 사용
   python hop_collector.py --input_file ./seeds/hop_0.jsonl --api_source scopus --start_hop 1 --max_hops 2

3. 🟠 Crossref 사용
   python hop_collector.py --input_file ./seeds/hop_0.jsonl --api_source crossref --start_hop 1 --max_hops 2


4. 🔄 작업 재개 (Resume)
   python hop_collector.py --input_file ./results_old/nodes/hop_2.jsonl --api_source openalex --start_hop 3 --max_hops 4 --resume
"""