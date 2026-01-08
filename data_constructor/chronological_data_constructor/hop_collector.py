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
# ======================================================
OPENCITATIONS_BASE_URL = "https://opencitations.net/index/coci/api/v1"

# API Base URLs
OPENALEX_BASE_URL = "https://api.openalex.org/works"
CROSSREF_BASE_URL = "https://api.crossref.org/works"
SCOPUS_BASE_URL = "https://api.elsevier.com/content/search/scopus"

# Default Emails (Polite Pool)
DEFAULT_EMAIL = "EMAIL" 

SCOPUS_KEYS = [
    "key1",
    "key2",
    "key3",
]

DB_FILENAME = "shared_metadata.db"

MAX_WORKERS_OC = 10
MAX_WORKERS_META = 10
CHUNK_SIZE = 50
BATCH_SIZE = 40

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
        """ DOI (year, cit) """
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
        """ DOI  Top-30 References """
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
        """API     (INSERT OR IGNORE -> UPDATE)"""
        if not data_list: return
        now = datetime.now().isoformat()
        
        with self.lock, sqlite3.connect(self.db_path) as conn:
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
        """  cached_refs   (JSON )"""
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
        
        self.metadata_fetcher = MetadataFetcher(args.api_source, self.session)
        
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
                
                target_sub = "nodes" if "hop_" in fname and "to" not in fname else "edges"
                shutil.copyfile(os.path.join(d, fname), os.path.join(self.output_dir, target_sub, fname))
                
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
          1   (Cache Hit/Miss  )
        Return: (EdgeDict, List[NodeDict])
        """
        parent_info = self.visited.get(parent_doi)
        if not parent_info: return None, []
        _, seed_doi, parent_year, _ = parent_info

        cached_refs = self.db.get_cached_refs(parent_doi)
        
        top_k_candidates = []
        cache_hit = False
        
        if cached_refs:
            filtered_cached = []
            for r in cached_refs:
                # r = {'doi':.., 'year':.., 'citation_count':..}
                if self._is_valid_year(parent_year, r.get('year')):
                    filtered_cached.append(r)
            
            if len(filtered_cached) >= self.args.max_neighbors:
                top_k_candidates = filtered_cached[:self.args.max_neighbors]
                cache_hit = True
            elif len(cached_refs) < 30: 
                top_k_candidates = filtered_cached
                cache_hit = True
        
        raw_ref_count = 0
        if not cache_hit:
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
            
            existing_meta = self.db.get_metadata_map(ref_dois)
            missing_dois = [d for d in ref_dois if d not in existing_meta]
            
            new_meta_map = {}
            if missing_dois:
                batches = [missing_dois[i:i+BATCH_SIZE] for i in range(0, len(missing_dois), BATCH_SIZE)]
                with ThreadPoolExecutor(max_workers=MAX_WORKERS_META) as exc:
                    futures = [exc.submit(self.metadata_fetcher.fetch_batch, b) for b in batches]
                    for f in as_completed(futures):
                        try:
                            batch_res = f.result() # Scopus 429 raises StopIteration
                            new_meta_map.update(batch_res)
                        except StopIteration: raise
                        except: pass
                
                if new_meta_map:
                    self.db.upsert_metadata_batch(list(new_meta_map.values()), self.args.api_source)
            
            full_meta = {**existing_meta, **new_meta_map} # {doi: {year, cit}}
            
            all_candidates = []
            for d in ref_dois:
                m = full_meta.get(d, {})
                all_candidates.append({
                    'doi': d,
                    'year': m.get('year'),
                    'citation_count': m.get('citation_count', 0)
                })
            
            all_candidates.sort(key=lambda x: x['citation_count'], reverse=True)
            
            self.db.update_cached_refs(parent_doi, all_candidates[:30])
            
            valid_candidates = [c for c in all_candidates if self._is_valid_year(parent_year, c['year'])]
            top_k_candidates = valid_candidates[:self.args.max_neighbors]

        else:
            raw_ref_count = len(top_k_candidates) 

        if not top_k_candidates: return None, []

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
        [Final Step]      
        """
        print("\n📊 Generating Final Statistics Report...")
        report_path = os.path.join(self.output_dir, "collection_report.txt")
        
        total_papers = 0
        hop_counts = {}       # {hop: count}
        year_counts_per_hop = {} # {hop: {year: count}}
        total_year_counts = {}   # {year: count}
        
        nodes_dir = os.path.join(self.output_dir, "nodes")
        if not os.path.exists(nodes_dir): return

        for fname in sorted(os.listdir(nodes_dir)):
            if not fname.endswith(".jsonl"): continue
            
            with open(os.path.join(nodes_dir, fname), 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        node = json.loads(line)
                        hop = node.get('hop')
                        year = node.get('year')
                        
                        hop_counts[hop] = hop_counts.get(hop, 0) + 1
                        total_papers += 1
                        
                        y_key = year if year else 'Unknown'
                        
                        if hop not in year_counts_per_hop: year_counts_per_hop[hop] = {}
                        year_counts_per_hop[hop][y_key] = year_counts_per_hop[hop].get(y_key, 0) + 1
                        
                        total_year_counts[y_key] = total_year_counts.get(y_key, 0) + 1
                    except: pass

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write(f"🔬 Collection Report\n")
            f.write(f"   Generated at: {datetime.now().isoformat()}\n")
            f.write("="*60 + "\n\n")
            
            f.write("[1] Collection Settings\n")
            f.write("-" * 30 + "\n")
            for key, value in vars(self.args).items():
                f.write(f"   • {key:<20}: {value}\n")
            f.write("\n")
            
            f.write("[2] Total Summary\n")
            f.write("-" * 30 + "\n")
            f.write(f"   • Total Papers Collected : {total_papers:,}\n")
            f.write(f"   • Max Hop Reached        : {max(hop_counts.keys()) if hop_counts else 0}\n\n")
            
            f.write("[3] Statistics by Hop\n")
            f.write("-" * 30 + "\n")
            sorted_hops = sorted(hop_counts.keys())
            
            for h in sorted_hops:
                count = hop_counts[h]
                ratio = (count / total_papers * 100) if total_papers > 0 else 0
                f.write(f"\n   [Hop {h}] Count: {count:,} ({ratio:.1f}%)\n")
                
                y_data = year_counts_per_hop.get(h, {})
                self._write_year_stats(f, y_data)
                
            f.write("\n" + "="*60 + "\n")
            f.write("[4] Grand Total Year Distribution\n")
            f.write("="*60 + "\n")
            self._write_year_stats(f, total_year_counts)
            
        print(f"✅ Report saved to: {report_path}")

    def _write_year_stats(self, f, year_data):
        """     (  &  )"""
        valid_years = {k: v for k, v in year_data.items() if isinstance(k, int)}
        unknown_count = year_data.get('Unknown', 0)
        
        f.write("\n      A. Fixed Intervals (Decades)\n")
        f.write("      " + "-"*40 + "\n")
        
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
        
        older_cnt = sum(v for y, v in valid_years.items() if y < 1980)
        if older_cnt > 0:
            f.write(f"      • ~1979 (Older)              : {older_cnt:,}\n")
            
        if unknown_count > 0:
            f.write(f"      • Unknown Year               : {unknown_count:,}\n")

        gap = self.args.max_year_diff
        if gap:
            f.write("\n      B. Dynamic Intervals (Gap: {})\n".format(gap))
            f.write("      " + "-"*40 + "\n")
            
            seed_start, seed_end = 2020, 2025
            seed_cnt = sum(v for y, v in valid_years.items() if seed_start <= y <= seed_end)
            f.write(f"      • {seed_start}~{seed_end} (Seed Fixed)   : {seed_cnt:,}\n")
            
            # Dynamic Loop
            curr_high = 2019
            min_year = 1980
            
            while curr_high >= min_year:
                curr_low = curr_high - gap + 1
                
                cnt = sum(v for y, v in valid_years.items() if curr_low <= y <= curr_high)
                f.write(f"      • {curr_low:>4}~{curr_high:<4}               : {cnt:,}\n")
                
                curr_high = curr_low - 1

    def run(self):
        try:
            self.load_state()
            for h in range(self.args.start_hop, self.args.max_hops + 1):
                self.process_hop(h - 1)
                
                self.current_layer = [d for d, val in self.visited.items() if val[0] == h]
                if not self.current_layer:
                    print("🛑 No more papers to expand.")
                    break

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
[  (Usage Examples)]

1. 🟢 OpenAlex 
   python hop_collector.py --input_file ./seeds/hop_0.jsonl --api_source openalex --start_hop 1 --max_hops 2 --max_neighbors 5

2. 🟣 Scopus 
   python hop_collector.py --input_file ./seeds/hop_0.jsonl --api_source scopus --start_hop 1 --max_hops 2

3. 🟠 Crossref 
   python hop_collector.py --input_file ./seeds/hop_0.jsonl --api_source crossref --start_hop 1 --max_hops 2

4. 🔄   (Resume)
   python hop_collector.py --input_file ./results_old/nodes/hop_2.jsonl --api_source openalex --start_hop 3 --max_hops 4 --resume
"""
