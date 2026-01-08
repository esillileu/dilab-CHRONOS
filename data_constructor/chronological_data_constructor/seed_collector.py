import json
import argparse
import os
import requests
import time
import threading
from itertools import cycle
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Set
from collections import Counter

# ======================================================
# ======================================================
OPENCITATIONS_BASE_URL = "https://opencitations.net/index/coci/api/v1/references"
MAX_WORKERS_OC = 15

SCOPUS_API_KEYS = [
    "key1",
    "key2",
    "key3",
]
SCOPUS_BATCH_SIZE = 25
MAX_WORKERS_SCOPUS = 10
MAX_RETRIES = 3
RETRY_DELAY = 2

class SeedPipeline:
    def __init__(self, input_file, output_file, min_year):
        self.input_file = input_file
        self.output_file = output_file
        self.min_year = min_year
        
        # Scopus Key Rotation
        self.api_key_cycle = cycle(SCOPUS_API_KEYS)
        self.key_lock = threading.Lock()
        
        # Requests Session
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=50, 
            pool_maxsize=50,
            max_retries=1
        )
        self.session.mount('https://', adapter)

    def get_next_api_key(self):
        with self.key_lock:
            return next(self.api_key_cycle)

    # ======================================================
    # ======================================================
    def load_dois(self) -> List[str]:
        print(f"📂 1.  : {self.input_file}")
        if not os.path.exists(self.input_file):
            print("❌ Input file not found.")
            return []

        with open(self.input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        unique_dois = set()
        for item in data:
            raw = str(item.get("doi", "")).strip().lower()
            if raw:
                unique_dois.add(raw)
                
        print(f"   -  DOI  (  ): {len(unique_dois):,}")
        return list(unique_dois)

    # ======================================================
    # ======================================================
    def _fetch_scopus_batch(self, batch_dois: List[str]) -> Dict[str, Dict]:
        api_key = self.get_next_api_key()
        query = " OR ".join([f"DOI({d})" for d in batch_dois])
        url = "https://api.elsevier.com/content/search/scopus"
        headers = {"X-ELS-APIKey": api_key, "Accept": "application/json"}
        params = {"query": query, "field": "doi,citedby-count,coverDate", "count": SCOPUS_BATCH_SIZE}
        
        res = {}
        for i in range(MAX_RETRIES):
            try:
                resp = self.session.get(url, headers=headers, params=params, timeout=20)
                if resp.status_code == 200:
                    data = resp.json()
                    for entry in data.get('search-results', {}).get('entry', []):
                        d = entry.get('prism:doi', '').lower()
                        c = entry.get('citedby-count')
                        date = entry.get('prism:coverDate')
                        year = int(date.split('-')[0]) if date else None
                        
                        if d and year is not None:
                            res[d] = {
                                'citation_count': int(c) if c else 0,
                                'year': year
                            }
                    return res
                elif resp.status_code in [429, 401]: # Rate Limit or Auth Error
                    time.sleep(RETRY_DELAY * 2)
                else:
                    time.sleep(RETRY_DELAY)
            except:
                time.sleep(RETRY_DELAY)
        return res

    def filter_by_scopus(self, dois: List[str]) -> Dict[str, Dict]:
        """
        Scopus API   , min_year  .
        : {doi: {'year': 2024, 'citation_count': 10}, ...}
        """
        print(f"\n🔍 2. Scopus     (: >= {self.min_year})")
        
        valid_metadata = {}
        batches = [dois[i:i+SCOPUS_BATCH_SIZE] for i in range(0, len(dois), SCOPUS_BATCH_SIZE)]
        total_batches = len(batches)
        
        with ThreadPoolExecutor(max_workers=MAX_WORKERS_SCOPUS) as executor:
            futures = [executor.submit(self._fetch_scopus_batch, b) for b in batches]
            
            completed = 0
            for future in as_completed(futures):
                try:
                    result_map = future.result()
                    for doi, meta in result_map.items():
                        if meta['year'] >= self.min_year:
                            valid_metadata[doi] = meta
                except:
                    pass
                
                completed += 1
                print(f"\r   : {completed}/{total_batches}  - : {len(valid_metadata):,}", end='')
        
        print(f"\n   -> Scopus  : {len(valid_metadata):,} (  , Scopus ,    )")
        return valid_metadata

    # ======================================================
    # ======================================================
    def _check_oc_reference(self, doi: str) -> bool:
        url = f"{OPENCITATIONS_BASE_URL}/{doi}"
        for i in range(MAX_RETRIES):
            try:
                resp = self.session.get(url, timeout=10)
                if resp.status_code == 200:
                    data = resp.json()
                    return True if data and len(data) > 0 else False
                elif resp.status_code == 404:
                    return False
                elif resp.status_code == 429:
                    time.sleep(RETRY_DELAY)
            except:
                time.sleep(RETRY_DELAY)
        return False

    def filter_by_opencitations(self, candidates: Dict[str, Dict]) -> List[Dict]:
        """
        Scopus    Reference   .
        """
        print(f"\n🔗 3. OpenCitations   (: {len(candidates):,})")
        
        final_nodes = []
        dois_to_check = list(candidates.keys())
        total = len(dois_to_check)
        completed = 0
        
        with ThreadPoolExecutor(max_workers=MAX_WORKERS_OC) as executor:
            future_to_doi = {executor.submit(self._check_oc_reference, d): d for d in dois_to_check}
            
            for future in as_completed(future_to_doi):
                doi = future_to_doi[future]
                has_ref = False
                try:
                    has_ref = future.result()
                except:
                    pass
                
                if has_ref:
                    meta = candidates[doi]
                    node = {
                        "doi": doi,
                        "citation_count": meta['citation_count'],
                        "year": meta['year'],
                        "hop": 0,
                        "seed_doi": doi
                    }
                    final_nodes.append(node)
                
                completed += 1
                if completed % 50 == 0:
                     print(f"\r   : {completed}/{total} - : {len(final_nodes):,}", end='')
                     
        print(f"\n   ->  : {len(final_nodes):,}")
        return final_nodes

    # ======================================================
    # ======================================================
    def save_statistics(self, final_data: List[Dict]):
        """
             TXT  .
         output_file  _stats.txt  .
        """
        if not final_data:
            return

        years = [item['year'] for item in final_data if item.get('year')]
        year_counts = Counter(years)
        
        base_name, _ = os.path.splitext(self.output_file)
        stats_file = f"{base_name}_stats.txt"
        
        print(f"\n📊   ...")
        
        try:
            with open(stats_file, 'w', encoding='utf-8') as f:
                f.write(f"======================================================\n")
                f.write(f" [Hop 0] Seed Statistics Summary\n")
                f.write(f"======================================================\n")
                f.write(f"Input Source : {self.input_file}\n")
                f.write(f"Target File  : {self.output_file}\n")
                f.write(f"Min Year Cut : >= {self.min_year}\n")
                f.write(f"Total Count  : {len(final_data):,}\n")
                f.write(f"======================================================\n")
                f.write(f"Year Distribution:\n\n")
                
                for year, count in sorted(year_counts.items(), key=lambda x: x[0], reverse=True):
                    f.write(f"  - {year}: {count:,} papers\n")
                
                f.write(f"======================================================\n")
            
            print(f"   ->    : {stats_file}")
            
        except Exception as e:
            print(f"❌    : {e}")

    # ======================================================
    # Main Execution
    # ======================================================
    def run(self):
        # 1. Load
        all_dois = self.load_dois()
        if not all_dois: return

        # 2. Filter by Scopus (Year)
        candidates = self.filter_by_scopus(all_dois)
        
        if not candidates:
            print("❌ Scopus     . (   )")
            return

        # 3. Filter by OpenCitations (Has Refs)
        final_data = self.filter_by_opencitations(candidates)

        # 4. Save JSONL
        print(f"\n💾 4.  : {self.output_file}")
        output_dir = os.path.dirname(self.output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        with open(self.output_file, 'w', encoding='utf-8') as f:
            for node in final_data:
                f.write(json.dumps(node, ensure_ascii=False) + '\n')
        
        # 5. Save Statistics (TXT)
        self.save_statistics(final_data)
                
        print(f"✅  ! {len(final_data):,}  Seed .")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Integrated Hop0 Generator (API-based Filtering)")
    parser.add_argument("input_file", help="Path to original raw JSON file")
    parser.add_argument("--output", default="./seeds/hop_0.jsonl", help="Output path for hop_0.jsonl")
    parser.add_argument("--min_year", type=int, required=True, help="Minimum year (inclusive) validated by Scopus")
    
    args = parser.parse_args()
    
    pipeline = SeedPipeline(args.input_file, args.output, args.min_year)
    pipeline.run()

"""

#      .
python seed_collector.py ./seeds/whole_seed.json --output ./seeds/2020plus/hop_0.jsonl --min_year 2020

"""
