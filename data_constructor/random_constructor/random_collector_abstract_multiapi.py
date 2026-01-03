import os
import json
import time
import random
import argparse
import threading
import sqlite3
import urllib.parse
import requests
import xml.etree.ElementTree as ET
from datetime import datetime
from dataclasses import dataclass
from typing import Optional, Dict, Any, List, Set
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter

# ======================================================
# [설정] 상수 및 API 키 설정 (하드코딩)
# ======================================================
CONTACT_EMAIL = "EMAIL"

S2_API_KEY_FILE = "api_key.txt"
ELSEVIER_API_KEY_FILE = "elsevier_key.txt"
CORE_API_KEY = "KEY"

DB_FILENAME = "shared_abstracts.db"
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
        self.keys: List[str] = []
        self.name = name
        try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    self.keys = [line.strip() for line in f if line.strip()]
                print(f"[{name}] Loaded {len(self.keys)} keys from {path}")
            else:
                print(f"[{name}] Key file not found: {path}")
        except Exception as e:
            print(f"[{name}] Error loading keys: {e}")

    def get_key(self) -> Optional[str]:
        if not self.keys:
            return None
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
                if title and abstract:
                    return ArticleInfo(doi=doi, source="DB_CACHE", title=title, abstract=abstract)
        return None

    def upsert(self, info: ArticleInfo):
        """
        DB 저장 (구형 SQLite 호환)
        1. INSERT OR IGNORE 시도
        2. UPDATE 시도 (조건: 기존 Abstract가 비어있거나, 새 Abstract가 더 길 때)
        """
        if not info.title and not info.abstract:
            return

        now = datetime.now().isoformat()

        with self.lock, sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR IGNORE INTO abstracts (doi, title, abstract, updated_at)
                VALUES (?, ?, ?, ?)
            """, (info.doi, info.title, info.abstract, now))

            conn.execute("""
                UPDATE abstracts
                SET title = ?, abstract = ?, updated_at = ?
                WHERE doi = ? AND (abstract IS NULL OR length(?) > length(abstract))
            """, (info.title, info.abstract, now, info.doi, info.abstract))
            conn.commit()

# ======================================================
# [API] Fetch Functions
# ======================================================
def reconstruct_openalex_abstract(idx: Optional[Dict[str, List[int]]]) -> Optional[str]:
    if not idx:
        return None
    max_pos = 0
    for positions in idx.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    tokens = [None] * (max_pos + 1)
    for token, positions in idx.items():
        for p in positions:
            if 0 <= p < len(tokens):
                tokens[p] = token
    text = " ".join(t or "" for t in tokens).strip()
    return text or None

def fetch_openalex(doi: str) -> Optional[ArticleInfo]:
    url = f"https://api.openalex.org/works/https://doi.org/{doi}"
    params = {}
    if CONTACT_EMAIL:
        params["mailto"] = CONTACT_EMAIL
    try:
        r = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200:
            data = r.json()
            title = data.get("title")
            abstract = reconstruct_openalex_abstract(data.get("abstract_inverted_index"))
            if title or abstract:
                return ArticleInfo(doi, "OpenAlex", title, abstract)
    except:
        pass
    return None

def fetch_europe_pmc(doi: str) -> Optional[ArticleInfo]:
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {"query": f"doi:{doi}", "format": "json", "resultType": "core"}
    if CONTACT_EMAIL:
        params["europepmcEmail"] = CONTACT_EMAIL
    try:
        r = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200:
            data = r.json()
            results = (data.get("resultList") or {}).get("result") or []
            if results:
                rec = results[0]
                return ArticleInfo(doi, "EuropePMC", rec.get("title"), rec.get("abstractText"))
    except:
        pass
    return None

def fetch_elsevier(doi: str) -> Optional[ArticleInfo]:
    api_key = elsevier_provider.get_key()
    if not api_key:
        return None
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
    except:
        pass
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
    except:
        pass
    return None

def fetch_core(doi: str) -> Optional[ArticleInfo]:
    if not CORE_API_KEY:
        return None
    url = "https://api.core.ac.uk/v3/search/works"
    headers = {"Authorization": f"Bearer {CORE_API_KEY}", "Content-Type": "application/json"}
    try:
        r = requests.post(
            url,
            headers=headers,
            data=json.dumps({"q": f"doi:{doi}", "limit": 1}),
            timeout=REQUEST_TIMEOUT
        )
        if r.status_code == 200:
            results = r.json().get("results", [])
            if results:
                return ArticleInfo(doi, "CORE", results[0].get("title"), results[0].get("abstract"))
    except:
        pass
    return None

def fetch_pubmed(doi: str) -> Optional[ArticleInfo]:
    # 1) ID converter
    try:
        conv = requests.get(
            "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/",
            params={"ids": doi, "format": "json"},
            timeout=REQUEST_TIMEOUT
        )
        if conv.status_code != 200:
            return None
        records = conv.json().get("records", [])
        if not records:
            return None
        pmid = records[0].get("pmid")
        if not pmid:
            return None
    except:
        return None

    # 2) efetch
    try:
        efetch = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pubmed", "id": pmid, "retmode": "xml", "email": CONTACT_EMAIL},
            timeout=REQUEST_TIMEOUT
        )
        if efetch.status_code != 200:
            return None
        root = ET.fromstring(efetch.text)
        title = root.findtext(".//ArticleTitle")
        parts = [el.text for el in root.findall(".//Abstract/AbstractText") if el.text]
        abstract = " ".join(parts).strip() if parts else None
        if title or abstract:
            return ArticleInfo(doi, "PubMed", title, abstract)
    except:
        pass
    return None

# ======================================================
# [Logic] Main Pipeline (DOI-level)
# ======================================================
class MultiAPICollector:
    def __init__(self):
        self.db = AbstractDB()
        # 순서 유지: OpenAlex -> EuropePMC -> Elsevier -> S2 -> CORE -> PubMed
        self.api_pipeline = [
            fetch_openalex,
            fetch_europe_pmc,
            fetch_elsevier,
            fetch_semantic_scholar,
            fetch_core,
            fetch_pubmed
        ]

    def process_doi(self, doi: str) -> Optional[ArticleInfo]:
        # 1) DB cache
        cached = self.db.get(doi)
        if cached:
            return cached

        # 2) API chain
        best_candidate: Optional[ArticleInfo] = None

        for api_func in self.api_pipeline:
            result = api_func(doi)
            if not result:
                continue

            abs_len = len(result.abstract) if result.abstract else 0

            # Case A: 충분히 긴 Abstract 발견 -> 즉시 채택
            if abs_len > 100:
                self.db.upsert(result)
                return result

            # Case B: 짧은 Abstract -> 후보로 저장 후 계속
            if best_candidate is None:
                best_candidate = result
            else:
                cur_best_len = len(best_candidate.abstract) if best_candidate.abstract else 0
                if abs_len > cur_best_len:
                    best_candidate = result

        # Loop 종료 후 최선책 선택
        if best_candidate:
            self.db.upsert(best_candidate)
            return best_candidate

        return None

# ======================================================
# [Pool / Done handling]
# ======================================================
def load_done_dois(path: str) -> Set[str]:
    done: Set[str] = set()
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                d = r.get("doi")
                if isinstance(d, str) and d.strip():
                    done.add(d.strip())
            except:
                pass
    return done

def load_pool_records(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except:
                continue
    return out

# ======================================================
# [Main]
# ======================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool_jsonl", required=True)
    ap.add_argument("--a_output_jsonl", required=True, help="A 코드 결과(이미 채운 파일)")
    ap.add_argument("--b_output_jsonl", required=True, help="B로 추가 채울 파일(새 파일 생성)")
    ap.add_argument("--target_n", type=int, required=True)
    ap.add_argument("--max_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20251226)
    args = ap.parse_args()

    random.seed(args.seed)

    # A 결과에서 이미 채운 DOI 수집
    done_dois = load_done_dois(args.a_output_jsonl)
    already = len(done_dois)
    need = max(0, args.target_n - already)

    print(f"[A output] already_kept={already:,} from {args.a_output_jsonl}")
    print(f"[target] target_n={args.target_n:,} -> need_from_B={need:,}")
    if need == 0:
        print("Nothing to do.")
        return

    # pool 전체 로드 + 셔플
    pool = load_pool_records(args.pool_jsonl)
    print(f"[pool] loaded={len(pool):,} from {args.pool_jsonl}")

    random.shuffle(pool)
    print(f"[pool] shuffled (seed={args.seed})")

    collector = MultiAPICollector()

    source_counts = Counter()
    kept_b = 0
    scanned = 0
    skipped_done = 0
    missing_doi = 0
    submitted = 0
    finished = 0

    t0 = time.time()
    last_log_t = t0

    # inflight 제어 파라미터(너무 크면 메모리/지연 증가)
    INFLIGHT_MAX = args.max_workers * 40
    DRAIN_BATCH = args.max_workers * 20

    with open(args.b_output_jsonl, "w", encoding="utf-8") as f_out, ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futures: Dict[Any, Dict[str, Any]] = {}

        def drain_some(limit: int):
            nonlocal kept_b, finished
            # futures 중 일부만 as_completed로 drain
            keys = list(futures.keys())[:limit]
            for fut in as_completed(keys):
                base = futures.pop(fut, None)
                if base is None:
                    continue
                finished += 1

                info = None
                try:
                    info = fut.result()
                except:
                    info = None

                if info and info.title and info.abstract:
                    out = dict(base)
                    out["title"] = info.title
                    out["abstract"] = info.abstract
                    out["text_source"] = info.source
                    f_out.write(json.dumps(out, ensure_ascii=False) + "\n")
                    kept_b += 1
                    done_dois.add(info.doi)
                    source_counts[info.source] += 1

                if kept_b >= need:
                    break

        for rec in pool:
            if kept_b >= need:
                break

            scanned += 1
            doi = rec.get("doi")

            if not isinstance(doi, str) or not doi.strip():
                missing_doi += 1
                continue
            doi = doi.strip()

            if doi in done_dois:
                skipped_done += 1
                continue

            # submit task
            futures[ex.submit(collector.process_doi, doi)] = rec
            submitted += 1

            # inflight가 커지면 일부 drain
            if len(futures) >= INFLIGHT_MAX:
                drain_some(DRAIN_BATCH)

            # 주기적 로그
            now = time.time()
            if now - last_log_t >= 15:
                elapsed = (now - t0) / 60
                print(
                    f"[tick] kept_b={kept_b:,}/{need:,} | scanned={scanned:,} | "
                    f"submitted={submitted:,} finished={finished:,} inflight={len(futures):,} | "
                    f"skipped_done={skipped_done:,} missing_doi={missing_doi:,} | "
                    f"elapsed={elapsed:.2f} min"
                )
                last_log_t = now

        # 남은 futures 전부 drain
        if kept_b < need and futures:
            drain_some(len(futures))

    elapsed = time.time() - t0

    print("\n==== DONE (B FILL) ====")
    print(f"need={need:,} | kept_b={kept_b:,}")
    print(f"scanned={scanned:,} | skipped_done={skipped_done:,} | missing_doi={missing_doi:,}")
    print(f"submitted={submitted:,} | finished={finished:,}")
    print(f"elapsed={elapsed/60:.2f} min")
    print("[source distribution]")
    for k, v in source_counts.most_common():
        print(f"  {k}: {v:,}")

    if kept_b < need:
        print("\n[warn] Could not fill all remaining items from this pool.")
        print("Actions: (1) increase pool size, (2) relax success criteria, (3) add more sources/keys, or (4) rerun with larger pool.")

if __name__ == "__main__":
    main()
