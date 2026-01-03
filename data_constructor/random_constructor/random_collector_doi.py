import os
import json
import time
import random
import gzip
import io
import hashlib
import requests
from typing import Dict, Any, Iterable, List, Optional

import re



# =========================
# Config
# =========================
API_KEY_FILE = "api_key.txt"
DATASETS_BASE = "https://api.semanticscholar.org/datasets/v1"
DATASET_NAME = "papers"

# ✅ target categories (source 무시, OR 조건)
# TARGET_CATEGORIES = ["Materials Science", "Chemistry"]

# K_TARGET = 50_000
# OUTPUT_JSONL = "random_collection_50000_doi.jsonl"
# META_JSON = "random_collection_50000_doi.meta.json"


TARGET_CATEGORIES = [
    "Materials Science",
    "Chemistry",
    "Physics",
    "Engineering",
    "Environmental Science",
    "Geology",
    "Agricultural and Food Sciences",
]

K_TARGET = 300_000
OUTPUT_JSONL = "random_collection_300k_board_doi.jsonl"
META_JSON = "random_collection_300k_doi.meta.json"

# (옵션) 연도 필터 — 필요하면 True로
ENABLE_YEAR_FILTER = True
YEAR_MIN, YEAR_MAX = 1980, 2025

# ✅ DOI 필터 (새로 추가)
REQUIRE_DOI = True

# ✅ 기존 수집 DOI 제외 필터 (선택적)
EXCLUDE_EXISTING = True  # True로 설정 시 활성화
# EXCLUDE_EXISTING_JSONL = "final_random_with_abstract_183202.concate_B.no_doi.jsonl"  # 제외할 DOI가 포함된 JSONL 파일
EXCLUDE_EXISTING_JSONL = "random_collection_183k_noabs.jsonl"  # 제외할 DOI가 포함된 JSONL 파일


# 초기 채택 확률(자동 조정 로직 포함이라 대략값으로 시작)
INITIAL_ACCEPT_PROB = 0.05

# 재현성 seed (같은 release+seed면 같은 샘플)
HASH_SEED = "seed_17"

# 로그/조정 파라미터
PRINT_EVERY_KEEP = 5000            # 몇 개 저장할 때마다 출력
PRINT_EVERY_SEC = 20               # 몇 초마다 한 번 출력
ADJUST_EVERY_TARGET = 200_000       # target 후보를 이만큼 볼 때마다 accept_prob 조정
ACCEPT_PROB_MIN = 0.001
ACCEPT_PROB_MAX = 0.30

# 저장할 필드 (덤프 스키마 소문자 기준)
# SAVE_KEYS = [
#     "corpusid", "title", "year", "url", "venue", "journal",
#     "authors", "publicationdate", "referencecount", "citationcount",
#     "influentialcitationcount", "isopenaccess", "publicationtypes",
#     "publicationvenueid", "externalids", "s2fieldsofstudy"
# ]
SAVE_KEYS = [
    "corpusid", "title", "year", "s2fieldsofstudy",
    "url", "journal", "authors", "publicationdate", 
    "referencecount", "citationcount", "influentialcitationcount", 
    "isopenaccess", "externalids"
]

# =========================
# Helpers
# =========================
def load_api_keys(path: str) -> List[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    keys = [l.strip() for l in open(path, "r", encoding="utf-8") if l.strip()]
    if not keys:
        raise ValueError("No API keys found in api.txt")
    return keys

def norm_doi(x):
    if x is None:
        return None
    if not isinstance(x, str):
        x = str(x)
    s = x.strip().lower()
    if not s or s in {"none", "null", "nan", "na", "n/a"}:
        return None
    s = re.sub(r"^\s*(https?://(dx\.)?doi\.org/)", "", s)
    s = re.sub(r"^\s*doi\s*:\s*", "", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".,;:)]}>\"'")
    return s or None



def load_excluded_dois(path: str) -> set:
    """
    ✅ 기존 수집된 논문의 DOI 목록 로드 (정규화 통일)

    Returns:
        set of normalized DOI strings
    """
    if not os.path.exists(path):
        print(f"[WARN] Exclude file not found: {path}")
        return set()

    excluded = set()
    load_start = time.time()

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                paper = json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] Failed to parse line {line_num} in {path}")
                continue

            doi = norm_doi(paper.get("doi"))
            if doi:
                excluded.add(doi)

    load_time = time.time() - load_start
    print(f"[INFO] Loaded {len(excluded):,} excluded DOIs from {path} ({load_time:.2f}s)")

    return excluded

def get_json_with_retry(url: str, headers: Dict[str, str], params: Optional[Dict[str, Any]] = None,
                        max_retries: int = 10, sleep_base: float = 1.5) -> Dict[str, Any]:
    for attempt in range(max_retries):
        r = requests.get(url, headers=headers, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(sleep_base * (attempt + 1))
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    raise RuntimeError("Retries exceeded")

def get_fresh_release_and_files() -> (str, List[str]):
    """
    presigned URL은 만료될 수 있으므로, 매 실행마다 files URL을 새로 받아온다.
    """
    keys = load_api_keys(API_KEY_FILE)
    headers = {"x-api-key": random.choice(keys)}

    latest = get_json_with_retry(f"{DATASETS_BASE}/release/latest", headers={})
    release_id = latest.get("release_id") or latest.get("releaseId") or latest.get("id")
    if not release_id:
        raise RuntimeError(f"Cannot parse release id: {latest}")

    info = get_json_with_retry(
        f"{DATASETS_BASE}/release/{release_id}/dataset/{DATASET_NAME}",
        headers=headers
    )
    files = info.get("files") or []
    if not files:
        raise RuntimeError(f"No files in dataset response: keys={list(info.keys())}")
    return release_id, files

def stream_gz_jsonl(url: str) -> Iterable[Dict[str, Any]]:
    """
    .gz JSONL HTTP 스트리밍 파서.
    400/403 같은 만료 케이스는 상위에서 URL 재발급으로 복구하도록 설계(여기서는 raise).
    """
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        gz = gzip.GzipFile(fileobj=r.raw)
        wrapper = io.TextIOWrapper(gz, encoding="utf-8")
        for line in wrapper:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue

def norm(s: str) -> str:
    return " ".join(s.strip().lower().split())

TARGET_SET_NORM = {norm(x) for x in TARGET_CATEGORIES}

def is_target_paper(p: Dict[str, Any]) -> bool:
    """
    s2fieldsofstudy: [{'category': 'Materials Science', 'source': '...'}, ...]
    - source 무시
    - category가 TARGET_CATEGORIES 중 하나면 True
    """
    s2fos = p.get("s2fieldsofstudy")
    if not isinstance(s2fos, list):
        return False
    for x in s2fos:
        if isinstance(x, dict) and isinstance(x.get("category"), str):
            if norm(x["category"]) in TARGET_SET_NORM:
                return True
    return False

def year_ok(p: Dict[str, Any]) -> bool:
    if not ENABLE_YEAR_FILTER:
        return True
    y = p.get("year")
    return isinstance(y, int) and (YEAR_MIN <= y <= YEAR_MAX)

def has_doi(p: Dict[str, Any]) -> bool:
    """
    ✅ DOI 존재 여부 체크
    """
    if not REQUIRE_DOI:
        return True
    
    ext = p.get("externalids")
    if not isinstance(ext, dict):
        return False
    
    doi = ext.get("DOI") or ext.get("doi")
    return doi is not None and isinstance(doi, str) and len(doi.strip()) > 0


def get_normalized_doi(p: Dict[str, Any]) -> Optional[str]:
    """
    ✅ 논문에서 정규화된 DOI 추출 (정규화 통일)

    Returns:
        normalized DOI string or None
    """
    ext = p.get("externalids")
    if not isinstance(ext, dict):
        return None

    doi = ext.get("DOI") or ext.get("doi")
    return norm_doi(doi)

def stable_u01_from_id(corpusid: Any, seed: str) -> float:
    """
    corpusid(정수)를 포함한 안정적 해시 -> [0,1)
    """
    s = f"{seed}|{corpusid}"
    h = hashlib.md5(s.encode("utf-8")).digest()
    v = int.from_bytes(h[:8], byteorder="big", signed=False)
    return v / 2**64

def slim_record(p: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: p.get(k) for k in SAVE_KEYS if k in p}
    # DOI 편의 추출 (externalids 키 구조가 소문자/대문자 혼재 가능성 대비)
    ext = out.get("externalids")
    doi = None
    if isinstance(ext, dict):
        doi = ext.get("DOI") or ext.get("doi")
    out["doi"] = doi
    return out

def now() -> float:
    return time.time()

def fmt_int(n: int) -> str:
    return f"{n:,}"

def fmt_rate(x: float) -> str:
    return f"{x:.2f}"

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

# =========================
# Main collector
# =========================
def run():
    release_id, files = get_fresh_release_and_files()

    # ✅ 기존 수집 DOI 로드 (선택적)
    excluded_dois = set()
    if EXCLUDE_EXISTING and EXCLUDE_EXISTING_JSONL:
        excluded_dois = load_excluded_dois(EXCLUDE_EXISTING_JSONL)

    accept_prob = INITIAL_ACCEPT_PROB
    kept = 0
    seen_total = 0
    seen_target = 0
    seen_target_year = 0
    seen_target_year_doi = 0  # ✅ DOI 필터 통과한 수
    excluded_count = 0  # ✅ 기존 DOI로 제외된 수

    t0 = now()
    last_print_t = t0
    last_seen_total = 0

    # target 후보 기반 확률 자동 조정
    last_adjust_target = 0

    print(f"[release] {release_id}")
    print(f"[dataset] {DATASET_NAME} | files={len(files)}")
    print(f"[target] {', '.join(TARGET_CATEGORIES)} | k={fmt_int(K_TARGET)}")
    print(f"[year_filter] {ENABLE_YEAR_FILTER} ({YEAR_MIN}-{YEAR_MAX})")
    print(f"[doi_filter] {REQUIRE_DOI}")
    print(f"[exclude_existing] {EXCLUDE_EXISTING} | excluded_dois={len(excluded_dois):,}")
    print(f"[accept_prob_init] {accept_prob}")
    print("----")

    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f_out:
        file_idx = 0
        while file_idx < len(files) and kept < K_TARGET:
            url = files[file_idx]
            file_idx += 1

            file_seen = 0
            file_target = 0
            file_target_year = 0
            file_target_year_doi = 0
            file_kept = 0
            file_excluded = 0  # ✅ 이 파일에서 제외된 수
            file_t0 = now()

            print(f"\n==> File {file_idx}/{len(files)} start (accept_prob={accept_prob:.4f})")

            try:
                for p in stream_gz_jsonl(url):
                    seen_total += 1
                    file_seen += 1

                    # 1) target 판정 (Materials OR Chemistry)
                    if not is_target_paper(p):
                        continue
                    seen_target += 1
                    file_target += 1

                    # 2) 연도 필터(옵션)
                    if not year_ok(p):
                        continue
                    seen_target_year += 1
                    file_target_year += 1

                    # 3) ✅ DOI 필터 (새로 추가)
                    if not has_doi(p):
                        continue
                    seen_target_year_doi += 1
                    file_target_year_doi += 1

                    # 4) ✅ 기존 수집 DOI 제외 (선택적)
                    if excluded_dois:
                        doi = get_normalized_doi(p)
                        if doi and doi in excluded_dois:
                            excluded_count += 1
                            file_excluded += 1
                            continue

                    # 5) 해시 채택
                    cid = p.get("corpusid")
                    if cid is None:
                        continue
                    u = stable_u01_from_id(cid, HASH_SEED)
                    if u >= accept_prob:
                        continue

                    rec = slim_record(p)
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
                    file_kept += 1

                    # 진행 출력 (kept 기반)
                    if kept % PRINT_EVERY_KEEP == 0:
                        elapsed = now() - t0
                        rate = (seen_total - last_seen_total) / max(1e-6, (now() - last_print_t))
                        last_seen_total = seen_total
                        last_print_t = now()
                        print(
                            f"  [progress] kept={fmt_int(kept)}/{fmt_int(K_TARGET)} | "
                            f"seen_total={fmt_int(seen_total)} | seen_target={fmt_int(seen_target)} | "
                            f"seen_target_year_doi={fmt_int(seen_target_year_doi)} | "
                            f"excluded={fmt_int(excluded_count)} | "
                            f"accept_prob={accept_prob:.4f} | "
                            f"throughput={fmt_rate(rate)} rec/s | elapsed={fmt_rate(elapsed/60)} min"
                        )

                    # 목표 도달 시 조기 종료
                    if kept >= K_TARGET:
                        break

                    # 6) accept_prob 자동 조정(너무 늦게 모이면 확률 ↑)
                    # ✅ seen_target_year_doi 기준으로 변경
                    if (seen_target_year_doi - last_adjust_target) >= ADJUST_EVERY_TARGET:
                        last_adjust_target = seen_target_year_doi
                        remaining = K_TARGET - kept
                        rough_needed = remaining / max(1, ADJUST_EVERY_TARGET)

                        if rough_needed > accept_prob * 1.6:
                            new_p = clamp(accept_prob * 1.3, ACCEPT_PROB_MIN, ACCEPT_PROB_MAX)
                            if new_p != accept_prob:
                                accept_prob = new_p
                                print(f"  [adjust↑] accept_prob -> {accept_prob:.4f} (rough_needed~{rough_needed:.4f})")
                        elif rough_needed < accept_prob * 0.4 and kept < K_TARGET * 0.7:
                            new_p = clamp(accept_prob * 0.85, ACCEPT_PROB_MIN, ACCEPT_PROB_MAX)
                            if new_p != accept_prob:
                                accept_prob = new_p
                                print(f"  [adjust↓] accept_prob -> {accept_prob:.4f} (rough_needed~{rough_needed:.4f})")

                    # 시간 기반 진행 출력
                    if (now() - last_print_t) >= PRINT_EVERY_SEC:
                        elapsed = now() - t0
                        rate = (seen_total - last_seen_total) / max(1e-6, (now() - last_print_t))
                        last_seen_total = seen_total
                        last_print_t = now()

                        target_rate = (seen_target / seen_total) if seen_total else 0.0
                        target_year_rate = (seen_target_year / seen_target) if seen_target else 0.0
                        doi_rate = (seen_target_year_doi / seen_target_year) if seen_target_year else 0.0

                        print(
                            f"  [tick] kept={fmt_int(kept)} | "
                            f"seen_total={fmt_int(seen_total)} | "
                            f"target_rate={target_rate:.4f} | year_rate={target_year_rate:.4f} | "
                            f"doi_rate={doi_rate:.4f} | excluded={fmt_int(excluded_count)} | "
                            f"accept_prob={accept_prob:.4f} | throughput={fmt_rate(rate)} rec/s | "
                            f"elapsed={fmt_rate(elapsed/60)} min"
                        )

            except requests.exceptions.HTTPError as e:
                print(f"  [HTTPError] {e}. Refreshing file URLs and retrying this file index={file_idx}...")
                release_id_new, files_new = get_fresh_release_and_files()
                if release_id_new != release_id:
                    print(f"  [warn] release changed {release_id} -> {release_id_new}. Continuing with new release.")
                    release_id = release_id_new
                files = files_new
                file_idx -= 1
                continue

            file_elapsed = now() - file_t0
            print(
                f"==> File {file_idx}/{len(files)} done | "
                f"seen={fmt_int(file_seen)} | target={fmt_int(file_target)} | "
                f"target_year={fmt_int(file_target_year)} | target_year_doi={fmt_int(file_target_year_doi)} | "
                f"excluded={fmt_int(file_excluded)} | "
                f"kept={fmt_int(file_kept)} | {fmt_rate(file_elapsed/60)} min"
            )

    elapsed = now() - t0
    meta = {
        "release_id": release_id,
        "dataset": DATASET_NAME,
        "target_categories": TARGET_CATEGORIES,
        "k_target": K_TARGET,
        "kept": kept,
        "enable_year_filter": ENABLE_YEAR_FILTER,
        "year_min": YEAR_MIN if ENABLE_YEAR_FILTER else None,
        "year_max": YEAR_MAX if ENABLE_YEAR_FILTER else None,
        "require_doi": REQUIRE_DOI,
        "exclude_existing": EXCLUDE_EXISTING,
        "excluded_dois_count": len(excluded_dois),
        "excluded_count": excluded_count,
        "hash_seed": HASH_SEED,
        "accept_prob_final": accept_prob,
        "seen_total_records": seen_total,
        "seen_target": seen_target,
        "seen_target_and_year": seen_target_year,
        "seen_target_year_and_doi": seen_target_year_doi,
        "elapsed_sec": elapsed,
        "output_jsonl": OUTPUT_JSONL,
        "note": "Hash-based early-stop sampling from S2 papers dump with DOI filter and optional existing DOI exclusion (lowercase schema)."
    }
    with open(META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n==== DONE ====")
    print(f"kept={fmt_int(kept)}/{fmt_int(K_TARGET)}")
    print(f"seen_total={fmt_int(seen_total)} | seen_target={fmt_int(seen_target)} | "
          f"seen_target_year={fmt_int(seen_target_year)} | seen_target_year_doi={fmt_int(seen_target_year_doi)}")
    print(f"excluded_by_existing_doi={fmt_int(excluded_count)}")
    print(f"DOI filter rate: {seen_target_year_doi/seen_target_year if seen_target_year else 0:.2%}")
    if excluded_dois:
        print(f"Exclusion rate: {excluded_count/(seen_target_year_doi+excluded_count) if (seen_target_year_doi+excluded_count) else 0:.2%}")
    print(f"elapsed={fmt_rate(elapsed/60)} min")
    print(f"Saved: {OUTPUT_JSONL}")
    print(f"Saved: {META_JSON}")

if __name__ == "__main__":
    run()