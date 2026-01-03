import os, json, random, time, gzip, io, requests
from collections import Counter

API_KEY_FILE = "api_key.txt"
DATASETS_BASE = "https://api.semanticscholar.org/datasets/v1"
DATASET_NAME = "papers"

MAX_LINES = 50000

def load_keys(path):
    keys = [l.strip() for l in open(path, "r", encoding="utf-8") if l.strip()]
    if not keys:
        raise ValueError("No keys in api.txt")
    return keys

def get_json_with_retry(url, headers=None, params=None, retries=10):
    headers = headers or {}
    for i in range(retries):
        r = requests.get(url, headers=headers, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(1.5 * (i + 1))
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    raise RuntimeError("Retries exceeded")

def get_fresh_dump_url():
    keys = load_keys(API_KEY_FILE)
    headers = {"x-api-key": random.choice(keys)}

    latest = get_json_with_retry(f"{DATASETS_BASE}/release/latest", headers={})
    release_id = latest.get("release_id") or latest.get("releaseId") or latest.get("id")
    info = get_json_with_retry(f"{DATASETS_BASE}/release/{release_id}/dataset/{DATASET_NAME}", headers=headers)
    files = info.get("files") or []
    return release_id, files[0]

def stream_gz_jsonl(url):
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

def main():
    release_id, url = get_fresh_dump_url()
    print(f"[release] {release_id}")
    print("Using DUMP_URL =", url[:120] + "...")

    key_counter = Counter()
    n = 0

    has = Counter()
    doi_cnt = 0
    example = None

    for p in stream_gz_jsonl(url):
        n += 1
        for k in p.keys():
            key_counter[k] += 1

        if "paperId" in p: has["paperId"] += 1
        if "year" in p: has["year"] += 1
        if "abstract" in p: has["abstract"] += 1
        if "externalIds" in p: has["externalIds"] += 1

        ext = p.get("externalIds")
        if isinstance(ext, dict) and ext.get("DOI"):
            doi_cnt += 1

        if example is None:
            example = p

        if n >= MAX_LINES:
            break

    print(f"\nSeen lines: {n:,}")
    print("\n[Key presence rate]")
    for k in ["paperId", "year", "abstract", "externalIds"]:
        print(f"  {k:12s}: {has[k]:,} ({has[k]/n:.2%})")
    print(f"  externalIds.DOI: {doi_cnt:,} ({doi_cnt/n:.2%})")

    print("\n[Top keys]")
    for k, v in key_counter.most_common(100):
        print(f"  {k:20s} {v:,} ({v/n:.2%})")

    if example:
        print("\n[Example keys]", list(example.keys()))
        ext = example.get("externalIds")
        if isinstance(ext, dict):
            print("[Example externalIds]", {kk: ext.get(kk) for kk in list(ext.keys())[:10]})

if __name__ == "__main__":
    main()


"""
[release] 2025-12-09
Using DUMP_URL = https://ai2-s2ag.s3.amazonaws.com/staging/2025-12-09/papers/20251212_080537_00178_ydedt_01126f64-13e6-4aea-a801-50215d5b...

Seen lines: 50,000

[Key presence rate]
  paperId     : 0 (0.00%)
  year        : 50,000 (100.00%)
  abstract    : 0 (0.00%)
  externalIds : 0 (0.00%)
  externalIds.DOI: 0 (0.00%)

[Top 100 keys]
  corpusid             50,000 (100.00%)
  externalids          50,000 (100.00%)
  url                  50,000 (100.00%)
  title                50,000 (100.00%)
  authors              50,000 (100.00%)
  venue                50,000 (100.00%)
  publicationvenueid   50,000 (100.00%)
  year                 50,000 (100.00%)
  referencecount       50,000 (100.00%)
  citationcount        50,000 (100.00%)
  influentialcitationcount 50,000 (100.00%)
  isopenaccess         50,000 (100.00%)
  s2fieldsofstudy      50,000 (100.00%)
  publicationtypes     50,000 (100.00%)
  publicationdate      50,000 (100.00%)
  journal              50,000 (100.00%)

[Example keys] ['corpusid', 'externalids', 'url', 'title', 'authors', 'venue', 'publicationvenueid', 'year', 'referencecount', 'citationcount', 'influentialcitationcount', 'isopenaccess', 's2fieldsofstudy', 'publicationtypes', 'publicationdate', 'journal']
"""


























# """
# s2fieldsofstudy 필드 값 확인
# """

# import os, json, random, time, gzip, io, requests
# from collections import Counter

# API_KEY_FILE = "api_key.txt"
# DATASETS_BASE = "https://api.semanticscholar.org/datasets/v1"
# DATASET_NAME = "papers"

# MAX_LINES = 100000  # 조금 넉넉히
# MAX_EXAMPLES = 10

# def load_keys(path):
#     keys = [l.strip() for l in open(path, "r", encoding="utf-8") if l.strip()]
#     if not keys:
#         raise ValueError("No keys in api.txt")
#     return keys

# def get_json_with_retry(url, headers=None, params=None, retries=10):
#     headers = headers or {}
#     for i in range(retries):
#         r = requests.get(url, headers=headers, params=params, timeout=60)
#         if r.status_code == 200:
#             return r.json()
#         if r.status_code in (429, 500, 502, 503, 504):
#             time.sleep(1.5 * (i + 1))
#             continue
#         raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
#     raise RuntimeError("Retries exceeded")

# def get_fresh_dump_url():
#     headers = {"x-api-key": random.choice(load_keys(API_KEY_FILE))}
#     latest = get_json_with_retry(f"{DATASETS_BASE}/release/latest", headers={})
#     release_id = latest.get("release_id") or latest.get("releaseId") or latest.get("id")
#     info = get_json_with_retry(f"{DATASETS_BASE}/release/{release_id}/dataset/{DATASET_NAME}", headers=headers)
#     files = info.get("files") or []
#     return release_id, files[0]

# def stream_gz_jsonl(url):
#     with requests.get(url, stream=True, timeout=120) as r:
#         r.raise_for_status()
#         r.raw.decode_content = True
#         gz = gzip.GzipFile(fileobj=r.raw)
#         wrapper = io.TextIOWrapper(gz, encoding="utf-8")
#         for line in wrapper:
#             line = line.strip()
#             if not line:
#                 continue
#             try:
#                 yield json.loads(line)
#             except json.JSONDecodeError:
#                 continue

# def main():
#     release_id, url = get_fresh_dump_url()
#     print(f"[release] {release_id}")
#     print("Using DUMP_URL =", url[:120] + "...")

#     examples = []
#     c = Counter()
#     n = 0

#     for p in stream_gz_jsonl(url):
#         n += 1
#         s2 = p.get("s2fieldsofstudy")
#         if s2 is not None and len(examples) < MAX_EXAMPLES:
#             examples.append(s2)

#         # 카운팅(형태별 처리)
#         if isinstance(s2, list):
#             for x in s2:
#                 if isinstance(x, str):
#                     c[x] += 1
#                 elif isinstance(x, dict):
#                     # 자주 쓰는 키 후보들
#                     for k in ("category", "name", "field", "label"):
#                         if isinstance(x.get(k), str):
#                             c[x[k]] += 1
#                             break

#         if n >= MAX_LINES:
#             break

#     print(f"\nSeen lines: {n:,}")
#     print("\n[s2fieldsofstudy examples]")
#     for i, ex in enumerate(examples, 1):
#         print(f"{i:02d}: {ex}")

#     print("\n[top categories]")
#     for k, v in c.most_common(30):
#         print(f"  {k}: {v}")

# if __name__ == "__main__":
#     main()



"""

"""




























# import os
# import json
# import random
# import time
# import requests

# API_KEY_FILE = "api_key.txt"
# DATASETS_BASE = "https://api.semanticscholar.org/datasets/v1"
# DATASET_NAME = "papers"

# # 네트워크 속도(메가비트/초) 가정값: 필요하면 바꿔
# ASSUMED_Mbps = 200  # 예: 200 Mbps (~25 MB/s)

# def load_keys(path="api.txt"):
#     if not os.path.exists(path):
#         raise FileNotFoundError(path)
#     keys = [l.strip() for l in open(path, "r", encoding="utf-8") if l.strip()]
#     if not keys:
#         raise ValueError("No keys in api.txt")
#     return keys

# def get_json(url, headers=None, params=None, retries=10):
#     headers = headers or {}
#     for i in range(retries):
#         r = requests.get(url, headers=headers, params=params, timeout=60)
#         if r.status_code == 200:
#             return r.json()
#         if r.status_code in (429, 500, 502, 503, 504):
#             time.sleep(1.5 * (i + 1))
#             continue
#         raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
#     raise RuntimeError("Retries exceeded")

# def get_content_length(url, headers=None):
#     """
#     가능한 경우:
#       1) HEAD의 Content-Length
#       2) Range GET 0-0의 Content-Range에서 전체 길이 파싱
#     """
#     headers = headers or {}
#     # 1) HEAD
#     try:
#         r = requests.head(url, headers=headers, allow_redirects=True, timeout=60)
#         if r.status_code < 400:
#             cl = r.headers.get("Content-Length")
#             if cl and cl.isdigit():
#                 return int(cl)
#     except Exception:
#         pass

#     # 2) Range GET (0-0)
#     try:
#         h = dict(headers)
#         h["Range"] = "bytes=0-0"
#         r = requests.get(url, headers=h, stream=True, allow_redirects=True, timeout=60)
#         if r.status_code in (200, 206):
#             cr = r.headers.get("Content-Range")  # e.g., "bytes 0-0/123456"
#             if cr and "/" in cr:
#                 total = cr.split("/")[-1].strip()
#                 if total.isdigit():
#                     return int(total)
#             cl = r.headers.get("Content-Length")
#             if cl and cl.isdigit():
#                 return int(cl)
#     except Exception:
#         pass

#     return None

# def human_bytes(n):
#     if n is None:
#         return "NA"
#     units = ["B", "KB", "MB", "GB", "TB"]
#     x = float(n)
#     for u in units:
#         if x < 1024 or u == units[-1]:
#             return f"{x:.2f} {u}"
#         x /= 1024

# def estimate_time(total_bytes, mbps):
#     # Mbps -> bytes/sec
#     bytes_per_sec = (mbps * 1_000_000) / 8.0
#     sec = total_bytes / bytes_per_sec
#     return sec

# def fmt_hms(sec):
#     sec = int(sec)
#     h = sec // 3600
#     m = (sec % 3600) // 60
#     s = sec % 60
#     return f"{h}h {m}m {s}s"

# def main():
#     keys = load_keys(API_KEY_FILE)
#     api_key = random.choice(keys)
#     headers = {"x-api-key": api_key}

#     latest = get_json(f"{DATASETS_BASE}/release/latest")
#     release_id = latest.get("release_id") or latest.get("releaseId") or latest.get("id")
#     if not release_id:
#         raise RuntimeError(f"Cannot parse release id: {latest}")

#     info = get_json(f"{DATASETS_BASE}/release/{release_id}/dataset/{DATASET_NAME}", headers=headers)
#     files = info.get("files") or []
#     if not files:
#         raise RuntimeError(f"No files found. keys={list(info.keys())}")

#     print(f"[release] {release_id}")
#     print(f"[dataset] {DATASET_NAME}")
#     print(f"[files ] {len(files)}")
#     print("----")

#     total = 0
#     missing = 0
#     per = []

#     for i, url in enumerate(files, 1):
#         size = get_content_length(url, headers=None)  # 다운로드 링크는 보통 공개, 헤더 불필요한 경우 많음
#         if size is None:
#             missing += 1
#         else:
#             total += size
#         per.append((i, size, url))
#         print(f"{i:4d}/{len(files)}  size={human_bytes(size)}")

#     print("----")
#     print(f"Total size (known): {human_bytes(total)}")
#     if missing:
#         print(f"Unknown size files : {missing} (HEAD/Range로 못 얻음)")

#     if total > 0:
#         sec = estimate_time(total, ASSUMED_Mbps)
#         print(f"Assumed bandwidth  : {ASSUMED_Mbps} Mbps")
#         print(f"ETA (download only): {fmt_hms(sec)}")

#     # 저장(나중에 다운로드 스크립트에 재사용)
#     out = {
#         "release_id": release_id,
#         "dataset": DATASET_NAME,
#         "assumed_mbps": ASSUMED_Mbps,
#         "files": [
#             {"index": i, "size_bytes": size, "url": url}
#             for (i, size, url) in per
#         ],
#         "total_known_bytes": total,
#         "unknown_count": missing,
#         "generated_at_unix": int(time.time())
#     }
#     with open("s2_dump_size_report.json", "w", encoding="utf-8") as f:
#         json.dump(out, f, ensure_ascii=False, indent=2)
#     print("Saved: s2_dump_size_report.json")

# if __name__ == "__main__":
#     main()

# """
# [release] 2025-12-09
# [dataset] papers
# [files ] 60
# ----
#    1/60  size=653.42 MB
#    2/60  size=568.69 MB
#    3/60  size=633.39 MB
#    4/60  size=588.98 MB
#    5/60  size=1.00 GB
#    6/60  size=1.00 GB
#    7/60  size=582.34 MB
#    8/60  size=652.31 MB
#    9/60  size=1.00 GB
#   10/60  size=587.41 MB
#   11/60  size=1.00 GB
#   12/60  size=557.41 MB
#   13/60  size=1.00 GB
#   14/60  size=591.92 MB
#   15/60  size=555.63 MB
#   16/60  size=563.48 MB
#   17/60  size=1.00 GB
#   18/60  size=575.94 MB
#   19/60  size=641.02 MB
#   20/60  size=1.00 GB
#   21/60  size=1.00 GB
#   22/60  size=1.00 GB
#   23/60  size=1.00 GB
#   24/60  size=1.00 GB
#   25/60  size=1.00 GB
#   26/60  size=1.00 GB
#   27/60  size=1.00 GB
#   28/60  size=560.17 MB
#   29/60  size=1.00 GB
#   30/60  size=692.46 MB
#   31/60  size=1.00 GB
#   32/60  size=676.50 MB
#   33/60  size=1.00 GB
#   34/60  size=1.00 GB
#   35/60  size=681.52 MB
#   36/60  size=576.72 MB
#   37/60  size=1.00 GB
#   38/60  size=1.00 GB
#   39/60  size=1.00 GB
#   40/60  size=658.07 MB
#   41/60  size=1.00 GB
#   42/60  size=551.26 MB
#   43/60  size=639.92 MB
#   44/60  size=1.00 GB
#   45/60  size=611.84 MB
#   46/60  size=610.17 MB
#   47/60  size=1.00 GB
#   48/60  size=1.00 GB
#   49/60  size=1.00 GB
#   50/60  size=612.84 MB
#   51/60  size=617.41 MB
#   52/60  size=1.00 GB
#   53/60  size=1.00 GB
#   54/60  size=1.00 GB
#   55/60  size=529.90 MB
#   56/60  size=1.00 GB
#   57/60  size=545.34 MB
#   58/60  size=634.39 MB
#   59/60  size=296.59 MB
#   60/60  size=552.51 MB
# ----
# Total size (known): 47.39 GB
# Assumed bandwidth  : 200 Mbps
# ETA (download only): 0h 33m 55s
# Saved: s2_dump_size_report.json
# """