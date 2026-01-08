import requests
import json
import time
import os
import random

# ======================================================
# ======================================================
API_KEY_FILE = "api_key.txt"
# KEYWORD_FILE = "keywords_sorted_by_freq.txt"
KEYWORD_FILE = "keyword_matscibert.txt"
OUTPUT_FILE = "keyword_collection_183k_matscibertkeywords.jsonl"

TARGET_COUNT = 183202
YEAR_START = 1980
YEAR_END = 2025

TARGET_CATEGORIES = ["Materials Science", "Chemistry"]

# ======================================================
# ======================================================
def load_api_key(path):
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                keys = [l.strip() for l in f if l.strip()]
                return random.choice(keys) if keys else None
    except: pass
    return None

def load_keywords(path):
    if not os.path.exists(path): return []
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def get_with_retry(url, headers, params, max_retries=5):
    """Rate Limit(429)      """
    wait_time = 2.0
    for _ in range(max_retries):
        try:
            r = requests.get(url, headers=headers, params=params, timeout=10)
            if r.status_code == 200:
                return r
            elif r.status_code == 429:
                print(f"\n⚠️ Rate limit (429). Sleeping {wait_time}s...")
                time.sleep(wait_time)
                wait_time *= 1.5
            elif r.status_code >= 500:
                print(f"\n⚠️ Server error ({r.status_code}). Retrying...")
                time.sleep(wait_time)
            else:
                return r
        except Exception as e:
            print(f"\n⚠️ Network error: {e}. Retrying...")
            time.sleep(wait_time)
    return None

def is_target_paper(paper):
    """  """
    s2_fields = paper.get('s2FieldsOfStudy') or []
    paper_cats = [item.get('category') for item in s2_fields if item and item.get('category')]
    
    if set(TARGET_CATEGORIES) & set(paper_cats):
        return True
    return False

# ======================================================
# ======================================================
def run_collector():
    keyword_pool = load_keywords(KEYWORD_FILE)
    if not keyword_pool:
        print(f"❌ '{KEYWORD_FILE}'  .  .")
        return

    print(f"🚀 Keywords Loaded: {len(keyword_pool):,} (Sorted by Frequency)")
    
    api_key = load_api_key(API_KEY_FILE)
    headers = {"x-api-key": api_key} if api_key else {}
    if not api_key: print("⚠️ Warning: API Key .    .")

    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    return_fields = "paperId,externalIds,title,abstract,year,s2FieldsOfStudy"
    
    collected_dois = set()
    
    if os.path.exists(OUTPUT_FILE):
        print(f"📂 Reading existing file: {OUTPUT_FILE}...")
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if "doi" in data: collected_dois.add(data["doi"])
                except: pass
        print(f"   -> Resuming from {len(collected_dois):,} papers.")

    keyword_idx = 0
    total_keywords = len(keyword_pool)

    with open(OUTPUT_FILE, "a", encoding="utf-8") as f_out:
        while len(collected_dois) < TARGET_COUNT:
            
            target_query = keyword_pool[keyword_idx]
            keyword_idx = (keyword_idx + 1) % total_keywords
            
            target_year = random.randint(YEAR_START, YEAR_END)
            target_offset = random.choice([0, 100])

            params = {
                "query": target_query,
                "fieldsOfStudy": "Materials Science,Chemistry",
                "year": str(target_year),
                "fields": return_fields,
                "offset": target_offset,
                "limit": 100
            }

            print(f"🔍 [{len(collected_dois):,}/{TARGET_COUNT:,}] Rank {keyword_idx}/{total_keywords}: '{target_query}' ({target_year})...   ", end="\r")
            
            response = get_with_retry(url, headers, params)
            
            if not response or response.status_code != 200:
                time.sleep(0.5)
                continue

            papers = response.json().get("data", [])
            saved_in_batch = 0
            
            for paper in papers:
                doi = paper.get("externalIds", {}).get("DOI")
                
                if (doi and paper.get("abstract") and 
                    doi not in collected_dois and 
                    is_target_paper(paper)):
                    
                    save_data = {
                        "doi": doi,
                        "title": paper.get("title"),
                        "abstract": paper.get("abstract"),
                        "year": paper.get("year"),
                        "s2FieldsOfStudy": paper.get("s2FieldsOfStudy"),
                        "source_keyword": target_query,
                        "keyword_rank": keyword_idx
                    }
                    
                    f_out.write(json.dumps(save_data, ensure_ascii=False) + "\n")
                    collected_dois.add(doi)
                    saved_in_batch += 1
                    
                    if len(collected_dois) >= TARGET_COUNT: break
            
            if saved_in_batch > 0:
                f_out.flush() 

            if len(collected_dois) >= TARGET_COUNT: break
            time.sleep(0.5)

    print(f"\n\n🎉 Collection Finished! Total: {len(collected_dois):,} papers")
    print(f"💾 Saved to: {os.path.abspath(OUTPUT_FILE)}")

if __name__ == "__main__":
    run_collector()

