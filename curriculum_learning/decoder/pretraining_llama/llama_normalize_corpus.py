import re
import unicodedata
from argparse import ArgumentParser
from tqdm import tqdm

CONTROL_CHARS = "".join(map(chr, list(range(0, 32)) + [127]))
CONTROL_RE = re.compile("[%s]" % re.escape(CONTROL_CHARS))

WS_RE = re.compile(r"\s+")

def load_mappings(path: str):
    """
    Optional character-level mappings file.
    Format per line:
      <src><TAB><dst>
    Example:
      α\talpha
    """
    if not path:
        return {}
    m = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.lstrip().startswith("#"):
                continue
            if "\t" not in line:
                continue
            src, dst = line.split("\t", 1)
            if src:
                m[src] = dst
    return m

def normalize_line(s: str, mappings: dict) -> str:
    # Unicode normalization for scientific text
    s = unicodedata.normalize("NFKC", s)
    # Drop control characters (keep newline handled by file IO)
    s = CONTROL_RE.sub(" ", s)
    # Apply user-provided mappings (character-level)
    if mappings:
        s = "".join(mappings.get(ch, ch) for ch in s)
    # Collapse whitespace
    s = WS_RE.sub(" ", s).strip()
    return s

parser = ArgumentParser()
parser.add_argument("--input_file", required=True, type=str)
parser.add_argument("--output_file", required=True, type=str)
parser.add_argument("--mappings_file", default="", type=str,
                    help="Optional <src>\\t<dst> mappings file")
parser.add_argument("--min_chars", default=1, type=int,
                    help="Skip lines shorter than this after normalization")
args = parser.parse_args()

mappings = load_mappings(args.mappings_file)

n_in = 0
n_out = 0

with open(args.input_file, "r", encoding="utf-8", errors="ignore") as fin, \
     open(args.output_file, "w", encoding="utf-8") as fout:
    for line in tqdm(fin, ncols=100, desc="normalize"):
        n_in += 1
        s = normalize_line(line.rstrip("\n"), mappings)
        if len(s) < args.min_chars:
            continue
        fout.write(s + "\n")
        n_out += 1

print(f"[normalize] lines: {n_in} -> {n_out} (kept)")
