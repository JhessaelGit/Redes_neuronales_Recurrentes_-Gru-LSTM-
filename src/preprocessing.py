import re
from collections import Counter
from typing import List, Dict, Tuple

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"

FIN_JARGON_MAP = {
    "btc": "bitcoin",
    "$btc": "bitcoin",
    "eth": "ethereum",
    "$eth": "ethereum",
    "bullish": "bullish",
    "bearish": "bearish",
    "hodl": "hold",
    "fomo": "fear_of_missing_out",
    "fud": "fear_uncertainty_doubt",
    "short squeeze": "short_squeeze",
    "fed": "federal_reserve",
}

URL_RE = re.compile(r'https?://\S+|www\.\S+')
USER_RE = re.compile(r'@\w+')

def tokenize_financial(text: str) -> List[str]:
    text = URL_RE.sub(" <url> ", text)
    text = USER_RE.sub(" <user> ", text)
    text = text.lower()
    text = re.sub(r'(\$[a-zA-Z]+)', r' \1 ', text)
    tokens = re.findall(r"[a-zA-Z$#]+|\d+|[%.,!?;:]", text)

    normalized = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and f"{tokens[i]} {tokens[i+1]}" in FIN_JARGON_MAP:
            normalized.append(FIN_JARGON_MAP[f"{tokens[i]} {tokens[i+1]}"])
            i += 2
            continue

        tok = tokens[i]
        if tok in FIN_JARGON_MAP:
            normalized.append(FIN_JARGON_MAP[tok])
        else:
            normalized.append(tok)
        i += 1

    return normalized


def build_vocab(
    texts: List[str],
    min_freq: int = 2,
    max_size: int = 20000
) -> Tuple[Dict[str, int], Dict[int, str]]:
    counter = Counter()
    for t in texts:
        tokens = tokenize_financial(t)
        counter.update(tokens)

    most_common = counter.most_common(max_size)
    most_common = [w for w, c in most_common if c >= min_freq]

    stoi = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for w in most_common:
        stoi[w] = len(stoi)

    itos = {i: w for w, i in stoi.items()}
    return stoi, itos


def encode_text(text: str, stoi: Dict[str, int]) -> List[int]:
    tokens = tokenize_financial(text)
    unk_id = stoi.get(UNK_TOKEN, 1)
    return [stoi.get(tok, unk_id) for tok in tokens]
