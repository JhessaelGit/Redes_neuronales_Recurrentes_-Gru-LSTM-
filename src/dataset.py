# src/dataset.py
from typing import List, Dict
from collections import Counter

import torch
from torch.utils.data import Dataset


# ----------------------------
# 1) Tokenización sencilla
# ----------------------------
def simple_tokenize(text: str) -> List[str]:
    """
    Tokenizador muy simple: minúsculas + split por espacios.
    """
    return text.lower().strip().split()


# ----------------------------
# 2) Construcción de vocabulario
# ----------------------------
def build_vocab(
    texts: List[str],
    max_size: int = 20000,
    min_freq: int = 2
) -> Dict[str, int]:
    """
    Construye un vocabulario {token -> id}.
      - 0: <pad>
      - 1: <unk>
    """
    counter = Counter()

    for t in texts:
        tokens = simple_tokenize(t)
        counter.update(tokens)

    stoi: Dict[str, int] = {"<pad>": 0, "<unk>": 1}

    # Ordenamos por frecuencia y respetamos max_size
    for token, freq in counter.most_common():
        if freq < min_freq:
            continue
        if len(stoi) >= max_size:
            break
        if token not in stoi:
            stoi[token] = len(stoi)

    return stoi


# ----------------------------
# 3) Codificar una oración con padding
# ----------------------------
def encode_sentence_pad(
    sentence: str,
    vocab: Dict[str, int],
    max_len: int
) -> List[int]:
    """
    Convierte un string en una lista de ids con padding / truncamiento.
    """
    tokens = simple_tokenize(sentence)
    ids = [vocab.get(tok, 1) for tok in tokens]  # 1 = <unk>

    if len(ids) > max_len:
        ids = ids[:max_len]
    else:
        ids += [0] * (max_len - len(ids))        # 0 = <pad>

    return ids


# ----------------------------
# 4) Dataset para tweets
# ----------------------------
class TweetsDataset(Dataset):
    """
    Dataset sencillo que devuelve:
      - input_ids: tensor [max_len]
      - lengths:   tensor [] (longitud real sin pads)
      - labels:    tensor []
    """

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        vocab: Dict[str, int],
        max_len: int,
    ):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        sentence = self.texts[idx]
        label = self.labels[idx]

        # tokens para calcular length
        tokens = simple_tokenize(sentence)
        length = min(len(tokens), self.max_len)

        ids = encode_sentence_pad(sentence, self.vocab, self.max_len)

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "lengths": torch.tensor(length, dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long),
        }
