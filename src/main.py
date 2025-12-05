import os
import sys
import random
from typing import List, Dict

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

# Asegurar que src es importable si ejecutas "python -m src.main"
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from .config import (
    DEVICE,
    BATCH_SIZE,
    MAX_LEN,
    SEED,
    EMBED_DIM,
    HIDDEN_DIM,
    NUM_LAYERS,
)
from .train_eval import run_experiment


# =========================
#   Utilidades de reproducibilidad
# =========================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================
#   Tokenización muy simple
# =========================
def simple_tokenize(text: str) -> List[str]:
    return text.lower().strip().split()


def build_vocab(texts: List[str], min_freq: int = 2) -> Dict[str, int]:
    from collections import Counter

    counter = Counter()
    for t in texts:
        tokens = simple_tokenize(t)
        counter.update(tokens)

    # 0 = PAD, 1 = UNK
    stoi = {"<pad>": 0, "<unk>": 1}
    for token, freq in counter.items():
        if freq >= min_freq and token not in stoi:
            stoi[token] = len(stoi)
    return stoi


def encode_text(text: str, stoi: Dict[str, int], max_len: int = 50):
    tokens = simple_tokenize(text)
    ids = [stoi.get(tok, 1) for tok in tokens][:max_len]  # 1 = <unk>
    length = len(ids)
    if length < max_len:
        ids += [0] * (max_len - length)  # 0 = <pad>
    return torch.tensor(ids, dtype=torch.long), length


# =========================
#   Dataset
# =========================
class TweetsDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], stoi: Dict[str, int], max_len: int):
        self.texts = texts
        self.labels = labels
        self.stoi = stoi
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        input_ids, length = encode_text(text, self.stoi, self.max_len)
        return {
            "input_ids": input_ids,
            "lengths": torch.tensor(length, dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long),
        }


# =========================
#   MAIN
# =========================
def main():
    set_seed(SEED)
    print(f">> Iniciando main.py en dispositivo: {DEVICE}")

    csv_path = os.path.join(PROJECT_ROOT, "data", "tweets_financieros.csv")
    print(f">> Intentando leer CSV desde: {csv_path}")

    df = pd.read_csv(csv_path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("El CSV debe tener columnas 'text' y 'label'")

    print(f">> CSV cargado con {len(df)} filas. Columnas: {list(df.columns)}")

    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(int).tolist()

    # Construir vocabulario
    stoi = build_vocab(texts, min_freq=2)
    vocab_size = len(stoi)
    print(f">> Vocab size: {vocab_size}")

    # Split train / val / test
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels, test_size=0.15, random_state=SEED, stratify=labels
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.15, random_state=SEED, stratify=y_temp
    )

    # Datasets y DataLoaders
    train_ds = TweetsDataset(X_train, y_train, stoi, MAX_LEN)
    val_ds = TweetsDataset(X_val, y_val, stoi, MAX_LEN)
    test_ds = TweetsDataset(X_test, y_test, stoi, MAX_LEN)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Etiquetas para pesos de clase (usamos todo el dataset)
    labels_all = y_train + y_val + y_test

    # =========================
    #   Selección de modo de atención
    # =========================
    print("\nSelecciona el modo de atención:")
    print("  [1] Atención clásica (Bahdanau-like)")
    print("  [2] Multi-Head Attention (MHA)")
    print("  [3] Ejecutar ambos y comparar")
    opcion = input("Opción: ").strip()

    # Diccionario para guardar resultados
    results_summary = {}

    # Helper para correr un “bloque” de experimentos (LSTM, GRU, BiLSTM con 3 variantes cada uno)
    def run_family(attention_tag: str, use_mha_flag: bool):
        """
        attention_tag: str, por ejemplo 'ATT' o 'MHA'
        use_mha_flag: True si queremos Multi-Head Attention, False para atención clásica
        """

        print(f"\n>>> Ejecutando modelos con modo = {attention_tag} "
              f"({'MHA' if use_mha_flag else 'clásica'})...")

        # ---------- LSTM: 3 variantes ----------
        # 1) LSTM 1 capa, dropout moderado
        _, metrics_lstm_1 = run_experiment(
            vocab_size=vocab_size,
            train_dl=train_dl,
            val_dl=val_dl,
            test_dl=test_dl,
            labels_all=labels_all,
            rnn_type="lstm",
            bidirectional=False,
            use_attention=True,
            use_mha=use_mha_flag,
            experiment_name=f"LSTM_{attention_tag}_1L_d0.4",
            hidden_dim=HIDDEN_DIM,
            num_layers=1,
            dropout=0.2,
        )

        # 2) LSTM 2 capas, mismo dropout
        _, metrics_lstm_2 = run_experiment(
            vocab_size=vocab_size,
            train_dl=train_dl,
            val_dl=val_dl,
            test_dl=test_dl,
            labels_all=labels_all,
            rnn_type="lstm",
            bidirectional=False,
            use_attention=True,
            use_mha=use_mha_flag,
            experiment_name=f"LSTM_{attention_tag}_2L_d0.4",
            hidden_dim=HIDDEN_DIM,
            num_layers=2,
            dropout=0.2,
        )

        # 3) LSTM 2 capas, más regularización
        _, metrics_lstm_3 = run_experiment(
            vocab_size=vocab_size,
            train_dl=train_dl,
            val_dl=val_dl,
            test_dl=test_dl,
            labels_all=labels_all,
            rnn_type="lstm",
            bidirectional=False,
            use_attention=True,
            use_mha=use_mha_flag,
            experiment_name=f"LSTM_{attention_tag}_2L_d0.5",
            hidden_dim=HIDDEN_DIM,
            num_layers=2,
            dropout=0.2,
        )

        results_summary[f"LSTM_{attention_tag}_1L_d0.4"] = metrics_lstm_1
        results_summary[f"LSTM_{attention_tag}_2L_d0.4"] = metrics_lstm_2
        results_summary[f"LSTM_{attention_tag}_2L_d0.5"] = metrics_lstm_3

        # ---------- GRU: 3 variantes ----------
        # 1) GRU 1 capa
        _, metrics_gru_1 = run_experiment(
            vocab_size=vocab_size,
            train_dl=train_dl,
            val_dl=val_dl,
            test_dl=test_dl,
            labels_all=labels_all,
            rnn_type="gru",
            bidirectional=False,
            use_attention=True,
            use_mha=use_mha_flag,
            experiment_name=f"GRU_{attention_tag}_1L_d0.4",
            hidden_dim=HIDDEN_DIM,
            num_layers=1,
            dropout=0.2,
        )

        # 2) GRU 2 capas
        _, metrics_gru_2 = run_experiment(
            vocab_size=vocab_size,
            train_dl=train_dl,
            val_dl=val_dl,
            test_dl=test_dl,
            labels_all=labels_all,
            rnn_type="gru",
            bidirectional=False,
            use_attention=True,
            use_mha=use_mha_flag,
            experiment_name=f"GRU_{attention_tag}_2L_d0.4",
            hidden_dim=HIDDEN_DIM,
            num_layers=2,
            dropout=0.2,
        )

        # 3) GRU 2 capas, más dropout
        _, metrics_gru_3 = run_experiment(
            vocab_size=vocab_size,
            train_dl=train_dl,
            val_dl=val_dl,
            test_dl=test_dl,
            labels_all=labels_all,
            rnn_type="gru",
            bidirectional=False,
            use_attention=True,
            use_mha=use_mha_flag,
            experiment_name=f"GRU_{attention_tag}_2L_d0.5",
            hidden_dim=HIDDEN_DIM,
            num_layers=2,
            dropout=0.2,
        )

        results_summary[f"GRU_{attention_tag}_1L_d0.4"] = metrics_gru_1
        results_summary[f"GRU_{attention_tag}_2L_d0.4"] = metrics_gru_2
        results_summary[f"GRU_{attention_tag}_2L_d0.5"] = metrics_gru_3

        # ---------- BiLSTM: 3 variantes ----------
        # 1) BiLSTM 1 capa
        _, metrics_bilstm_1 = run_experiment(
            vocab_size=vocab_size,
            train_dl=train_dl,
            val_dl=val_dl,
            test_dl=test_dl,
            labels_all=labels_all,
            rnn_type="lstm",
            bidirectional=True,
            use_attention=True,
            use_mha=use_mha_flag,
            experiment_name=f"BiLSTM_{attention_tag}_1L_d0.4",
            hidden_dim=HIDDEN_DIM,
            num_layers=1,
            dropout=0.2,
        )

        # 2) BiLSTM 2 capas
        _, metrics_bilstm_2 = run_experiment(
            vocab_size=vocab_size,
            train_dl=train_dl,
            val_dl=val_dl,
            test_dl=test_dl,
            labels_all=labels_all,
            rnn_type="lstm",
            bidirectional=True,
            use_attention=True,
            use_mha=use_mha_flag,
            experiment_name=f"BiLSTM_{attention_tag}_2L_d0.4",
            hidden_dim=HIDDEN_DIM,
            num_layers=2,
            dropout=0.2,
        )

        # 3) BiLSTM 3 capas (más profundo)
        _, metrics_bilstm_3 = run_experiment(
            vocab_size=vocab_size,
            train_dl=train_dl,
            val_dl=val_dl,
            test_dl=test_dl,
            labels_all=labels_all,
            rnn_type="lstm",
            bidirectional=True,
            use_attention=True,
            use_mha=use_mha_flag,
            experiment_name=f"BiLSTM_{attention_tag}_3L_d0.4",
            hidden_dim=HIDDEN_DIM,
            num_layers=3,
            dropout=0.2,
        )

        results_summary[f"BiLSTM_{attention_tag}_1L_d0.4"] = metrics_bilstm_1
        results_summary[f"BiLSTM_{attention_tag}_2L_d0.4"] = metrics_bilstm_2
        results_summary[f"BiLSTM_{attention_tag}_3L_d0.4"] = metrics_bilstm_3

    # =========================
    #   Ejecutar según opción
    # =========================
    if opcion == "1":
        # Solo atención clásica
        run_family(attention_tag="ATT", use_mha_flag=False)
    elif opcion == "2":
        # Solo MHA
        run_family(attention_tag="MHA", use_mha_flag=True)
    elif opcion == "3":
        # Ambos modos
        run_family(attention_tag="ATT", use_mha_flag=False)
        run_family(attention_tag="MHA", use_mha_flag=True)
    else:
        print("Opción no válida. Saliendo...")
        return

    # =========================
    #   Resumen final
    # =========================
    print("\n===========================")
    print("   RESUMEN DE RESULTADOS")
    print("===========================\n")
    for name, m in results_summary.items():
        print(
            f"{name:25s} -> "
            f"loss={m['test_loss']:.4f}, "
            f"acc={m['test_acc']:.4f}, "
            f"f1={m['test_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
