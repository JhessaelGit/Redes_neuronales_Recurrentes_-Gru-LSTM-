import os
import pickle

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report
import pandas as pd

from src.models import RNNWithAttention
from src.dataset import TweetsDataset
from src.config import (
    TEXT_COLUMN,
    LABEL_COLUMN,
    MAX_LEN,
    BATCH_SIZE,
    EMBED_DIM,
    HIDDEN_DIM,
    NUM_CLASSES,
    DEVICE,
)


def build_model_lstm(vocab_size, ckpt_dir):
    """
    LSTM BASE (el que entrenaste en train_base_lstm.py)
    num_layers=2, sin MHA, con atención clásica.
    """
    model = RNNWithAttention(
        vocab_size=vocab_size,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=2,         
        num_classes=NUM_CLASSES,
        rnn_type="lstm",
        bidirectional=False,
        use_attention=True,
        use_mha=False,
        dropout=0.4,
    ).to(DEVICE)

    ckpt_path = os.path.join(ckpt_dir, "mejor_modelo_base_lstm.pt")
    state = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(state)  # ahora sí matchea las capas
    model.eval()
    return model


def build_model_gru(vocab_size, ckpt_dir):
    """
    GRU BASE (el que entrenaste antes en train_base.py)
    num_layers=2, sin MHA, con atención clásica.
    """
    model = RNNWithAttention(
        vocab_size=vocab_size,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=1,          
        num_classes=NUM_CLASSES,
        rnn_type="gru",
        bidirectional=False,
        use_attention=True,
        use_mha=False,
        dropout=0.4,
    ).to(DEVICE)

    ckpt_path = os.path.join(ckpt_dir, "mejor_modelo_base.pt")
    state = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


def main():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt_dir = os.path.join(BASE_DIR, "checkpoints")

    print(">> [ENSEMBLE] Cargando vocab_base y modelos LSTM+GRU...")

    # -----------------------------
    # 1) Cargar vocabulario BASE
    # -----------------------------
    vocab_path = os.path.join(ckpt_dir, "vocab_base.pkl")
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    print(f">> vocab_base.pkl cargado ({len(vocab)} tokens)")

    # -----------------------------
    # 2) Cargar modelos LSTM y GRU
    # -----------------------------
    model_lstm = build_model_lstm(len(vocab), ckpt_dir)
    model_gru = build_model_gru(len(vocab), ckpt_dir)

    # -----------------------------
    # 3) Cargar dataset de sarcasmo/jergas
    # -----------------------------
    val_path = os.path.join(BASE_DIR, "data", "val_sarcasmo_jergas.csv")
    print(f">> Leyendo validación desde: {val_path}")
    df_val = pd.read_csv(val_path)

    texts = df_val[TEXT_COLUMN].astype(str).tolist()
    labels = df_val[LABEL_COLUMN].astype(int).tolist()

    val_ds = TweetsDataset(texts, labels, vocab, MAX_LEN)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    all_labels = []
    all_preds_ens = []
    all_preds_lstm = []
    all_preds_gru = []

    # -----------------------------
    # 4) Inferencia conjunto
    # -----------------------------
    with torch.no_grad():
        for batch in val_dl:
            input_ids = batch["input_ids"].to(DEVICE)
            lengths = batch["lengths"].to(DEVICE)
            y = batch["labels"].tolist()

            logits_lstm = model_lstm(input_ids, lengths)
            logits_gru = model_gru(input_ids, lengths)

            # Ensemble: promedio de logits
            logits_ens = (logits_lstm + logits_gru) / 2.0

            preds_lstm = torch.argmax(logits_lstm, dim=1).cpu().tolist()
            preds_gru = torch.argmax(logits_gru, dim=1).cpu().tolist()
            preds_ens = torch.argmax(logits_ens, dim=1).cpu().tolist()

            all_labels.extend(y)
            all_preds_lstm.extend(preds_lstm)
            all_preds_gru.extend(preds_gru)
            all_preds_ens.extend(preds_ens)

    # -----------------------------
    # 5) Métricas
    # -----------------------------
    def summarize(name, y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average="macro")
        print(f"\n[{name}] accuracy = {acc:.4f}, macro-F1 = {f1:.4f}")
        print(f"Reporte de clasificación ({name}):")
        print(classification_report(y_true, y_pred))

    summarize("LSTM_BASE", all_labels, all_preds_lstm)
    summarize("GRU_BASE", all_labels, all_preds_gru)
    summarize("ENSEMBLE_LSTM+GRU", all_labels, all_preds_ens)


if __name__ == "__main__":
    main()
