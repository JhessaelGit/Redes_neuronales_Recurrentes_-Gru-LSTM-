import os
import pickle

import torch
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from src.models import RNNWithAttention
from src.dataset import encode_sentence_pad
from src.config import (
    TEXT_COLUMN,
    LABEL_COLUMN,
    MAX_LEN,
    EMBED_DIM,
    HIDDEN_DIM,
    NUM_LAYERS,      # 👈 usamos NUM_LAYERS del config
    NUM_CLASSES,
    DEVICE,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
DATA_DIR = os.path.join(BASE_DIR, "data")


def build_model(vocab_size: int) -> RNNWithAttention:
    """
    Modelo BASE: GRU + atención clásica (sin MHA),
    usando el checkpoint entrenado en src.train_base.
    """
    model = RNNWithAttention(
        vocab_size=vocab_size,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,   # 👈 AHORA COINCIDE CON EL TRAIN_BASE
        num_classes=NUM_CLASSES,
        rnn_type="gru",
        bidirectional=False,
        use_attention=True,
        use_mha=False,           # sin MHA en el modelo base
        dropout=0.4,
    ).to(DEVICE)

    ckpt_path = os.path.join(CKPT_DIR, "mejor_modelo_base.pt")
    state_dict = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    print(">> Modelo BASE cargado correctamente")
    return model


def predict_batch(model, texts, vocab):
    preds = []
    for t in texts:
        ids = encode_sentence_pad(t, vocab, MAX_LEN)
        x = torch.tensor(ids, dtype=torch.long, device=DEVICE).unsqueeze(0)
        lengths = torch.tensor([len(ids)], dtype=torch.long, device=DEVICE)

        with torch.no_grad():
            logits = model(x, lengths)
            pred = torch.argmax(logits, dim=1).item()
        preds.append(pred)
    return preds


def main():
    print(">> [BASE] Cargando vocabulario y modelo...")

    # vocab_base.pkl viene de train_base
    vocab_path = os.path.join(CKPT_DIR, "vocab_base.pkl")
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    print(f">> vocab_base.pkl cargado ({len(vocab)} tokens)")

    model = build_model(len(vocab))

    # Dataset de validación con sarcasmo/jerga
    val_path = os.path.join(DATA_DIR, "val_sarcasmo_jergas.csv")
    print(f">> Leyendo validación desde: {val_path}")
    df_val = pd.read_csv(val_path)

    texts = df_val[TEXT_COLUMN].astype(str).tolist()
    y_true = df_val[LABEL_COLUMN].astype(int).tolist()

    y_pred = predict_batch(model, texts, vocab)

    acc = accuracy_score(y_true, y_pred)
    print(f"\n[VAL_SARCASMO_JERGA - BASE] accuracy = {acc:.4f}\n")

    print("Reporte de clasificación (BASE):")
    print(classification_report(y_true, y_pred))

    print("\nDetalle por ejemplo (BASE):")
    for gold, pred, txt in zip(y_true, y_pred, texts):
        mark = "✓" if gold == pred else "✗"
        print(f"[{mark}] gold={gold}, pred={pred} :: {txt}")


if __name__ == "__main__":
    main()
