import os
import pickle

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
import pandas as pd

from src.models import RNNWithAttention
from src.dataset import TweetsDataset, build_vocab
from src.config import (
    TEXT_COLUMN,
    LABEL_COLUMN,
    MAX_LEN,
    BATCH_SIZE,
    RANDOM_SEED,
    MAX_VOCAB_SIZE,
    MIN_FREQ,
    EMBED_DIM,
    HIDDEN_DIM,
    NUM_LAYERS,
    NUM_CLASSES,
    LR,
    WEIGHT_DECAY,
    MAX_EPOCHS,
    PATIENCE,
    DEVICE,
)


# =========================
#  Utilidad de reproducibilidad
# =========================
def set_seed(seed: int = 42):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================
#  Época de entrenamiento
# =========================
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, total_correct, total_examples = 0.0, 0, 0
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        lengths = batch["lengths"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad()
        logits = model(input_ids, lengths)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        preds = torch.argmax(logits, dim=1)

        total_loss += loss.item() * labels.size(0)
        total_correct += (preds == labels).sum().item()
        total_examples += labels.size(0)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / total_examples
    acc = total_correct / total_examples
    f1 = f1_score(all_labels, all_preds, average="macro")

    return avg_loss, acc, f1


# =========================
#  Época de validación / test
# =========================
def eval_epoch(model, dataloader, criterion):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    all_labels = []
    all_preds = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(DEVICE)
            lengths = batch["lengths"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)

            total_loss += loss.item() * input_ids.size(0)

            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == labels).sum().item()
            total_examples += input_ids.size(0)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    avg_loss = total_loss / total_examples
    acc = total_correct / total_examples
    f1 = f1_score(all_labels, all_preds, average="macro")

    return avg_loss, acc, f1, all_labels, all_preds


# =========================
#  MAIN - Modelo MEJORADO (MHA + sarcasmo big)
# =========================
def main():
    set_seed(RANDOM_SEED)

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ckpt_dir = os.path.join(BASE_DIR, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # ------------------------------
    # 1) Leer datasets
    # ------------------------------
    csv_main_path = os.path.join(BASE_DIR, "data", "tweets_financieros.csv")
    print(f">> Leyendo dataset base desde: {csv_main_path}")
    df_main = pd.read_csv(csv_main_path)

    # Dataset extra pequeño
    extra_small_path = os.path.join(BASE_DIR, "data", "extra_sarcasmo_jergas_train.csv")
    # Dataset extra grande
    extra_big_path = os.path.join(BASE_DIR, "data", "extra_sarcasmo_jergas_train_big.csv")

    dfs = [df_main]
    info_partes = [f"{len(df_main)} filas base"]

    if os.path.exists(extra_small_path):
        df_extra_small = pd.read_csv(extra_small_path)
        dfs.append(df_extra_small)
        info_partes.append(f"{len(df_extra_small)} extra_small")
        print(f">> Leyendo dataset extra (small) desde: {extra_small_path}")
    else:
        print(">> NO se encontró extra_sarcasmo_jergas_train.csv")

    if os.path.exists(extra_big_path):
        df_extra_big = pd.read_csv(extra_big_path)
        dfs.append(df_extra_big)
        info_partes.append(f"{len(df_extra_big)} extra_big")
        print(f">> Leyendo dataset extra BIG desde: {extra_big_path}")
    else:
        print(">> NO se encontró extra_sarcasmo_jergas_train_big.csv")

    df = pd.concat(dfs, ignore_index=True)
    print(">> Dataset combinado:", " + ".join(info_partes), f"= {len(df)} total filas")

    # ------------------------------
    # 2) Construir vocabulario
    # ------------------------------
    print(">> Construyendo vocabulario (MHA + sarcasmo)...")
    texts = df[TEXT_COLUMN].astype(str).tolist()
    labels = df[LABEL_COLUMN].astype(int).tolist()

    vocab = build_vocab(texts, max_size=MAX_VOCAB_SIZE, min_freq=MIN_FREQ)
    print(f">> Vocab size: {len(vocab)}")

    vocab_path = os.path.join(ckpt_dir, "vocab_mha.pkl")
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)
    print(f">> vocab_mha.pkl guardado en: {vocab_path}")

    # ------------------------------
    # 3) Split train / val / test
    # ------------------------------
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels, test_size=0.15, random_state=RANDOM_SEED, stratify=labels
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.15, random_state=RANDOM_SEED, stratify=y_temp
    )

    train_ds = TweetsDataset(X_train, y_train, vocab, MAX_LEN)
    val_ds = TweetsDataset(X_val, y_val, vocab, MAX_LEN)
    test_ds = TweetsDataset(X_test, y_test, vocab, MAX_LEN)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # ------------------------------
    # 4) Definir modelo (GRU + MHA)
    # ------------------------------
    print(">> Creando modelo GRU_MHA_2L_d0.4 (MEJORADO)...")
    model = RNNWithAttention(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,      # típicamente 2 en tu config
        num_classes=NUM_CLASSES,
        rnn_type="gru",
        bidirectional=False,
        use_attention=True,
        use_mha=True,               # <<--- AQUÍ ACTIVAMOS MHA
        dropout=0.4,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # ------------------------------
    # 5) Entrenamiento con early stopping
    # ------------------------------
    print(">> Entrenando modelo MEJORADO (MHA + sarcasmo)...")
    best_val_f1 = -1.0
    best_state = None
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_acc, train_f1 = train_epoch(model, train_dl, criterion, optimizer)
        val_loss, val_acc, val_f1, _, _ = eval_epoch(model, val_dl, criterion)

        print(
            f"Epoch {epoch:02d}: "
            f"Train loss={train_loss:.4f}, acc={train_acc:.4f}, f1={train_f1:.4f} | "
            f"Val loss={val_loss:.4f}, acc={val_acc:.4f}, f1={val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(">> Early stopping activado.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    best_model_path = os.path.join(ckpt_dir, "mejor_modelo_mha.pt")
    torch.save(model.state_dict(), best_model_path)
    print(f">> Mejor modelo MEJORADO guardado en: {best_model_path}")

    # ------------------------------
    # 6) Evaluar en TEST
    # ------------------------------
    test_loss, test_acc, test_f1, test_labels, test_preds = eval_epoch(model, test_dl, criterion)

    print(f"\n[DEMO_MODEL_MHA] TEST:")
    print(f"  loss={test_loss:.4f}, acc={test_acc:.4f}, f1={test_f1:.4f}")

    print("\nReporte de clasificación (MHA):")
    print(classification_report(test_labels, test_preds))


if __name__ == "__main__":
    main()
