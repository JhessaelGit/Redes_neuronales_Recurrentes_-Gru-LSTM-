from typing import List, Tuple
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from .models import RNNWithAttention
from .config import (
    DEVICE,
    EMBED_DIM,
    HIDDEN_DIM,
    NUM_LAYERS,
    NUM_CLASSES,
    LR,
    WEIGHT_DECAY,
    MAX_EPOCHS,
    PATIENCE,
)


def compute_class_weights(labels: List[int]) -> torch.Tensor:
    counts = Counter(labels)
    total = len(labels)
    num_classes = len(set(labels))
    weights = []
    for c in range(num_classes):
        weights.append(total / (num_classes * counts[c]))
    return torch.tensor(weights, dtype=torch.float)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer,
    criterion,
):
    model.train()
    epoch_loss = 0.0
    all_preds, all_labels = [], []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(DEVICE)
        lengths = batch["lengths"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad()
        logits, _ = model(input_ids, lengths)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        epoch_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=-1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = epoch_loss / len(dataloader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return avg_loss, acc, f1


@torch.no_grad()
def eval_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion,
):
    model.eval()
    epoch_loss = 0.0
    all_preds, all_labels = [], []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(DEVICE)
        lengths = batch["lengths"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        logits, _ = model(input_ids, lengths)
        loss = criterion(logits, labels)

        epoch_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = epoch_loss / len(dataloader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return avg_loss, acc, f1, all_preds, all_labels


def run_experiment(
    vocab_size: int,
    train_dl: DataLoader,
    val_dl: DataLoader,
    test_dl: DataLoader,
    labels_all: List[int],
    rnn_type: str = "lstm",
    bidirectional: bool = False,
    use_attention: bool = True,
    use_mha: bool = False,               # 👈 clave para elegir MHA o atención clásica
    experiment_name: str = "exp1",
    hidden_dim: int = HIDDEN_DIM,
    num_layers: int = NUM_LAYERS,
    dropout: float = 0.4,
    pretrained_vectors: torch.Tensor = None,  # por si luego metemos FastText/GloVe
) -> Tuple[nn.Module, dict]:

    print(f"\n=== Experimento: {experiment_name} ===")

    class_weights = compute_class_weights(labels_all).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = RNNWithAttention(
        vocab_size=vocab_size,
        embed_dim=EMBED_DIM,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=NUM_CLASSES,
        rnn_type=rnn_type,
        bidirectional=bidirectional,
        use_attention=use_attention,
        use_mha=use_mha,
        dropout=dropout,
        pretrained_vectors=pretrained_vectors,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    best_val_f1 = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_dl, optimizer, criterion
        )
        val_loss, val_acc, val_f1, _, _ = eval_model(
            model, val_dl, criterion
        )
        scheduler.step()

        print(f"Epoch {epoch}:")
        print(f"  Train loss={train_loss:.4f}, acc={train_acc:.4f}, f1={train_f1:.4f}")
        print(f"  Val   loss={val_loss:.4f}, acc={val_acc:.4f}, f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_acc, test_f1, test_preds, test_labels = eval_model(
        model, test_dl, criterion
    )
    print(f"[{experiment_name}] TEST:")
    print(f"  loss={test_loss:.4f}, acc={test_acc:.4f}, f1={test_f1:.4f}")
    print(classification_report(test_labels, test_preds, digits=4))
    print("Matriz de confusión:")
    print(confusion_matrix(test_labels, test_preds))

    metrics = {
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_f1": test_f1,
    }
    return model, metrics
