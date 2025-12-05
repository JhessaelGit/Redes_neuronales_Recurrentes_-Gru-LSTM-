import torch
import pandas as pd
import pickle
from src.models import RNNWithAttention
from src.dataset import build_vocab, encode_sentence_pad
from src.config import (
    TEXT_COLUMN, LABEL_COLUMN, MAX_LEN, EMBED_DIM, 
    HIDDEN_DIM, NUM_LAYERS, NUM_CLASSES, DEVICE
)

# ----------------------------
# 1) Intentar cargar vocab.pkl
# ----------------------------
try:
    with open("checkpoints/vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    print(">> vocab.pkl cargado")
except:
    print(">> vocab.pkl NO encontrado. Reconstruyendo vocabulario desde el dataset...")
    df = pd.read_csv("data/tweets_financieros.csv")
    vocab = build_vocab(df[TEXT_COLUMN], max_size=20000, min_freq=2)

# ----------------------------
# 2) Cargar modelo
# ----------------------------
model = RNNWithAttention(
    vocab_size=len(vocab),
    embed_dim=EMBED_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    num_classes=NUM_CLASSES,
    dropout=0.4
).to(DEVICE)

state_dict = torch.load("checkpoints/mejor_modelo.pt", map_location=DEVICE)
model.load_state_dict(state_dict)
model.eval()
print(">> Modelo cargado: checkpoints/mejor_modelo.pt")

# ----------------------------
# 3) Función para predecir
# ----------------------------
def predict_sentence(sentence):
    ids = encode_sentence_pad(sentence, vocab, MAX_LEN)
    ids = torch.tensor(ids).unsqueeze(0).to(DEVICE)  # batch=1
    with torch.no_grad():
        logits = model(ids)
        pred = torch.argmax(logits, dim=1).item()
    return pred

# ----------------------------
# 4) Loop interactivo
# ----------------------------
print("\n=== DEMO DE PREDICCIÓN ===")
print("Escribe una frase financiera o 'exit' para salir.\n")

while True:
    text = input(">> ")
    if text.lower() == "exit":
        break
    pred = predict_sentence(text)
    print(f"Predicción: {pred}\n")
