import os
import torch

# Ruta del dataset
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "tweets_financieros.csv")

TEXT_COLUMN = "text"
LABEL_COLUMN = "label"

RANDOM_SEED = 42
BATCH_SIZE = 64
MAX_VOCAB_SIZE = 20000
MIN_FREQ = 2
MAX_LEN = 64

EMBED_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 1
NUM_CLASSES = 3

LR = 1e-3
WEIGHT_DECAY = 1e-3
MAX_EPOCHS = 10
PATIENCE = 3
SEED = 42


# 👇 ESTA ES LA LÍNEA IMPORTANTE
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
