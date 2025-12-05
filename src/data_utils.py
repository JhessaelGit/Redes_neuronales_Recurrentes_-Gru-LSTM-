import re

def basic_tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9$.,!?%+-]", " ", text)
    text = text.replace("  ", " ")
    return text.strip().split()

def tokenize(text):
    return basic_tokenize(text)
