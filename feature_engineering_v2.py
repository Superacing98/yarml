import json
import numpy as np
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

DATASET_FILE = r"C:\Users\super\Desktop\yarml_v2\dataset\strings_dataset.jsonl"
TOKENIZER_FILE = r"C:\Users\super\Desktop\yarml_v2\token\tokenizer2.json"
NPZ_OUT = r"C:\Users\super\Desktop\yarml_v2\dataset\strings_cnn_dataset.npz"

MAX_LEN = 128

def main():
    texts = []
    labels = []

    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts.append(" ".join(row["strings"]))
            labels.append(row["label"])

    with open(TOKENIZER_FILE, "r", encoding="utf-8") as f:
        tok_json = f.read()
    tok = tokenizer_from_json(tok_json)

    seqs = tok.texts_to_sequences(texts)
    X = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")
    y = np.array(labels, dtype="int32")

    np.savez_compressed(NPZ_OUT, X=X, y=y)

if __name__ == "__main__":
    main()