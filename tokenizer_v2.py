import json
from tensorflow.keras.preprocessing.text import Tokenizer

DATASET_FILE = r"C:\Users\super\Desktop\yarml_v2\dataset\strings_dataset.jsonl"
TOKENIZER_OUT = r"C:\Users\super\Desktop\yarml_v2\token\tokenizer2.json"

MAX_WORDS = 50000

def main():
    texts = []
    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            # concatena le stringhe del file in un unico documento
            texts.append(" ".join(row["strings"]))

    tok = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tok.fit_on_texts(texts)

    tok_json = tok.to_json()
    with open(TOKENIZER_OUT, "w", encoding="utf-8") as f:
        f.write(tok_json)

if __name__ == "__main__":
    main()