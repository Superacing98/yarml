import pandas as pd
import numpy as np
import json
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

# --- Impostazioni ---
INPUT_CSV = 'dataset\\strings_dataset.csv' # Il file grezzo stringa/label
MAX_STRING_LENGTH = 128     # Lunghezza massima di una stringa (più lunghe verranno tagliate)
VOCAB_SIZE = None             # None = usa tutti i caratteri unici trovati

# --- File di Output ---
TOKENIZER_FILE = 'token\\tokenizer.json'
X_DATA_FILE = 'token\\x_data_padded.npy'
Y_DATA_FILE = 'token\\y_data_labels.npy'

print("--- Fase 1: Preparazione Dati per TensorFlow ---")

# 1. Caricamento Dati
print(f"Caricamento da '{INPUT_CSV}'...")
df = pd.read_csv(INPUT_CSV)
df.dropna(inplace=True) # Rimuovi eventuali stringhe vuote
strings = df['stringa'].astype(str).tolist()
labels = df['label'].values

# 2. Creazione e Fit del Tokenizer
# char_level=True significa che ogni carattere è un "token"
print("Creazione del Tokenizer a livello di carattere...")
tokenizer = Tokenizer(num_words=VOCAB_SIZE, char_level=True, oov_token="<UNK>")
tokenizer.fit_on_texts(strings)

# Stampa di informazioni utili
vocab_size = len(tokenizer.word_index) + 1
print(f"Dimensione del vocabolario (caratteri unici): {vocab_size}")

# 3. Conversione stringhe in sequenze numeriche
print("Conversione delle stringhe in sequenze numeriche...")
sequences = tokenizer.texts_to_sequences(strings)

# 4. Padding
# Rendiamo tutte le sequenze lunghe esattamente MAX_STRING_LENGTH
# 'post' aggiunge gli zeri alla fine (padding) o taglia alla fine (truncating)
print(f"Esecuzione del padding a {MAX_STRING_LENGTH} caratteri...")
x_data = pad_sequences(sequences, maxlen=MAX_STRING_LENGTH, padding='post', truncating='post')

# 5. Salvataggio dei file
print("Salvataggio dei dati processati...")

# Salviamo i dati paddati
np.save(X_DATA_FILE, x_data)
# Salviamo le etichette
np.save(Y_DATA_FILE, labels)

# Salviamo il tokenizer
# È FONDAMENTALE salvarlo, ci servirà per lo scoring
tokenizer_json = tokenizer.to_json()
with open(TOKENIZER_FILE, 'w', encoding='utf-8') as f:
    f.write(json.dumps(tokenizer_json, ensure_ascii=False))

print("\n--- Completato! ---")
print(f"Dati di training (X) salvati in: {X_DATA_FILE}")
print(f"Etichette (Y) salvate in: {Y_DATA_FILE}")
print(f"Tokenizer salvato in: {TOKENIZER_FILE}")

