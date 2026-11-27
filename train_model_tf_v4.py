import numpy as np
import tensorflow as tf
import json
from tensorflow.keras import layers, models
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, GlobalMaxPooling1D, Embedding, Input, Dropout
from tensorflow.keras.metrics import Precision, Recall
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import tokenizer_from_json


# --- OTTIMIZZAZIONE PER GPU AD ALTE PRESTAZIONI (AMD/DirectML) ---
# Abilitiamo la Mixed Precision. Questo usa calcoli a 16-bit
# per velocizzare l'addestramento e risparmiare VRAM.
try:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    print("✅ Mixed Precision Abilitata (FP16). L'addestramento sarà più veloce.")
except Exception as e:
    print(f"⚠️ Attenzione: Impossibile abilitare Mixed Precision. {e}")
# ---

# --- Impostazioni ---
'''X_DATA_FILE = 'token\\x_data_padded.npy'
Y_DATA_FILE = 'token\\y_data_labels.npy'''
TOKENIZER_FILE = 'token\\tokenizer2.json'
DATASET_NPZ = r"C:\Users\super\Desktop\yarml_v2\dataset\strings_cnn_dataset.npz"

# --- PARAMETRI OTTIMIZZATI PER 16GB VRAM ---
BATCH_SIZE = 2048           # Aumentato da 512. La tua GPU può gestire batch molto più grandi.
EPOCHS = 5                  # Lasciamo 5, puoi aumentare a 10 o 15 se vedi che il modello impara ancora.
VALIDATION_SPLIT = 0.2

# Impostazioni del modello (rese più complesse)
EMBEDDING_DIM = 128         # Aumentato da 64. Più "spazio" per imparare il significato dei caratteri.
MAX_STRING_LENGTH = 128     # DEVE corrispondere a quello in prepare_data_tf.py
CONV_FILTERS = 256        # Aumentato da 128. La CNN cercherà più pattern.
DENSE_UNITS = 256         # Aumentato da 128. Il "cervello" finale è più grande.
# ---

# --- File di Output ---
MODEL_OUTPUT_FILE = 'model\\yara_scorer_cnn_v4_16GB.h5' # Nome modello aggiornato

print("--- Fase 2: Addestramento Modello TensorFlow (Ottimizzato per 16GB VRAM) ---")

# 1. Caricamento Dati Processati
print("Caricamento dei dati tokenizzati e paddati...")
data = np.load(DATASET_NPZ)
X, y = data["X"], data["y"]

vocab_size = int(X.max()) + 1
print(f"Vocab size: {vocab_size:,}")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

with open(TOKENIZER_FILE, 'r') as f:
    tokenizer_json = f.read()
    tokenizer = tokenizer_from_json(tokenizer_json)
    vocab_size = len(tokenizer.word_index) + 1
    print(f"Dimensione vocabolario caricata: {vocab_size}")

# 2. Divisione Dati
print("Divisione dei dati in training e validation set...")
#X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=VALIDATION_SPLIT, random_state=42, stratify=y)
print(f"Campioni di training: {len(X_train)}")
print(f"Campioni di validazione: {len(X_val)}")

# 3. Costruzione del Modello (Architettura Char-CNN Potenziata)
print("Costruzione del modello Char-CNN (Potenziato)...")
model = Sequential()
model.add(Input(shape=(MAX_STRING_LENGTH,)))

model.add(Embedding(input_dim=vocab_size, 
                    output_dim=EMBEDDING_DIM, 
                    input_length=MAX_STRING_LENGTH))

model.add(Conv1D(filters=256, kernel_size=5, activation='relu', padding='same'))
model.add(Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'))
model.add(Conv1D(filters=128, kernel_size=7, activation='relu', padding='same'))
model.add(GlobalMaxPooling1D())

# Aggiungiamo un layer Dropout per evitare overfitting (visto che il modello è più grande)
model.add(Dropout(0.3)) # "Spegne" il 30% dei neuroni a caso durante il training

model.add(Dense(DENSE_UNITS, activation='relu'))

# Layer di Output. Usiamo float32 qui per stabilità numerica (richiesto da mixed precision)
model.add(Dense(1, activation='sigmoid', dtype='float32')) 

# 4. Compilazione del Modello
print("Compilazione del modello...")
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy', Precision(name='precision'), Recall(name='recall')])

model.summary()

# 5. Addestramento
print(f"\n--- Inizio Addestramento (Batch Size: {BATCH_SIZE}, Epoche: {EPOCHS}) ---")
print("🚀 La tua RX 7800 XT (via DirectML) sta per essere messa al lavoro...")

history = model.fit(X_train, y_train,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    validation_data=(X_val, y_val),
                    verbose=1)

print("\n--- Addestramento Completato ---")

# 6. Salvataggio del Modello
print(f"Salvataggio del modello addestrato in '{MODEL_OUTPUT_FILE}'...")
model.save(MODEL_OUTPUT_FILE)

print("--- Fatto! ---")