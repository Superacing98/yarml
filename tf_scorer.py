import json
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

# --- Impostazioni ---
# Questi file devono trovarsi nella stessa cartella di questo script
MODEL_FILE = 'model\\yara_scorer_cnn_v2_16GB.h5'
TOKENIZER_FILE = 'token\\tokenizer.json'
WHITELIST_FILE = 'dataset\\goodware_whitelist.txt' # La super-whitelist da yarGen DB

# Parametri che DEVONO corrispondere a quelli usati in addestramento
MAX_STRING_LENGTH = 128

# Parametri di scoring
TOP_N_STRINGS = 20      # Quante stringhe migliori restituire
MINIMUM_CONFIDENCE = 0.98 # SOGLIA DI FIDUCIA: Non fidarti di score inferiori al 98%

# --- Variabili globali per caricare i modelli solo una volta ---
_MODEL = None
_TOKENIZER = None
_WHITELIST = None

def _load_resources():
    """
    Funzione interna per caricare in memoria il modello,
    il tokenizer e la whitelist al primo utilizzo.
    """
    global _MODEL, _TOKENIZER, _WHITELIST
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Carica il Modello TensorFlow
    model_path = os.path.join(script_dir, MODEL_FILE)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"File del modello non trovato: {model_path}")
    print(f"[TF Scorer] Caricamento modello da '{MODEL_FILE}'...")
    _MODEL = load_model(model_path)
    print("[TF Scorer] Modello caricato.")

    # 2. Carica il Tokenizer
    tokenizer_path = os.path.join(script_dir, TOKENIZER_FILE)
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"File tokenizer non trovato: {tokenizer_path}")
    print(f"[TF Scorer] Caricamento tokenizer da '{TOKENIZER_FILE}'...")
    with open(tokenizer_path) as f:
        data = json.load(f)
        tokenizer_json = json.dumps(data)
        _TOKENIZER = tokenizer_from_json(tokenizer_json)
    print("[TF Scorer] Tokenizer caricato.")

    # 3. Carica la Whitelist professionale
    whitelist_path = os.path.join(script_dir, WHITELIST_FILE)
    if not os.path.exists(whitelist_path):
        raise FileNotFoundError(f"File whitelist non trovato: {whitelist_path}")
    print(f"[TF Scorer] Caricamento whitelist da '{WHITELIST_FILE}'...")
    with open(whitelist_path, 'r', encoding='utf-8') as f:
        # Usiamo un set per una ricerca ultra-veloce
        _WHITELIST = set(line.strip() for line in f)
    print(f"[TF Scorer] Whitelist caricata con {len(_WHITELIST)} stringhe.")

# --- Funzione Principale da chiamare da yarGen ---

def get_best_strings(string_list):
    """
    Funzione principale che riceve una lista di stringhe grezze, le valuta
    con il modello CNN e restituisce le N stringhe migliori e più sicure.
    """
    if _MODEL is None: # Carica le risorse solo se non sono già in memoria
        _load_resources()

    if not string_list:
        return []

    print(f"[TF Scorer] Inizio valutazione di {len(string_list)} stringhe...")
    
    # 1. Tokenizzazione: Stringhe -> Sequenze di numeri
    sequences = _TOKENIZER.texts_to_sequences(string_list)
    
    # 2. Padding: Rendi tutte le sequenze lunghe MAX_STRING_LENGTH
    data_padded = pad_sequences(sequences, maxlen=MAX_STRING_LENGTH, padding='post', truncating='post')

    # 3. Predizione (Scoring) 🚀
    #    Questo comando usa la GPU e ottiene gli score (0.0 - 1.0)
    print(f"[TF Scorer] Predizione in corso sulla GPU (Batch size: {len(data_padded)})...")
    scores = _MODEL.predict(data_padded, batch_size=2048).flatten() # .flatten() trasforma [[0.1], [0.9]] in [0.1, 0.9]

    # 4. Creazione DataFrame per filtrare
    results = pd.DataFrame({
        'stringa': string_list,
        'score': scores
    })

    # 5. Filtro #1: Thresholding (Fiducia)
    #    Tieni solo le stringhe con uno score molto alto
    confident_results = results[results['score'] >= MINIMUM_CONFIDENCE]
    print(f"[TF Scorer] {len(confident_results)} stringhe hanno superato la soglia di fiducia ({MINIMUM_CONFIDENCE*100}%)")

    if confident_results.empty:
        print("[TF Scorer] Nessuna stringa ha superato la soglia. Impossibile generare la regola.")
        return []

    # 6. Filtro #2: Whitelist
    #    Rimuovi le stringhe che appaiono nel software legittimo
    final_candidates = confident_results[~confident_results['stringa'].isin(_WHITELIST)]
    print(f"[TF Scorer] {len(final_candidates)} stringhe rimaste dopo il filtro whitelist.")

    if final_candidates.empty:
        print("[TF Scorer] Nessuna stringa rimasta dopo il filtro whitelist.")
        return []

    # 7. Selezione Finale
    #    Ordina per score (dalla più sicura) e prendi le migliori
    top_strings_df = final_candidates.sort_values(by='score', ascending=False).head(TOP_N_STRINGS)

    print("\n--- Stringhe Selezionate dal Modello TF ---")
    print(top_strings_df)
    print("-------------------------------------------\n")
    
    return top_strings_df['stringa'].tolist()

# --- Blocco di Test ---
# Questo codice viene eseguito solo se lanci lo script direttamente
# (es. `python tf_scorer.py`) per testare se funziona.
if __name__ == "__main__":
    print("--- ESECUZIONE TEST LOCALE DI TF_SCORER ---")
    
    # Simula una lista di stringhe estratte da un malware
    test_strings = [
        "CreateRemoteThread",                   # Dovrebbe avere score ALTO
        "kernel32.dll",                         # Dovrebbe avere score ALTO
        "http://malicious-server.com/gate.php", # Dovrebbe avere score ALTO
        "C:\\Windows\\System32\\cmd.exe",         # Dovrebbe essere in whitelist
        "Copyright (C) Microsoft Corporation.", # Dovrebbe essere in whitelist
        "This program cannot be run in DOS mode", # Dovrebbe essere in whitelist
        "a_stringa_casuale_senza_senso_xxyyzz", # Score basso
        "unaltra_stringa_normale"               # Score basso
    ]
    
    try:
        best = get_best_strings(test_strings)
        print(f"\nStringhe migliori identificate dal test: {best}")
    except FileNotFoundError as e:
        print(f"\nERRORE NEL TEST: Impossibile caricare le risorse. {e}")
        print("Assicurati che i file .h5, .json e .txt siano nella stessa cartella.")