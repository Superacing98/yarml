import os
import csv
import re
from collections import defaultdict

MIN_STRING_LENGTH = 6
GOODWARE_PATH = 'C:\\Users\\Flare\\Desktop\\yarml\\goodware_samples'
MALWARE_PATH = 'C:\\Users\\Flare\\Desktop\\yarml\\malware_samples'
OUTPUT_CSV = 'C:\\Users\\Flare\\Desktop\\yarml\\strings_dataset.csv'

ascii_re = re.compile(b'[\x20-\x7e]{'+ str(MIN_STRING_LENGTH).encode() + b',}')
unicode_re = re.compile(b'(?:[\x20-\x7e]\x00){' + str(MIN_STRING_LENGTH).encode() + b'}')

def extract_strings_from_file(file_path):
    strings = set()
    try:
        with open(file_path, 'rb') as f:
            content = f.read()

            for match in ascii_re.finditer(content):
                try:
                    strings.add(match.group(0).decode('ascii'))
                except UnicodeDecodeError:
                    continue

            for match in unicode_re.finditer(content):
                try:
                    strings.add(match.group(0).replace(b'\x00',b'').decode('ascii'))
                except UnicodeDecodeError:
                    continue
    except (IOError, PermissionError) as e:
        print(f"Errore durante la lettura del file {file_path}: {e}")
    return strings

def process_directory(path):
    all_strings = set()
    print(f"Inizio elaborazione cartella: {path}")
    if not os.path.isdir(path):
        print(f"ERRORE: La cartella '{path}' non esiste. Assicurati di averla creata.")
        return all_strings
    
    for root, _, files in os.walk(path):
        for name in files:
            file_path = os.path.join(root, name)
            print(f" - Estraggo da: {name}")
            all_strings.update(extract_strings_from_file(file_path))
    print(f"Trovate {len(all_strings)} stringhe uniche in {path}.")
    return all_strings

def create_dataset():
    print("--- Fase 1: Estrazione Stringhe ---")
    malicious_strings = process_directory(MALWARE_PATH)
    benign_strings = process_directory(GOODWARE_PATH)

    print("\n--- Fase 2: Pulizia del Dataset ---")
    common_strings = malicious_strings.intersection(benign_strings)
    print(f"Trovate {len(common_strings)} stringhe comuni che verranno rimosse.")

    malicious_only = malicious_strings - common_strings
    benign_only = benign_strings - common_strings

    print(f"Numero di stringhe uniche malevole: {len(malicious_only)}.")
    print(f"Numero di stringhe uniche benigne: {len(benign_only)}.")

    #print("\n--- Fase 3: Creazione del file CSV ---")
    dataset = []

    for s in malicious_only:
        dataset.append({'stringa': s, 'label': 1})
    for s in benign_only:
        dataset.append({'stringa': s, 'label': 0})
    return dataset
'''
try:
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['stringa', 'label'])
        writer.writeheader()
        writer.writerows(dataset)
    print(f"\nDataset creato con successo! Salvato come '{OUTPUT_CSV}'.")
    print(f"Contiene un totale di {len(dataset)} campioni.")
except IOError as e:
    print(f"Errore durante la scrittura del file CSV: {e}")'''
