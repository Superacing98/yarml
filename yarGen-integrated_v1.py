#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# yarGen - ML Enhanced Edition
# A Rule Generator for YARA Rules with TensorFlow CNN Integration
#
# Original by Florian Roth
# ML Integration with TensorFlow CNN for Advanced String Classification
# Enhanced by ML Team

__version__ = "0.26.0-ML"
__author__ = "Florian Roth, ML Enhancement Team"

import os
import sys
import argparse
import re
import traceback
import operator
import datetime
import time
import json
import gzip
import urllib.request
import binascii
import base64
import shutil
import signal as signal_module
from collections import Counter
from hashlib import sha256
from typing import List, Dict, Set, Tuple, Optional
import logging
import pandas as pd
import numpy as np

def print_banner():
    banner = """
╔═════════════════════════════════════════════════════════════════════════════╗
║                                                                             ║
║  ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄ ║
║  █ __  __           __  _____                                             █ ║
║  █ \ \/ /___ ______/  |/  / /                                             █ ║
║  █  \  / __ `/ ___/ /|_/ / /                                              █ ║
║  █  / / /_/ / /  / /  / / /___                                            █ ║
║  █ /_/\__,_/_/  /_/  /_/_____/                                            █ ║
║  █ YARA Rule Generator with ML Enhancement                                █ ║
║  █                                                                        █ ║
║  █   TensorFlow CNN  •  Smart String Scoring  •  GPU/CPU Auto             █ ║
║  █   Feature Engineering                                                  █ ║
║  ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄ ║
║                                                                             ║
║  Version 0.26.0-ML  •  MIT License  •  Python 3.8+                          ║
║  Original yarGen by Florian Roth  •  YarML by superacing98                  ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
    print(banner)

# Check GPU/CPU availability for TensorFlow
def check_tf_device(verbose: bool = False):
    try:
        import tensorflow as tf
        from tensorflow.keras.models import load_model
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        from tensorflow.keras.preprocessing.text import tokenizer_from_json
        ML_AVAILABLE = True

        # ================== GESTIONE AUTOMATICA GPU / CPU ==================
        try:
            # Verifica se c'è almeno una GPU visibile da TensorFlow
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                # Imposta uso dinamico della memoria GPU (evita errori OOM)
                for gpu in gpus:
                    try:
                        tf.config.experimental.set_memory_growth(gpu, True)
                    except Exception as e:
                        print(f"[yarML] Impossibile impostare memory_growth sulla GPU {gpu}: {e}") if verbose else None
                tf_device_mode = "GPU"
                print(f"[yarML] TensorFlow userà la GPU (trovate {len(gpus)} GPU).") if verbose else None
            else:
                # Nessuna GPU → forza CPU
                tf.config.set_visible_devices([], 'GPU')
                tf_device_mode = "CPU"
                print("[yarML] Nessuna GPU rilevata. TensorFlow userà la CPU.") if verbose else None
        except Exception as e:
            # In caso di problemi con la config, fallback a CPU
            try:
                tf.config.set_visible_devices([], 'GPU')
            except Exception:
                pass
            tf_device_mode = "CPU"
            print(f"[yarML] Errore durante la configurazione GPU, uso CPU. Dettagli: {e}") if verbose else None
        # ===================================================================

    except ImportError as e:
        print(f"⚠️  Warning: TensorFlow ML not available. Using legacy mode. Error: {e}")
        ML_AVAILABLE = False
        tf_device_mode = "NONE"

# Standard imports
try:
    from os import walk
except ImportError:
    from scandir import walk

try:
    import lief
    LIEF_AVAILABLE = True
except ImportError:
    LIEF_AVAILABLE = False

try:
    from lxml import etree
    LXML_AVAILABLE = True
except ImportError:
    LXML_AVAILABLE = False

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONSTANTS
# ============================================================================
RELEVANT_EXTENSIONS = [
    ".asp", ".vbs", ".ps", ".ps1", ".tmp", ".bas", ".bat", ".cmd", ".com", ".cpl",
    ".crt", ".dll", ".exe", ".msc", ".scr", ".sys", ".vb", ".vbe", ".vbs", ".wsc",
    ".wsf", ".wsh", ".input", ".war", ".jsp", ".php", ".asp", ".aspx", ".psd1", 
    ".psm1", ".py", ".jar", ".class", ".apk"
]

SUSPICIOUS_APIS = [
    'getprocaddress', 'loadlibrary', 'createremotethread', 'virtualalloc', 
    'isdebuggerpresent', 'writeprocessmemory', 'setwindowshookex', 'createprocessw',
    'createprocessa', 'shellexecutea', 'shellexecutew', 'regcreatekeyex', 'regopenkeyex'
]

CMD_COMMANDS = [
    'powershell', 'cmd.exe', 'net user', 'schtasks', 'rundll32', 'svchost',
    'wmic', 'taskkill', 'del /s /q', 'icacls'
]

REGISTRY_KEYS = [
    'hklm\\', 'hkcu\\', 'hkey_local_machine', 'hkey_current_user',
    'software\\microsoft\\windows', 'system\\currentcontrolset'
]

MIN_STRING_LENGTH = 6
MAX_STRING_LENGTH = 128
VOCAB_SIZE = None

# ML Model paths
MODEL_DIR = "model"
TOKEN_DIR = "token"
DATASET_DIR = "dataset"
DEFAULT_MODEL_FILE = os.path.join(MODEL_DIR, "yara_scorer_cnn_v2.h5")
DEFAULT_TOKENIZER_FILE = os.path.join(TOKEN_DIR, "tokenizer.json")
DEFAULT_WHITELIST_FILE = os.path.join(DATASET_DIR, "goodware_whitelist.txt")

AI_COMMENT = """
The provided rule is a YARA rule, encompassing a wide range of suspicious strings. 
Kindly review the list and pinpoint the twenty strings that are most distinctive or 
appear most suited for a YARA rule focused on malware detection. Arrange them in 
descending order based on their level of suspicion. Then, swap out the current list 
of strings in the YARA rule with your chosen set and supply the revised rule.
---
"""

RELEASE_TAG = "2020-1"
BASE = f"https://github.com/Neo23x0/yarGen-dbs/releases/download/{RELEASE_TAG}/"

def parts(prefix: str, n: int) -> List[str]:
    """Generate database file parts"""
    return [f"{prefix}{i}.db" for i in range(1, n + 1)]

FILES = (
    parts("good-opcodes-part", 11)
    + parts("good-strings-part", 11)
    + parts("good-exports-part", 11)
    + parts("good-imphashes-part", 11)
)

REPO_URLS = {fname: f"{BASE}{fname}" for fname in FILES}

PE_STRINGS_FILE = "./3rdparty/strings.xml"

KNOWN_IMPHASHES = {
    'a04dd9f5ee88d7774203e0a0cfa1b941': 'PsExec',
    '2b8c9d9ab6fefc247adaf927e83dcea6': 'RAR SFX variant'
}

# ============================================================================
# ML MODULE - Feature Engineering, Tokenization, Scoring
# ============================================================================

class FeatureEngineer:
    """Extract and calculate features for strings"""
    
    @staticmethod
    def get_max_consecutive_consonants(s: str) -> int:
        """Calculate longest sequence of consecutive consonants"""
        max_len = 0
        current_len = 0
        vowels = "aeiouAEIOU"
        for char in s:
            if char.isalpha() and char not in vowels:
                current_len += 1
            else:
                max_len = max(max_len, current_len)
                current_len = 0
        return max(max_len, current_len)
    
    @staticmethod
    def calculate_entropy(s: str) -> float:
        """Calculate Shannon entropy of a string"""
        if not s:
            return 0.0
        import math
        p, lns = Counter(s), float(len(s))
        return -sum(count/lns * math.log(count/lns, 2) for count in p.values())
    
    @staticmethod
    def create_features(string_list: List[str]) -> pd.DataFrame:
        """Generate feature matrix for strings"""
        if not isinstance(string_list, list):
            string_list = list(string_list)
        
        df = pd.DataFrame(string_list, columns=['stringa'])
        df.dropna(subset=['stringa'], inplace=True)
        
        # Basic features
        df['length'] = df['stringa'].str.len()
        df['entropy'] = df['stringa'].apply(FeatureEngineer.calculate_entropy)
        df['number_perc'] = df['stringa'].str.count(r'[0-9]') / df['length'].replace(0, 1)
        df['letter_perc'] = df['stringa'].str.count(r'[a-zA-Z]') / df['length'].replace(0, 1)
        df['symbol_perc'] = df['stringa'].str.count(r'[^a-zA-Z0-9]') / df['length'].replace(0, 1)
        
        # Structural features
        df['is_path_windows'] = df['stringa'].str.contains(
            r':\\[^\\/:\"*?<>|]+|\\{2}[^\\/:\"*?<>|]+', regex=True
        ).astype(int)
        df['is_url'] = df['stringa'].str.contains(r'https?://', regex=True).astype(int)
        df['is_hex'] = df['stringa'].str.fullmatch(r'[0-9a-fA-F]+$').astype(int)
        
        # Suspicious patterns
        string_lower = df['stringa'].str.lower()
        df['has_susp_api'] = string_lower.str.contains('|'.join(SUSPICIOUS_APIS), regex=True).astype(int)
        df['has_cmd_cmd'] = string_lower.str.contains('|'.join(CMD_COMMANDS), regex=True).astype(int)
        df['has_reg_key'] = string_lower.str.contains('|'.join(REGISTRY_KEYS), regex=True).astype(int)
        
        # Character statistics
        df['dot_count'] = df['stringa'].str.count(r'\.')
        df['ratio_digit_alpha'] = df['number_perc'] / (df['letter_perc'] + 1e-6)
        df['consonant_consecutive'] = df['stringa'].apply(
            FeatureEngineer.get_max_consecutive_consonants
        )
        
        return df


class StringTokenizer:
    """Tokenize strings for TensorFlow model"""
    
    def __init__(self, tokenizer_path: str = DEFAULT_TOKENIZER_FILE):
        """Initialize tokenizer from saved JSON"""
        self.tokenizer = None
        self.tokenizer_path = tokenizer_path
        self._load_tokenizer()
    
    def _load_tokenizer(self):
        """Load tokenizer from disk"""
        if not os.path.exists(self.tokenizer_path):
            logger.warning(f"Tokenizer not found at {self.tokenizer_path}")
            return
        
        try:
            with open(self.tokenizer_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                tokenizer_json = json.dumps(data)
                self.tokenizer = tokenizer_from_json(tokenizer_json)
            logger.info(f"Tokenizer loaded from {self.tokenizer_path}")
        except Exception as e:
            logger.error(f"Error loading tokenizer: {e}")
    
    def tokenize_strings(self, strings: List[str]) -> np.ndarray:
        """Convert strings to tokenized sequences"""
        if self.tokenizer is None:
            logger.warning("Tokenizer not available")
            return np.array([])
        
        sequences = self.tokenizer.texts_to_sequences(strings)
        padded = pad_sequences(
            sequences, 
            maxlen=MAX_STRING_LENGTH, 
            padding='post', 
            truncating='post'
        )
        return padded


class MLStringScorer:
    """Score strings using TensorFlow CNN model"""
    
    def __init__(
        self, 
        model_path: str = DEFAULT_MODEL_FILE,
        tokenizer_path: str = DEFAULT_TOKENIZER_FILE,
        whitelist_path: str = DEFAULT_WHITELIST_FILE,
        confidence_threshold: float = 0.7
    ):
        """Initialize ML scorer"""
        self.model = None
        self.tokenizer = None
        self.whitelist = set()
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.whitelist_path = whitelist_path
        self.confidence_threshold = confidence_threshold
        self.ml_enabled = False
        
        self._load_resources()
    
    def _load_resources(self):
        """Load model, tokenizer, and whitelist"""
        if not ML_AVAILABLE:
            logger.warning("TensorFlow not available - ML scoring disabled")
            return
        
        # Load model
        if os.path.exists(self.model_path):
            try:
                self.model = load_model(self.model_path)
                logger.info(f"Model loaded from {self.model_path}")
            except Exception as e:
                logger.error(f"Error loading model: {e}")
                return
        else:
            logger.warning(f"Model file not found: {self.model_path}")
        
        # Load tokenizer
        if os.path.exists(self.tokenizer_path):
            try:
                self.tokenizer = StringTokenizer(self.tokenizer_path)
                logger.info(f"Tokenizer loaded")
            except Exception as e:
                logger.error(f"Error loading tokenizer: {e}")
        else:
            logger.warning(f"Tokenizer not found: {self.tokenizer_path}")
        
        # Load whitelist
        if os.path.exists(self.whitelist_path):
            try:
                with open(self.whitelist_path, 'r', encoding='utf-8') as f:
                    self.whitelist = set(line.strip() for line in f)
                logger.info(f"Whitelist loaded with {len(self.whitelist)} entries")
            except Exception as e:
                logger.error(f"Error loading whitelist: {e}")
        else:
            logger.warning(f"Whitelist not found: {self.whitelist_path}")
        
        self.ml_enabled = (self.model is not None and self.tokenizer is not None)
    
    def score_strings(self, strings: List[str], top_n: int = 20) -> List[Tuple[str, float]]:
        """Score strings and return top N with confidence scores"""
        if not self.ml_enabled:
            logger.warning("ML scoring not available, returning empty scores")
            return []
        
        # Filter already-whitelisted strings
        filtered_strings = [s for s in strings if s not in self.whitelist]
        
        if not filtered_strings:
            return []
        
        try:
            # Tokenize
            X = self.tokenizer.tokenize_strings(filtered_strings)
            
            # Score
            predictions = self.model.predict(X, verbose=0)
            
            # Get scores (probability of being malicious)
            scores = [(filtered_strings[i], float(predictions[i][0])) 
                     for i in range(len(filtered_strings))
                     if float(predictions[i][0]) >= self.confidence_threshold]
            
            # Sort by score (descending)
            scores.sort(key=lambda x: x[1], reverse=True)
            
            return scores[:top_n]
        
        except Exception as e:
            logger.error(f"Error scoring strings: {e}")
            return []


# ============================================================================
# ORIGINAL YARGEN FUNCTIONS (Adapted)
# ============================================================================

def get_abs_path(filename: str) -> str:
    """Get absolute path for filename"""
    return os.path.join(os.getcwd(), filename)


def get_files(folder: str, not_recursive: bool = False):
    """Get files from folder"""
    if not_recursive:
        for filename in os.listdir(folder):
            file_path = os.path.join(folder, filename)
            if os.path.isdir(file_path):
                continue
            yield file_path
    else:
        for root, dirs, files in os.walk(folder, topdown=False):
            for name in files:
                file_path = os.path.join(root, name)
                yield file_path


def extract_strings_from_file(file_path: str, min_length: int = MIN_STRING_LENGTH) -> Set[str]:
    """Extract ASCII and Unicode strings from binary file"""
    strings = set()
    try:
        with open(file_path, 'rb') as f:
            content = f.read()
            
            # ASCII strings
            ascii_re = re.compile(rb'[\x20-\x7e]{' + str(min_length).encode() + b',}')
            for match in ascii_re.finditer(content):
                try:
                    strings.add(match.group(0).decode('ascii'))
                except (UnicodeDecodeError, AttributeError):
                    continue
            
            # Unicode strings
            unicode_re = re.compile(rb'(?:[\x20-\x7e]\x00){' + str(min_length).encode() + b',}')
            for match in unicode_re.finditer(content):
                try:
                    strings.add(match.group(0).replace(b'\x00', b'').decode('ascii'))
                except (UnicodeDecodeError, AttributeError):
                    continue
    
    except (IOError, PermissionError) as e:
        logger.error(f"Error reading {file_path}: {e}")
    
    return strings


def parse_sample_dir(
    dir_path: str, 
    not_recursive: bool = False, 
    only_relevant_extensions: bool = False,
    ml_scorer: Optional[MLStringScorer] = None
) -> Dict[str, any]:
    """Parse sample directory and extract strings"""
    
    string_stats = {}
    opcode_stats = {}
    file_info = {}
    
    for file_path in get_files(dir_path, not_recursive):
        try:
            logger.info(f"Processing {file_path}")
            
            extension = os.path.splitext(file_path)[1].lower()
            if only_relevant_extensions and extension not in RELEVANT_EXTENSIONS:
                continue
            
            # Extract strings
            strings = extract_strings_from_file(file_path)
            
            if strings:
                for string in strings:
                    string_stats[string] = string_stats.get(string, 0) + 1
            
            if LIEF_AVAILABLE:
                try:
                    binary = lief.parse(file_path)
                    if binary and binary.sections:
                        file_info[file_path] = {
                            'type': binary.abstract,
                            'format': 'PE' if hasattr(binary, 'dos_header') else 'ELF'
                        }
                except Exception as e:
                    logger.debug(f"Could not parse {file_path} with LIEF: {e}")
        
        except Exception as e:
            logger.error(f"Error processing {file_path}: {e}")
            traceback.print_exc()
    
    return {
        'strings': string_stats,
        'opcodes': opcode_stats,
        'file_info': file_info
    }


def generate_yara_rule(
    rule_name: str,
    strings: List[Tuple[str, float]],
    meta_dict: Optional[Dict] = None,
    use_ml: bool = False
) -> str:
    """Generate YARA rule from strings"""
    
    if meta_dict is None:
        meta_dict = {
            'author': 'yarGen ML',
            'date': datetime.datetime.now().strftime('%Y-%m-%d'),
            'version': __version__
        }
    
    rule = f"rule {rule_name}\n"
    rule += "{\n"
    rule += "    meta:\n"
    
    for key, value in meta_dict.items():
        rule += f'        {key} = "{value}"\n'
    
    if use_ml:
        rule += '        detection_method = "ML-CNN"\n'
        rule += f'        confidence_scores = true\n'
    
    rule += "    strings:\n"
    
    for i, (string, score) in enumerate(strings, 1):
        # Escape special characters
        escaped = string.replace('\\', '\\\\').replace('"', '\\"')
        if use_ml:
            rule += f'        $s{i} = "{escaped}" // confidence: {score:.3f}\n'
        else:
            rule += f'        $s{i} = "{escaped}"\n'
    
    rule += "    condition:\n"
    rule += f"        any of ($s*)\n"
    rule += "}\n"
    
    return rule


# ============================================================================
# MAIN FUNCTIONS
# ============================================================================

def main():
    """Main entry point"""
    
    print_banner()
    
    parser = argparse.ArgumentParser(
        description='YarML - YARA Rule Generator with ML Enhancement',
        epilog='For more info visit: https://github.com/yourusername/yarml'
    )
    
    # Input/Output arguments
    parser.add_argument('-m', '--malware-dir', 
                       help='Directory containing malware samples',
                       dest='malware_dir')
    parser.add_argument('-g', '--goodware-dir',
                       help='Directory containing goodware samples',
                       dest='goodware_dir')
    parser.add_argument('-o', '--output',
                       help='Output file for YARA rules',
                       dest='output_file',
                       default='yargen_rules.yar')
    
    # ML arguments
    parser.add_argument('--ml', '--use-ml',
                       help='Use ML model for string scoring',
                       dest='use_ml',
                       action='store_true',
                       default=False)
    parser.add_argument('--model',
                       help='Path to TensorFlow model',
                       dest='model_path',
                       default=DEFAULT_MODEL_FILE)
    parser.add_argument('--tokenizer',
                       help='Path to tokenizer JSON',
                       dest='tokenizer_path',
                       default=DEFAULT_TOKENIZER_FILE)
    parser.add_argument('--threshold',
                       help='ML confidence threshold (0-1)',
                       dest='threshold',
                       type=float,
                       default=0.7)
    
    # Processing arguments
    parser.add_argument('-r', '--recursive',
                       help='Recursive directory scanning',
                       dest='recursive',
                       action='store_true',
                       default=True)
    parser.add_argument('--no-recursive',
                       help='Non-recursive directory scanning',
                       dest='recursive',
                       action='store_false')
    
    # Filtering arguments
    parser.add_argument('--top-n',
                       help='Number of strings to include in rule',
                       dest='top_n',
                       type=int,
                       default=20)
    parser.add_argument('--min-length',
                       help='Minimum string length',
                       dest='min_length',
                       type=int,
                       default=MIN_STRING_LENGTH)
    
    # Meta arguments
    parser.add_argument('--author',
                       help='Author name for rule',
                       dest='author',
                       default='yarGen ML')
    parser.add_argument('--rule-name',
                       help='Base name for generated rules',
                       dest='rule_name',
                       default='generated_rule')
    
    # Output arguments
    parser.add_argument('-v', '--verbose',
                       help='Verbose output',
                       dest='verbose',
                       action='store_true',
                       default=False)
    parser.add_argument('--version',
                       help='Show version',
                       action='version',
                       version=f'yarGen ML v{__version__}')
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    check_tf_device(verbose=args.verbose)
    
    logger.info(f"yarGen ML v{__version__} started")
    
    # Validate inputs
    if not args.malware_dir:
        logger.error("Malware directory required (-m/--malware-dir)")
        sys.exit(1)
    
    if not os.path.isdir(args.malware_dir):
        logger.error(f"Malware directory not found: {args.malware_dir}")
        sys.exit(1)
    
    # Initialize ML scorer if requested
    ml_scorer = None
    if args.use_ml:
        if not ML_AVAILABLE:
            logger.error("TensorFlow not available. Install with: pip install tensorflow")
            sys.exit(1)
        
        logger.info("Initializing ML String Scorer...")
        ml_scorer = MLStringScorer(
            model_path=args.model_path,
            tokenizer_path=args.tokenizer_path,
            confidence_threshold=args.threshold
        )
        
        if not ml_scorer.ml_enabled:
            logger.error("ML scorer initialization failed")
            sys.exit(1)
    
    # Parse malware directory
    logger.info(f"Parsing malware samples from {args.malware_dir}")
    malware_data = parse_sample_dir(
        args.malware_dir,
        not_recursive=not args.recursive,
        only_relevant_extensions=True,
        ml_scorer=ml_scorer
    )
    
    malware_strings = malware_data['strings']
    logger.info(f"Found {len(malware_strings)} unique strings in malware")
    
    # Parse goodware directory if provided
    goodware_strings = set()
    if args.goodware_dir and os.path.isdir(args.goodware_dir):
        logger.info(f"Parsing goodware samples from {args.goodware_dir}")
        goodware_data = parse_sample_dir(
            args.goodware_dir,
            not_recursive=not args.recursive,
            only_relevant_extensions=True
        )
        goodware_strings = set(goodware_data['strings'].keys())
        logger.info(f"Found {len(goodware_strings)} unique strings in goodware")
    
    # Filter strings
    filtered_strings = list(set(malware_strings.keys()) - goodware_strings)
    logger.info(f"After filtering: {len(filtered_strings)} unique strings")
    
    # Score strings
    if ml_scorer and ml_scorer.ml_enabled:
        logger.info("Scoring strings with ML model...")
        scored_strings = ml_scorer.score_strings(filtered_strings, top_n=args.top_n)
        if not scored_strings:
            logger.warning("ML model returned no scores, using fallback scoring")
            scored_strings = [(s, 0.5) for s in filtered_strings[:args.top_n]]
    else:
        logger.info("Using frequency-based scoring...")
        # Fallback: frequency-based scoring
        frequency_scores = [(s, malware_strings[s]) for s in filtered_strings]
        frequency_scores.sort(key=lambda x: x[1], reverse=True)
        scored_strings = [(s, min(1.0, freq/10.0)) for s, freq in frequency_scores[:args.top_n]]
    
    # Generate YARA rule
    logger.info("Generating YARA rule...")
    meta = {
        'author': args.author,
        'date': datetime.datetime.now().strftime('%Y-%m-%d'),
        'version': __version__,
        'description': 'Auto-generated rule with ML enhancement'
    }
    
    yara_rule = generate_yara_rule(
        args.rule_name,
        scored_strings,
        meta_dict=meta,
        use_ml=(ml_scorer is not None and ml_scorer.ml_enabled)
    )
    
    # Write output
    with open(args.output_file, 'w', encoding='utf-8') as f:
        f.write(yara_rule)
    
    logger.info(f"Rule written to {args.output_file}")
    print("\n" + "="*80)
    print("Generated YARA Rule:")
    print("="*80)
    print(yara_rule)
    print("="*80)
    logger.info("YarML completed successfully")


if __name__ == '__main__':
    main()
