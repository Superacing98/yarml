#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# yarGen - ML Enhanced Edition
# A Rule Generator for YARA Rules with TensorFlow CNN Integration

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
import logging
from collections import Counter
from hashlib import sha256
from typing import List, Dict, Set, Tuple, Optional

# Silence TensorFlow logging initially
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# TensorFlow ML Imports
try:
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import tokenizer_from_json
    ML_AVAILABLE = True

    # Gestione GPU/CPU
    try:
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            tf_device_mode = "GPU"
        else:
            tf.config.set_visible_devices([], 'GPU')
            tf_device_mode = "CPU"
    except Exception:
        tf.config.set_visible_devices([], 'GPU')
        tf_device_mode = "CPU"

except ImportError as e:
    print(f"⚠️  Warning: TensorFlow ML not available. Using legacy mode.")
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

MIN_STRING_LENGTH = 6
MAX_STRING_LENGTH = 128

# ML Model paths
MODEL_DIR = "model"
TOKEN_DIR = "token"
DATASET_DIR = "dataset"
DEFAULT_MODEL_FILE = os.path.join(MODEL_DIR, "yara_scorer_cnn_v2.h5")
DEFAULT_TOKENIZER_FILE = os.path.join(TOKEN_DIR, "tokenizer.json")
DEFAULT_WHITELIST_FILE = os.path.join(DATASET_DIR, "goodware_whitelist.txt")

# ============================================================================
# BANNER FUNCTION
# ============================================================================
def print_banner(verbose: bool = False):
    """Stampa il banner di benvenuto yarML"""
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
    print(f"[yarML] Started at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[yarML] Python {sys.version.split()[0]}")
    print(f"[yarML] ML Available: {ML_AVAILABLE}")
    
    if verbose and ML_AVAILABLE:
        try:
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                print(f"[yarML] 🚀 GPU Detected: {len(gpus)} device(s)")
                for i, gpu in enumerate(gpus):
                    print(f"[yarML]     GPU {i}: {gpu.name}")
            else:
                print("[yarML] 💻 CPU Mode (optimized)")
        except Exception as e:
            print(f"[yarML] 💻 CPU Mode")

# ============================================================================
# ML MODULE - Feature Engineering, Tokenization, Scoring
# ============================================================================

'''class StringTokenizer:
    """Tokenize strings for TensorFlow model"""
    
    def __init__(self, tokenizer_path: str = DEFAULT_TOKENIZER_FILE):
        """Initialize tokenizer from saved JSON"""
        self.tokenizer = None
        self.tokenizer_path = tokenizer_path
        self._load_tokenizer()
    
    def _load_tokenizer(self):
        """Load tokenizer from disk"""
        if not os.path.exists(self.tokenizer_path):
            logger.debug(f"Tokenizer not found at {self.tokenizer_path}")
            return
        
        try:
            with open(self.tokenizer_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                tokenizer_json = json.dumps(data)
                self.tokenizer = tokenizer_from_json(tokenizer_json)
            logger.debug(f"Tokenizer loaded from {self.tokenizer_path}")
        except Exception as e:
            logger.debug(f"Error loading tokenizer: {e}")
    
    def tokenize_strings(self, strings: List[str]) -> np.ndarray:
        """Convert strings to tokenized sequences"""
        if self.tokenizer is None:
            logger.debug("Tokenizer not available")
            return np.array([])
        
        try:
            sequences = self.tokenizer.texts_to_sequences(strings)
            padded = pad_sequences(
                sequences, 
                maxlen=MAX_STRING_LENGTH, 
                padding='post', 
                truncating='post'
            )
            return padded
        except Exception as e:
            logger.debug(f"Error tokenizing: {e}")
            return np.array([])'''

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
            logger.debug(f"Tokenizer not found at {self.tokenizer_path}")
            return
        
        try:
            with open(self.tokenizer_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Il file potrebbe contenere una stringa JSON o direttamente JSON
            # Se è una stringa, parsalo
            if isinstance(content, str) and content.startswith('"'):
                # È una stringa JSON, decodificala
                tokenizer_json_str = json.loads(content)
                tokenizer_json = tokenizer_json_str
            else:
                # È JSON diretto
                tokenizer_json = content
            
            self.tokenizer = tokenizer_from_json(tokenizer_json)
            logger.debug(f"✅ Tokenizer loaded from {self.tokenizer_path}")
        
        except Exception as e:
            logger.warning(f"⚠️  Error loading tokenizer: {e}")
            logger.debug(f"Full error: {type(e).__name__}: {str(e)}")
    
    def tokenize_strings(self, strings: List[str]) -> np.ndarray:
        """Convert strings to tokenized sequences"""
        if self.tokenizer is None:
            logger.debug("Tokenizer not available")
            return np.array([])
        
        try:
            sequences = self.tokenizer.texts_to_sequences(strings)
            padded = pad_sequences(
                sequences, 
                maxlen=MAX_STRING_LENGTH, 
                padding='post', 
                truncating='post'
            )
            return padded
        except Exception as e:
            logger.debug(f"Error tokenizing: {e}")
            return np.array([])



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
            logger.debug("TensorFlow not available - ML scoring disabled")
            return
        
        # Load model
        if os.path.exists(self.model_path):
            try:
                logger.debug(f"Loading model from {self.model_path}")
                self.model = load_model(self.model_path)
                logger.info(f"✅ Model loaded successfully")
            except Exception as e:
                logger.warning(f"⚠️  Error loading model: {e}")
                logger.info("Using fallback frequency-based scoring")
                return
        else:
            logger.debug(f"Model file not found: {self.model_path}")
            logger.info("Using fallback frequency-based scoring")
            return
        
        # Load tokenizer
        if os.path.exists(self.tokenizer_path):
            try:
                self.tokenizer = StringTokenizer(self.tokenizer_path)
                if self.tokenizer.tokenizer is None:
                    raise Exception("Tokenizer failed to load")
                logger.debug(f"Tokenizer loaded")
            except Exception as e:
                logger.warning(f"⚠️  Error loading tokenizer: {e}")
                self.model = None
                return
        else:
            logger.debug(f"Tokenizer not found: {self.tokenizer_path}")
            self.model = None
            return
        
        # Load whitelist
        if os.path.exists(self.whitelist_path):
            try:
                with open(self.whitelist_path, 'r', encoding='utf-8') as f:
                    self.whitelist = set(line.strip() for line in f if line.strip())
                logger.debug(f"Whitelist loaded with {len(self.whitelist)} entries")
            except Exception as e:
                logger.debug(f"Error loading whitelist: {e}")
        
        self.ml_enabled = (self.model is not None and self.tokenizer is not None)
        if self.ml_enabled:
            logger.info(f"✅ ML Scorer initialized (threshold: {self.confidence_threshold})")
    
    def score_strings(self, strings: List[str], top_n: int = 20) -> List[Tuple[str, float]]:
        """Score strings and return top N with confidence scores"""
        if not self.ml_enabled or self.model is None:
            logger.debug("ML scoring not available")
            return []
        
        # Filter already-whitelisted strings
        filtered_strings = [s for s in strings if s not in self.whitelist]
        
        if not filtered_strings:
            return []
        
        try:
            # Tokenize
            X = self.tokenizer.tokenize_strings(filtered_strings)
            
            if X.size == 0:
                return []
            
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
            logger.debug(f"Error scoring strings: {e}")
            return []

# ============================================================================
# STRING EXTRACTION FUNCTIONS
# ============================================================================

def extract_strings_from_file(file_path: str, min_length: int = MIN_STRING_LENGTH) -> Set[str]:
    """Extract ASCII and Unicode strings from binary file - SMART FILTERING"""
    strings = set()
    
    try:
        with open(file_path, 'rb') as f:
            content = f.read()
        
        # ========== ASCII STRINGS ==========
        i = 0
        while i < len(content):
            if 0x20 <= content[i] <= 0x7E:
                start = i
                while i < len(content) and 0x20 <= content[i] <= 0x7E:
                    i += 1
                
                candidate = content[start:i].decode('ascii', errors='ignore')
                
                # SMART FILTERING
                if len(candidate) >= min_length:
                    # Filtro 1: Deve avere ALMENO una lettera o numero significativo
                    has_letter = any(c.isalpha() for c in candidate)
                    has_digit = any(c.isdigit() for c in candidate)
                    
                    # Filtro 2: Non deve essere SOLO simboli speciali
                    spec_count = sum(1 for c in candidate if not c.isalnum())
                    spec_ratio = spec_count / len(candidate)
                    
                    # Filtro 3: Stringhe "buone" hanno pattern riconoscibili
                    # Es: path (contiene /\:), URL (contiene ://), testo (spazi)
                    has_path = any(c in '\\/' for c in candidate)
                    has_colon = ':' in candidate
                    has_space = ' ' in candidate
                    looks_good = has_path or (has_colon and has_letter) or has_space
                    
                    # Accetta se:
                    # - Ha almeno una lettera E non è solo simboli
                    # - O sembra una struttura riconoscibile (path, URL, testo)
                    if (has_letter and spec_ratio < 0.7) or looks_good:
                        strings.add(candidate)
            else:
                i += 1
        
        # ========== UNICODE/WIDE-CHAR STRINGS ==========
        i = 0
        while i < len(content) - 1:
            if 0x20 <= content[i] <= 0x7E and content[i + 1] == 0x00:
                start = i
                while i + 1 < len(content):
                    if 0x20 <= content[i] <= 0x7E and content[i + 1] == 0x00:
                        i += 2
                    else:
                        break
                
                try:
                    candidate = content[start:i].decode('utf-16le', errors='ignore').strip('\x00')
                    if len(candidate) >= min_length:
                        # Stessi filtri
                        has_letter = any(c.isalpha() for c in candidate)
                        spec_count = sum(1 for c in candidate if not c.isalnum())
                        spec_ratio = spec_count / len(candidate)
                        
                        has_path = any(c in '\\/' for c in candidate)
                        has_colon = ':' in candidate
                        has_space = ' ' in candidate
                        looks_good = has_path or (has_colon and has_letter) or has_space
                        
                        if (has_letter and spec_ratio < 0.7) or looks_good:
                            if '\x00' not in candidate:
                                strings.add(candidate)
                except Exception:
                    pass
                
                i += 1
            else:
                i += 1
    
    except (IOError, PermissionError) as e:
        logger.debug(f"Error reading {file_path}: {e}")
    
    return strings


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


def parse_sample_dir(
    dir_path: str, 
    not_recursive: bool = False, 
    only_relevant_extensions: bool = False
) -> Dict[str, any]:
    """Parse sample directory and extract strings"""
    
    string_stats = {}
    
    for file_path in get_files(dir_path, not_recursive):
        try:
            extension = os.path.splitext(file_path)[1].lower()
            if only_relevant_extensions and extension not in RELEVANT_EXTENSIONS:
                continue
            
            logger.info(f"Processing: {os.path.basename(file_path)}")
            
            # Extract strings
            strings = extract_strings_from_file(file_path)
            
            logger.debug(f"  Found {len(strings)} strings")
            
            if strings:
                for string in strings:
                    # Filtra stringhe troppo corte
                    if len(string) < MIN_STRING_LENGTH:
                        continue
                    
                    string_stats[string] = string_stats.get(string, 0) + 1
        
        except Exception as e:
            logger.debug(f"Error processing {file_path}: {e}")
    
    logger.debug(f"Total unique strings after processing: {len(string_stats)}")
    return {'strings': string_stats}

# ============================================================================
# YARA RULE GENERATION
# ============================================================================

def generate_yara_rule(
    rule_name: str,
    strings: List[Tuple[str, float]],
    meta_dict: Optional[Dict] = None,
    use_ml: bool = False,
    sample_hash: str = "",
    sample_size: int = 0
) -> str:
    """Generate YARA rule from strings"""
    
    if meta_dict is None:
        meta_dict = {
            'author': 'yarGen ML',
            'date': datetime.datetime.now().strftime('%Y-%m-%d'),
            'hash1': sample_hash
        }
    
    rule = f"rule {rule_name}\n"
    rule += "{\n"
    rule += "    meta:\n"
    
    for key, value in meta_dict.items():
        escaped_value = str(value).replace('"', '\\"')
        rule += f'        {key} = "{escaped_value}"\n'
    
    if use_ml:
        rule += '        detection_method = "ML-CNN"\n'
        rule += f'        ml_model = "TensorFlow CNN v0.26.0"\n'
    
    rule += "    strings:\n"
    
    for i, (string, score) in enumerate(strings, 1):
        # Escape special characters properly for YARA
        escaped = string.replace('\\', '\\\\').replace('"', '\\"')
        
        if use_ml and score > 0:
            rule += f'        $s{i} = "{escaped}" // confidence: {score:.3f}\n'
        else:
            rule += f'        $s{i} = "{escaped}" fullword ascii\n'
    
    rule += "    condition:\n"
    if sample_size > 0:
        # Filesize condition (in KB come yarGen)
        max_size_kb = sample_size // 1024
        rule += f"        uint16(0) == 0x5a4d and filesize < {max_size_kb + 1000}KB and\n"
    rule += f"        1 of ($s*)\n"
    rule += "}\n"
    
    return rule

# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='yarGen - YARA Rule Generator with ML Enhancement',
        epilog='For more info visit: https://github.com/yourusername/yarml'
    )
    
    # Input/Output arguments
    parser.add_argument('-m', '--malware-dir', 
                       help='Directory containing malware samples',
                       dest='malware_dir',
                       required=True)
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
    
    # ================== TENSORFLOW LOGGING CONTROL ==================
    if not args.verbose:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        if ML_AVAILABLE:
            tf.get_logger().setLevel('ERROR')
            logging.getLogger('tensorflow').setLevel(logging.ERROR)
            logging.getLogger('tensorflow.keras').setLevel(logging.ERROR)
    else:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'
    # ================================================================
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    print_banner(verbose=args.verbose)
    
    # Validate inputs
    if not os.path.isdir(args.malware_dir):
        logger.error(f"Malware directory not found: {args.malware_dir}")
        sys.exit(1)
    
    logger.info(f"yarGen ML v{__version__} started")
    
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
    
    # Parse malware directory
    logger.info(f"Parsing malware samples from {args.malware_dir}")
    logger.info(f"Min length: {args.min_length}")  # ⭐ DEBUG
    malware_data = parse_sample_dir(
        args.malware_dir,
        not_recursive=not args.recursive,
        only_relevant_extensions=True
    )
    
    malware_strings = malware_data['strings']
    logger.info(f"Found {len(malware_strings)} unique strings in malware")

    # ⭐ DEBUG: Mostra i primi 10
    if args.verbose:
        sorted_strings = sorted(malware_strings.keys(), key=lambda x: len(x), reverse=True)
        print("\n[DEBUG] Top 10 extracted strings:")
        for i, s in enumerate(sorted_strings[:10], 1):
            freq = malware_strings[s]
            print(f"  {i}. ({len(s):3d} chars, freq={freq}) {repr(s[:80])}")
        print()
    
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
    
    filtered_strings = [
        s for s in filtered_strings 
        if len(s) >= MIN_STRING_LENGTH and len(s) <= 256
    ]
    logger.info(f"After length filtering: {len(filtered_strings)} valid strings")
    
    # Score strings
    if ml_scorer and ml_scorer.ml_enabled:
        logger.info("Scoring strings with ML model...")
        scored_strings = ml_scorer.score_strings(filtered_strings, top_n=args.top_n)
        if not scored_strings:
            logger.warning("⚠️  ML model returned no scores, using length-based fallback")
            # Fallback: ordina per lunghezza (stringhe lunghe = più significative)
            scored_strings = [(s, 0.5) for s in sorted(filtered_strings, key=len, reverse=True)[:args.top_n]]
    else:
        logger.info("Using length-based scoring (no ML model available)...")
        # Se niente frequenza, usa lunghezza (stringhe lunghe tendono ad essere più significative)
        scored_strings = [(s, 0.5) for s in sorted(filtered_strings, key=len, reverse=True)[:args.top_n]]
        logger.info(f"Selected {len(scored_strings)} strings by length")
    
    logger.info(f"Selected {len(scored_strings)} strings for rule")

    sample_paths = []
    for file_path in get_files(args.malware_dir, not_recursive=not args.recursive):
        sample_paths.append(file_path)

    if sample_paths:
        avg_size = sum(os.path.getsize(p) for p in sample_paths) // len(sample_paths)
        sample_hash = sha256(open(sample_paths[0], 'rb').read()).hexdigest()
    else:
        avg_size = 0
        sample_hash = ""

    logger.info(f"Sample hash: {sample_hash[:16]}...")
    logger.info(f"Average sample size: {avg_size//1024}KB")
    
    # Generate YARA rule
    logger.info("Generating YARA rule...")
    meta = {
        'author': args.author,
        'date': datetime.datetime.now().strftime('%Y-%m-%d'),
        'description': 'Auto-generated rule with ML enhancement' if args.use_ml else 'Auto-generated rule',
        'hash1': sample_hash
    }
    
    yara_rule = generate_yara_rule(
        args.rule_name,
        scored_strings,
        meta_dict=meta,
        use_ml=(ml_scorer is not None and ml_scorer.ml_enabled),
        sample_hash=sample_hash,
        sample_size=avg_size
    )
    
    # Write output
    with open(args.output_file, 'w', encoding='utf-8') as f:
        f.write(yara_rule)
    
    logger.info(f"✅ Rule written to {args.output_file}")
    print("\n" + "="*80)
    print("Generated YARA Rule:")
    print("="*80)
    print(yara_rule)
    print("="*80)


if __name__ == '__main__':
    main()
