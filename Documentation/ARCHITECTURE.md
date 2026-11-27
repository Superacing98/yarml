# Architecture Documentation

## System Overview

```
┌──────────────────────────────────────────────────────────────┐
│                    yarML System Architecture                 │
└──────────────────────────────────────────────────────────────┘

                    INPUT LAYER
                        ↓
            ┌───────────────────────┐
            │  Binary Sample Files  │
            │  (PE, ELF, Mach-O)   │
            └───────────────────────┘
                        ↓
        ┌────────────────────────────────────┐
        │  STRING EXTRACTION MODULE          │
        │  ├─ ASCII String Extraction        │
        │  ├─ Unicode String Extraction      │
        │  ├─ Opcode Extraction              │
        │  └─ Export Table Parsing           │
        └────────────────────────────────────┘
                        ↓
        ┌────────────────────────────────────┐
        │  FEATURE ENGINEERING MODULE        │
        │  ├─ Entropy Calculation            │
        │  ├─ Character Statistics           │
        │  ├─ Pattern Detection              │
        │  ├─ Suspicious API Detection       │
        │  └─ Structural Analysis            │
        └────────────────────────────────────┘
                        ↓
        ┌────────────────────────────────────┐
        │  TOKENIZATION MODULE               │
        │  ├─ Character-level Encoding       │
        │  ├─ Sequence Generation            │
        │  ├─ Padding/Truncation             │
        │  └─ Vocabulary Management          │
        └────────────────────────────────────┘
                        ↓
        ┌────────────────────────────────────┐
        │  TensorFlow CNN MODEL              │
        │  ├─ Input: (batch, 128, vocab)    │
        │  ├─ Embedding: 128-dim vectors    │
        │  ├─ Conv1D: 256 filters, k=5      │
        │  ├─ MaxPooling: Global reduction  │
        │  ├─ Dense: 256→128→1 units        │
        │  └─ Output: Confidence [0, 1]     │
        └────────────────────────────────────┘
                        ↓
        ┌────────────────────────────────────┐
        │  SCORING & FILTERING               │
        │  ├─ Confidence Thresholding        │
        │  ├─ Top-N Selection                │
        │  ├─ Deduplication                  │
        │  └─ Whitelist Filtering            │
        └────────────────────────────────────┘
                        ↓
        ┌────────────────────────────────────┐
        │  YARA RULE GENERATION              │
        │  ├─ Metadata Creation              │
        │  ├─ String Organization            │
        │  ├─ Condition Building             │
        │  └─ Rule Validation                │
        └────────────────────────────────────┘
                        ↓
                    OUTPUT LAYER
                        ↓
            ┌───────────────────────┐
            │  Generated YARA Rules  │
            │  (*.yar files)        │
            └───────────────────────┘
```

## Module Architecture

### 1. String Extraction (`extract_strings_from_file()`)

**Purpose**: Extract ASCII and Unicode strings from binary files

**Process**:
```
Binary File → Regex Matching → Encoding Conversion → String Set
```

**Details**:
- **ASCII Pattern**: `[\x20-\x7e]{6,}` (printable ASCII, min 6 chars)
- **Unicode Pattern**: `(?:[\x20-\x7e]\x00){6,}` (UTF-16LE, min 6 chars)
- **Deduplication**: Automatic via Python set

**Complexity**: O(n) where n = file size

### 2. Feature Engineering

**Purpose**: Extract 15+ statistical and behavioral features per string

**Features**:
```
Statistical Features:
├─ length: String length
├─ entropy: Shannon entropy [0, 8]
├─ number_perc: Percentage of digits [0, 1]
├─ letter_perc: Percentage of letters [0, 1]
├─ symbol_perc: Percentage of symbols [0, 1]
└─ consonant_consecutive: Longest consonant sequence

Pattern Features:
├─ is_path_windows: Windows path detection
├─ is_url: URL pattern detection
├─ is_hex: Hexadecimal string detection
├─ has_susp_api: Suspicious API names
├─ has_cmd_cmd: Command execution patterns
└─ has_reg_key: Registry key patterns

Structural Features:
├─ dot_count: Number of dots
└─ ratio_digit_alpha: Digit to letter ratio
```

**Implementation**:
```python
# Example: Entropy Calculation
entropy = -sum(p/n * log2(p/n) for p in Counter(s).values())
```

### 3. Tokenization

**Purpose**: Convert character sequences to numerical representations

**Process**:
```
String → Character Splitting → Token Mapping → Padding
"malware" → ['m','a','l','w','a','r','e'] → [45,12,23,78,12,56,34] → [45,12,23,78,12,56,34,0,0,...]
```

**Parameters**:
- **Char Level**: Yes (character-level, not word-level)
- **Vocab Size**: Dynamic (all unique characters)
- **Max Length**: 128 characters
- **Padding**: Post-padding with zeros

**Tokenizer File Format** (JSON):
```json
{
  "class_name": "Tokenizer",
  "config": {
    "num_words": null,
    "filters": "!\"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n",
    "lower": false,
    "split": " ",
    "char_level": true,
    "word_index": {
      "m": 1,
      "a": 2,
      // ... all characters
    }
  }
}
```

### 4. CNN Model Architecture

**Type**: Character-level Convolutional Neural Network

**Architecture Details**:
```
Input Layer
├─ Shape: (batch_size, 128) - sequence of token IDs
│
├─ Embedding Layer
│  ├─ Input Dim: vocab_size (unique characters)
│  ├─ Output Dim: 128 (character embedding dimension)
│  └─ Output Shape: (batch_size, 128, 128)
│
├─ Conv1D Layer
│  ├─ Filters: 256
│  ├─ Kernel Size: 5
│  ├─ Activation: ReLU
│  ├─ Output Shape: (batch_size, 124, 256)
│  └─ Feature Maps: 256 different patterns
│
├─ GlobalMaxPooling1D
│  ├─ Operation: max(sequence_dimension)
│  └─ Output Shape: (batch_size, 256)
│
├─ Dropout Layer
│  ├─ Rate: 0.3 (disable 30% of neurons)
│  └─ Purpose: Regularization / prevent overfitting
│
├─ Dense Layer 1
│  ├─ Units: 256
│  ├─ Activation: ReLU
│  └─ Output Shape: (batch_size, 256)
│
├─ Dense Layer 2
│  ├─ Units: 128
│  ├─ Activation: ReLU
│  └─ Output Shape: (batch_size, 128)
│
├─ Dense Output Layer
│  ├─ Units: 1
│  ├─ Activation: Sigmoid (binary classification)
│  └─ Output: Probability of being malicious [0, 1]

Output
└─ Binary Score: Confidence level
```

**Training Configuration**:
```python
Model Compilation:
├─ Loss: Binary Crossentropy
├─ Optimizer: Adam (learning_rate=0.001)
├─ Metrics: [Precision, Recall, AUC]
│
Training Parameters:
├─ Batch Size: 2048 (optimized for 16GB VRAM)
├─ Epochs: 5-15
├─ Validation Split: 0.2
├─ Early Stopping: Yes (patience=3)
└─ Mixed Precision: FP16 for speed
```

### 5. Scoring Pipeline

**Purpose**: Score strings and rank by maliciousness confidence

**Process**:
```
Filtered Strings → Tokenization → Batch Processing → Scoring → Thresholding → Sorting
```

**Algorithm**:
```python
1. Load trained model & tokenizer
2. For each batch of strings:
   a. Tokenize using saved tokenizer
   b. Pad to MAX_STRING_LENGTH
   c. Run through CNN model
   d. Get confidence scores [0, 1]
3. Filter by confidence_threshold
4. Sort by confidence (descending)
5. Return top_n results
```

**Confidence Score Interpretation**:
```
Score   Interpretation
-----   ---------------
0.90+   Very Suspicious (Malware)
0.70+   Suspicious
0.50    Neutral
0.30-   Likely Benign
0.10-   Definitely Benign
```

### 6. YARA Rule Generation

**Format**:
```yara
rule <name>
{
    meta:
        author = "..."
        date = "..."
        description = "..."
    
    strings:
        $s1 = "string1" // confidence: 0.95
        $s2 = "string2" // confidence: 0.87
        ...
    
    condition:
        any of ($s*)
}
```

## Data Flow Diagram

```
┌─────────────────────────────────────┐
│  Step 1: Sample Preparation         │
├─────────────────────────────────────┤
│ Input: Malware/Goodware binaries    │
│ Output: File paths grouped by type  │
└──────────────────┬──────────────────┘
                   ↓
┌─────────────────────────────────────┐
│  Step 2: String Extraction          │
├─────────────────────────────────────┤
│ Process: Regex-based extraction     │
│ Output: Set<String> per sample      │
│ Stats: ~1-5K strings per binary     │
└──────────────────┬──────────────────┘
                   ↓
┌─────────────────────────────────────┐
│  Step 3: Goodware Filtering         │
├─────────────────────────────────────┤
│ Process: Set difference operation   │
│ Output: Malware-only strings        │
│ Reduction: ~40-60% of strings       │
└──────────────────┬──────────────────┘
                   ↓
┌─────────────────────────────────────┐
│  Step 4: Feature Extraction         │
├─────────────────────────────────────┤
│ Process: Vectorize features         │
│ Output: DataFrame [n_strings, 15]   │
│ Computation: ~0.1ms per string      │
└──────────────────┬──────────────────┘
                   ↓
┌─────────────────────────────────────┐
│  Step 5: Tokenization               │
├─────────────────────────────────────┤
│ Process: Char→Token mapping         │
│ Output: Padded sequences [n, 128]   │
│ Storage: NumPy arrays (.npy)        │
└──────────────────┬──────────────────┘
                   ↓
┌─────────────────────────────────────┐
│  Step 6: ML Inference               │
├─────────────────────────────────────┤
│ Process: Forward pass through CNN    │
│ Output: Scores in [0, 1]            │
│ Speed: ~10K strings/sec on GPU      │
└──────────────────┬──────────────────┘
                   ↓
┌─────────────────────────────────────┐
│  Step 7: Ranking & Filtering        │
├─────────────────────────────────────┤
│ Process: Sort by confidence         │
│ Output: Top-N strings with scores   │
│ Result: Usually 20-30 strings       │
└──────────────────┬──────────────────┘
                   ↓
┌─────────────────────────────────────┐
│  Step 8: YARA Generation            │
├─────────────────────────────────────┤
│ Process: Template-based rendering   │
│ Output: Valid YARA rule file        │
│ Validation: Basic syntax check      │
└──────────────────┬──────────────────┘
                   ↓
              ✓ Complete
```

## Performance Characteristics

### Time Complexity
```
String Extraction:     O(n)    where n = binary file size
Feature Engineering:   O(m)    where m = number of strings
Tokenization:          O(m*l)  where l = max sequence length
ML Inference:          O(m)    with batch processing
YARA Generation:       O(k)    where k = top_n strings
─────────────────────────────────────
Total:                 O(n + m*l) → O(n) for typical use
```

### Space Complexity
```
Strings Set:           O(m)
Feature Matrix:        O(m*15)
Tokenized Data:        O(m*128)
Model Weights:         ~5-10 MB
Tokenizer:             ~1 KB
─────────────────────────────────────
Total:                 O(m) where m = number of strings
```

### Scalability
```
1 Binary Sample (1-5K strings):
├─ Extraction:  <100ms
├─ Features:    100-500ms
├─ Tokenize:    <100ms
├─ Score:       100-500ms (GPU) / 1-2s (CPU)
└─ Total:       ~1-3 seconds

100 Samples (100K-500K strings):
├─ Extraction:  5-10 seconds
├─ Features:    30-120 seconds
├─ Tokenize:    5-10 seconds
├─ Score:       10-50 seconds (GPU) / 1-5 minutes (CPU)
└─ Total:       ~1-10 minutes
```

## Error Handling & Fallbacks

```
Exception Handling Hierarchy:
│
├─ Model Loading Error
│  └─ Fallback: Legacy frequency-based scoring
│
├─ Tokenizer Missing
│  └─ Fallback: No tokenization, skip ML
│
├─ VRAM Out of Memory
│  └─ Fallback: Batch-process with smaller chunks
│
├─ Invalid Sample Format
│  └─ Fallback: Skip sample, continue with others
│
└─ Malformed Rule Output
   └─ Fallback: Manual rule template
```

## Security Considerations

### Input Validation
- File existence checks
- Directory permissions verification
- Binary format validation (LIEF)
- String length bounds

### Output Safety
- String escaping in YARA rules
- Regex special character handling
- SQL injection prevention (if applicable)
- XSS prevention (if web interface)

### Model Security
- Adversarial robustness testing
- Input perturbation handling
- Confidence score calibration
- Uncertainty quantification

## Future Architecture Improvements

1. **Distributed Processing**
   - Spark/Dask for multi-node scaling
   - Load balancing for parallel inference

2. **Advanced ML Models**
   - LSTM for sequential patterns
   - Transformers for contextual understanding
   - Ensemble methods for confidence

3. **Real-time Monitoring**
   - Streaming data processing
   - Online learning capabilities
   - Concept drift detection

4. **Explainability**
   - SHAP values for feature importance
   - Attention mechanisms
   - Rule confidence reasoning

---

**Architecture Version**: 1.0  
**Last Updated**: January 2024  
**Maintained by**: ML Enhancement Team
