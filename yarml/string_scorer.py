"""ML string scorer used by yarGen (--ml).

A scorer is described by a JSON "bundle" file that ties a model to the exact
tokenizer and preprocessing it was trained with, so the two can no longer be
mismatched at inference time. Example (model/string_scorer_cnn_v2_16GB.json):

    {
      "name": "char-cnn-v2-16GB",
      "model": "yara_scorer_cnn_v2_16GB.h5",
      "tokenizer": "../token/tokenizer.json",
      "char_level": true,
      "max_len": 128,
      "padding": "post",
      "truncating": "post"
    }

Paths are resolved relative to the bundle file.
"""

import json
import os
from typing import Dict, Iterable, List


class StringScorerError(Exception):
    """Raised when a scorer bundle cannot be loaded or is inconsistent."""


class StringScorer:
    def __init__(self, bundle_path: str, batch_size: int = 1024):
        self.bundle_path = os.path.abspath(bundle_path)
        self.batch_size = batch_size
        self._cache: Dict[str, float] = {}

        if not os.path.isfile(self.bundle_path):
            raise StringScorerError("bundle file not found: %s" % self.bundle_path)
        with open(self.bundle_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        for key in ("model", "tokenizer", "max_len"):
            if key not in self.meta:
                raise StringScorerError("bundle is missing the '%s' key" % key)

        self.name = self.meta.get("name", os.path.basename(self.bundle_path))
        self.max_len = int(self.meta["max_len"])
        self.padding = self.meta.get("padding", "post")
        self.truncating = self.meta.get("truncating", "post")

        base = os.path.dirname(self.bundle_path)
        model_path = os.path.normpath(os.path.join(base, self.meta["model"]))
        tokenizer_path = os.path.normpath(os.path.join(base, self.meta["tokenizer"]))

        self._load(model_path, tokenizer_path)

    # ------------------------------------------------------------------ load
    def _load(self, model_path: str, tokenizer_path: str):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        try:
            import tensorflow as tf
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            from tensorflow.keras.preprocessing.text import tokenizer_from_json
        except ImportError as e:
            raise StringScorerError("TensorFlow is not installed (%s)" % e)
        tf.get_logger().setLevel("ERROR")
        self._pad_sequences = pad_sequences

        if not os.path.isfile(model_path):
            raise StringScorerError("model not found: %s" % model_path)
        if not os.path.isfile(tokenizer_path):
            raise StringScorerError("tokenizer not found: %s" % tokenizer_path)

        # Tokenizer: the file may hold the JSON object or a JSON-encoded string
        # of it (tokenizer.to_json() written with json.dump).
        with open(tokenizer_path, "r", encoding="utf-8") as f:
            raw = f.read()
        data = json.loads(raw)
        if isinstance(data, str):
            data = json.loads(data)
        self.tokenizer = tokenizer_from_json(json.dumps(data))

        self.model = tf.keras.models.load_model(model_path, compile=False)
        self._validate()

    def _validate(self):
        expected_char = self.meta.get("char_level")
        if expected_char is not None and bool(self.tokenizer.char_level) != bool(expected_char):
            raise StringScorerError(
                "tokenizer char_level=%s but bundle expects %s: wrong tokenizer for this model"
                % (self.tokenizer.char_level, expected_char))

        input_shape = self.model.input_shape
        if isinstance(input_shape, list):
            raise StringScorerError("models with multiple inputs are not supported")
        if input_shape[-1] is not None and int(input_shape[-1]) != self.max_len:
            raise StringScorerError(
                "model expects sequences of length %s but bundle max_len is %s"
                % (input_shape[-1], self.max_len))

        output_shape = self.model.output_shape
        if output_shape[-1] != 1:
            raise StringScorerError("model must have a single sigmoid output, got %s" % (output_shape,))

        # Every token id the tokenizer can produce must fit in the embedding.
        embeddings = [l for l in self.model.layers if l.__class__.__name__ == "Embedding"]
        if embeddings:
            max_index = max(self.tokenizer.word_index.values()) if self.tokenizer.word_index else 0
            if self.tokenizer.num_words:
                max_index = min(max_index, self.tokenizer.num_words - 1)
            if max_index >= embeddings[0].input_dim:
                raise StringScorerError(
                    "tokenizer produces ids up to %d but the model embedding has only %d entries: "
                    "wrong tokenizer for this model" % (max_index, embeddings[0].input_dim))

    # --------------------------------------------------------------- predict
    def predict(self, strings: Iterable[str]) -> List[float]:
        """Return P(string is a good malware indicator) for each string, in order."""
        strings = list(strings)
        missing = [s for s in dict.fromkeys(strings) if s not in self._cache]
        if missing:
            seqs = self.tokenizer.texts_to_sequences(missing)
            X = self._pad_sequences(seqs, maxlen=self.max_len,
                                    padding=self.padding, truncating=self.truncating)
            probs = self.model.predict(X, batch_size=self.batch_size, verbose=0).reshape(-1)
            for s, p in zip(missing, probs):
                self._cache[s] = float(p)
        return [self._cache[s] for s in strings]

    def describe(self) -> str:
        return "%s (max_len=%d, char_level=%s)" % (self.name, self.max_len, self.tokenizer.char_level)
