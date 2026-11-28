"""TensorFlow-free inference for the yarML string scorers.

Keras .h5 files saved by Keras 2 (e.g. with a mixed_float16 policy) do not load
in Keras 3 (TF >= 2.16), and TF wheels are not available for every Python. The
scorers are small Sequential models, so they are re-implemented here with
NumPy and read straight from the .h5 file with h5py (files saved by Keras 2 and
by Keras 3 with model.save("x.h5") both work):

    Embedding, Conv1D, GlobalMaxPooling1D, GlobalAveragePooling1D, MaxPooling1D,
    Flatten, Dropout / SpatialDropout1D (identity at inference), Dense, Activation

The Keras Tokenizer (texts_to_sequences) and pad_sequences are re-implemented
as well. A model with any other layer raises UnsupportedModel and the caller can
fall back to TensorFlow.
"""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import List, Sequence

import numpy as np


class UnsupportedModel(Exception):
    pass


# ----------------------------------------------------------------- tokenizer
class CharTokenizer:
    """Subset of keras.preprocessing.text.Tokenizer used at inference time."""

    def __init__(self, data: dict):
        cfg = data.get("config", data)
        word_index = cfg.get("word_index", {})
        if isinstance(word_index, str):
            word_index = json.loads(word_index)
        self.word_index = {k: int(v) for k, v in word_index.items()}
        self.char_level = bool(cfg.get("char_level", False))
        self.lower = bool(cfg.get("lower", True))
        self.num_words = cfg.get("num_words")
        self.oov_token = cfg.get("oov_token")
        self.filters = cfg.get("filters", "")
        self.split = cfg.get("split", " ")
        self._oov_index = self.word_index.get(self.oov_token) if self.oov_token is not None else None

    def _tokens(self, text: str):
        if self.char_level:
            return text.lower() if self.lower else text
        if self.lower:
            text = text.lower()
        text = text.translate(str.maketrans({c: self.split for c in self.filters}))
        return [t for t in text.split(self.split) if t]

    def texts_to_sequences(self, texts: Sequence[str]) -> List[List[int]]:
        out = []
        for text in texts:
            seq = []
            for token in self._tokens(text):
                i = self.word_index.get(token)
                if i is not None:
                    if self.num_words and i >= self.num_words:
                        if self._oov_index is not None:
                            seq.append(self._oov_index)
                    else:
                        seq.append(i)
                elif self._oov_index is not None:
                    seq.append(self._oov_index)
            out.append(seq)
        return out


def pad_sequences(seqs, maxlen, padding="post", truncating="post", value=0):
    X = np.full((len(seqs), maxlen), value, dtype=np.int64)
    for row, seq in enumerate(seqs):
        if not seq:
            continue
        seq = seq[:maxlen] if truncating == "post" else seq[-maxlen:]
        if padding == "post":
            X[row, :len(seq)] = seq
        else:
            X[row, maxlen - len(seq):] = seq
    return X


# --------------------------------------------------------------------- model
def _activation(name):
    if name in (None, "linear"):
        return lambda x: x
    if name == "relu":
        return lambda x: np.maximum(x, 0.0)
    if name == "sigmoid":
        return lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if name == "tanh":
        return np.tanh
    if name == "softmax":
        def softmax(x):
            e = np.exp(x - x.max(axis=-1, keepdims=True))
            return e / e.sum(axis=-1, keepdims=True)
        return softmax
    raise UnsupportedModel("activation '%s' is not supported" % name)


def _first(v):
    return v[0] if isinstance(v, (list, tuple)) else v


class NumpySequential:
    """Forward pass of a Keras Sequential model stored in a Keras 2 .h5 file."""

    SUPPORTED = {"InputLayer", "Embedding", "Conv1D", "GlobalMaxPooling1D", "GlobalAveragePooling1D",
                 "MaxPooling1D", "Flatten", "Dropout", "SpatialDropout1D", "Dense", "Activation"}

    def __init__(self, h5_path: str):
        try:
            import h5py
        except ImportError as e:
            raise UnsupportedModel("h5py is not installed (%s)" % e)
        with h5py.File(h5_path, "r") as f:
            if "model_config" not in f.attrs:
                raise UnsupportedModel("no model_config in %s (weights-only file?)" % h5_path)
            raw = f.attrs["model_config"]
            config = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
            if config.get("class_name") != "Sequential":
                raise UnsupportedModel("only Sequential models are supported, got %s" % config.get("class_name"))
            layers = config["config"]["layers"] if isinstance(config["config"], dict) else config["config"]
            group = f["model_weights"] if "model_weights" in f else f
            self.layers = []
            for layer in layers:
                kind, cfg = layer["class_name"], layer["config"]
                if kind not in self.SUPPORTED:
                    raise UnsupportedModel("layer '%s' is not supported" % kind)
                self.layers.append((kind, cfg, self._weights(group, cfg.get("name"), kind)))
        self._tables_lock = threading.Lock()
        self._check()

    @staticmethod
    def _weights(group, name, kind):
        if kind in ("InputLayer", "Flatten", "Dropout", "SpatialDropout1D", "Activation",
                    "GlobalMaxPooling1D", "GlobalAveragePooling1D", "MaxPooling1D"):
            return []
        if name not in group:
            raise UnsupportedModel("weights for layer '%s' not found" % name)
        g = group[name]
        names = [n.decode() if isinstance(n, bytes) else n for n in g.attrs.get("weight_names", [])]
        return [np.asarray(g[n], dtype=np.float32) for n in names]

    def _check(self):
        """Derive input length, embedding size and output size from the config."""
        self.input_len = None
        self.embedding_dim = None
        for kind, cfg, w in self.layers:
            shape = cfg.get("batch_input_shape") or cfg.get("batch_shape")
            if shape and self.input_len is None:
                self.input_len = shape[-1]
            if kind == "Embedding" and self.embedding_dim is None:
                if cfg.get("mask_zero"):
                    raise UnsupportedModel("Embedding(mask_zero=True) is not supported")
                self.embedding_dim = int(cfg["input_dim"])
                if self.input_len is None:
                    self.input_len = cfg.get("input_length")
        last = [l for l in self.layers if l[0] == "Dense"]
        if not last:
            raise UnsupportedModel("model has no Dense output layer")
        self.output_units = int(last[-1][1]["units"])
        if self.layers[-1][0] not in ("Dense", "Activation"):
            raise UnsupportedModel("model must end with a Dense/Activation layer")

    # The fused convolution is memory bound: blocks of 8 strings keep the (8, len, filters)
    # buffer in the CPU cache (measured ~10x faster than blocks of 1024), and a few threads
    # help because NumPy releases the GIL while gathering and adding.
    MICRO_BATCH = 8
    THREADS = 4

    def predict(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0, self.output_units), np.float32)
        step = self.MICRO_BATCH if getattr(self, "fuse", True) else batch_size
        n = len(X)
        # Pad to a multiple of the block size: BLAS may round differently for a shorter
        # last block, and a string's score must not depend on which strings share its
        # block (otherwise ties between equal scores can flip from run to run).
        if n % step:
            X = np.concatenate([X, np.zeros((step - n % step, X.shape[1]), dtype=X.dtype)])
        chunks = [X[i:i + step] for i in range(0, len(X), step)]
        threads = min(self.THREADS, os.cpu_count() or 1)
        if threads > 1 and len(chunks) > 1:
            if getattr(self, "_pool", None) is None:
                self._pool = ThreadPoolExecutor(max_workers=threads)
            out = list(self._pool.map(self._forward, chunks))
        else:
            out = [self._forward(c) for c in chunks]
        return np.concatenate(out, axis=0)[:n]

    # Embedding followed by Conv1D: conv(E[x])[t] = sum_j E[x[t*s + j*d]] @ W[j]. With a
    # small vocabulary the products E @ W[j] are computed once (vocab x filters) and the
    # convolution becomes a sum of table look-ups: same result, a fraction of the work.
    def _fused_tables(self, emb_w, cfg, w):
        key = id(w[0])
        with self._tables_lock:
            return self._fused_tables_locked(key, emb_w, w)

    def _fused_tables_locked(self, key, emb_w, w):
        tables = getattr(self, "_tables", {})
        if key not in tables:
            kernel = w[0]                                   # (k, dim, filters)
            vocab = emb_w.shape[0]
            if vocab * kernel.shape[0] > 4_000_000:        # too big to be worth it
                tables[key] = None
            else:
                t = np.einsum("vd,kdf->kvf", emb_w, kernel).astype(np.float32)
                # an extra all-zero row: zero padding of the *embedded* sequence
                tables[key] = np.concatenate([t, np.zeros((t.shape[0], 1, t.shape[2]), np.float32)], axis=1)
            self._tables = tables
        return tables[key]

    def _fused_conv(self, ids, cfg, w, tables):
        k = tables.shape[0]
        pad_id = tables.shape[1] - 1
        stride = int(_first(cfg.get("strides", 1)))
        dil = int(_first(cfg.get("dilation_rate", 1)))
        padding = cfg.get("padding", "valid")
        span = (k - 1) * dil + 1
        if padding == "same":
            total = max((int(np.ceil(ids.shape[1] / stride)) - 1) * stride + span - ids.shape[1], 0)
            ids = np.pad(ids, ((0, 0), (total // 2, total - total // 2)), constant_values=pad_id)
        elif padding == "causal":
            ids = np.pad(ids, ((0, 0), (span - 1, 0)), constant_values=pad_id)
        elif padding != "valid":
            raise UnsupportedModel("Conv1D padding '%s' is not supported" % padding)
        n = (ids.shape[1] - span) // stride + 1
        out = np.zeros((ids.shape[0], n, tables.shape[2]), dtype=np.float32)
        for j in range(k):
            start = j * dil
            out += tables[j][ids[:, start:start + (n - 1) * stride + 1:stride]]
        if cfg.get("use_bias", True):
            out += w[1]
        return _activation(cfg.get("activation"))(out)

    def _forward(self, x):
        layers = self.layers
        i = 0
        while i < len(layers):
            kind, cfg, w = layers[i]
            if kind == "Embedding" and i + 1 < len(layers) and layers[i + 1][0] == "Conv1D" \
                    and getattr(self, "fuse", True):
                ccfg, cw = layers[i + 1][1], layers[i + 1][2]
                if ccfg.get("data_format", "channels_last") == "channels_last" and int(ccfg.get("groups", 1)) == 1:
                    tables = self._fused_tables(w[0], ccfg, cw)
                    if tables is not None:
                        x = self._fused_conv(x, ccfg, cw, tables)
                        i += 2
                        continue
            x = self._layer(kind, cfg, w, x)
            i += 1
        return x.astype(np.float32)

    def _layer(self, kind, cfg, w, x):
        if kind == "Embedding":
            x = w[0][x]
        elif kind == "Conv1D":
            x = self._conv1d(x, cfg, w)
        elif kind == "GlobalMaxPooling1D":
            x = x.max(axis=1)
        elif kind == "GlobalAveragePooling1D":
            x = x.mean(axis=1)
        elif kind == "MaxPooling1D":
            size = int(_first(cfg.get("pool_size", 2)))
            stride = int(_first(cfg.get("strides") or size))
            if cfg.get("padding", "valid") != "valid":
                raise UnsupportedModel("MaxPooling1D padding='same' is not supported")
            n = (x.shape[1] - size) // stride + 1
            x = np.stack([x[:, i * stride:i * stride + size].max(axis=1) for i in range(n)], axis=1)
        elif kind == "Flatten":
            x = x.reshape(len(x), -1)
        elif kind == "Dense":
            x = x @ w[0]
            if cfg.get("use_bias", True):
                x = x + w[1]
            x = _activation(cfg.get("activation"))(x)
        elif kind == "Activation":
            x = _activation(cfg.get("activation"))(x)
        # InputLayer, Dropout, SpatialDropout1D: identity at inference
        return x

    @staticmethod
    def _conv1d(x, cfg, w):
        if cfg.get("data_format", "channels_last") != "channels_last" or int(cfg.get("groups", 1)) != 1:
            raise UnsupportedModel("Conv1D must be channels_last with groups=1")
        kernel = w[0]                                   # (k, in, out)
        k = kernel.shape[0]
        stride = int(_first(cfg.get("strides", 1)))
        dil = int(_first(cfg.get("dilation_rate", 1)))
        padding = cfg.get("padding", "valid")
        span = (k - 1) * dil + 1
        if padding == "same":
            total = max((int(np.ceil(x.shape[1] / stride)) - 1) * stride + span - x.shape[1], 0)
            x = np.pad(x, ((0, 0), (total // 2, total - total // 2), (0, 0)))
        elif padding == "causal":
            x = np.pad(x, ((0, 0), (span - 1, 0), (0, 0)))
        elif padding != "valid":
            raise UnsupportedModel("Conv1D padding '%s' is not supported" % padding)
        n = (x.shape[1] - span) // stride + 1
        out = np.zeros((x.shape[0], n, kernel.shape[2]), dtype=np.float32)
        for j in range(k):
            start = j * dil
            out += x[:, start:start + (n - 1) * stride + 1:stride, :] @ kernel[j]
        if cfg.get("use_bias", True):
            out += w[1]
        return _activation(cfg.get("activation"))(out)
