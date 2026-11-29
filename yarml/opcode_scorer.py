"""yarML opcode scorer: probability that a Capstone opcode pattern of a sample is
also found in other samples of its family (yarml.train_opcode_scorer).

The pattern ("8B 45 08 E8 ?? ?? ?? ?? 85 C0 ...") is split into its hex tokens,
token n-grams are hashed (sklearn HashingVectorizer) and scored by a logistic
regression. The model file is a numpy npz: coef, intercept and the vectorizer
settings (meta), so training and yarGen always use the same features.
"""

import json

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

DEFAULT_FEATURES = {"n_features": 1 << 20, "ngram_range": [1, 3]}


def vectorizer(n_features, ngram_range):
    return HashingVectorizer(analyzer="word", token_pattern=r"\S+", lowercase=False,
                             ngram_range=tuple(ngram_range), n_features=n_features,
                             alternate_sign=False, binary=True, norm="l2")


class OpcodeScorer:
    def __init__(self, coef, intercept, meta):
        self.coef = np.asarray(coef, np.float32)
        self.intercept = float(intercept)
        self.meta = meta
        self.vec = vectorizer(meta["n_features"], meta["ngram_range"])

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(z["coef"], z["intercept"], json.loads(str(z["meta"])))

    def save(self, path):
        np.savez_compressed(path, coef=self.coef, intercept=np.float64(self.intercept),
                            meta=json.dumps(self.meta))

    def score(self, patterns):
        """Probability for every pattern (numpy float array)."""
        if not len(patterns):
            return np.zeros(0)
        z = self.vec.transform(patterns) @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-z))
