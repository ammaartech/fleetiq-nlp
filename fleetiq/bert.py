"""BERT-family transformer (MiniLM-L6-H384) implemented in NumPy.  [Syllabus Module 3 and Module 5]

Model: sentence-transformers/all-MiniLM-L6-v2, a pretrained, distilled BERT:
6 transformer layers, 12 attention heads, 384-dimensional hidden states, a 30,522-token
WordPiece vocabulary. Its weights are stored in fleetiq/models/minilm (float16, 45 MB).

Why NumPy instead of PyTorch? PyTorch is far larger than the 250 MB limit for a Vercel
function. The forward pass below is the standard BERT computation, written out explicitly:

    embeddings = LayerNorm(token + position + segment embeddings)
    for each of the 6 layers:
        attention = softmax(Q K^T / sqrt(d_head)) V      (12 heads, scaled dot-product)
        x = LayerNorm(x + attention_output)
        x = LayerNorm(x + W2 GELU(W1 x))                  (feed-forward network)
    sentence vector = mean of token vectors, L2-normalised

The output matches the reference ONNX model (verified in tests/test_bert.py).
"""
from __future__ import annotations

import os
import unicodedata
from functools import lru_cache

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "minilm")
HIDDEN, HEADS, LAYERS, LN_EPS = 384, 12, 6, 1e-12
HEAD_DIM = HIDDEN // HEADS
MAX_TOKENS = 128
BATCH_SIZE = 32


# --------------------------------------------------------------------------------------
# WordPiece tokenizer (BERT "uncased"): clean -> lower-case -> strip accents ->
# split punctuation -> greedy longest-match-first sub-words ("##" marks a continuation).
# --------------------------------------------------------------------------------------
class WordPieceTokenizer:
    def __init__(self, vocab_path: str):
        with open(vocab_path, encoding="utf-8") as f:
            self.vocab = {line.rstrip("\n"): i for i, line in enumerate(f)}
        self.inverse = {i: t for t, i in self.vocab.items()}
        self.cls, self.sep, self.unk = self.vocab["[CLS]"], self.vocab["[SEP]"], self.vocab["[UNK]"]

    @staticmethod
    def _is_punctuation(ch: str) -> bool:
        cp = ord(ch)
        if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
            return True
        return unicodedata.category(ch).startswith("P")

    @staticmethod
    def _is_cjk(cp: int) -> bool:
        return any(lo <= cp <= hi for lo, hi in ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF),
                                                  (0x2A700, 0x2B73F), (0x2B740, 0x2B81F), (0x2B820, 0x2CEAF),
                                                  (0xF900, 0xFAFF), (0x2F800, 0x2FA1F)))

    def basic_tokenize(self, text: str) -> list[str]:
        cleaned = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or (unicodedata.category(ch).startswith("C") and ch not in "\t\n\r"):
                continue
            if self._is_cjk(cp):
                cleaned.append(f" {ch} ")
            else:
                cleaned.append(" " if ch.isspace() else ch)
        text = unicodedata.normalize("NFD", "".join(cleaned).lower())
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
        words = []
        for word in text.split():
            current = ""
            for ch in word:
                if self._is_punctuation(ch):
                    if current:
                        words.append(current)
                    words.append(ch)
                    current = ""
                else:
                    current += ch
            if current:
                words.append(current)
        return words

    def wordpiece(self, word: str) -> list[str]:
        if len(word) > 100:
            return ["[UNK]"]
        pieces, start = [], 0
        while start < len(word):
            end, piece = len(word), None
            while start < end:
                candidate = ("##" if start else "") + word[start:end]
                if candidate in self.vocab:
                    piece = candidate
                    break
                end -= 1
            if piece is None:
                return ["[UNK]"]
            pieces.append(piece)
            start = end
        return pieces

    def encode(self, text: str, max_tokens: int = MAX_TOKENS) -> tuple[list[int], list[str], list[int]]:
        """Return token ids, token strings and, for each token, the index of the word it came from (-1 for CLS/SEP)."""
        tokens, word_index = [], []
        for w_i, word in enumerate(self.basic_tokenize(text)):
            for piece in self.wordpiece(word):
                tokens.append(piece)
                word_index.append(w_i)
        tokens, word_index = tokens[: max_tokens - 2], word_index[: max_tokens - 2]
        tokens = ["[CLS]"] + tokens + ["[SEP]"]
        word_index = [-1] + word_index + [-1]
        ids = [self.vocab.get(t, self.unk) for t in tokens]
        return ids, tokens, word_index


# --------------------------------------------------------------------------------------
# Transformer encoder
# --------------------------------------------------------------------------------------
def _layer_norm(x, gamma, beta):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + LN_EPS) * gamma + beta


_INV_SQRT2 = 0.7071067811865476


def _gelu(x):
    """GELU(x) = 0.5 x (1 + erf(x / sqrt 2)), computed in place on the [B, T, 1536] FFN activations.

    erf uses Abramowitz & Stegun 7.1.26 (max abs error 1.5e-7), since NumPy has no erf.
    Constants are Python floats so float32 stays float32: an np.float64 scalar such as
    np.sqrt(2.0) would promote the whole network to float64 under NumPy 2's casting rules.
    """
    z = x * _INV_SQRT2
    sign = np.sign(z)
    np.abs(z, out=z)
    t = 0.3275911 * z
    t += 1.0
    np.reciprocal(t, out=t)
    poly = 1.061405429 * t
    poly -= 1.453152027
    poly *= t
    poly += 1.421413741
    poly *= t
    poly -= 0.284496736
    poly *= t
    poly += 0.254829592
    poly *= t
    np.square(z, out=z)
    np.negative(z, out=z)
    np.exp(z, out=z)
    poly *= z                     # poly = 1 - erf(|x| / sqrt 2)
    np.subtract(1.0, poly, out=poly)
    poly *= sign                  # erf(x / sqrt 2)
    poly += 1.0
    poly *= x
    poly *= 0.5
    return poly


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class MiniLM:
    def __init__(self, model_dir: str = MODEL_DIR):
        raw = np.load(os.path.join(model_dir, "weights.npz"))
        self.w = {}
        for k in raw.files:
            value = raw[k]
            if k == "emb.word_emb.weight":
                # 30,522 x 384 table (half the model): keep it float16 and convert only the rows a
                # request looks up. float16 -> float32 is exact, so results are unchanged.
                self.w[k] = value
            elif k.endswith(".weight") and value.ndim == 2 and not k.startswith("emb."):
                # Linear layers: store W^T once, contiguous, so x @ W^T is a plain BLAS GEMM
                # instead of a strided matmul (about 6x faster on small batches).
                self.w[k] = np.ascontiguousarray(value.T, dtype=np.float32)
            else:
                self.w[k] = value.astype(np.float32)
        for layer in range(LAYERS):
            # Fuse the query, key and value projections into one [384, 1152] matrix: one GEMM, not three.
            p = f"L{layer}.att"
            self.w[f"{p}.qkv.weight"] = np.ascontiguousarray(
                np.concatenate([self.w.pop(f"{p}.{n}.weight") for n in ("query", "key", "value")], axis=1))
            self.w[f"{p}.qkv.bias"] = np.concatenate([self.w.pop(f"{p}.{n}.bias") for n in ("query", "key", "value")])
        self.tokenizer = tokenizer() if model_dir == MODEL_DIR else WordPieceTokenizer(os.path.join(model_dir, "vocab.txt"))

    def _linear(self, x, name):
        return x @ self.w[f"{name}.weight"] + self.w[f"{name}.bias"]

    def forward(self, batch_ids: list[list[int]], return_attentions: bool = False):
        """Run the encoder. Returns (hidden states [B, T, 384], mask [B, T], attentions per layer)."""
        batch, length = len(batch_ids), max(len(ids) for ids in batch_ids)
        ids = np.zeros((batch, length), dtype=np.int64)
        mask = np.zeros((batch, length), dtype=np.float32)
        for i, seq in enumerate(batch_ids):
            ids[i, : len(seq)] = seq
            mask[i, : len(seq)] = 1.0

        w = self.w
        x = w["emb.word_emb.weight"][ids].astype(np.float32) + w["emb.position_emb.weight"][:length] \
            + w["emb.token_type_emb.weight"][0]
        x = _layer_norm(x, w["emb.LayerNorm.weight"], w["emb.LayerNorm.bias"])
        attention_bias = (1.0 - mask)[:, None, None, :] * -1e9  # padding positions get no attention
        attentions = []

        def heads(t):  # [B, T, 384] -> [B, 12, T, 32]
            return t.reshape(batch, length, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)

        scale = 1.0 / HEAD_DIM ** 0.5
        for layer in range(LAYERS):
            p = f"L{layer}"
            q, k, v = np.split(self._linear(x, f"{p}.att.qkv"), 3, axis=-1)
            q, k, v = heads(q * scale), heads(k), heads(v)
            probs = _softmax(q @ k.transpose(0, 1, 3, 2) + attention_bias)
            if return_attentions:
                attentions.append(probs)
            context = (probs @ v).transpose(0, 2, 1, 3).reshape(batch, length, HIDDEN)
            x = _layer_norm(x + self._linear(context, f"{p}.attout.dense"),
                            w[f"{p}.attout.LayerNorm.weight"], w[f"{p}.attout.LayerNorm.bias"])
            ffn = self._linear(_gelu(self._linear(x, f"{p}.intermediate.dense")), f"{p}.output.dense")
            x = _layer_norm(x + ffn, w[f"{p}.output.LayerNorm.weight"], w[f"{p}.output.LayerNorm.bias"])
        return x, mask, attentions

    def embed(self, texts: list[str]) -> np.ndarray:
        """Sentence embeddings: mean-pooled, L2-normalised vectors of shape [N, 384]."""
        if not texts:
            return np.zeros((0, HIDDEN), dtype=np.float32)
        encoded = [self.tokenizer.encode(t)[0] for t in texts]
        # Batch texts of similar length together so little compute is spent on padding.
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        out = np.empty((len(texts), HIDDEN), dtype=np.float32)
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start: start + BATCH_SIZE]
            hidden, mask, _ = self.forward([encoded[i] for i in idx])
            pooled = (hidden * mask[..., None]).sum(1) / np.clip(mask.sum(1, keepdims=True), 1e-9, None)
            out[idx] = pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
        return out

    def contextual(self, text: str) -> dict:
        """Token-level contextual vectors plus the attention maps, for one sentence."""
        ids, tokens, word_index = self.tokenizer.encode(text)
        hidden, _, attentions = self.forward([ids], return_attentions=True)
        return {"tokens": tokens, "word_index": word_index, "hidden": hidden[0],
                "attentions": [a[0] for a in attentions]}


@lru_cache(maxsize=1)
def tokenizer() -> WordPieceTokenizer:
    """The WordPiece vocabulary alone (fast to load: no 43 MB weight file). Shared with model()."""
    return WordPieceTokenizer(os.path.join(MODEL_DIR, "vocab.txt"))


@lru_cache(maxsize=1)
def model() -> MiniLM:
    """Load the model once per process (about 0.3 s) and reuse it."""
    return MiniLM()


def embed(texts: list[str]) -> np.ndarray:
    return model().embed(texts)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between rows of a and rows of b (inputs need not be normalised)."""
    a = a / np.clip(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12, None)
    b = b / np.clip(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12, None)
    return a @ b.T
