"""Zero-dependency Tokenizers for Colure: UTF-8 ByteTokenizer & trainable BPETokenizer."""
from __future__ import annotations

import json
from collections import Counter
from typing import Dict, List, Tuple


class ByteTokenizer:
    """Zero-OOV UTF-8 byte-level tokenizer (vocab_size = 256)."""

    vocab_size: int = 256

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: List[int]) -> str:
        return bytes([i & 0xFF for i in ids]).decode("utf-8", errors="replace")


class BPETokenizer:
    """Trainable Byte-Pair Encoding (BPE) tokenizer with JSON save/load."""

    def __init__(self):
        self.merges: List[Tuple[int, int, int]] = []
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def train(self, text: str, vocab_size: int = 512) -> None:
        assert vocab_size >= 256
        ids = list(text.encode("utf-8"))
        self.merges = []
        self.vocab = {i: bytes([i]) for i in range(256)}

        for new_id in range(256, vocab_size):
            if len(ids) < 2:
                break
            pairs = Counter(zip(ids, ids[1:]))
            best_pair, count = pairs.most_common(1)[0]
            if count < 2:
                break
            a, b = best_pair
            self.merges.append((a, b, new_id))
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
            merged: List[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged

    def encode(self, text: str) -> List[int]:
        ids = list(text.encode("utf-8"))
        for a, b, new_id in self.merges:
            if len(ids) < 2:
                break
            merged: List[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def decode(self, ids: List[int]) -> str:
        raw = b"".join(self.vocab.get(i, b"") for i in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": self.merges}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        tok = cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for a, b, new_id in data["merges"]:
            tok.merges.append((a, b, new_id))
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        return tok
