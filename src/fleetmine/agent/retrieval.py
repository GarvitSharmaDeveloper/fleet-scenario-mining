"""Retrieval for the prompt: which tables to describe and which worked
examples to show. Both are tiny corpora, so this is plain BM25 over word
tokens; no embedding model to download or keep in memory."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from fleetmine.agent.catalog import TABLES, Table

EXAMPLES_FILE = Path(__file__).with_name("examples.json")
_STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are", "was", "were", "what", "which",
         "how", "many", "much", "show", "list", "give", "me", "by", "with", "that", "did", "do", "does", "per", "each",
         "return", "all", "at", "it", "its", "as", "from", "there", "have", "has", "had", "be", "their"}


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))
    # crude stemming is enough here: "brakes"/"braking" -> "brak"
    return [re.sub(r"(ing|es|s)$", "", w) if len(w) > 4 else w for w in words if w not in _STOP]


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [tokens(d) for d in documents]
        self.k1, self.b = k1, b
        self.avg_len = sum(len(d) for d in self.docs) / max(1, len(self.docs))
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokens(query)
        out = []
        for d in self.docs:
            tf = Counter(d)
            score = 0.0
            for t in q:
                if t in tf:
                    score += self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * len(d) / self.avg_len))
            out.append(score)
        return out


def load_examples(path: Path = EXAMPLES_FILE) -> list[dict]:
    return json.loads(path.read_text())


# Words that mean the same thing to a person asking but share no token.
_SYNONYMS = {"fraction": "share", "percentage": "share", "percent": "share", "proportion": "share", "ratio": "share"}


class Retriever:
    """Retrieval changed after the first round of failure analysis, so the
    v2 behaviour is switched on by prompt version; v1 keeps what it had."""

    def __init__(self, examples: list[dict] | None = None, prompt_version: str = "v2"):
        examples = examples if examples is not None else load_examples()
        self.refined = prompt_version >= "v2"
        # Examples added after failure analysis carry "added_in". An older
        # prompt version must not see them, or "before" would not be before.
        self.examples = [e for e in examples if e.get("added_in", "v1") <= prompt_version]
        self._index = BM25([self._canonical(e["question"]) for e in self.examples])

    def _canonical(self, text: str) -> str:
        if not self.refined:
            return text
        return " ".join(_SYNONYMS.get(w, w) for w in text.lower().replace("?", " ").split())

    def examples_for(self, question: str, k: int = 3) -> list[dict]:
        scores = self._index.scores(self._canonical(question))
        ranked = sorted(range(len(self.examples)), key=lambda i: (-scores[i], i))
        return [self.examples[i] for i in ranked[:k]]

    def tables_for(self, question: str) -> list[Table]:
        """``scenarios`` is always described. ``trips`` and ``vehicles`` are
        added when the question uses one of their words. In v1 that included
        every categorical value, so "highway" or "rain" pulled in ``trips``
        for most questions; v2 only counts words that ``scenarios`` does not
        also use."""
        q = set(tokens(question))
        chosen = [TABLES["scenarios"]]
        shared = {t for c in TABLES["scenarios"].columns for t in tokens(" ".join(c.values))} if self.refined else set()
        for name in ("trips", "vehicles"):
            table = TABLES[name]
            vocabulary = set(tokens(" ".join(table.keywords)))
            vocabulary |= {t for c in table.columns for t in tokens(" ".join(c.values))} - shared
            if q & vocabulary:
                chosen.append(table)
        return chosen
