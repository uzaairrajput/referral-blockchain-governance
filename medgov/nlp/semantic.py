"""Meaning-based symptom matching.

Blind testing showed that word lists (and disease-trained BioBERT) only find
phrasings they have seen: each new group of patients brings new words ("woozy",
"welts", "being sick"). This extractor compares the MEANING of short phrases in
the text with the known wordings of each symptom, using a small sentence-embedding
model (all-MiniLM-L6-v2, 88 MB, runs offline on CPU; cached under HF_HOME on D:).

It is layered on top of the lexicon extractor (which stays first: high precision)
and only adds symptoms whose best phrase is semantically close enough. Negation
reuses the same NegEx-style check. The threshold was tuned on the development
sets and non-medical sentences only, never on the final blind set.
"""
from __future__ import annotations

import re

import numpy as np

from .symptoms import SYMPTOM_LEXICON, Extraction, LexiconExtractor, _is_negated, covered_mask

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_THRESHOLD = 0.70          # multi-word phrases
SINGLE_WORD_THRESHOLD = 0.88      # a lone word needs a much stronger match ("cold" is not a fever)

# surface forms too short/ambiguous to act as meaning prototypes
_SKIP_PROTOTYPES = {"runs", "fit", "temp", "spots", "weak", "numb", "fall", "fell", "panic", "bumps", "itches",
                    "slipped", "crashed", "got hit", "landed on", "temperature", "congestion", "urgency", "cramps"}
_STOP = {"i", "i'm", "im", "my", "me", "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "with",
         "have", "has", "had", "been", "is", "are", "was", "were", "it", "its", "it's", "this", "that", "since",
         "for", "after", "before", "all", "very", "really", "so", "just", "some", "bit", "lot", "day", "days",
         "week", "weeks", "night", "morning", "today", "yesterday", "now", "feel", "feels", "feeling", "keep",
         "out", "of", "up", "down", "over", "his", "her", "their", "he", "she", "they", "we", "our", "every"}
_CLAUSE_SPLIT = re.compile(r"[.,;:!?()]|\s(?:and|but|with|plus|then|also|while|although|though)\s", re.I)
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")


class _Encoder:
    def __init__(self, name: str):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), 128):
                batch = self.tok(texts[i:i + 128], padding=True, truncation=True, max_length=32, return_tensors="pt")
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).float()
                emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(self.torch.nn.functional.normalize(emb, dim=1).numpy())
        return np.vstack(out) if out else np.zeros((0, 384), dtype=np.float32)


class SemanticExtractor:
    def __init__(self, base=None, model_name: str = MODEL_NAME, threshold: float = DEFAULT_THRESHOLD,
                 single_word_threshold: float = SINGLE_WORD_THRESHOLD):
        self.base = base or LexiconExtractor()
        self.threshold = threshold
        self.single_word_threshold = single_word_threshold
        self.enc = _Encoder(model_name)
        self.engine = f"{self.base.engine}+semantic:{model_name.split('/')[-1]}"
        protos, labels = [], []
        for canon, forms in SYMPTOM_LEXICON.items():
            for f in forms:
                if f not in _SKIP_PROTOTYPES and len(f) >= 4:
                    protos.append(f)
                    labels.append(canon)
        self.proto_labels = np.array(labels)
        self.proto_vecs = self.enc.encode(protos)

    def _spans(self, text: str) -> list[tuple[str, int]]:
        spans = []
        pos = 0
        for part in _CLAUSE_SPLIT.split(text):
            if part is None:
                continue
            start = text.find(part, pos)
            if start < 0:
                start = pos
            pos = start + len(part)
            words = [(m.group(), start + m.start()) for m in _WORD.finditer(part)]
            for n in range(1, 6):
                for i in range(len(words) - n + 1):
                    chunk = words[i:i + n]
                    toks = [w.lower() for w, _ in chunk]
                    if toks[0] in _STOP or toks[-1] in _STOP:   # trim function words at the edges
                        continue
                    if n == 1 and len(toks[0]) < 4:
                        continue
                    spans.append((" ".join(w for w, _ in chunk), chunk[0][1]))
        return spans

    def scored_spans(self, text: str):
        spans = self._spans(text)
        if not spans:
            return []
        sims = self.enc.encode([s for s, _ in spans]) @ self.proto_vecs.T
        best = sims.argmax(1)
        return [(spans[i][0], spans[i][1], str(self.proto_labels[best[i]]), float(sims[i, best[i]]))
                for i in range(len(spans))]

    def extract(self, text: str) -> Extraction:
        base = self.base.extract(text)
        present, negated = set(base.present), set(base.negated)
        found: dict[str, tuple[float, int]] = {}
        covered = covered_mask(text)
        for span, start, canon, score in self.scored_spans(text):
            if any(covered[start:start + len(span)]):   # already explained by an exact match
                continue
            th = self.single_word_threshold if " " not in span else self.threshold
            if score >= th and canon not in present and canon not in negated:
                if canon not in found or score > found[canon][0]:
                    found[canon] = (score, start)
        for canon, (_, start) in found.items():
            (negated if _is_negated(text, start) else present).add(canon)
        negated -= present
        return Extraction(sorted(present), sorted(negated), self.engine)
