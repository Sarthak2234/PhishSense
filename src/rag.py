"""Retrieval over the curated knowledge base and the grounded, cited explanation.

The generator is template-based on purpose: every sentence is built from a model
cue plus the passage it cites, so it adds no facts beyond the retrieved evidence
and answers in milliseconds. The evidence check then verifies each sentence
against its cited passage (semantic similarity + category agreement) and, as in
the design, refines the query once before flagging a claim as unsupported.
"""
import json

import numpy as np

from config import EMBED_MODEL, KB_DIR

_ENCODER = None


def encoder():
    global _ENCODER
    if _ENCODER is None:
        from sentence_transformers import SentenceTransformer
        _ENCODER = SentenceTransformer(EMBED_MODEL, device="cpu")
        _ENCODER.max_seq_length = 128
    return _ENCODER


class KnowledgeBase:
    def __init__(self, path=KB_DIR / "knowledge_base.json"):
        data = json.loads(path.read_text())
        self.passages = data["passages"]
        self.categories = data["categories"]
        self.by_id = {p["id"]: p for p in self.passages}
        cache = KB_DIR / "kb_embeddings.npy"
        texts = [f"{p['title']}. {p['text']}" for p in self.passages]
        if cache.exists() and np.load(cache).shape[0] == len(texts):
            self.emb = np.load(cache)
        else:
            self.emb = encoder().encode(texts, normalize_embeddings=True)
            np.save(cache, self.emb)

        self.cat_names = list(self.categories)
        self.cat_emb = dict(zip(self.cat_names, encoder().encode(
            [self.categories[c] for c in self.cat_names], normalize_embeddings=True)))
        self.pcat = np.array([p["category"] for p in self.passages])

    def search_vec(self, q, k=1, category=None, random_baseline=False):
        if random_baseline:
            order = np.random.permutation(len(self.passages))[:k]
            return [(self.passages[i], float(self.emb[i] @ q)) for i in order]
        sims = self.emb @ q
        if category is not None:  # soft boost for passages of the cue's category
            sims = sims + 0.15 * (self.pcat == category)
        order = np.argsort(-sims)[:k]
        return [(self.passages[i], float(sims[i])) for i in order]

    def search(self, query: str, k: int = 2, category: str | None = None):
        return self.search_vec(encoder().encode([query], normalize_embeddings=True)[0], k, category)


def build_query(cue: dict, categories: dict) -> str:
    desc = categories.get(cue["category"], "")
    return f"phishing indicator: {cue['cue']}. {desc}"


SUPPORT_THRESHOLD = 0.30


def explain_with_evidence(kb: KnowledgeBase, cues: list[dict], use_check=True, k=1,
                          use_category=True, random_baseline=False):
    """Return cited claims for each cue: retrieve -> compose -> check -> refine once -> flag.

    All query texts are encoded in a single batch so the whole step costs one
    encoder call per email.
    """
    claims = []
    seen, selected = {"general"}, []  # cues without a specific indicator type get no claim
    for cue in cues:
        if cue["category"] not in seen:  # one claim per indicator type keeps the report short
            seen.add(cue["category"])
            selected.append(cue)
    if not selected:
        return claims
    texts = [build_query(c, kb.categories) for c in selected] + [f"{c['cue']}." for c in selected]
    vecs = encoder().encode(texts, normalize_embeddings=True)
    n = len(selected)
    for j, cue in enumerate(selected):
        cat = cue["category"]
        support_vec = vecs[n + j] + kb.cat_emb[cat]  # the claim = cue + the indicator type it signals
        support_vec /= np.linalg.norm(support_vec)
        attempts = [vecs[j], kb.cat_emb[cat]]  # refinement = the category description alone
        claim = None
        for attempt, q in enumerate(attempts):
            passage, score = kb.search_vec(q, k=k, category=cat if use_category else None,
                                           random_baseline=random_baseline)[0]
            sentence = f"Indicator '{cue['cue']}' ({cue['branch']} branch): {passage['text']}"
            support = float(kb.emb[kb.passages.index(passage)] @ support_vec)
            supported = passage["category"] == cat and support >= SUPPORT_THRESHOLD
            claim = {"cue": cue["cue"], "branch": cue["branch"], "category": cat,
                     "weight": round(cue["weight"], 4), "source_id": passage["id"],
                     "source": passage["reference"], "url": passage["url"],
                     "retrieval_score": round(score, 3), "support_score": round(support, 3),
                     "supported": bool(supported), "refined": attempt > 0, "sentence": sentence}
            if supported or not use_check:
                break
        if use_check and not claim["supported"]:
            claim["sentence"] = f"Indicator '{cue['cue']}' ({cue['branch']} branch): insufficient evidence in the knowledge base."
        claims.append(claim)
    return claims
