"""DistilRoBERTa text branch: CPU inference (optionally int8) and gradient x input attribution.

The fine-tuned checkpoints come from vast/train_transformer.py (GPU). Scoring uses a
dynamically int8-quantised copy for lower CPU latency; attribution needs gradients,
so it runs on the full-precision copy of the same weights.
"""
import re

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import MODELS
from explain import text_category

RUN_DIR = MODELS / "transformer" / "outputs_transformer"
WORD_RE = re.compile(r"\S+")
STRIP = ".,;:!?\"'()[]{}<>*-_=+/\\|`~"


class DistilRoBERTaBranch:
    def __init__(self, run="B", max_len=256, quantize=True):
        path = RUN_DIR / f"run_{run}" / "model"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        self.max_len = max_len
        self.scorer = self.model
        if quantize:
            self.scorer = torch.ao.quantization.quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8)

    @torch.no_grad()
    def predict_proba(self, texts, batch_size=32):
        texts = list(texts)
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], truncation=True, max_length=self.max_len,
                           padding=True, return_tensors="pt")
            out.append(torch.softmax(self.scorer(**enc).logits, -1)[:, 1].numpy())
        p = np.concatenate(out) if out else np.zeros(0)
        return np.c_[1 - p, p]

    def _token_scores(self, enc, method, steps):
        emb = self.model.get_input_embeddings()(enc["input_ids"]).detach()
        mask = enc["attention_mask"]
        if method == "grad_x_input":
            x = emb.clone().requires_grad_(True)
            logits = self.model(inputs_embeds=x, attention_mask=mask).logits[0]
            (logits[1] - logits[0]).backward()
            return (x.grad[0] * emb[0]).sum(-1).numpy()
        # Integrated Gradients (Sundararajan et al., 2017): average gradients along a straight
        # path from a <pad>-token baseline to the input; robust to saturated (confident) outputs.
        pad = self.model.get_input_embeddings()(torch.full_like(enc["input_ids"], self.tok.pad_token_id)).detach()
        special = (enc["input_ids"] == self.tok.cls_token_id) | (enc["input_ids"] == self.tok.sep_token_id)
        base = torch.where(special[..., None], emb, pad)
        alphas = torch.linspace(1.0 / steps, 1.0, steps)[:, None, None]
        path = (base + alphas * (emb - base)).requires_grad_(True)
        logits = self.model(inputs_embeds=path, attention_mask=mask.expand(steps, -1)).logits
        (logits[:, 1] - logits[:, 0]).sum().backward()
        return ((emb - base)[0] * path.grad.mean(0)).sum(-1).detach().numpy()

    def attribution(self, text: str, k: int = 15, method: str = "integrated_gradients", steps: int = 16):
        """Token attributions for P(phishing) merged into whole words; positive = towards phishing.

        method: "integrated_gradients" (default) or "grad_x_input" (one backward pass).
        """
        enc = self.tok(text, truncation=True, max_length=self.max_len, return_offsets_mapping=True,
                       return_tensors="pt")
        offsets = enc.pop("offset_mapping")[0].tolist()
        tok_scores = self._token_scores(enc, method, steps)

        spans = [(m.start(), m.end()) for m in WORD_RE.finditer(text)]
        word_scores = np.zeros(len(spans))
        j = 0
        for (s, e), sc in zip(offsets, tok_scores):
            if s == e:  # special tokens
                continue
            while j < len(spans) and spans[j][1] <= s:
                j += 1
            if j < len(spans):
                word_scores[j] += sc
        merged = {}
        for (s, e), sc in zip(spans, word_scores):
            w = text[s:e].strip(STRIP).lower()
            if len(w) >= 2:
                merged[w] = merged.get(w, 0.0) + float(sc)
        ranked = sorted(merged.items(), key=lambda kv: -abs(kv[1]))[:k]
        return [{"branch": "text", "cue": w, "weight": sc, "category": text_category(w)} for w, sc in ranked]
