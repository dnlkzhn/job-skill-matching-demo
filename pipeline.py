"""Best Phase 2 system: zero-shot JobBERT retrieval + cross-encoder reranking.

Mirrors the evaluated pipeline exactly:
  * retrieval  - notebook 08 / phase2_data.py: TechWolf/JobBERT-v2, normalised job-title
                 embedding against precomputed skill embeddings (mean of normalised alias
                 embeddings, renormalised); cosine = dot product, stable descending sort;
  * classifier - notebook 10: cross-encoder on "job title [SEP] first skill alias",
                 max_length 48, probabilities = softmax(logits + prior shift);
  * reranking  - notebook 11: inside the top-K pool the score is
                 OFFSET + alpha * cos + (1 - alpha) * (P(1) + 2 P(2)); the other skills keep
                 their JobBERT order below the pool;
  * labels     - two-step rule with thresholds tuned on the dev `tune` queries:
                 relevant if P(1) + P(2) >= t_rel, core if P(2) / (P(1) + P(2)) >= t_type.

Labels: 0 = not relevant, 1 = contextual, 2 = core.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OFFSET = 10.0          # a reranked pool always ranks above all other skills (notebook 11)
LABEL_NAMES = {0: "not relevant", 1: "contextual", 2: "core"}


def load_config(path: str | Path = HERE / "config.json") -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing next to pipeline.py ({path})")
    return path


def load_skills(path: str | Path = HERE / "skills.csv"):
    """Skill table [c_id, esco_uri, skill_name, skill_aliases(list)] in corpus order."""
    import pandas as pd

    skills = pd.read_csv(_require(Path(path)))
    skills["skill_aliases"] = skills["skill_aliases"].map(ast.literal_eval)
    return skills


def two_step_labels(probs: np.ndarray, t_rel: float, t_type: float) -> np.ndarray:
    p_rel = probs[:, 1] + probs[:, 2]
    core_share = np.divide(probs[:, 2], p_rel, out=np.zeros_like(p_rel), where=p_rel > 0)
    return np.where(p_rel >= t_rel, np.where(core_share >= t_type, 2, 1), 0)


def rerank_scores(cos_row: np.ndarray, pool_idx: np.ndarray, probs: np.ndarray, alpha: float) -> np.ndarray:
    """Final scores for all skills (notebook 11, `rerank`)."""
    cos_row = np.asarray(cos_row, dtype=np.float64)
    expected_grade = probs[:, 1] + 2.0 * probs[:, 2]
    scores = cos_row.copy()
    scores[pool_idx] = OFFSET + alpha * cos_row[pool_idx] + (1.0 - alpha) * expected_grade
    return scores


def _cross_encoder_source(cfg: dict) -> str:
    """MODEL_REPO env variable, then config.json, then the local model from notebook 10."""
    source = os.environ.get("MODEL_REPO") or cfg.get("cross_encoder_repo")
    if source:
        return source
    local = (HERE / cfg["cross_encoder_local_fallback"]).resolve()
    if not local.is_dir():
        raise FileNotFoundError(
            "No cross-encoder: set MODEL_REPO (Hugging Face repo id) or run notebook 10 "
            f"to create {local}")
    return str(local)


class SkillMatcher:
    def __init__(self, config: dict | None = None, device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.cfg = config or load_config()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.skills = load_skills()
        self.skill_emb = np.load(_require(HERE / "skill_embeddings.npy"))
        if len(self.skills) != len(self.skill_emb):
            raise ValueError("skills.csv and skill_embeddings.npy do not match")
        self.skill_text = [aliases[0] for aliases in self.skills["skill_aliases"]]   # skill_text_mode "first"

        token = os.environ.get("HF_TOKEN")    # None -> local Hugging Face login, if any
        self.retriever = SentenceTransformer(self.cfg["retriever_model"], device=self.device, token=token)
        source = _cross_encoder_source(self.cfg)
        self.tokenizer = AutoTokenizer.from_pretrained(source, token=token)
        self.cross_encoder = (AutoModelForSequenceClassification.from_pretrained(source, token=token)
                              .to(self.device).eval())
        self.shift = torch.tensor(self.cfg["prior_shift"], dtype=torch.float32)

    # ---------------------------------------------------------------- steps
    def cosine(self, titles) -> np.ndarray:
        """Cosine of each title against all skills (same call as phase2_data.encode_texts)."""
        q = self.retriever.encode(list(titles), batch_size=64, show_progress_bar=False,
                                  convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        return q @ self.skill_emb.T                       # float32, as in notebooks 08 / 11

    def classify(self, title: str, skill_idx: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """P(not relevant), P(contextual), P(core) for the given skills."""
        F = self.torch.nn.functional
        skills = [self.skill_text[i] for i in skill_idx]
        out = []
        with self.torch.no_grad():
            for start in range(0, len(skills), batch_size):
                chunk = skills[start:start + batch_size]
                enc = self.tokenizer([title] * len(chunk), chunk, padding=True, truncation=True,
                                     max_length=self.cfg["max_len"], return_tensors="pt").to(self.device)
                logits = self.cross_encoder(**enc).logits
                out.append(F.softmax(logits.float().cpu() + self.shift, dim=1).double())
        probs = self.torch.cat(out).numpy()
        return probs / probs.sum(axis=1, keepdims=True)

    def rank(self, title: str, cos_row: np.ndarray | None = None) -> dict:
        """Full ranking of all skills for one job title."""
        title = str(title).strip()
        if cos_row is None:
            cos_row = self.cosine([title])[0]
        K, alpha = int(self.cfg["K"]), float(self.cfg["alpha"])
        pool_idx = np.argsort(-cos_row, kind="stable")[:K]
        probs = self.classify(title, pool_idx)
        scores = rerank_scores(cos_row, pool_idx, probs, alpha)
        order = np.argsort(-scores, kind="stable")
        return {"order": order, "scores": scores, "cos": cos_row, "pool_idx": pool_idx, "pool_probs": probs}

    def top(self, title: str, n: int = 30):
        """Top-n skills with probabilities and the two-step label, as a DataFrame."""
        import pandas as pd

        if n > int(self.cfg["K"]):
            raise ValueError("n must not exceed K: only the top-K pool has classifier probabilities")
        res = self.rank(title)
        prob_of = {int(c): p for c, p in zip(res["pool_idx"], res["pool_probs"])}
        top_idx = res["order"][:n]
        probs = np.array([prob_of[int(i)] for i in top_idx])
        labels = two_step_labels(probs, self.cfg["t_rel"], self.cfg["t_type"])
        return pd.DataFrame({
            "rank": np.arange(1, len(top_idx) + 1),
            "skill": self.skills["skill_name"].iloc[top_idx].tolist(),
            "label": [LABEL_NAMES[int(l)] for l in labels],
            "P(core)": probs[:, 2].round(3),
            "P(contextual)": probs[:, 1].round(3),
            "P(not relevant)": probs[:, 0].round(3),
            "esco_uri": self.skills["esco_uri"].iloc[top_idx].tolist(),
        })
