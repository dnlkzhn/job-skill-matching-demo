"""Best Phase 2 system: zero-shot JobBERT retrieval + cross-encoder reranking.

Mirrors the evaluated pipeline exactly:
  * retrieval  - notebook 08 / phase2_data.py: TechWolf/JobBERT-v2, normalised job-title
                 embedding, skill = mean of normalised alias embeddings (renormalised),
                 cosine = dot product, stable descending sort;
  * classifier - notebook 10: cross-encoder on "job title [SEP] first skill alias",
                 max_length 48, probabilities = softmax(logits + prior shift);
  * reranking  - notebook 11: inside the top-K pool the score is
                 OFFSET + alpha * cos + (1 - alpha) * (P(1) + 2 P(2)); the rest keep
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


def load_skills(path: str | Path = HERE / "skills.csv"):
    """Skill table [c_id, esco_uri, skill_name, skill_aliases(list)] in corpus order."""
    import pandas as pd

    skills = pd.read_csv(path)
    skills["skill_aliases"] = skills["skill_aliases"].map(ast.literal_eval)
    return skills


def encode_texts(model, texts, batch_size: int = 64) -> np.ndarray:
    """Same call as phase2_data.encode_texts."""
    return model.encode(
        list(texts), batch_size=batch_size, show_progress_bar=False,
        convert_to_numpy=True, normalize_embeddings=True,
    ).astype(np.float32)


def encode_mean_aliases(model, aliases_by_skill, batch_size: int = 64) -> np.ndarray:
    """Same as phase2_data.encode_mean_aliases (Phase 1 'mean' strategy)."""
    counts = np.array([len(a) for a in aliases_by_skill])
    flat = encode_texts(model, [alias for aliases in aliases_by_skill for alias in aliases], batch_size)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    means = np.add.reduceat(flat, starts, axis=0) / counts[:, None]
    means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
    return means.astype(np.float32)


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


class SkillMatcher:
    def __init__(self, config: dict | None = None, skills=None, skill_emb: np.ndarray | None = None,
                 device: str | None = None, cross_encoder_path: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.cfg = config or load_config()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.skills = skills if skills is not None else load_skills()
        self.skill_emb = skill_emb if skill_emb is not None else np.load(HERE / "skill_embeddings.npy")
        assert len(self.skills) == len(self.skill_emb), "skills.csv and skill_embeddings.npy do not match"
        self.skill_text = [aliases[0] for aliases in self.skills["skill_aliases"]]   # skill_text_mode "first"

        token = os.environ.get("HF_TOKEN")
        self.retriever = SentenceTransformer(self.cfg["retriever_model"], device=self.device, token=token)
        ce_path = cross_encoder_path or os.environ.get("MODEL_REPO") or self.cfg.get("cross_encoder_repo")
        if not ce_path:
            ce_path = str((HERE / self.cfg["cross_encoder_local_fallback"]).resolve())
        self.tokenizer = AutoTokenizer.from_pretrained(ce_path, token=token)
        self.shift = torch.tensor(self.cfg["prior_shift"], dtype=torch.float32)
        # "torch" = the evaluated fp32 model; "onnx_int8" = the same model exported to ONNX and quantised
        # (faster on CPU, probabilities differ slightly - see the accuracy check in the README).
        self.backend = os.environ.get("CE_BACKEND") or self.cfg.get("cross_encoder_backend", "torch")
        self.cross_encoder, self.ort_session = None, None
        if self.backend == "torch":
            self.cross_encoder = AutoModelForSequenceClassification.from_pretrained(ce_path, token=token).to(self.device).eval()
        elif self.backend.startswith("onnx"):
            self.ort_session = self._load_onnx(ce_path, token)
        else:
            raise ValueError(f"unknown cross_encoder_backend {self.backend!r}")

    def _load_onnx(self, ce_path: str, token: str | None):
        import onnxruntime as ort

        name = self.cfg.get("onnx_file", "model_int8.onnx")
        subfolder = self.cfg.get("onnx_subfolder", "onnx")
        local_fallback = self.cfg.get("onnx_local_fallback")
        if local_fallback and (HERE / local_fallback / name).exists():   # local run: ../models/..._onnx/
            onnx_path = (HERE / local_fallback / name).resolve()
        elif Path(ce_path).is_dir():                                     # local model dir with an onnx/ subfolder
            onnx_path = Path(ce_path) / subfolder / name
        else:                                                            # Hub repo: <repo>/onnx/<file>
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(ce_path, filename=f"{subfolder}/{name}", token=token)
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.torch.get_num_threads()
        options.inter_op_num_threads = 1
        return ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])

    # ---------------------------------------------------------------- steps
    def cosine(self, titles) -> np.ndarray:
        q = encode_texts(self.retriever, titles)
        return q @ self.skill_emb.T                       # float32, as in notebooks 08 / 11

    def classify(self, title: str, skill_idx: np.ndarray, batch_size: int = 256) -> np.ndarray:
        torch = self.torch
        F = torch.nn.functional
        skills = [self.skill_text[i] for i in skill_idx]
        out = []
        with torch.no_grad():
            for start in range(0, len(skills), batch_size):
                chunk = skills[start:start + batch_size]
                if self.ort_session is not None:
                    enc = self.tokenizer([title] * len(chunk), chunk, padding=True, truncation=True,
                                         max_length=self.cfg["max_len"], return_tensors="np")
                    feeds = {i.name: enc[i.name].astype(np.int64) for i in self.ort_session.get_inputs()}
                    logits = torch.from_numpy(self.ort_session.run(None, feeds)[0])
                else:
                    enc = self.tokenizer([title] * len(chunk), chunk, padding=True, truncation=True,
                                         max_length=self.cfg["max_len"], return_tensors="pt").to(self.device)
                    logits = self.cross_encoder(**enc).logits
                out.append(F.softmax(logits.float().cpu() + self.shift, dim=1).double())
        probs = torch.cat(out).numpy()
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

        res = self.rank(title)
        prob_of = {int(c): p for c, p in zip(res["pool_idx"], res["pool_probs"])}
        top_idx = res["order"][:n]
        probs = np.array([prob_of[int(i)] for i in top_idx])     # top n <= K always lies inside the pool
        labels = two_step_labels(probs, self.cfg["t_rel"], self.cfg["t_type"])
        return pd.DataFrame({
            "rank": np.arange(1, len(top_idx) + 1),
            "skill": [self.skills["skill_name"].iloc[i] for i in top_idx],
            "label": [LABEL_NAMES[int(l)] for l in labels],
            "P(core)": probs[:, 2].round(3),
            "P(contextual)": probs[:, 1].round(3),
            "P(not relevant)": probs[:, 0].round(3),
            "esco_uri": [self.skills["esco_uri"].iloc[i] for i in top_idx],
        })
