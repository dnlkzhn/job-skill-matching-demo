# Job–skill matching demo

Student project, Natural Language Processing course (TUKE). Interactive demo of the best
Phase 2 system from the repository
[Job-Skill-Matching-Ranking-and-Classification-Using-NLP-Approaches](https://github.com/TheDim0nu4/Job-Skill-Matching-Ranking-and-Classification-Using-NLP-Approaches),
deployed on Streamlit Community Cloud.

For an English job title the app ranks the 9,052 ESCO skills of the TalentCLEF 2026
Task B development corpus:

1. `TechWolf/JobBERT-v2` (zero-shot) scores all skills by cosine similarity
   (skill = mean of its alias embeddings) and keeps the top 500;
2. a fine-tuned JobBERT-v2 cross-encoder reads "job title [SEP] skill" and predicts
   P(not relevant), P(contextual), P(core);
3. the 500 candidates are reranked by `0.05 · cosine + 0.95 · (P(contextual) + 2·P(core))`;
4. the shown label uses the two-step thresholds tuned on the development `tune` queries.

The app shows all 500 reranked skills in pages of 25 and can sort them by rank, by name
or by type. Users rate skills directly in the table, can download the full result as CSV,
Excel or JSON, and get ESCO occupation names as suggestions while typing a job title
(any other title can be entered as well).

K = 500, α = 0.05 and the thresholds are the values selected in notebooks 10–11
(`config.json`). On the 152 held-out development `test` queries this pipeline gives
graded nDCG 0.7659 (zero-shot JobBERT: 0.7384), the same value as in the report.

## Files

| File | Content |
|---|---|
| `streamlit_app.py` | Streamlit interface and feedback logging |
| `pipeline.py` | retrieval, cross-encoder, reranking and labels (same steps as notebooks 08, 10, 11) |
| `config.json` | K, α, thresholds, prior-shift vector of the cross-encoder, model repo id |
| `skills.csv` | ESCO skills of the development corpus (id, URI, name, aliases) |
| `job_titles.txt` | 3,039 ESCO occupation names used as job title suggestions (first term per occupation in `jobid2terms.json` of the Task B training data) |
| `skill_embeddings.npy` | precomputed JobBERT-v2 mean-alias embeddings of the skills (9,052 × 1,024, float32), built with `phase2_data.encode_mean_aliases` |
| `requirements.txt` | pinned dependencies (CPU build of PyTorch) |
| `.streamlit/config.toml` | Streamlit settings (file watcher off, no usage statistics) |

## Configuration (Streamlit secrets or environment variables)

| Variable | Meaning |
|---|---|
| `MODEL_REPO` | Hugging Face repo id of the fine-tuned cross-encoder (default: `config.json`) |
| `HF_TOKEN` | token to read the private model repo and to write feedback |
| `FEEDBACK_REPO` | private Hugging Face dataset repo for feedback (each save is uploaded immediately as its own file) |

On Streamlit Community Cloud they are set in *App settings → Secrets*:

```toml
HF_TOKEN = "hf_..."
MODEL_REPO = "dnlkozhan/spj-jobbert-skill-cross-encoder"
FEEDBACK_REPO = "dnlkozhan/spj-skill-feedback"
```

Locally the same lines go into `.streamlit/secrets.toml`, which is ignored by git.
Inside a clone of the project repository the app can also load the cross-encoder from
`../models/phase2_cross_encoder_jobbert` (created by notebook 10).

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Feedback

Each rating stores the job title, the rated skill with its rank, predicted label and
probabilities, the rating (`up`, `down`, `wrong_type`), an optional comment and a UTC
timestamp — no personal data.
