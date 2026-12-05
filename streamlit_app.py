"""Streamlit demo of the best Phase 2 system (JobBERT retrieval + cross-encoder reranking).

Feedback is logged as JSON lines and uploaded to a private Hugging Face dataset.

Settings (Streamlit secrets or environment variables, all optional):
    MODEL_REPO     Hugging Face repo id of the fine-tuned cross-encoder
                   (default: config.json, then ../models/phase2_cross_encoder_jobbert)
    HF_TOKEN       token used to read a private model repo and to write feedback
                   (if unset, the local Hugging Face login is used)
    FEEDBACK_REPO  private dataset repo id; every saved rating batch is uploaded there
                   immediately as its own file data/<date>/<time>-<id>.jsonl
    FEEDBACK_DIR   local folder for a backup copy of all feedback (default: ./feedback)
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
TOP_N = 30
SHOWN_COLUMNS = ["rank", "skill", "label"]   # probabilities are logged with feedback, not shown
RATINGS = {
    "👍 relevant, type correct": "up",
    "👎 not relevant": "down",
    "🔄 relevant, but wrong type (core ↔ contextual)": "wrong_type",
}
EXAMPLES = ["data scientist", "nurse", "welder", "accountant", "software developer"]

st.set_page_config(page_title="Job–skill matching", page_icon="🧭", layout="wide")

# Streamlit secrets -> environment variables, so pipeline.py reads them the same way as on any other host.
try:
    for key in ("MODEL_REPO", "HF_TOKEN", "FEEDBACK_REPO", "FEEDBACK_DIR"):
        if key in st.secrets and not os.environ.get(key):
            os.environ[key] = str(st.secrets[key])
except Exception:  # no secrets file locally
    pass

from pipeline import SkillMatcher, load_config  # noqa: E402  (after the environment is set)


@st.cache_resource(show_spinner="Loading models (first start takes about a minute)…")
def get_matcher():
    cfg = load_config()
    return cfg, SkillMatcher(config=cfg)


@st.cache_resource
def get_local_log():
    """Backup copy of all feedback of this app process (lost on restart; the dataset upload is the record)."""
    folder = Path(os.environ.get("FEEDBACK_DIR", HERE / "feedback"))
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"feedback-{uuid.uuid4().hex[:8]}.jsonl", threading.Lock()


def store_feedback(records: list[dict]) -> bool:
    """Append to the local log and upload the batch at once; True if the upload succeeded."""
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")
    with LOCAL_LOCK, open(LOCAL_LOG, "ab") as handle:
        handle.write(payload)
    repo = os.environ.get("FEEDBACK_REPO")
    if not repo:
        return False
    from huggingface_hub import HfApi

    now = datetime.now(timezone.utc)
    path_in_repo = f"data/{now:%Y-%m-%d}/{now:%H%M%S}-{uuid.uuid4().hex[:8]}.jsonl"   # one file per save: no conflicts
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    for attempt in range(2):
        try:
            api.upload_file(path_or_fileobj=payload, path_in_repo=path_in_repo, repo_id=repo,
                            repo_type="dataset", commit_message=f"feedback: {len(records)} rating(s)")
            return True
        except Exception as error:  # network / rate limit: retry once, then keep the local copy only
            print(f"feedback upload failed (attempt {attempt + 1}): {error!r}", flush=True)
            time.sleep(1)
    return False


CFG, matcher = get_matcher()
LOCAL_LOG, LOCAL_LOCK = get_local_log()

st.markdown(
    """
# Job–skill matching (TalentCLEF 2026 Task B)

Student project (Natural Language Processing course, TUKE). Enter an English job title. The system ranks
9,052 ESCO skills: JobBERT-v2 retrieves 500 candidates, a cross-encoder decides whether each skill is **core**
(always needed), **contextual** (needed only in some variants of the job) or **not relevant**, and the candidates
are reranked. Please rate the results: select skills, choose a rating and click *Save*.

Feedback stores only the job title, the rated skills, your rating and optional comment — no personal data.
"""
)

with st.form("search"):
    col_title, col_button = st.columns([4, 1], vertical_alignment="bottom")
    title = col_title.text_input("Job title", placeholder="e.g. data scientist")
    submitted = col_button.form_submit_button("Search", type="primary", width="stretch")
st.caption("Examples: " + ", ".join(EXAMPLES))

if submitted:
    title = (title or "").strip()
    if not title:
        st.error("Enter a job title.")
    else:
        with st.spinner("Ranking 9,052 skills…"):
            start = time.perf_counter()
            table = matcher.top(title, n=TOP_N)
            seconds = time.perf_counter() - start
        st.session_state["result"] = {"title": title, "rows": table.to_dict("records"), "seconds": seconds}

result = st.session_state.get("result")
if result:
    import pandas as pd

    table = pd.DataFrame(result["rows"])
    st.markdown(f"**{result['title']}** — {len(matcher.skills):,} ESCO skills ranked in "
                f"{result['seconds']:.1f} s. Showing the top {TOP_N}.")
    st.dataframe(table[SHOWN_COLUMNS], hide_index=True, width="stretch")

    st.markdown("### Feedback")
    by_label = {f"{r['rank']}. {r['skill']}": r for r in result["rows"]}
    with st.form("feedback", clear_on_submit=True):
        selected = st.multiselect("Skills to rate", list(by_label))
        rating = st.radio("Rating of the selected skills", list(RATINGS), index=None)
        comment = st.text_input("Comment (optional)")
        saved = st.form_submit_button("Save")
    if saved:
        if not selected:
            st.error("Select at least one skill.")
        elif rating is None:
            st.error("Choose a rating.")
        else:
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            records = [{
                "timestamp_utc": now, "app_version": CFG["app_version"], "frontend": "streamlit",
                "query": result["title"], "rank": int(row["rank"]), "skill": row["skill"],
                "esco_uri": row["esco_uri"], "predicted_label": row["label"],
                "p_core": float(row["P(core)"]), "p_contextual": float(row["P(contextual)"]),
                "p_not_relevant": float(row["P(not relevant)"]),
                "rating": RATINGS[rating], "comment": (comment or "").strip()[:500],
            } for row in (by_label[item] for item in selected)]
            with st.spinner("Saving…"):
                uploaded = store_feedback(records)
            if uploaded or not os.environ.get("FEEDBACK_REPO"):
                st.success(f"Thank you! Saved ratings: {len(records)}")
            else:
                st.warning("Your rating could not be saved right now. Please try again in a minute.")
