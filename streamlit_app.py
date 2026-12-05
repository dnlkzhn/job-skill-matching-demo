"""Streamlit demo of the best Phase 2 system (JobBERT retrieval + cross-encoder reranking).

Same pipeline and feedback format as app.py (Gradio); only the interface differs.

Settings (Streamlit secrets or environment variables, all optional):
    MODEL_REPO     Hugging Face repo id of the fine-tuned cross-encoder
                   (default: config.json, then ../models/phase2_cross_encoder_jobbert)
    HF_TOKEN       token used to read a private model repo and to write feedback
    FEEDBACK_REPO  private dataset repo id; when set together with HF_TOKEN, the
                   feedback folder is uploaded there every 5 minutes
    FEEDBACK_DIR   local folder for feedback files (default: ./feedback)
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
SHOWN_COLUMNS = ["rank", "skill", "label", "P(core)", "P(contextual)", "P(not relevant)"]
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
def get_feedback_sink():
    """One feedback file per app process; uploaded to the dataset repo every 5 minutes if configured."""
    folder = Path(os.environ.get("FEEDBACK_DIR", HERE / "feedback"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"feedback-{uuid.uuid4().hex[:8]}.jsonl"
    lock = threading.Lock()
    if os.environ.get("HF_TOKEN") and os.environ.get("FEEDBACK_REPO"):
        from huggingface_hub import CommitScheduler

        scheduler = CommitScheduler(
            repo_id=os.environ["FEEDBACK_REPO"], repo_type="dataset", folder_path=folder,
            path_in_repo="data", every=5, private=True, token=os.environ["HF_TOKEN"],
        )
        lock = scheduler.lock
    return path, lock


CFG, matcher = get_matcher()
FEEDBACK_FILE, FEEDBACK_LOCK = get_feedback_sink()

st.markdown(
    """
# Job–skill matching (TalentCLEF 2026 Task B)

**SK:** Študentský projekt z predmetu Spracovanie prirodzeného jazyka (TUKE). Zadajte názov pracovnej pozície
v angličtine. Systém zoradí 9 052 zručností ESCO: model JobBERT-v2 vyberie 500 kandidátov, cross-encoder odhadne
pre každého pravdepodobnosť, že je zručnosť **core** (základná, potrebná vždy), **contextual** (potrebná iba
v niektorých variantoch povolania) alebo **not relevant**, a kandidáti sa podľa toho preusporiadajú.
Pomôžte nám ohodnotiť výsledky: vyberte zručnosti, zvoľte hodnotenie a kliknite na *Uložiť*.

**EN:** Student project (Natural Language Processing course, TUKE). Enter an English job title. The system ranks
9,052 ESCO skills: JobBERT-v2 retrieves 500 candidates, a cross-encoder estimates whether each skill is **core**
(always needed), **contextual** (needed only in some variants of the job) or **not relevant**, and the candidates
are reranked. Please rate the results: select skills, choose a rating and click *Save*.

Feedback stores only the job title, the rated skills, your rating and optional comment — no personal data.
"""
)

with st.form("search"):
    col_title, col_button = st.columns([4, 1], vertical_alignment="bottom")
    title = col_title.text_input("Názov pozície / job title", placeholder="e.g. data scientist")
    submitted = col_button.form_submit_button("Hľadať / Search", type="primary", width="stretch")
st.caption("Príklady / examples: " + ", ".join(EXAMPLES))

if submitted:
    title = (title or "").strip()
    if not title:
        st.error("Zadajte názov pracovnej pozície / enter a job title.")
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
    st.dataframe(table[SHOWN_COLUMNS], hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ("P(core)", "P(contextual)", "P(not relevant)")})

    st.markdown("### Hodnotenie / feedback")
    by_label = {f"{r['rank']}. {r['skill']}": r for r in result["rows"]}
    with st.form("feedback", clear_on_submit=True):
        selected = st.multiselect("Zručnosti na hodnotenie / skills to rate", list(by_label))
        rating = st.radio("Hodnotenie vybraných zručností / rating of the selected skills", list(RATINGS), index=None)
        comment = st.text_input("Komentár (nepovinný) / comment (optional)")
        saved = st.form_submit_button("Uložiť / Save")
    if saved:
        if not selected:
            st.error("Vyberte aspoň jednu zručnosť / select at least one skill.")
        elif rating is None:
            st.error("Vyberte hodnotenie / choose a rating.")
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
            with FEEDBACK_LOCK, open(FEEDBACK_FILE, "a", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            st.success(f"Ďakujeme! Uložené hodnotenia / saved ratings: {len(records)}")
