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

import io
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
PAGE_SIZE = 25
RATINGS = {
    "👍 relevant, type correct": "up",
    "👎 not relevant": "down",
    "🔄 relevant, wrong type": "wrong_type",
}
SORTS = {
    "Rank": (["rank"], [True]),
    "Skill A–Z": (["skill_key", "rank"], [True, True]),
    "Skill Z–A": (["skill_key", "rank"], [False, True]),
    "Type (core first)": (["type_order", "rank"], [True, True]),
}
TYPE_ORDER = {"core": 0, "contextual": 1, "not relevant": 2}
EXPORT_COLUMNS = ["rank", "skill", "label", "esco_uri"]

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


@st.cache_data
def get_job_titles() -> list[str]:
    """ESCO occupation names offered as suggestions (any other title can be typed as well)."""
    path = HERE / "job_titles.txt"
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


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


def export_files(table: pd.DataFrame, title: str) -> dict[str, tuple[bytes, str, str]]:
    """The full result in three formats: format -> (bytes, file name, MIME type)."""
    data = table[EXPORT_COLUMNS].rename(columns={"label": "type"})
    stem = "skills-" + "".join(c if c.isalnum() else "-" for c in title.lower()).strip("-")[:60]
    excel = io.BytesIO()
    data.to_excel(excel, index=False, sheet_name="skills")
    payload = {"job_title": title, "app_version": CFG["app_version"], "skills": data.to_dict("records")}
    return {
        "CSV": (data.to_csv(index=False).encode("utf-8-sig"), f"{stem}.csv", "text/csv"),
        "Excel": (excel.getvalue(), f"{stem}.xlsx",
                  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        "JSON": (json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"), f"{stem}.json",
                 "application/json"),
    }


def change_page(step: int, n_pages: int) -> None:
    st.session_state["page"] = min(max(st.session_state.get("page", 1) + step, 1), n_pages)


CFG, matcher = get_matcher()
LOCAL_LOG, LOCAL_LOCK = get_local_log()
K = int(CFG["K"])

st.markdown(
    f"""
# Job–skill matching (TalentCLEF 2026 Task B)

Student project (Natural Language Processing course, TUKE). Enter an English job title. The system ranks
9,052 ESCO skills: JobBERT-v2 retrieves {K} candidates, a cross-encoder decides whether each skill is **core**
(always needed), **contextual** (needed only in some variants of the job) or **not relevant**, and the candidates
are reranked. Please rate the results directly in the table and click *Save ratings*.

Feedback stores only the job title, the rated skills, your rating and optional comment — no personal data.
"""
)

with st.form("search"):
    col_title, col_button = st.columns([4, 1], vertical_alignment="bottom")
    title = col_title.selectbox(
        "Job title", options=get_job_titles(), index=None, accept_new_options=True,
        placeholder="Start typing, e.g. data scientist — pick a suggestion or use your own title")
    submitted = col_button.form_submit_button("Search", type="primary", width="stretch")

if submitted:
    title = (title or "").strip()
    if not title:
        st.error("Enter a job title.")
    else:
        with st.spinner("Ranking 9,052 skills…"):
            start = time.perf_counter()
            table = matcher.top(title, n=K)
            seconds = time.perf_counter() - start
        st.session_state["result"] = {"title": title, "rows": table.to_dict("records"), "seconds": seconds,
                                      "id": uuid.uuid4().hex[:8]}
        st.session_state["page"] = 1
        st.session_state["skill_filter"] = ""

result = st.session_state.get("result")
if result:
    table = pd.DataFrame(result["rows"])
    table["skill_key"] = table["skill"].str.lower()
    table["type_order"] = table["label"].map(TYPE_ORDER)
    counts = table["label"].value_counts()

    st.markdown(f"**{result['title']}** — {len(matcher.skills):,} ESCO skills ranked in "
                f"{result['seconds']:.1f} s. Showing the top {len(table)} in pages of {PAGE_SIZE}.")
    st.markdown(" · ".join(f"**{int(counts.get(label, 0))}** {label}" for label in TYPE_ORDER)
                + f" in the top {len(table)}")

    col_search, col_sort = st.columns([3, 2], vertical_alignment="bottom")
    query = col_search.text_input("Search in results", key="skill_filter",
                                  placeholder="e.g. python, safety, customer").strip()
    sort_by = col_sort.selectbox("Sort by", list(SORTS))

    columns, ascending = SORTS[sort_by]
    ordered = table.sort_values(columns, ascending=ascending, kind="stable").reset_index(drop=True)
    shown = ordered[ordered["skill_key"].str.contains(query.lower(), regex=False)] if query else ordered

    download_cols = st.columns([2, 1, 1, 1], vertical_alignment="center")
    download_cols[0].markdown(f"**Download all {len(ordered)} results** (current sorting)")
    for col, (name, (data, filename, mime)) in zip(download_cols[1:], export_files(ordered, result["title"]).items()):
        col.download_button(name, data=data, file_name=filename, mime=mime, width="stretch", on_click="ignore")

    if query:
        st.caption(f"{len(shown)} of {len(table)} skills contain “{query}”.")
    if shown.empty:
        st.info("No skill in the results matches your search.")
        st.stop()
    n_pages = -(-len(shown) // PAGE_SIZE)

    col_prev, col_page, col_next = st.columns([1, 2, 1], vertical_alignment="bottom")
    st.session_state["page"] = min(max(st.session_state.get("page", 1), 1), n_pages)
    col_prev.button("◀ Previous", width="stretch", on_click=change_page, args=(-1, n_pages),
                    disabled=st.session_state["page"] <= 1)
    col_page.selectbox("Page", list(range(1, n_pages + 1)), key="page",
                       format_func=lambda p: f"Page {p} of {n_pages}")
    col_next.button("Next ▶", width="stretch", on_click=change_page, args=(1, n_pages),
                    disabled=st.session_state["page"] >= n_pages)

    page = st.session_state["page"]
    view = shown.iloc[(page - 1) * PAGE_SIZE: page * PAGE_SIZE].copy()
    view["rating"] = None
    view["comment"] = ""

    form_key = f"ratings-{result['id']}-{sort_by}-{page}-{uuid.uuid5(uuid.NAMESPACE_URL, query).hex[:8]}"
    with st.form(form_key, clear_on_submit=True):
        edited = st.data_editor(
            view[["rank", "skill", "label", "rating", "comment"]],
            hide_index=True, width="stretch", num_rows="fixed",
            disabled=["rank", "skill", "label"],
            column_config={
                "rank": st.column_config.NumberColumn("Rank", width="small"),
                "skill": st.column_config.TextColumn("Skill", width="large"),
                "label": st.column_config.TextColumn("Type", width="small"),
                "rating": st.column_config.SelectboxColumn("Your rating", options=list(RATINGS), width="medium"),
                "comment": st.column_config.TextColumn("Comment (optional)", max_chars=500),
            },
        )
        saved = st.form_submit_button("Save ratings")
    st.caption("Ratings are saved per page: click *Save ratings* before you change the page, the sorting or the search.")

    if saved:
        rated = edited[edited["rating"].notna()]
        if rated.empty:
            st.error("Choose a rating for at least one skill.")
        else:
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            by_rank = table.set_index("rank")
            records = []
            for _, row in rated.iterrows():
                full = by_rank.loc[int(row["rank"])]
                records.append({
                    "timestamp_utc": now, "app_version": CFG["app_version"], "frontend": "streamlit",
                    "query": result["title"], "rank": int(row["rank"]), "skill": row["skill"],
                    "esco_uri": full["esco_uri"], "predicted_label": full["label"],
                    "p_core": float(full["P(core)"]), "p_contextual": float(full["P(contextual)"]),
                    "p_not_relevant": float(full["P(not relevant)"]),
                    "rating": RATINGS[row["rating"]],
                    "comment": "" if pd.isna(row["comment"]) else str(row["comment"]).strip()[:500],
                })
            with st.spinner("Saving…"):
                uploaded = store_feedback(records)
            if uploaded or not os.environ.get("FEEDBACK_REPO"):
                st.success(f"Thank you! Saved ratings: {len(records)}")
            else:
                st.warning("Your rating could not be saved right now. Please try again in a minute.")
