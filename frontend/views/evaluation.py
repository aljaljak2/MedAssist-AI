import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from frontend.constants import MODES
from frontend.theme import DARK, MODE_COLORS, MUTED, hero, note

RESULTS_DIR = Path(
    os.environ.get(
        "EVAL_RESULTS_DIR", Path(__file__).resolve().parents[2] / "evaluation" / "results"
    )
)


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _retrieval_chart(summaries: list[dict]) -> None:
    rows = []
    for s in summaries:
        for metric, value in (
            ("Hit@1", s["hit_at"]["1"]),
            ("Hit@5", s["hit_at"]["5"]),
            ("MRR", s["mrr"]),
        ):
            rows.append({"Mode": MODES.get(s["mode"], s["mode"]), "Metric": metric, "Score": value})
    data = pd.DataFrame(rows)
    order = [MODES[m] for m in MODE_COLORS]
    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width={"band": 0.9})
        .encode(
            x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13)),
            xOffset=alt.XOffset("Mode:N", sort=order, scale=alt.Scale(paddingInner=0.08)),
            y=alt.Y(
                "Score:Q",
                title=None,
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".1f", tickCount=5, gridColor="#E6EEEF", domain=False),
            ),
            color=alt.Color(
                "Mode:N",
                sort=order,
                scale=alt.Scale(domain=order, range=list(MODE_COLORS.values())),
                legend=alt.Legend(orient="top", title=None, labelFontSize=13, symbolType="square"),
            ),
            tooltip=[
                alt.Tooltip("Mode:N"),
                alt.Tooltip("Metric:N"),
                alt.Tooltip("Score:Q", format=".3f"),
            ],
        )
        .properties(height=300)
        .configure_view(stroke=None)
        .configure_axis(labelColor=MUTED, tickColor="#E6EEEF", domainColor="#E6EEEF")
        .configure_legend(labelColor=DARK)
    )
    st.altair_chart(chart, width="stretch")


def _retrieval_table(summaries: list[dict]) -> None:
    table = pd.DataFrame(
        [
            {
                "Mode": MODES.get(s["mode"], s["mode"]),
                "Hit@1": s["hit_at"]["1"],
                "Hit@3": s["hit_at"]["3"],
                "Hit@5": s["hit_at"]["5"],
                "Hit@10": s["hit_at"]["10"],
                "MRR": s["mrr"],
                "Median latency (ms)": s["latency_p50_ms"],
            }
            for s in summaries
        ]
    )
    pct = st.column_config.NumberColumn(format="percent")
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Hit@1": pct,
            "Hit@3": pct,
            "Hit@5": pct,
            "Hit@10": pct,
            "MRR": st.column_config.NumberColumn(format="%.3f"),
            "Median latency (ms)": st.column_config.NumberColumn(format="%d"),
        },
    )


def _generation(report: dict) -> None:
    g = report["generation"]
    st.subheader("End-to-end answers", anchor=False)
    st.caption(f"Mode `{g['mode']}` with `{g['model']}`")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Answered", _pct(g["answer_rate"]), help=f"Of {g['in_scope']} answerable questions")
    c2.metric(
        "Refused",
        _pct(g["correct_refusal_rate"]),
        help=f"Of {g['out_of_scope']} out-of-scope questions",
    )
    c3.metric(
        "Key facts",
        _pct(g["fact_recall"]),
        help="Expected facts present (string check, a lower bound)",
    )
    c4.metric(
        "Right source",
        _pct(g["citation_doc_precision"]),
        help="Citations pointing to a gold document",
    )
    c5.metric("Latency p50", f"{g['latency_p50_ms'] / 1000:.1f}s")

    flagged = [
        r
        for r in report["generation_rows"]
        if (not r["out_of_scope"] and r["status"] != "answered")
        or (not r["out_of_scope"] and r["citation_support"] == 0)
        or (r["out_of_scope"] and r["status"] == "answered")
        or ((r["fact_recall"] is not None) and r["fact_recall"] < 1)
    ]
    if flagged:
        with st.expander(f"Cases to review ({len(flagged)})", icon=":material/flag:"):
            for r in flagged:
                st.markdown(f"**`{r['question_id']}`** ({r['status']})")
                st.text(r["answer"])


def _gate(report: dict) -> None:
    st.subheader("Relevance gate", anchor=False)
    st.caption(
        "If no reranked passage scores above the threshold, the question is refused before the "
        "LLM is called."
    )
    table = pd.DataFrame(
        [
            {
                "Threshold": g["threshold"],
                "In-scope refused": g["in_scope_gated"],
                "Relevant passages dropped": g["relevant_dropped"],
                "Out-of-scope refused early": g["out_of_scope_gated"],
            }
            for g in report["gate"]
        ]
    )
    pct = st.column_config.NumberColumn(format="percent")
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "In-scope refused": pct,
            "Relevant passages dropped": pct,
            "Out-of-scope refused early": pct,
        },
    )
    if report.get("recommended_gate") is not None:
        st.caption(f"Configured threshold: **{report['recommended_gate']:g}**")


hero(
    "Evaluation",
    "Measured, not assumed.",
    "Retrieval and answers are scored against a hand-checked question set: passages must "
    "contain the gold evidence, and out-of-scope questions must be refused.",
)
st.write("")

json_path = RESULTS_DIR / "latest.json"
md_path = RESULTS_DIR / "latest.md"
if json_path.exists():
    report = json.loads(json_path.read_text())
    cfg = report["config"]
    st.caption(
        f"Run {cfg['timestamp']} · {cfg['documents']} documents, {cfg['chunks']} passages "
        f"· {cfg['in_scope']} answerable + {cfg['out_of_scope']} out-of-scope questions"
    )
    with st.container(border=True):
        st.subheader("Retrieval quality by mode", anchor=False)
        st.caption(
            "Hit@k: share of questions with a gold passage in the top k. MRR: mean reciprocal "
            "rank of the first gold passage. All on a 0\u20131 scale; higher is better."
        )
        _retrieval_chart(report["retrieval"])
        with st.expander("Table view", icon=":material/table:"):
            _retrieval_table(report["retrieval"])
    st.write("")
    if report.get("generation"):
        with st.container(border=True):
            _generation(report)
        st.write("")
    if report.get("gate"):
        with st.container(border=True):
            _gate(report)
    st.write("")
    total = cfg["in_scope"] + cfg["out_of_scope"]
    note(
        f"Small set ({total} questions) written from the corpus, so absolute numbers are "
        "optimistic "
        "and differences of a few points are within noise. Reproduce with "
        "<code>uv run python scripts/evaluate.py --generation</code>."
    )
elif md_path.exists():
    st.markdown(md_path.read_text())
else:
    note(
        "No evaluation results yet. Run <code>uv run python scripts/evaluate.py</code> "
        "after ingesting the corpus."
    )
