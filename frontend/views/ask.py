import streamlit as st

from frontend.api_client import ApiClient, ApiError
from frontend.constants import CATEGORIES, MODES
from frontend.render import answer_to_html, citation_card_html, esc
from frontend.theme import disclaimer, hero
from frontend.visitor import visitor_headers

EXAMPLES = [
    "How does tirzepatide compare with GLP-1 receptor agonists for HbA1c reduction?",
    "What blood pressure targets does the WHO guideline recommend?",
    "Does continuous glucose monitoring improve HbA1c in type 2 diabetes?",
    "How do hypertensive disorders of pregnancy affect later hypertension risk?",
]

api = ApiClient(headers_provider=visitor_headers)


def _use_example() -> None:
    choice = st.session_state.get("example")
    if choice:
        st.session_state.question = choice
        st.session_state.example = None


def _how_it_works() -> None:
    steps = [
        ("Retrieve", "Dense and keyword search over your library, reranked by relevance."),
        ("Ground", "The model sees only the retrieved passages, never the open web."),
        ("Cite", "Every claim links to a document, section and page you can verify."),
    ]
    st.html(
        '<div class="ma-card">'
        + "".join(
            f'<div class="ma-step"><span class="ma-step-num">{i}</span><div>'
            f'<div class="ma-step-title">{esc(title)}</div>'
            f'<div class="ma-step-text">{esc(text)}</div></div></div>'
            for i, (title, text) in enumerate(steps, start=1)
        )
        + "</div>"
    )


def _render_result(result: dict) -> None:
    answered = result["status"] == "answered"
    timings = result["timings"]
    seconds = (timings["retrieval_ms"] + timings["generation_ms"]) / 1000
    badge = (
        '<span class="ma-badge ok">✓ Grounded answer</span>'
        if answered
        else '<span class="ma-badge warn">○ Not enough evidence</span>'
    )
    meta = [MODES.get(result["mode"], result["mode"]), f"{seconds:.1f}s"]
    if result.get("model"):
        meta.insert(1, result["model"])
    st.html(
        f'<div style="display:flex;gap:.8rem;align-items:center;flex-wrap:wrap">{badge}'
        f'<span class="ma-meta">{" · ".join(esc(m) for m in meta)}</span></div>'
    )

    if not answered:
        st.html(
            '<div class="ma-card ma-answer"><p>The indexed documents do not contain enough '
            "evidence to answer this question, so no answer was generated.</p>"
            '<p class="ma-meta" style="font-family:Manrope,sans-serif">Try rephrasing with '
            "terms used in the literature, widening the filters, or adding relevant documents "
            "in the Library.</p></div>"
        )
        return

    st.html(f'<div class="ma-card ma-answer">{answer_to_html(result["answer"])}</div>')

    citations = result["citations"]
    st.subheader(f"Sources ({len(citations)})", anchor=False)
    columns = st.columns(2, gap="medium")
    for i, citation in enumerate(citations):
        with columns[i % 2]:
            st.html(citation_card_html(citation))
            with st.expander("Show cited passage"):
                st.html(
                    f'<div class="ma-answer" style="font-size:.95rem">{esc(citation["text"])}</div>'
                )


# Shareable links: /?q=<question> pre-fills the question and runs it once.
shared = st.query_params.get("q")
if shared and st.session_state.get("shared_q") != shared:
    st.session_state.shared_q = shared
    st.session_state.question = shared[:1000]
    st.session_state.run_shared = True

left, right = st.columns([1.45, 1], gap="large", vertical_alignment="center")
with left:
    hero(
        "Evidence-grounded answers",
        "Clinical questions, answered from your literature.",
        "Ask about the guidelines and papers in your library. Answers are built only from "
        "retrieved passages, and every statement is cited to the page it came from.",
    )
with right:
    _how_it_works()

st.write("")
with st.container(border=True):
    with st.form("ask", border=False):
        question = st.text_area(
            "Your question",
            key="question",
            placeholder="e.g. What are first-line drug classes for hypertension in adults?",
            height=96,
            max_chars=1000,
        )
        with st.expander("Search options"):
            c1, c2 = st.columns(2)
            mode = c1.segmented_control(
                "Retrieval mode",
                options=list(MODES),
                format_func=lambda m: MODES[m],
                default="hybrid_rerank",
                help="Hybrid + rerank is the most precise; see the Evaluation page.",
            )
            top_k = c2.slider("Passages given to the model", 3, 12, 6)
            c3, c4 = st.columns(2)
            categories = c3.multiselect(
                "Document types", options=list(CATEGORIES), format_func=lambda c: CATEGORIES[c]
            )
            years = c4.slider("Publication year", 2000, 2026, (2000, 2026))
        submitted = st.form_submit_button("Ask MedAssist", type="primary", icon=":material/search:")
    st.pills(
        "Try an example",
        EXAMPLES,
        key="example",
        on_change=_use_example,
        label_visibility="collapsed",
    )

if submitted or st.session_state.pop("run_shared", False):
    text = (st.session_state.get("question") or "").strip()
    if len(text) < 3:
        st.warning("Please enter a question of at least a few words.")
    else:
        filters: dict = {}
        if categories:
            filters["categories"] = categories
        if years != (2000, 2026):
            filters["year_from"], filters["year_to"] = years
        with st.spinner("Searching the literature and composing a cited answer..."):
            try:
                st.session_state.result = api.ask(text, mode=mode, top_k=top_k, filters=filters)
                st.query_params["q"] = text
                st.session_state.shared_q = text
            except ApiError as exc:
                st.session_state.result = None
                st.error(exc.message, icon=":material/error:")

if st.session_state.get("result"):
    st.write("")
    _render_result(st.session_state.result)

st.write("")
disclaimer()
