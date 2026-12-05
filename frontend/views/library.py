import pandas as pd
import streamlit as st

from frontend.api_client import ApiClient, ApiError
from frontend.constants import CATEGORIES, CATEGORY_SHORT
from frontend.selection import resolve_selection, selection_is_current
from frontend.theme import hero, note
from frontend.visitor import visitor_headers

api = ApiClient(headers_provider=visitor_headers)
STATUS_LABELS = {
    "ready": "✓ Ready",
    "processing": "⏳ Processing",
    "pending": "⏳ Queued",
    "failed": "✗ Failed",
}


@st.cache_data(ttl=300, show_spinner=False)
def _demo_config() -> dict:
    try:
        return api.config()
    except ApiError:
        return {"public_demo": False}


def _upload_panel() -> None:
    with st.container(border=True):
        st.markdown("**Add documents**")
        with st.form("upload", border=False, clear_on_submit=True):
            files = st.file_uploader(
                "PDF files", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed"
            )
            category = st.selectbox(
                "Document type",
                options=[None, *CATEGORIES],
                format_func=lambda c: "Detect automatically" if c is None else CATEGORIES[c],
            )
            submitted = st.form_submit_button(
                "Upload and index", type="primary", icon=":material/upload:"
            )
        if submitted and files:
            for f in files:
                try:
                    api.upload_document(f.name, f.getvalue(), category)
                    st.toast(f"Uploaded {f.name}: processing started", icon=":material/check:")
                except ApiError as exc:
                    st.error(f"{f.name}: {exc.message}", icon=":material/error:")
        config = _demo_config()
        if config.get("public_demo"):
            note(
                "<b>Public demo:</b> uploads are visible to everyone and removed after "
                f"{config['upload_ttl_hours']:g} h (max {config['uploads_per_day']} per day). "
                "Text-based PDFs only; <b>never upload patient information</b>."
            )
        else:
            note(
                "Text-based PDFs only (scanned images are rejected). Use open-access literature "
                "and <b>never upload documents containing patient information</b>."
            )


def _table_key() -> str:
    # Changing the key is the only way to clear a dataframe selection in Streamlit.
    return f"library_table_{st.session_state.get('library_table_version', 0)}"


def _clear_selection() -> None:
    st.session_state.library_table_version = st.session_state.get("library_table_version", 0) + 1
    st.session_state.library_selected = None
    st.session_state.library_ids_at_selection = None


def _on_select(key: str) -> None:
    """Resolve the clicked row to a document id against the rows the user actually saw."""
    rows = st.session_state[key].selection.rows
    shown = st.session_state.get("library_ids_shown", [])
    st.session_state.library_selected = resolve_selection(rows, shown)
    st.session_state.library_ids_at_selection = list(shown)


@st.fragment(run_every=4)
def _live_library() -> None:
    """Re-runs on its own every few seconds, so processing status updates without a reload."""
    try:
        data = api.list_documents()
    except ApiError as exc:
        st.error(exc.message, icon=":material/cloud_off:")
        return

    docs = data["items"]
    ready = [d for d in docs if d["status"] == "ready"]
    busy = [d for d in docs if d["status"] in ("pending", "processing")]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", len(docs))
    c2.metric("Ready", len(ready))
    c3.metric("Passages", sum(d["chunk_count"] or 0 for d in ready))
    c4.metric("Processing", len(busy))

    if not docs:
        note("Your library is empty. Upload a guideline or paper to get started.")
        return

    table = pd.DataFrame(
        [
            {
                "id": d["id"],
                "Status": STATUS_LABELS.get(d["status"], d["status"]),
                "Source": "\U0001f512 Corpus" if d.get("protected") else "Visitor",
                "Title": d["title"] or d["filename"],
                "Type": CATEGORY_SHORT.get(d["category"], "Other"),
                "Year": d["year"],
                "Passages": d["chunk_count"],
                "Problem": d["error"] or "",
            }
            for d in sorted(docs, key=lambda d: (d["title"] or d["filename"]).lower())
        ]
    )
    if not table["Problem"].any():
        table = table.drop(columns="Problem")
    demo = bool(_demo_config().get("public_demo"))
    if not demo:
        table = table.drop(columns="Source")
    ids = table["id"].tolist()
    if st.session_state.get("library_selected") and not selection_is_current(
        st.session_state.get("library_ids_at_selection"), ids
    ):
        # Rows changed since the click (refresh, re-sort, upload): never act on a stale position.
        _clear_selection()
    st.session_state.library_ids_shown = ids

    key = _table_key()
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_order=[c for c in table.columns if c != "id"],
        column_config={
            "Title": st.column_config.TextColumn(width="large"),
            "Type": st.column_config.TextColumn(width="small"),
            "Year": st.column_config.NumberColumn(format="%d", width="small"),
            "Passages": st.column_config.NumberColumn(width="small"),
            "Status": st.column_config.TextColumn(width="small"),
            "Source": st.column_config.TextColumn(
                width="small", help="Core corpus documents are protected in the public demo."
            ),
        },
        on_select=lambda: _on_select(key),
        selection_mode="single-row",
        key=key,
    )

    selected_id = st.session_state.get("library_selected")
    if not selected_id:
        return
    title = table.loc[table["id"] == selected_id, "Title"].iloc[0]
    if demo and table.loc[table["id"] == selected_id, "Source"].iloc[0] != "Visitor":
        st.caption(
            f"\u201c{title[:60]}\u201d is part of the core corpus, which is protected in the "
            "public demo."
        )
        return
    with st.popover(f"Remove \u201c{title[:60]}\u201d", icon=":material/delete:"):
        st.write("This deletes the PDF and its indexed passages. It cannot be undone.")
        if st.button("Delete permanently", type="primary"):
            try:
                api.delete_document(selected_id)
            except ApiError as exc:
                st.error(exc.message)
                return
            _clear_selection()
            st.toast("Document removed", icon=":material/delete:")
            st.rerun()


hero(
    "Library",
    "Your evidence base.",
    "Upload clinical guidelines, systematic reviews and research papers. Each one is parsed, "
    "split into passages and indexed for search; answers can only cite what is here.",
)
st.write("")
left, right = st.columns([1, 2.6], gap="large")
with left:
    _upload_panel()
with right:
    _live_library()
