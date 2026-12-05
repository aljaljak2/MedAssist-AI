import pandas as pd
import streamlit as st

from frontend.api_client import ApiClient, ApiError
from frontend.constants import CATEGORIES, CATEGORY_SHORT
from frontend.theme import hero, note

api = ApiClient()
STATUS_LABELS = {
    "ready": "✓ Ready",
    "processing": "⏳ Processing",
    "pending": "⏳ Queued",
    "failed": "✗ Failed",
}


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
        note(
            "Text-based PDFs only (scanned images are rejected). Use open-access literature "
            "and <b>never upload documents containing patient information</b>."
        )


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
    selection = st.dataframe(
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
        },
        on_select="rerun",
        selection_mode="single-row",
        key="library_table",
    )
    rows = selection.selection.rows if selection else []
    if rows:
        doc = table.iloc[rows[0]]
        with st.popover(f"Remove “{doc['Title'][:60]}”", icon=":material/delete:"):
            st.write("This deletes the PDF and its indexed passages. It cannot be undone.")
            if st.button("Delete permanently", type="primary"):
                try:
                    api.delete_document(doc["id"])
                    st.toast("Document removed", icon=":material/delete:")
                    st.rerun()
                except ApiError as exc:
                    st.error(exc.message)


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
