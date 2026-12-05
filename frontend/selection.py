"""Row selection for live-refreshing tables.

Streamlit reports a table selection as row *positions*, and keeps it across reruns. A table
that refreshes (new uploads, titles filled in after processing, deletions) can change which
document sits at a position, so positions are resolved to document ids once, against the rows
the user actually saw, and the selection is dropped as soon as the visible rows change.
"""


def resolve_selection(rows: list[int], ids_shown: list[str]) -> str | None:
    """The id of the selected row, or None if nothing valid is selected."""
    if not rows or not 0 <= rows[0] < len(ids_shown):
        return None
    return ids_shown[rows[0]]


def selection_is_current(ids_at_selection: list[str] | None, current_ids: list[str]) -> bool:
    """A selection stays valid only while the table shows exactly the same rows, in order."""
    return ids_at_selection == current_ids
