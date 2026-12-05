"""Identify the browser visitor for the API's per-visitor demo limits.

The UI calls the API from the server, so without this every visitor would share one limit.
Caddy sets X-Forwarded-For on the Streamlit connection (it replaces any client-supplied value),
so its first entry is the visitor's address.
"""

import streamlit as st


def visitor_headers() -> dict[str, str]:
    try:
        forwarded = st.context.headers.get("X-Forwarded-For") or ""
        ip = forwarded.split(",")[0].strip() or (st.context.ip_address or "")
    except Exception:  # outside a Streamlit session (tests, scripts)
        return {}
    return {"X-Client-IP": ip} if ip else {}
