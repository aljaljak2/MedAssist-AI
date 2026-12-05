"""Visual layer: CSS for the calm teal look and a few reusable page components.

Colors and Manrope come from .streamlit/config.toml; this adds Source Serif 4 for long-form
answer text, card styles, citation chips and status badges.
"""

import streamlit as st

PRIMARY = "#176B6B"
DARK = "#193238"
ACCENT = "#DCEFF1"
MUTED = "#5E7477"
BACKGROUND = "#F6FAFA"
# Ordinal ramp for retrieval modes (validated: monotone lightness, single hue, light end >= 2:1).
MODE_COLORS = {"semantic": "#7DBDB9", "hybrid": "#2F8F8B", "hybrid_rerank": "#145A5A"}

DISCLAIMER = (
    "Research support only. Answers are generated from the indexed literature and must be "
    "checked against the cited sources. Not a substitute for clinical judgment, diagnosis "
    "or individualized treatment. Do not enter patient-identifiable information."
)

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');

.block-container {{ padding-top: 5rem; max-width: 1120px; }}

.ma-eyebrow {{
  display: inline-flex; align-items: center; gap: .45rem; padding: .3rem .8rem;
  border-radius: 999px; background: {ACCENT}; color: {PRIMARY};
  font-size: .78rem; font-weight: 700; letter-spacing: .04em; text-transform: uppercase;
}}
.ma-hero h1 {{
  font-size: 2.6rem; line-height: 1.12; margin: .8rem 0 .6rem; color: {DARK};
  letter-spacing: -.02em;
}}
.ma-hero p {{
  font-family: 'Source Serif 4', Georgia, serif; font-size: 1.12rem; color: {MUTED};
  max-width: 44rem; margin: 0;
}}

.ma-card {{
  background: #FFFFFF; border: 1px solid #E1ECEE; border-radius: 1rem;
  padding: 1.4rem 1.6rem; box-shadow: 0 6px 24px rgba(25, 50, 56, .06);
}}
.ma-answer {{
  font-family: 'Source Serif 4', Georgia, serif; font-size: 1.08rem; line-height: 1.7;
  color: {DARK};
}}
.ma-answer p {{ margin: 0 0 .8rem; }}
.ma-answer ul, .ma-answer ol {{ margin: 0 0 .8rem 1.2rem; }}
.ma-answer li {{ margin-bottom: .35rem; }}

a.ma-cite {{
  display: inline-flex; align-items: center; justify-content: center;
  min-width: 1.35rem; height: 1.35rem; padding: 0 .3rem; margin: 0 .1rem;
  border-radius: .45rem; background: {ACCENT}; color: {PRIMARY} !important;
  font-family: 'Manrope', sans-serif; font-size: .72rem; font-weight: 700;
  text-decoration: none !important; vertical-align: .15em;
}}
a.ma-cite:hover {{ background: {PRIMARY}; color: #FFFFFF !important; }}

.ma-badge {{
  display: inline-flex; align-items: center; gap: .4rem; padding: .28rem .75rem;
  border-radius: 999px; font-size: .8rem; font-weight: 700;
}}
.ma-badge.ok {{ background: {ACCENT}; color: {PRIMARY}; }}
.ma-badge.warn {{ background: #FFF4E0; color: #7A4B00; }}
.ma-badge.neutral {{ background: #EEF3F4; color: {MUTED}; }}

.ma-meta {{ color: {MUTED}; font-size: .82rem; }}

.ma-source {{
  background: #FFFFFF; border: 1px solid #E1ECEE; border-radius: .9rem;
  padding: .9rem 1.1rem; margin-bottom: .2rem; scroll-margin-top: 5rem;
}}
.ma-source:target {{ border-color: {PRIMARY}; box-shadow: 0 0 0 3px {ACCENT}; }}
.ma-source-head {{ display: flex; gap: .8rem; align-items: flex-start; }}
.ma-source-num {{
  flex: none; display: inline-flex; align-items: center; justify-content: center;
  width: 1.7rem; height: 1.7rem; border-radius: .55rem; background: {PRIMARY};
  color: #FFFFFF; font-weight: 800; font-size: .82rem;
}}
.ma-source-title {{ font-weight: 700; color: {DARK}; line-height: 1.35; }}
.ma-source-meta {{ color: {MUTED}; font-size: .82rem; margin-top: .15rem; }}
.ma-source-loc {{
  display: flex; flex-wrap: wrap; gap: .4rem 1rem; margin: .6rem 0 0 2.5rem;
  color: {PRIMARY}; font-size: .8rem; font-weight: 600;
}}
.ma-source-loc a.ma-doi {{ color: {MUTED}; font-weight: 500; }}

.ma-note {{
  display: flex; gap: .7rem; align-items: flex-start; padding: .85rem 1.1rem;
  border: 1px solid #D3E3E5; border-radius: .9rem; background: #FFFFFF;
  color: {MUTED}; font-size: .86rem; line-height: 1.5;
}}
.ma-note b {{ color: {DARK}; }}

.ma-step {{ display: flex; gap: .8rem; align-items: flex-start; margin-bottom: .9rem; }}
.ma-step-num {{
  flex: none; width: 1.9rem; height: 1.9rem; border-radius: 999px;
  border: 2px solid {PRIMARY}; color: {PRIMARY}; font-weight: 800; font-size: .85rem;
  display: inline-flex; align-items: center; justify-content: center;
}}
.ma-step-title {{ font-weight: 700; color: {DARK}; }}
.ma-step-text {{ color: {MUTED}; font-size: .86rem; }}

[data-testid="stMetric"] {{
  background: #FFFFFF; border: 1px solid #E1ECEE; border-radius: 1rem;
  padding: .9rem 1.1rem;
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-weight: 600; }}
</style>
"""


def apply_theme() -> None:
    st.html(_CSS)


def hero(eyebrow: str, title: str, subtitle: str) -> None:
    from frontend.render import esc

    st.html(
        f'<div class="ma-hero"><span class="ma-eyebrow">{esc(eyebrow)}</span>'
        f"<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>"
    )


def note(text_html: str, icon: str = "ⓘ") -> None:
    """Small bordered note. ``text_html`` must already be safe (static strings only)."""
    st.html(f'<div class="ma-note"><span>{icon}</span><div>{text_html}</div></div>')


def disclaimer() -> None:
    note(f"<b>Not a clinical decision tool.</b> {DISCLAIMER}")
