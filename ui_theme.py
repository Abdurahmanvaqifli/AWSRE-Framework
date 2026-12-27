"""
AWSRE visual style: academic, set like a thesis rather than a product page.

- Headings in Source Serif 4 (bundled with Streamlit as "Source Serif"),
  body text in Streamlit's own Source Sans: one superfamily, serif for structure.
- One accent colour (ink blue), white page, grey hairlines, small corner radius.
- Streamlit's toolbar, footer and sidebar are hidden; the language switch sits
  in the masthead.
- Altair charts get the same fonts and muted axes (theme "awsre").

Colours used by charts live here so every page draws with the same palette.
"""

from __future__ import annotations

import html

import altair as alt
import streamlit as st

from i18n import get_lang, language_selector, t

INK = "#1B1F27"
MUTED = "#5B6472"
ACCENT = "#1D3F6E"      # ink blue: the only interface accent
ACCENT_TINT = "#C5D0DF"
SECOND = "#9A5B13"      # dark amber: second data series only
RULE = "#D8DCE2"
PANEL = "#F3F4F6"
NEGATIVE = "#8A2B2B"   # verdict "not found" only

# Categorical palette for charts (method colours), accent first.
PALETTE = [ACCENT, SECOND, "#4F7A5A", "#7A4A7E", "#6B7380", "#4C7BA8"]

SERIF = '"Source Serif", "Source Serif 4", Georgia, "Times New Roman", serif'
SANS = '"Source Sans", "Source Sans Pro", "Helvetica Neue", Arial, sans-serif'


_CSS = f"""
<style>
/* ---- Streamlit chrome: toolbar, footer, sidebar ---- */
header[data-testid="stHeader"] {{ display: none; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"],
footer, #MainMenu {{ display: none !important; }}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {{ display: none !important; }}

/* ---- page column ---- */
.block-container, [data-testid="stMainBlockContainer"] {{
    max-width: 920px;
    padding-top: 2.4rem;
    padding-bottom: 5rem;
}}
html, body, [data-testid="stAppViewContainer"] {{
    font-feature-settings: "kern", "liga";
}}
p, li {{ line-height: 1.6; }}

/* ---- headings ---- */
h1, h2, h3, h4, h5 {{
    font-family: {SERIF} !important;
    color: {INK};
    letter-spacing: 0;
}}
h1 {{ font-weight: 600 !important; }}
h2, h3 {{ font-weight: 600 !important; }}
[data-testid="stHeading"] h3, [data-testid="stHeading"] h2 {{
    font-size: 1.45rem;
    padding-top: 1.6rem;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid {RULE};
    margin-bottom: 0.6rem;
}}
h4 {{ font-size: 1.12rem !important; font-weight: 600 !important; padding-top: 0.9rem; }}

/* ---- language switch, top right ---- */
.st-key-awsre_lang_widget {{ align-items: flex-end; margin-bottom: -1.6rem; }}
.st-key-awsre_lang_widget [role="radiogroup"] {{ justify-content: flex-end; }}
.st-key-awsre_lang_widget label p {{ font-size: 0.88rem; color: {MUTED}; }}

/* ---- masthead ---- */
.awsre-masthead {{ padding-bottom: 1.1rem; border-bottom: 1px solid {INK}; margin-bottom: 0.4rem; }}
.awsre-masthead .awsre-title {{
    font-family: {SERIF};
    font-size: 2.7rem !important;
    font-weight: 650 !important;
    line-height: 1.05;
    color: {INK};
    margin: 0;
    font-variation-settings: "opsz" 60;
}}
.awsre-masthead .awsre-fullname {{
    font-family: {SERIF};
    font-style: italic;
    font-size: 1.18rem;
    color: {INK};
    margin: 0.35rem 0 0.9rem 0;
}}
.awsre-masthead .awsre-byline {{
    font-size: 0.92rem;
    color: {MUTED};
    line-height: 1.5;
    margin: 0;
}}
.awsre-lead {{
    font-family: {SERIF};
    font-size: 1.08rem;
    line-height: 1.6;
    color: {INK};
    max-width: 40em;
    margin: 0.9rem 0 1.4rem 0;
}}

/* ---- tabs: plain section names with an underline ---- */
[data-baseweb="tab-list"] {{ gap: 1.8rem; border-bottom: 1px solid {RULE}; }}
[data-baseweb="tab"] {{ padding-left: 0; padding-right: 0; height: auto; padding-bottom: 0.55rem; }}
[data-baseweb="tab"] p {{ font-family: {SERIF}; font-size: 1.05rem; color: {MUTED}; }}
[data-baseweb="tab"][aria-selected="true"] p {{ color: {INK}; font-weight: 600; }}
[data-baseweb="tab-highlight"] {{ background-color: {ACCENT}; height: 2px; }}
[data-baseweb="tab-border"] {{ display: none; }}

/* ---- captions read like figure notes ---- */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
    color: {MUTED} !important;
    opacity: 1 !important;
    font-size: 0.86rem;
    line-height: 1.5;
}}

/* ---- buttons ---- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
    border-radius: 3px;
    font-weight: 600;
    box-shadow: none;
}}
.stButton > button[kind="secondary"], .stDownloadButton > button[kind="secondary"] {{
    border: 1px solid {ACCENT};
    color: {ACCENT};
    background: #FFFFFF;
}}
.stButton > button[kind="secondary"]:hover, .stDownloadButton > button[kind="secondary"]:hover {{
    background: {PANEL};
}}
button:focus-visible, [role="tab"]:focus-visible, input:focus-visible, summary:focus-visible {{
    outline: 2px solid {ACCENT} !important;
    outline-offset: 2px;
}}

/* ---- metrics: small label, serif figure ---- */
[data-testid="stMetric"] {{ border-top: 1px solid {RULE}; padding-top: 0.5rem; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: 0.85rem; }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{
    font-family: {SERIF} !important;
    font-weight: 500;
    font-size: 1.7rem;
    font-variant-numeric: tabular-nums lining-nums;
}}

/* ---- expanders: hairline frame, no shadow ---- */
[data-testid="stExpander"] details {{ border: 1px solid {RULE}; border-radius: 3px; box-shadow: none; }}
[data-testid="stExpander"] summary p {{ font-weight: 600; }}

/* ---- notes (info / success / warning / error): rule on the left ---- */
[data-testid="stAlert"] > div {{
    border-radius: 0;
    border-left: 3px solid currentColor;
    background-color: {PANEL};
}}
[data-testid="stAlert"] [data-testid="stAlertContentInfo"],
[data-testid="stAlert"] [data-testid="stAlertContentSuccess"] {{ color: {INK}; }}

/* ---- dividers: the section heading already carries the rule ---- */
hr {{ border: none !important; margin: 0.8rem 0 !important; }}

/* ---- slider numbers in the text face, not monospace ---- */
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {{
    font-family: {SANS} !important;
}}

/* ---- tables and images ---- */
[data-testid="stDataFrame"], [data-testid="stTable"] {{ font-variant-numeric: tabular-nums; }}
[data-testid="stImageCaption"] {{ color: {MUTED}; font-size: 0.82rem; }}

/* ---- verdict of a check: one clear line first ---- */
.awsre-verdict {{ border-left: 4px solid {ACCENT}; background: {PANEL}; padding: 0.9rem 1.1rem; margin: 0.4rem 0 1rem 0; }}
.awsre-verdict.negative {{ border-left-color: {NEGATIVE}; }}
.awsre-verdict.neutral {{ border-left-color: {MUTED}; }}
.awsre-verdict .awsre-verdict-title {{
    font-family: {SERIF}; font-size: 1.5rem; font-weight: 600; color: {INK}; margin: 0; line-height: 1.25;
}}
.awsre-verdict .awsre-verdict-detail {{ color: {MUTED}; font-size: 0.95rem; margin: 0.3rem 0 0 0; }}

/* ---- abstract block ---- */
.awsre-abstract {{ margin: 1.2rem 0 0.6rem 0; padding: 0 0 1rem 0; border-bottom: 1px solid {RULE}; }}
.awsre-abstract .awsre-abstract-head {{ font-family: {SERIF}; font-weight: 600; font-size: 1.05rem; margin: 0 0 0.3rem 0; }}
.awsre-abstract p {{ font-family: {SERIF}; font-size: 1.02rem; line-height: 1.65; color: {INK}; max-width: 44em; margin: 0; }}

@media (max-width: 640px) {{
    .awsre-masthead .awsre-title {{ font-size: 2.1rem; }}
    [data-baseweb="tab-list"] {{ gap: 1.1rem; overflow-x: auto; }}
}}
@media (prefers-reduced-motion: reduce) {{
    * {{ transition: none !important; animation: none !important; }}
}}
</style>
"""


# Streamlit's own widget texts (file uploader etc.) are English only in 1.46
# and cannot be set from Python, so on the Azerbaijani page they are hidden
# with font-size 0 and the Azerbaijani text is drawn in their place.
_AZ_WIDGET_CSS = """
<style>
[data-testid="stFileUploaderDropzoneInstructions"] > div > span { font-size: 0; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > span::after {
    content: "Faylları bura sürüşdürüb atın"; font-size: 1rem;
}
[data-testid="stFileUploaderDropzone"]:not(:has(input[multiple])) [data-testid="stFileUploaderDropzoneInstructions"] > div > span::after {
    content: "Faylı bura sürüşdürüb atın";
}
[data-testid="stFileUploaderDropzoneInstructions"] > div > small { font-size: 0; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > small::after {
    content: "Hər fayl ən çox 25 MB • PNG, JPG, JPEG, BMP, TIF, TIFF, WEBP"; font-size: 0.875rem;
}
[data-testid="stFileUploaderDropzone"]:not(:has(input[accept*=".webp"])) [data-testid="stFileUploaderDropzoneInstructions"] > div > small::after {
    content: "Hər fayl ən çox 25 MB • PNG, JPG, JPEG, BMP";
}
[data-testid="stFileUploaderDropzone"] > button[data-testid="stBaseButton-secondary"] { font-size: 0; white-space: nowrap; }
[data-testid="stFileUploaderDropzone"] > button[data-testid="stBaseButton-secondary"]::after {
    content: "Fayl seçin"; font-size: 1rem;
}
[data-testid="stFileUploaderPagination"] > small { visibility: hidden; }
[data-testid="InputInstructions"] { display: none; }
</style>
"""


def _altair_theme():
    return {
        "config": {
            "font": SANS,
            "background": "#FFFFFF",
            "view": {"stroke": None},
            "title": {"font": SERIF, "fontWeight": 600, "fontSize": 14, "color": INK, "anchor": "start"},
            "axis": {
                "labelColor": MUTED,
                "titleColor": INK,
                "titleFontWeight": 500,
                "labelFontSize": 11,
                "titleFontSize": 12,
                "domainColor": "#9AA1AB",
                "tickColor": "#9AA1AB",
                "gridColor": "#ECEEF1",
            },
            "legend": {"labelColor": INK, "titleColor": MUTED, "titleFontWeight": 500, "symbolType": "circle"},
            "range": {"category": PALETTE},
            "bar": {"color": ACCENT},
            "line": {"color": ACCENT},
            "point": {"color": ACCENT},
        }
    }


def _register_altair_theme() -> None:
    try:
        alt.themes.register("awsre", _altair_theme)
        alt.themes.enable("awsre")
    except Exception:  # newer Altair moves themes to alt.theme
        try:
            alt.theme.register("awsre", enable=True)(_altair_theme)
        except Exception:
            pass


def apply_theme() -> None:
    """Inject the stylesheet and the chart theme. Call once per run, first."""
    st.markdown(_CSS, unsafe_allow_html=True)
    if get_lang() == "az":
        st.markdown(_AZ_WIDGET_CSS, unsafe_allow_html=True)
    _register_altair_theme()
    st.session_state["_awsre_figure_number"] = 0


def masthead() -> None:
    """Title block like a thesis title page, under a small AZ/EN switch."""
    language_selector(st.container(), horizontal=True)
    st.markdown(
        '<div class="awsre-masthead">'
        '<p class="awsre-title">AWSRE</p>'
        f'<p class="awsre-fullname">{t("Adaptive Watermarking Strategy Recommendation Engine", "Adaptiv su nişanlama strategiyası tövsiyə sistemi")}</p>'
        f'<p class="awsre-byline">{t("Experimental software of the PhD dissertation “Methods for creating and embedding invisible watermarks in graphic images”.", "“Qrafik təsvirlər üçün gizli su nişanlarının yaradılması və yeridilməsi üsulları” fəlsəfə doktoru dissertasiyasının eksperimental proqram təminatı.")}<br>'
        f'{t("Abdurahman Vagifli, Azerbaijan Technical University, Baku, 2026", "Abdurahman Vaqifli, Azərbaycan Texniki Universiteti, Bakı, 2026")}</p>'
        "</div>",
        unsafe_allow_html=True,
    )


def lead(text: str) -> None:
    """One short introductory paragraph under the masthead."""
    st.markdown(f'<p class="awsre-lead">{text}</p>', unsafe_allow_html=True)


def figure_caption(text: str) -> None:
    """Caption under a chart, numbered in order of appearance: "Şəkil 3. ..."."""
    number = st.session_state.get("_awsre_figure_number", 0) + 1
    st.session_state["_awsre_figure_number"] = number
    st.caption(t("**Figure {n}.** ", "**Şəkil {n}.** ").format(n=number) + text)


def verdict(title: str, detail: str = "", kind: str = "positive") -> None:
    """The one-line result of a check, shown before any details.
    kind: positive, negative or neutral. title/detail are the site's own text."""
    css_class = {"positive": "", "negative": " negative", "neutral": " neutral"}.get(kind, "")
    detail_html = f'<p class="awsre-verdict-detail">{html.escape(detail)}</p>' if detail else ""
    st.markdown(
        f'<div class="awsre-verdict{css_class}"><p class="awsre-verdict-title">{html.escape(title)}</p>{detail_html}</div>',
        unsafe_allow_html=True,
    )


def abstract(heading: str, text: str) -> None:
    """Abstract-style summary paragraph (site text only)."""
    st.markdown(
        f'<div class="awsre-abstract"><p class="awsre-abstract-head">{html.escape(heading)}</p>'
        f"<p>{html.escape(text)}</p></div>",
        unsafe_allow_html=True,
    )
