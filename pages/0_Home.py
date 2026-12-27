"""
AWSRE Framework
Home page: the simple, product-style workflow.

Two actions, like commercial invisible-watermark tools:

    Protect  one or more photos -> AWSRE picks the strategy for EACH photo
             -> download the protected photos
    Verify   suspect photo + original -> watermark found / not found

Author record: Protect also writes who (typed name), when, which method and
alpha into the PNG's metadata, signed with HMAC-SHA256 (core/provenance.py).
Verify reads it from the photo alone, before the watermark check. It is
lost when the file is re-saved, screenshotted or uploaded to social media.

(The robust blind mode from research/robust_tiled and core/robust_watermark.py
is no longer shown on the site; the code is kept for future work.)

For every protected photo the page also shows the scientific part:
the predicted outcome of all strategies, why one was chosen, the prediction
checked against a real measurement (16 training attacks), robustness per
attack, and the watermark extracted before and after attacks. Other
strategies are measured only when the user asks to compare with them.

Everything runs through core/protect.py and core/recommender.py, which use
the trained models and the weight-free Pareto + ideal-point rule.
"""

from __future__ import annotations

import io
import zipfile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from core.protect import (
    FOUND_BER_THRESHOLD,
    MIN_SIDE,
    TRAINING_ATTACKS,
    default_mark,
    mark_from_image,
    measure_candidate,
    protect,
    verify,
)
from core.lab import (
    LAB_ATTACKS,
    LAB_ATTACKS_BY_KEY,
    attack_sweep,
    comparison_frame,
    difference_map,
    embed_luma,
    fingerprint_json,
    new_session_id,
    run_attack,
    run_fingerprint,
    wpsnr,
)
from core.domain_priority import DOMAIN_CONTEXTS, DOMAIN_CONTEXTS_BY_KEY, DOMAIN_METHOD, choose_alpha, measure_alphas
from core.dynamic_alpha import (
    FIXED_ALPHA,
    GRAPH_4_5_7,
    POOL,
    REGIMES,
    REGIMES_BY_KEY,
    STEPS_PER_REGIME,
    TABLE_4_5_7,
    choose_dynamic,
    measure_pool,
    simulate,
)
from core.methods_compare import ALL_METHODS, compare_methods
from core.privacy import TABLE_4_7_3, privacy_report
from core.priorities import explain_choice, priority_picks
from core.protect import measure_strategy
from core.provenance import make_record, png_with_record, read_record
from core.report import now_local_text, results_csv, results_pdf
from core.watermark_bank import BANK_BY_FILE, WATERMARK_BANK, bank_mark
from core.recommender import MODEL_SUMMARY, TRAINED_ALPHAS, TRAINED_METHODS
from core.recommender import load_models as _load_models_uncached
from i18n import t
from research_results import show_research_results
from dissertation_page import show_dissertation
from ui_theme import ACCENT, ACCENT_TINT, INK, PALETTE, SECOND, figure_caption, lead, verdict

try:
    st.set_page_config(page_title="AWSRE", page_icon="assets/favicon.png", layout="centered")
except st.errors.StreamlitAPIException:
    pass

TEAL = ACCENT  # name kept from the old teal theme
ORANGE = SECOND
PHOTO_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"]

# Photos larger than this are refused (memory and time on the free server).
MAX_PIXELS = 24_000_000

# Demo photos bundled with scikit-image (public-domain / CC0 images), so the
# site works without uploading anything, e.g. on a weak connection.
SAMPLE_PHOTOS = {
    "astronaut": ("Astronaut (512×512)", "Astronavt (512×512)"),
    "coffee": ("Coffee cup (600×400)", "Qəhvə fincanı (600×400)"),
    "chelsea": ("Cat (451×300)", "Pişik (451×300)"),
    "rocket": ("Rocket (640×427)", "Raket (640×427)"),
}


@st.cache_data(show_spinner=False)
def sample_photo(name: str) -> np.ndarray:
    import skimage.data

    return np.asarray(getattr(skimage.data, name)(), dtype=np.uint8)


# ============================================================
# HELPERS
# ============================================================

@st.cache_resource(show_spinner=False)
def load_models():
    return _load_models_uncached()


def _pareto_hit_text() -> str:
    """Pareto hit rate of the models in use: from model_summary.json for the
    5-method models; for the 3-method models the dissertation's mean over
    30 repeated splits (Table 4.6.12: 96.52 +- 0.91%)."""
    rate = ((MODEL_SUMMARY or {}).get("recommendation") or {}).get("pareto_hit_rate")
    return f"{100 * rate:.1f}%" if rate is not None else "96.5%"


def read_rgb(uploaded) -> np.ndarray:
    return np.asarray(Image.open(uploaded).convert("RGB"), dtype=np.uint8)


def png_bytes(rgb: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def zip_bytes(entries) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for entry in entries:
            stem = entry["name"].rsplit(".", 1)[0]
            archive.writestr(f"{stem}_awsre.png", protected_png(entry))
    return buffer.getvalue()


def protected_png(entry) -> bytes:
    """The protected photo as PNG, with the signed author record attached
    (core/provenance.py). The record is made once, when the photo is
    protected, so its date is the protection time."""
    if entry.get("png") is None:
        entry["png"] = png_with_record(entry["result"].protected, entry["record"])
    return entry["png"]


def mark_preview(mark: np.ndarray) -> np.ndarray:
    return (np.kron(mark, np.ones((4, 4), dtype=np.uint8)) * 255).astype(np.uint8)


def attack_label(attack: str, parameter: float) -> str:
    labels = {
        "jpeg": t("JPEG q{p:g}", "JPEG q{p:g}"),
        "gaussian_noise": t("Noise σ{p:g}", "Küy σ{p:g}"),
        "gaussian_blur": t("Blur k{p:g}", "Bulanıqlıq k{p:g}"),
        "crop": t("Crop {p:.0%}", "Kəsmə {p:.0%}"),
        "rotation": t("Rotation {p:g}°", "Fırlatma {p:g}°"),
        "brightness": t("Brightness {p:+g}", "Parlaqlıq {p:+g}"),
        "contrast": t("Contrast {p:+g}", "Kontrast {p:+g}"),
        "salt_pepper": t("Salt & pepper {p:.1%}", "Duz-istiot {p:.1%}"),
        "scale": t("Scale ×{p:g}", "Miqyas ×{p:g}"),
        "gamma": t("Gamma {p:g}", "Qamma {p:g}"),
        "sharpen": t("Sharpen {p:g}", "Kəskinləşdirmə {p:g}"),
    }
    return labels.get(attack, attack + " {p:g}").format(p=parameter)


def strategy_name(row) -> str:
    return ("★ " if row.is_awsre else "") + f"{row.method}, α = {row.alpha:g}"


MARK_DEFAULT = "default"
MARK_OWN = "own"


def mark_option_label(option: str) -> str:
    if option == MARK_DEFAULT:
        return t("Built-in \"AW\" mark", "Daxili \"AW\" nişanı")
    if option == MARK_OWN:
        return t("My own logo (upload)", "Öz loqom (yüklə)")
    mark = BANK_BY_FILE[option]
    return t(
        "Bank No. {n}: {kind} ({params})", "Bank № {n}: {kind} ({params})"
    ).format(n=mark.number, kind=t(mark.kind_en, mark.kind_az), params=t(mark.params_en, mark.params_az))


def custom_mark_input(key: str):
    """Watermark choice: the built-in mark, one of the dissertation's 13
    bank marks (Table 2.1.1) or an uploaded logo. Returns (mark, is_custom)."""
    with st.expander(t("Watermark (default: \"AW\")", "Su nişanı (standart: \"AW\")")):
        option = st.selectbox(
            t("Which mark to hide", "Hansı nişan gizlədilsin"),
            [MARK_DEFAULT, *[mark.file for mark in WATERMARK_BANK], MARK_OWN],
            format_func=mark_option_label,
            key=f"{key}_choice",
            help=t(
                "The 13 marks of the dissertation's watermark bank (Table 2.1.1, Appendix G) "
                "or your own logo. Verify needs the same mark that was used in Protect.",
                "Dissertasiyanın su nişanı bankının 13 nişanı (Cədvəl 2.1.1, Əlavə G) və ya öz "
                "loqonuz. Yoxlama üçün \"Qoru\"da istifadə olunan eyni nişan seçilməlidir.",
            ),
        )
        logo = None
        if option == MARK_OWN:
            logo = st.file_uploader(
                t("Logo image", "Loqo şəkli"),
                type=["png", "jpg", "jpeg", "bmp"],
                key=key,
            )
        if logo is not None:
            mark = mark_from_image(np.asarray(Image.open(logo).convert("L")))
        elif option in BANK_BY_FILE:
            mark = bank_mark(option)
        else:
            mark = default_mark()
        st.image(
            mark_preview(mark),
            caption=t("What gets hidden (32×32)", "Gizlədilən nişan (32×32)"),
            width=128,
        )
        st.caption(
            t(
                "Bold, simple marks work best. Thin text disappears at 32×32 "
                "(e.g. bank No. 8).",
                "Qalın, sadə nişanlar ən yaxşısıdır. Nazik yazı 32×32-də itir "
                "(məs. bank № 8).",
            )
        )
    return mark, option != MARK_DEFAULT


# ============================================================
# AUTHOR RECORD (PNG metadata, core/provenance.py)
# ============================================================

METADATA_WARNING = (
    "The record lives in the file, not in the pixels. A screenshot, re-saving "
    "in another program, converting to JPEG, or uploading to social media "
    "(Instagram, WhatsApp, Facebook...) usually deletes it. The invisible "
    "watermark is what stays in the pixels.",
    "Bu qeyd piksellərdə deyil, faylın içindədir. Ekran şəkli, başqa proqramda "
    "yenidən yadda saxlama, JPEG-ə çevirmə və ya sosial şəbəkəyə yükləmə "
    "(Instagram, WhatsApp, Facebook...) adətən onu silir. Piksellərdə qalan "
    "hissə görünməz su nişanıdır.",
)


def format_local_time(check_or_none) -> str:
    created = check_or_none.created_local if check_or_none else None
    return created.strftime("%d.%m.%Y %H:%M:%S") + " (UTC+4)" if created else "—"


def show_record_written(record: dict) -> None:
    from core.provenance import BAKU, _parse_utc

    created = _parse_utc(record["created_utc"]).astimezone(BAKU).strftime("%d.%m.%Y %H:%M:%S")
    author = record["author"] or t("not given", "göstərilməyib")
    st.info(
        t(
            "**Author record saved in the PNG:** {a} · {d} (UTC+4) · {m}, α = {al:g}",
            "**PNG faylına müəllif qeydi yazıldı:** {a} · {d} (UTC+4) · {m}, α = {al:g}",
        ).format(a=author, d=created, m=record["method"], al=record["alpha"])
    )
    st.caption(t(*METADATA_WARNING))


def record_status_text(check) -> str:
    """One sentence on the file's author record, for the verdict line."""
    if check is None or not check.present:
        return t("The file has no AWSRE author record.", "Faylda AWSRE müəllif qeydi yoxdur.")
    if check.broken:
        return t("Its author record is damaged.", "Müəllif qeydi zədələnib.")
    if check.signature_ok and check.pixels_ok:
        return t("Its author record is signed and unchanged.", "Müəllif qeydi imzalıdır və dəyişdirilməyib.")
    if check.signature_ok:
        return t("Its author record is signed, but the pixels were changed.", "Müəllif qeydi imzalıdır, amma piksellər dəyişdirilib.")
    return t("Its author record's signature does not match.", "Müəllif qeydinin imzası uyğun gəlmir.")


def show_record_check(check) -> None:
    st.markdown(t("#### Author record", "#### Müəllif qeydi"))
    if not check.present:
        st.warning(
            t(
                "This file carries no AWSRE author record.",
                "Bu faylda AWSRE müəllif qeydi yoxdur.",
            )
        )
        st.caption(
            t(
                "Either it was never protected on this site, or the metadata was "
                "removed (screenshot, re-saving, JPEG, social media). The watermark "
                "check below can still find the mark in the pixels.",
                "Ya bu şəkil bu saytda qorunmayıb, ya da metadata silinib (ekran "
                "şəkli, yenidən yadda saxlama, JPEG, sosial şəbəkə). Aşağıdakı su "
                "nişanı yoxlaması nişanı yenə də piksellərdə tapa bilər.",
            )
        )
        return
    if check.broken:
        st.error(
            t(
                "An AWSRE record is present but cannot be read: it was damaged or edited.",
                "AWSRE qeydi var, amma oxunmur: zədələnib və ya dəyişdirilib.",
            )
        )
        return

    record = check.record
    if check.signature_ok and check.pixels_ok:
        st.success(t(
            "This image carries an AWSRE record, unchanged since it was protected.",
            "Bu şəkildə AWSRE qeydi var və qorunduqdan sonra dəyişdirilməyib.",
        ))
    elif check.signature_ok:
        st.warning(t(
            "The record is genuine, but the pixels were changed after protection "
            "(edited, or re-encoded with the record copied over).",
            "Qeyd orijinaldır, amma qorunduqdan sonra piksellər dəyişdirilib "
            "(redaktə olunub və ya qeyd köçürülərək yenidən kodlanıb).",
        ))
    else:
        st.error(t(
            "The signature does not match: the record was edited or forged, "
            "or written with a different key. Do not trust the details below.",
            "İmza uyğun gəlmir: qeyd dəyişdirilib və ya saxtadır, ya da başqa "
            "açarla yazılıb. Aşağıdakı məlumatlara etibar etməyin.",
        ))

    # Plain text, not st.metric: metric boxes cut long names and dates off.
    details = [
        (t("Author", "Müəllif"), record.get("author") or t("not given", "göstərilməyib")),
        (t("Protected on", "Qorunma tarixi"), format_local_time(check)),
        (t("Method", "Metod"), f"{record.get('method', '—')}, α = {float(record.get('alpha', 0)):g}"),
    ]
    for column, (label, value) in zip(st.columns([1.3, 1.3, 1]), details):
        with column:
            st.caption(label)
            st.markdown(f"**{value}**")
    if record.get("note"):
        st.markdown(t("**Note:** ", "**Qeyd:** ") + str(record["note"]))

    rows = [
        (t("Signature (HMAC-SHA256)", "İmza (HMAC-SHA256)"),
         t("valid", "düzgündür") if check.signature_ok else t("does not match", "uyğun gəlmir")),
        (t("Pixels since protection", "Qorunmadan sonra piksellər"),
         t("unchanged", "dəyişməyib") if check.pixels_ok else t("changed", "dəyişib")),
        (t("Size when protected", "Qorunanda ölçü"), f"{record.get('width', '—')}×{record.get('height', '—')}"),
    ]
    if record.get("psnr_db") is not None:
        rows.append(("PSNR", f"{record['psnr_db']:.2f} dB"))
    st.dataframe(
        [{t("Check", "Yoxlama"): name, t("Result", "Nəticə"): value} for name, value in rows],
        hide_index=True,
        use_container_width=True,
    )
    notes = [
        t(
            "The author name is what the person typed when protecting; the site "
            "does not check identity.",
            "Müəllif adı qorunma zamanı yazılan addır; sayt şəxsiyyəti yoxlamır.",
        ),
        t(*METADATA_WARNING),
    ]
    if not check.secret_key:
        notes.append(t(
            "The site runs with the demo signing key from its public code, so a "
            "skilled person could forge a record. The owner can set a secret key.",
            "Sayt açıq koddakı demo imza açarı ilə işləyir, ona görə bacarıqlı "
            "biri qeydi saxtalaşdıra bilər. Sahib gizli açar təyin edə bilər.",
        ))
    st.caption(" ".join(notes))


# ============================================================
# DETAIL SECTIONS FOR ONE PROTECTED PHOTO
# ============================================================

def show_metrics(awsre_row, wpsnr_value: float) -> None:
    psnr_column, wpsnr_column, ssim_column, ber_column, corr_column = st.columns(5)
    with psnr_column:
        st.metric("PSNR", f"{awsre_row.psnr:.1f} dB", help=t(
            "Peak signal-to-noise ratio: invisibility. Above ~40 dB the change cannot be seen.",
            "Pik siqnal-küy nisbəti: görünməzlik. ~40 dB-dən yuxarı dəyişiklik gözlə görünmür.",
        ))
    with wpsnr_column:
        st.metric("WPSNR", f"{wpsnr_value:.1f} dB", help=t(
            "Weighted PSNR: errors in textured areas, where the eye notices them less, "
            "count less (noise visibility function, Voloshynovskiy et al. 1999; D = 75, "
            "3×3 window). Measured here only; the models do not predict it.",
            "Çəkili PSNR: gözün az hiss etdiyi teksturlu sahələrdəki xətalar az sayılır "
            "(küy görünürlüyü funksiyası, Voloshynovskiy və b. 1999; D = 75, 3×3 pəncərə). "
            "Yalnız burada ölçülür; modellər onu proqnozlaşdırmır.",
        ))
    with ssim_column:
        st.metric("SSIM", f"{awsre_row.ssim:.3f}", help=t(
            "Structural similarity to the original (1 = identical).",
            "Orijinala struktur oxşarlığı (1 = eyni).",
        ))
    with ber_column:
        st.metric(t("Wrong bits (BER)", "Səhv bitlər (BER)"), f"{awsre_row.mean_attack_ber:.1%}", help=t(
            "Average over the 16 attacks. 0% = perfect, ~50% = lost.",
            "16 hücum üzrə ortalama. 0% = mükəmməl, ~50% = itib.",
        ))
    with corr_column:
        st.metric(t("Correlation", "Korrelyasiya"), f"{awsre_row.mean_attack_correlation:.2f}", help=t(
            "Similarity of the recovered mark to the embedded one, averaged over the 16 attacks (1 = identical).",
            "Çıxarılan nişanın yerləşdirilənə oxşarlığı, 16 hücum üzrə ortalama (1 = eyni).",
        ))
    st.caption(
        t(
            "Measured on this photo: PSNR/WPSNR/SSIM against the original, BER and "
            "correlation after the 16 attacks the models were trained on.",
            "Bu şəkil üzərində ölçülüb: PSNR/WPSNR/SSIM orijinala görə, BER və "
            "korrelyasiya modellərin öyrədildiyi 16 hücumdan sonra.",
        )
    )


def show_extraction(awsre_row, mark: np.ndarray) -> None:
    st.markdown(t("#### Watermark extraction", "#### Su nişanının çıxarılması"))
    embedded_column, clean_column, *attack_columns = st.columns(2 + len(awsre_row.gallery))
    with embedded_column:
        st.image(mark_preview(mark), caption=t("Embedded", "Yerləşdirilən"), use_container_width=True)
    with clean_column:
        st.image(
            mark_preview(awsre_row.clean_extracted_mark),
            caption=t("No attack · {b:.0%} wrong", "Hücumsuz · {b:.0%} səhv").format(b=awsre_row.clean_ber),
            use_container_width=True,
        )
    for column, item in zip(attack_columns, awsre_row.gallery):
        with column:
            st.image(
                mark_preview(item.extracted_mark),
                caption=f"{attack_label(item.attack, item.parameter)} · {item.ber:.0%}",
                use_container_width=True,
            )

    with st.expander(t("See the attacked images", "Hücumlu şəkillərə bax")):
        image_columns = st.columns(len(awsre_row.gallery))
        for column, item in zip(image_columns, awsre_row.gallery):
            with column:
                st.image(
                    item.attacked_thumbnail,
                    caption=attack_label(item.attack, item.parameter),
                    use_container_width=True,
                )
    st.caption(
        t(
            "The mark recovered from the protected photo, without and after attacks. "
            "Rotation and cropping destroy it: a known limit of these methods.",
            "Qorunmuş şəkildən çıxarılan nişan: hücumsuz və hücumlardan sonra. "
            "Fırlatma və kəsmə onu məhv edir: bu metodların məlum məhdudiyyətidir.",
        )
    )


def show_strategy_grid(result) -> None:
    st.markdown(
        t(
            "Before embedding anything, AWSRE predicted how all {n} strategies "
            "would do on this photo from its measured features, and picked the "
            "best balance of invisibility, robustness and speed for your priorities: **{m}, α = {a:g}**.",
            "AWSRE heç nə yerləşdirmədən əvvəl bu şəklin ölçülmüş "
            "xüsusiyyətlərinə görə {n} strategiyanın nəticəsini proqnozlaşdırdı "
            "və prioritetlərinizə görə görünməzlik, dayanıqlılıq və sürət arasında "
            "ən balanslısını seçdi: **{m}, α = {a:g}**.",
        ).format(n=len(result.recommendation.candidates), m=result.recommendation.winner["method"],
                 a=float(result.recommendation.winner["alpha"]))
    )

    grid = result.recommendation.candidates[
        ["method", "alpha", "pareto_optimal", "pred_clean_psnr", "pred_mean_attack_ber"]
    ].copy()
    grid["alpha_label"] = grid["alpha"].map(lambda a: f"α {a:g}")
    winner = result.recommendation.winner
    grid["is_winner"] = (grid["method"] == winner["method"]) & (grid["alpha"] == winner["alpha"])
    # Each cell shows both sides of the trade-off: invisibility on top,
    # robustness below. Showing PSNR alone made the highest-PSNR cell look
    # like the obvious winner.
    grid["label"] = [
        ("★ " if win else ("✓ " if pareto else "")) + f"{psnr:.1f} dB"
        for win, pareto, psnr in zip(grid["is_winner"], grid["pareto_optimal"], grid["pred_clean_psnr"])
    ]
    grid["ber_label"] = grid["pred_mean_attack_ber"].map(lambda ber: t("{b:.1%} wrong", "{b:.1%} səhv").format(b=ber))
    shown_methods = [m for m in TRAINED_METHODS if m in set(grid["method"])]
    alpha_order = [f"α {a:g}" for a in TRAINED_ALPHAS]
    base = alt.Chart(grid).encode(
        x=alt.X("alpha_label:N", sort=alpha_order, title=None, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("method:N", sort=shown_methods, title=None),
    )
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color(
            "pred_clean_psnr:Q",
            legend=None,
            scale=alt.Scale(scheme=alt.SchemeParams(name="blues", extent=[0.05, 0.5]), zero=False),
        ),
        tooltip=[
            alt.Tooltip("method:N", title=t("Method", "Metod")),
            alt.Tooltip("alpha:Q", title="α"),
            alt.Tooltip("pred_clean_psnr:Q", title=t("Predicted PSNR (dB)", "Proqnoz PSNR (dB)"), format=".2f"),
            alt.Tooltip("pred_mean_attack_ber:Q", title=t("Predicted wrong bits", "Proqnoz səhv bitlər"), format=".1%"),
        ],
    )
    winner_box = (
        alt.Chart(grid[grid["is_winner"]])
        .mark_rect(fill=None, stroke=TEAL, strokeWidth=4)
        .encode(x=alt.X("alpha_label:N", sort=alpha_order), y=alt.Y("method:N", sort=shown_methods))
    )
    text = base.mark_text(fontSize=13, fontWeight="bold", dy=-8).encode(text="label:N", color=alt.value(INK))
    ber_text = base.mark_text(fontSize=11, dy=9).encode(text="ber_label:N", color=alt.value("#7A2E0E"))
    st.altair_chart(
        (cells + winner_box + text + ber_text).properties(height=64 * len(shown_methods) + 36),
        use_container_width=True,
    )
    figure_caption(
        t(
            "Each cell: predicted PSNR (dB, higher = more invisible) and predicted "
            "wrong bits after attacks (lower = more robust). The highest PSNR is "
            "not automatically best: it usually comes with more wrong bits. ✓ = "
            "Pareto-optimal: no other strategy is "
            "predicted to be at least as good on all three objectives (distortion, "
            "wrong bits after attacks, time) and better on one. ★ = among the ✓, "
            "the one closest to the ideal point with your priority weights: AWSRE's choice.",
            "Hər hüceyrə: proqnozlaşdırılan PSNR (dB, yüksək = daha görünməz) və "
            "hücumdan sonra proqnozlaşdırılan səhv bitlər (aşağı = daha davamlı). "
            "Ən yüksək PSNR avtomatik ən yaxşı deyil: adətən daha çox səhv bitlə "
            "gəlir. ✓ = Pareto-optimal: heç bir "
            "başqa strategiyanın üç meyarın (təhrif, hücumdan sonra səhv bitlər, "
            "vaxt) hamısında ən azı onun qədər yaxşı və birində daha yaxşı olacağı "
            "proqnozlaşdırılmır. ★ = ✓-lar arasında prioritet çəkilərinizlə ideal "
            "nöqtəyə ən yaxın olan: AWSRE-nin seçimi.",
        )
    )


    missing = [m for m in TRAINED_METHODS if m not in shown_methods]
    if missing:
        st.caption(
            t(
                "Not offered for this photo: {m}. The photo is too small for the 32×32 mark "
                "with this method (DWT-SVD needs about 512 px on the short side).",
                "Bu şəkil üçün təklif olunmur: {m}. Şəkil bu metodla 32×32 nişan üçün kiçikdir "
                "(DWT-SVD üçün qısa tərəf təxminən 512 px olmalıdır).",
            ).format(m=", ".join(missing))
        )


def show_measurement_table(comparison) -> None:
    # One row per metric; for every strategy a "predicted" and a "real" column.
    metrics = [
        ("PSNR ↑", "predicted_psnr", "psnr", "{:.2f} dB"),
        ("SSIM ↑", "predicted_ssim", "ssim", "{:.4f}"),
        ("MSE ↓", "predicted_mse", "mse", "{:.2f}"),
        (t("BER (wrong bits) ↓", "BER (səhv bitlər) ↓"), "predicted_ber", "mean_attack_ber", "{:.1%}"),
        (t("NC (correlation) ↑", "NC (korrelyasiya) ↑"), "predicted_correlation", "mean_attack_correlation", "{:.3f}"),
    ]

    def fmt(template: str, value: float) -> str:
        return "—" if value != value else template.format(value)

    columns = {t("Metric", "Göstərici"): [label for label, *_ in metrics]}
    for row in comparison:
        name = ("★ " if row.is_awsre else "") + f"{row.method} α{row.alpha:g}"
        columns[f"{name} · " + t("predicted", "proqnoz")] = [fmt(f, getattr(row, p)) for _, p, _, f in metrics]
        columns[f"{name} · real"] = [fmt(f, getattr(row, r)) for _, _, r, f in metrics]
    st.dataframe(pd.DataFrame(columns), hide_index=True, use_container_width=True)

    awsre_position = next(i for i, row in enumerate(comparison) if row.is_awsre)
    awsre_row = comparison[awsre_position]
    others = [row for row in comparison if not row.is_awsre]
    caption = t(
        "Predicted before anything was embedded: PSNR and SSIM by the clean-quality "
        "model, MSE and BER by the strategy model, NC by the attack model (all "
        "averaged over the 16 training attacks where attacks apply). Real: measured "
        "now on this photo. Prediction error for AWSRE's choice: {pe:.2f} dB PSNR, "
        "{be:.1%} BER. ",
        "Heç nə yerləşdirilmədən əvvəl proqnozlaşdırılıb: PSNR və SSIM təmiz-keyfiyyət "
        "modeli, MSE və BER strategiya modeli, NC hücum modeli ilə (hücumla bağlı "
        "olanlar 16 təlim hücumu üzrə ortalamadır). Real: bu şəkil üzərində indi "
        "ölçülüb. AWSRE seçimi üçün proqnoz xətası: PSNR {pe:.2f} dB, BER {be:.1%}. ",
    ).format(
        pe=abs(awsre_row.predicted_psnr - awsre_row.psnr),
        be=abs(awsre_row.predicted_ber - awsre_row.mean_attack_ber),
    ) if np.isfinite(awsre_row.predicted_psnr) else t(
        "{m} (the domain-priority choice) is outside the models' trained methods, so it has no "
        "prediction: its values are measured only. Others: predicted before embedding, then measured. ",
        "{m} (domen-prioritetli seçim) modellərin öyrədildiyi üsullardan kənardadır, ona görə onun "
        "proqnozu yoxdur: dəyərləri yalnız ölçülüb. Digərləri: yeridilmədən əvvəl proqnozlaşdırılıb, sonra ölçülüb. ",
    ).format(m=awsre_row.method)
    if not others:
        caption += t(
            "The other strategies were not embedded: AWSRE chose from their "
            "predictions. Compare with any of them below.",
            "Digər strategiyalar yerləşdirilmədi: AWSRE onların proqnozuna görə "
            "seçdi. İstənilən biri ilə aşağıda müqayisə edə bilərsiniz.",
        )
    elif np.isfinite(awsre_row.predicted_psnr):
        beaten = any(
            row.psnr >= awsre_row.psnr
            and row.mean_attack_ber <= awsre_row.mean_attack_ber
            and (row.psnr > awsre_row.psnr or row.mean_attack_ber < awsre_row.mean_attack_ber)
            for row in others
        )
        caption += (
            t(
                "A compared strategy was better on both real PSNR and real BER here: "
                "AWSRE decides from predictions and lands on a best trade-off in "
                "{hit} of the study's test cases, not all of them.",
                "Burada müqayisə olunan strategiya həm real PSNR, həm də real BER-də "
                "daha yaxşı çıxdı: AWSRE proqnoza əsasən qərar verir və tədqiqatın "
                "test hallarının hamısında yox, {hit}-də ən yaxşı kompromisə düşür.",
            ).format(hit=_pareto_hit_text())
            if beaten
            else t(
                "No compared strategy beats AWSRE's choice on both PSNR and wrong bits.",
                "Müqayisə olunan heç bir strategiya AWSRE seçimini həm PSNR, həm "
                "də səhv bitlərdə üstələmir.",
            )
        )
    st.caption(caption)


ATTACK_CATEGORIES = {
    "jpeg": ("Compression", "Sıxılma"),
    "gaussian_noise": ("Noise", "Küy"),
    "salt_pepper": ("Noise", "Küy"),
    "gaussian_blur": ("Filtering", "Filtrləmə"),
    "sharpen": ("Filtering", "Filtrləmə"),
    "crop": ("Geometric", "Həndəsi"),
    "rotation": ("Geometric", "Həndəsi"),
    "scale": ("Geometric", "Həndəsi"),
    "brightness": ("Photometric", "Fotometrik"),
    "contrast": ("Photometric", "Fotometrik"),
    "gamma": ("Photometric", "Fotometrik"),
}


def attack_category(attack: str) -> str:
    return t(*ATTACK_CATEGORIES.get(attack, ("Other", "Digər")))


def show_robustness_chart(comparison) -> None:
    order = [attack_label(a, p) for a, p in TRAINING_ATTACKS]
    categories = list(dict.fromkeys(attack_category(a) for a, _ in TRAINING_ATTACKS))
    data = pd.DataFrame(
        [
            {
                "attack": attack_label(outcome.attack, outcome.parameter),
                "category": attack_category(outcome.attack),
                "strategy": strategy_name(row),
                "ber": outcome.ber,
                "predicted_ber": outcome.predicted_ber,
            }
            for row in comparison
            for outcome in row.attacks
        ]
    )
    strategies = [strategy_name(row) for row in comparison]
    palette = PALETTE[:5]
    base = alt.Chart(data)
    bars = base.mark_bar().encode(
        x=alt.X("attack:N", sort=order, title=None, axis=alt.Axis(labelAngle=-45, labelOverlap=False)),
        xOffset=alt.XOffset("strategy:N", sort=strategies),
        y=alt.Y(
            "ber:Q",
            title=t("Wrong bits (lower is better)", "Səhv bitlər (aşağı daha yaxşı)"),
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, 0.6]),
        ),
        color=alt.Color(
            "strategy:N",
            sort=strategies,
            scale=alt.Scale(domain=strategies, range=palette[: len(strategies)]),
            legend=alt.Legend(orient="top", title=None),
        ),
        tooltip=[
            alt.Tooltip("strategy:N", title=t("Strategy", "Strategiya")),
            alt.Tooltip("attack:N", title=t("Attack", "Hücum")),
            alt.Tooltip("ber:Q", title=t("Wrong bits", "Səhv bitlər"), format=".1%"),
        ],
    )
    predicted_marks = base.transform_filter("isValid(datum.predicted_ber)").mark_tick(
        color=INK, thickness=2, size=10
    ).encode(
        x=alt.X("attack:N", sort=order),
        xOffset=alt.XOffset("strategy:N", sort=strategies),
        y="predicted_ber:Q",
        tooltip=[
            alt.Tooltip("strategy:N", title=t("Strategy", "Strategiya")),
            alt.Tooltip("attack:N", title=t("Attack", "Hücum")),
            alt.Tooltip("predicted_ber:Q", title=t("Predicted wrong bits", "Proqnoz səhv bitlər"), format=".1%"),
        ],
    )
    threshold = base.mark_rule(strokeDash=[5, 4], color="#888888").encode(y=alt.datum(FOUND_BER_THRESHOLD))
    # One panel per attack category (grouped as in the WAVES benchmark); each
    # panel's width follows the number of attacks in it.
    counts = data.drop_duplicates("attack").groupby("category")["attack"].count()
    total_width = 700
    panels = []
    for position, category in enumerate(categories):
        layer = (bars + predicted_marks + threshold).transform_filter(alt.datum.category == category)
        if position > 0:
            layer = layer.encode(y=alt.Y("ber:Q", axis=None, scale=alt.Scale(domain=[0, 0.6])))
        panels.append(
            layer.properties(
                width=int(total_width * counts.get(category, 1) / len(order)),
                height=260,
                title=alt.TitleParams(category, anchor="middle", fontSize=13, fontWeight=600, font="Source Serif, Georgia, serif"),
            )
        )
    chart = alt.hconcat(*panels, spacing=8).resolve_scale(y="shared")
    st.altair_chart(chart, use_container_width=False)
    figure_caption(
        t(
            "Bars: measured (each strategy embedded, attacked and extracted). Black "
            "ticks: the attack model's prediction for the same attack, made before "
            "embedding. Above the dashed line ({th:.0%}) the watermark counts as lost.",
            "Sütunlar: ölçülüb (hər strategiya yerləşdirilib, hücuma məruz qalıb və "
            "çıxarılıb). Qara xətlər: həmin hücum üçün hücum modelinin yerləşdirmədən "
            "əvvəlki proqnozu. Qırıq xəttdən ({th:.0%}) yuxarıda su nişanı itmiş sayılır.",
        ).format(th=FOUND_BER_THRESHOLD)
    )


def show_compare_controls(entry_index: int, entry) -> None:
    st.markdown(t("**Compare with another strategy**", "**Başqa strategiya ilə müqayisə et**"))
    method_column, alpha_column, button_column = st.columns([1.2, 1, 1])
    with method_column:
        # Only the methods that fit this photo (all of them have predictions).
        offered = [m for m in TRAINED_METHODS
                   if m in set(entry["result"].recommendation.candidates["method"])]
        other_method = st.selectbox(t("Method", "Metod"), offered, key="home_compare_method")
    with alpha_column:
        other_alpha = st.selectbox("α", TRAINED_ALPHAS, format_func=lambda a: f"{a:g}", key="home_compare_alpha")
    with button_column:
        st.write("")
        clicked = st.button(t("Compare", "Müqayisə et"), use_container_width=True, key="home_compare_button")

    if not clicked:
        return
    if any(row.method == other_method and row.alpha == float(other_alpha) for row in entry["comparison"]):
        st.info(t("That strategy is already in the table.", "Bu strategiya artıq cədvəldədir."))
        return
    with st.spinner(t(
        "Embedding {m}, α = {a:g} and running 16 attacks...",
        "{m}, α = {a:g} yerləşdirilir və 16 hücum tətbiq olunur...",
    ).format(m=other_method, a=other_alpha)):
        measured = measure_candidate(
            entry["original"], entry["mark"], entry["result"].recommendation, other_method, float(other_alpha),
            attack_model=attack_model, chosen=(entry["result"].method, entry["result"].alpha),
        )
    update_entry(entry_index, comparison=entry["comparison"] + [measured])
    st.rerun()


def update_entry(index: int, **changes) -> None:
    batch = dict(st.session_state["home_protect_batch"])
    entries = list(batch["entries"])
    entries[index] = {**entries[index], **changes}
    batch["entries"] = entries
    st.session_state["home_protect_batch"] = batch


# ============================================================
# PRIORITIES: the dissertation's two adaptive modes (3.2 and 3.3, joined in 3.4)
# ============================================================

OBJECTIVE_LABELS = {
    "invisibility": ("Invisibility (MSE)", "Görünməzlik (MSE)"),
    "robustness": ("Robustness (BER)", "Dayanıqlılıq (BER)"),
    "speed": ("Speed (time)", "Sürət (vaxt)"),
}
UNKNOWN_CONTEXT = "unknown"


def context_name(key: str) -> str:
    if key == UNKNOWN_CONTEXT:
        return t("Not known → AWSRE (2nd novelty)", "Məlum deyil → AWSRE (2-ci elmi yenilik)")
    context = DOMAIN_CONTEXTS_BY_KEY[key]
    return t(context.name_en, context.name_az) + t(" → domain priority (1st novelty)", " → domen-prioritetli (1-ci elmi yenilik)")


STANDARD_REGIME = "standard"


def regime_name(key: str) -> str:
    if key == STANDARD_REGIME:
        return t("Not known: 5 standard attacks, static α* (3.2.4)", "Məlum deyil: 5 standart hücum, statik α* (3.2.4)")
    regime = REGIMES_BY_KEY[key]
    return t(regime.name_en, regime.name_az) + t(": dynamic α (3.2.6)", ": dinamik α (3.2.6)")


def priority_panel():
    """Returns (context key, AWSRE priority weights or None, attack regime key)."""
    st.subheader(t("2. Priorities", "2. Prioritetlər"))
    st.caption(t(
        "As in the dissertation (3.4): if the application domain is known, its priorities choose α "
        "(domain-priority mode, 3.2); if not, AWSRE chooses the method and α from the photo's "
        "features (3.3).",
        "Dissertasiyadakı kimi (3.4): tətbiq sahəsi məlumdursa, onun prioritetləri α-nı seçir "
        "(domen-prioritetli rejim, 3.2); məlum deyilsə, AWSRE şəklin xüsusiyyətlərinə görə üsulu və "
        "α-nı seçir (3.3).",
    ))
    context_key = st.selectbox(
        t("Application domain", "Tətbiq sahəsi"),
        [UNKNOWN_CONTEXT] + [c.key for c in DOMAIN_CONTEXTS],
        format_func=context_name,
        key="home_context",
    )
    if context_key != UNKNOWN_CONTEXT:
        context = DOMAIN_CONTEXTS_BY_KEY[context_key]
        st.dataframe(
            [{"PSNR": f"{context.weights[0]:.3f}", "SSIM": f"{context.weights[1]:.3f}",
              "BER": f"{context.weights[2]:.3f}", t("Correlation", "Korrelyasiya"): f"{context.weights[3]:.3f}"}],
            hide_index=True, use_container_width=True,
        )
        st.caption(t(
            "{why} Weights from Table 3.2.1 (literature-based fuzzy AHP). On Protect, the photo is embedded "
            "with Block-SVD at every α in {{5, 10, 15, 20, 25, 30, 40, 50}}, attacked (JPEG 70, noise σ 2/3/5, "
            "blur 7×7) and α* = argmax U_c(α) is used (eq. 3.2.3–3.2.4).",
            "{why} Çəkilər Cədvəl 3.2.1-dəndir (ədəbiyyat əsaslı qeyri-səlis AHP). \"Qoru\" basılanda şəkil "
            "{{5, 10, 15, 20, 25, 30, 40, 50}} α-larının hər biri ilə Block-SVD üsulu ilə yeridilir, hücuma məruz "
            "qalır (JPEG 70, küy σ 2/3/5, bulanıqlıq 7×7) və α* = argmax U_c(α) istifadə olunur (3.2.3–3.2.4).",
        ).format(why=t(context.reason_en, context.reason_az)))
        regime_key = st.selectbox(
            t("Expected attack regime", "Gözlənilən hücum rejimi"),
            [STANDARD_REGIME] + [r.key for r in REGIMES],
            format_func=regime_name,
            key="home_attack_regime",
            help=t(
                "Dissertation 3.2.6: if the expected attacks are known (attack profile λ over 8 strong attacks), "
                "α_dyn(λ) = argmax Σ λ_j·u_j(α) is used instead of the static α*. The photo is then also attacked "
                "with the 8 attacks at every α.",
                "Dissertasiya 3.2.6: gözlənilən hücumlar məlumdursa (8 güclü hücum üzrə λ profili), statik α* "
                "əvəzinə α_dyn(λ) = argmax Σ λ_j·u_j(α) istifadə olunur. Bunun üçün şəkil hər α-da 8 hücumla da "
                "yoxlanılır.",
            ),
        )
        return context_key, None, regime_key

    expert = st.toggle(
        t("Expert mode: set an AWSRE priority", "Geniş rejim: AWSRE prioriteti ver"),
        key="home_expert_mode",
        help=t(
            "Off: no priority, the Pareto-optimal strategy closest to the utopia point (eq. 3.3.3). "
            "On: priority vector w, weighted sum of normalised objectives (eq. 3.3.4).",
            "Söndürülü: prioritet yoxdur, utopiya nöqtəsinə ən yaxın Pareto-optimal strategiya (3.3.3). "
            "Açıq: w prioritet vektoru, normallaşdırılmış məqsədlərin çəkili cəmi (3.3.4).",
        ),
    )
    if not expert:
        st.caption(t(
            "No priority: Pareto front, then the strategy closest to the utopia point (eq. 3.3.3).",
            "Prioritet yoxdur: Pareto cəbhəsi, sonra utopiya nöqtəsinə ən yaxın strategiya (3.3.3).",
        ))
        return context_key, None, STANDARD_REGIME
    columns = st.columns(3)
    values = []
    for column, objective in zip(columns, OBJECTIVE_LABELS):
        with column:
            values.append(st.slider(t(*OBJECTIVE_LABELS[objective]), 0.0, 1.0, 1 / 3, step=0.05,
                                    key=f"home_weight_{objective}", format="%.2f"))
    if sum(values) == 0:
        st.warning(t("All weights are 0; using equal weights.", "Bütün çəkilər 0-dır; bərabər çəkilər istifadə olunur."))
        values = [1.0, 1.0, 1.0]
    weights = tuple(round(v / sum(values), 4) for v in values)
    st.caption(t(
        "w = ({w}) after scaling to sum 1. AWSRE picks argmin Σ w_k·ṽ_k(s) over the candidate strategies (eq. 3.3.4); "
        "with every w_k > 0 the pick is always Pareto-optimal.",
        "Cəmi 1 olacaq şəkildə miqyaslandıqdan sonra w = ({w}). AWSRE namizəd strategiyalar arasından "
        "argmin Σ w_k·ṽ_k(s) seçir (3.3.4); bütün w_k > 0 olduqda seçim həmişə Pareto-optimaldır.",
    ).format(w="; ".join(f"{w:.2f}" for w in weights)))
    return context_key, weights, STANDARD_REGIME


def show_domain_choice(domain) -> None:
    rows = domain.rows
    st.markdown(
        t(
            "**Domain-priority mode, {c}.** Block-SVD was embedded and attacked at all {n} α values on this "
            "photo; U_c(α) is highest at **α* = {a:g}**.",
            "**Domen-prioritetli rejim, {c}.** Block-SVD bu şəkildə {n} α dəyərinin hamısı ilə yeridilib və "
            "hücuma məruz qalıb; U_c(α) ən böyük qiymətini **α* = {a:g}**-də alır.",
        ).format(c=t(domain.context.name_en, domain.context.name_az).lower(), n=len(rows), a=domain.alpha)
    )
    frame = pd.DataFrame([{"alpha": r.alpha, "utility": r.utility, "chosen": r.alpha == domain.alpha} for r in rows])
    bars = alt.Chart(frame).mark_bar().encode(
        x=alt.X("alpha:O", title="α"),
        y=alt.Y("utility:Q", title=t("Utility U_c(α) (higher is better)", "Faydalılıq U_c(α) (yüksək daha yaxşı)"),
                scale=alt.Scale(domain=[0, 1])),
        color=alt.condition(alt.datum.chosen, alt.value(TEAL), alt.value(ACCENT_TINT)),
        tooltip=[alt.Tooltip("alpha:O", title="α"), alt.Tooltip("utility:Q", title="U", format=".3f")],
    )
    st.altair_chart(bars.properties(height=220), use_container_width=True)
    figure_caption(t(
        "Utility U_c(α) of each tested α on this photo under the selected domain profile; the dark bar is α*.",
        "Seçilmiş domen profilində bu şəkil üçün hər sınanan α-nın faydalılığı U_c(α); tünd sütun α*-dır.",
    ))
    st.dataframe(
        [
            {
                "α": f"{r.alpha:g}" + (" ★" if r.alpha == domain.alpha else ""),
                "PSNR (dB)": f"{r.psnr:.2f}", "SSIM": f"{r.ssim:.4f}",
                t("BER (5 attacks)", "BER (5 hücum)"): f"{r.ber:.1%}",
                t("Corr. (5 attacks)", "Korr. (5 hücum)"): f"{r.correlation:.3f}",
                "z (PSNR, SSIM, BER, Corr)": ", ".join(f"{z:.2f}" for z in r.z),
                "U_c(α)": f"{r.utility:.3f}",
            }
            for r in rows
        ],
        hide_index=True, use_container_width=True,
    )
    picks = {c.key: choose_alpha(rows, c).alpha for c in DOMAIN_CONTEXTS}
    st.markdown(
        t("**The same measurements under each domain profile:** ", "**Eyni ölçmələr hər domen profilində:** ")
        + " · ".join(f"{t(c.name_en, c.name_az)}: α* = {picks[c.key]:g}" for c in DOMAIN_CONTEXTS)
    )
    st.caption(t(
        "Measured, not predicted. z: each criterion min-max normalised over the tested α (BER as a cost, "
        "eq. 3.2.1–3.2.2). In the dissertation the normalisation runs over the 50 images of each context and the "
        "chosen α beat a universal fixed α by 2.2–3.4% in two protocols; here it runs over this one photo.",
        "Ölçülüb, proqnozlaşdırılmayıb. z: hər meyar sınanan α-lar üzrə min-maks normallaşdırılıb (BER xərc "
        "meyarı kimi, 3.2.1–3.2.2). Dissertasiyada normallaşdırma hər kontekstin 50 təsviri üzrə aparılır və "
        "seçilmiş α iki protokolda universal sabit α-dan 2,2–3,4% yaxşı olub; burada isə bu bir şəkil üzrədir.",
    ))


def _pct_change(new: float, old: float) -> str:
    if old <= 0:
        return "—"
    text = f"{100 * (new - old) / old:+.1f}%".replace("-", "−")
    return t(text, text.replace(".", ","))


def show_dynamic_alpha(index: int, entry) -> None:
    """Dissertation 3.2.6 / 4.5.6 on this photo: per-attack α, α_dyn(λ) per
    regime and the online update (eq. 3.2.7 + CUSUM). All measured."""
    domain = entry["domain"]
    st.markdown(t("#### Dynamic α by attack regime (3.2.6)", "#### Hücum rejiminə görə dinamik α (3.2.6)"))
    st.caption(t(
        "The static α* above is chosen for the 5 standard attacks. If the attacks change over time, the best α "
        "can change too. Here the photo is embedded with Block-SVD at every α and attacked with the 8 strong "
        "attacks of 4.5.6 ({pool}); for each attack j the utility u_j(α) = w_P·z_PSNR + w_S·z_SSIM + "
        "(w_B + w_C)·(1 − z_BER,j) is computed with the domain's weights, and for an attack profile λ "
        "α_dyn(λ) = argmax Σ λ_j·u_j(α) (eq. 3.2.6).",
        "Yuxarıdakı statik α* 5 standart hücum üçün seçilir. Hücumlar zamanla dəyişərsə, ən yaxşı α da dəyişə "
        "bilər. Burada şəkil hər α-da Block-SVD ilə yeridilir və 4.5.6-nın 8 güclü hücumu ilə yoxlanılır "
        "({pool}); hər j hücumu üçün domenin çəkiləri ilə u_j(α) = w_P·z_PSNR + w_S·z_SSIM + "
        "(w_B + w_C)·(1 − z_BER,j) faydalılığı hesablanır, λ hücum profili üçün isə "
        "α_dyn(λ) = argmax Σ λ_j·u_j(α) (3.2.6).",
    ).format(pool=", ".join(t(a.name_en, a.name_az) for a in POOL)))

    dynamic = entry.get("dynamic")
    if dynamic is None or dynamic.context.key != domain.context.key:
        if not st.button(
            t("Measure the 8 attacks at every α (about 5 s)", "8 hücumu hər α-da ölç (təxminən 5 s)"),
            use_container_width=True, key=f"home_dynamic_run_{index}",
        ):
            return
        bar = st.progress(0.0, text=t("Embedding and attacking...", "Yeridilir və hücum edilir..."))
        measurement = measure_pool(entry["original"], entry["mark"], progress=bar.progress)
        bar.empty()
        dynamic = choose_dynamic(measurement, domain.context, None)
        update_entry(index, dynamic=dynamic)

    measurement = dynamic.measurement
    alphas = list(measurement.alphas)
    if dynamic.regime is not None:
        st.success(t(
            "Expected regime **{r}**: α_dyn = **{a:g}** was used for protection (static α* for the 5 standard "
            "attacks: {s:g}; α_dyn for a uniform profile over the 8 attacks: {u:g}).",
            "Gözlənilən rejim **{r}**: qoruma üçün α_dyn = **{a:g}** istifadə olundu (5 standart hücum üçün statik "
            "α*: {s:g}; 8 hücum üzrə bərabər profil üçün α_dyn: {u:g}).",
        ).format(r=t(dynamic.regime.name_en, dynamic.regime.name_az), a=dynamic.alpha, s=domain.alpha,
                 u=dynamic.static_alpha))

    # 1. Optimal alpha per attack (cf. Graph 4.5.7)
    st.markdown(t("**1. Best α for each attack on this photo**", "**1. Bu şəkildə hər hücum üçün ən yaxşı α**"))
    per_attack = [alphas[i] for i in dynamic.utility.argmax(axis=1)]
    reference = GRAPH_4_5_7[domain.context.key]
    st.dataframe(
        [
            {
                t("Attack", "Hücum"): t(a.name_en, a.name_az),
                t("BER at each α (5 → 50)", "Hər α-da BER (5 → 50)"): " · ".join(f"{b:.0%}" for b in measurement.ber[k]),
                t("Best α, this photo", "Ən yaxşı α, bu şəkil"): f"{per_attack[k]:g}",
                t("Best α, dissertation (200 images)", "Ən yaxşı α, dissertasiya (200 şəkil)"): f"{reference[k]:g}",
            }
            for k, a in enumerate(POOL)
        ],
        hide_index=True, use_container_width=True,
    )
    spread = max(per_attack) - min(per_attack)
    st.caption(t(
        "Dissertation column: Graph 4.5.7 (protocol 2, {c}). Here the best α differs between attacks by {d:g}; "
        "the dynamic rule can only help when it differs (4.5.6).",
        "Dissertasiya sütunu: Qrafik 4.5.7 (2-ci protokol, {c}). Burada ən yaxşı α hücumlar arasında {d:g} "
        "qədər fərqlənir; dinamik qayda yalnız fərq olduqda fayda verə bilər (4.5.6).",
    ).format(c=t(domain.context.name_en, domain.context.name_az).lower(), d=spread))

    # 2. Known regime: alpha_dyn and expected loss
    st.markdown(t("**2. α_dyn for the four attack regimes of 4.5.6**", "**2. 4.5.6-nın dörd hücum rejimi üçün α_dyn**"))
    st.dataframe(
        [
            {
                t("Regime", "Rejim"): t(r.regime.name_en, r.regime.name_az),
                "λ": ", ".join(f"{p:.3f}" for p in r.regime.profile),
                "α_dyn": f"{r.alpha_dyn:g}",
                t("Loss: fixed α = 15", "İtki: sabit α = 15"): f"{r.loss_fixed:.4f}",
                t("Loss: static α = {a:g}", "İtki: statik α = {a:g}").format(a=dynamic.static_alpha): f"{r.loss_static:.4f}",
                t("Loss: α_dyn", "İtki: α_dyn"): f"{r.loss_dynamic:.4f}",
            }
            for r in dynamic.rows
        ],
        hide_index=True, use_container_width=True,
    )
    st.caption(t(
        "Loss = Σ λ_j·(max_α u_j(α) − u_j(chosen α)): how much utility is lost against the best α for each attack "
        "(lower is better). λ in pool order. Static = α_dyn of the uniform profile; fixed = the universal α = 15 "
        "of 4.5.4. Here λ is assumed known.",
        "İtki = Σ λ_j·(max_α u_j(α) − u_j(seçilmiş α)): hər hücum üçün ən yaxşı α-ya qarşı itirilən faydalılıq "
        "(kiçik yaxşıdır). λ hovuzun sırası ilədir. Statik = bərabər profilin α_dyn-i; sabit = 4.5.4-ün universal "
        "α = 15-i. Burada λ məlum sayılır.",
    ))

    # 3. Online update when the regime is not known
    st.markdown(t("**3. Online update when the regime is unknown (eq. 3.2.7 + CUSUM)**",
                  "**3. Rejim məlum olmadıqda onlayn yeniləmə (3.2.7 + CUSUM)**"))
    st.caption(t(
        "A stream of {n} attacks: {s} steps in each regime R1 → R2 → R3 → R4. After every attack the rule sees "
        "only the BER b_t and updates λ: r_t,j ∝ λ_j·N(b_t; μ_j(α_t), σ), λ_t = 0.95·λ_t−1 + 0.05·r_t. A CUSUM "
        "(κ = 0.5, h = 5) raises an alarm when the regime changes; the 'alarm only' rule re-estimates λ by EM on "
        "the last 40 steps after an alarm. b_t and μ are this photo's measured BER; σ = 0.03 (the floor of the "
        "dissertation's script), because one photo has no spread across images. {r} runs with different seeds.",
        "{n} hücumluq axın: hər rejimdə {s} addım, R1 → R2 → R3 → R4. Hər hücumdan sonra qayda yalnız BER b_t-ni "
        "görür və λ-nı yeniləyir: r_t,j ∝ λ_j·N(b_t; μ_j(α_t), σ), λ_t = 0,95·λ_t−1 + 0,05·r_t. Rejim dəyişəndə "
        "CUSUM (κ = 0,5, h = 5) siqnal verir; \"yalnız anomaliyada\" qaydası siqnaldan sonra λ-nı son 40 addım üzrə "
        "EM ilə yenidən qiymətləndirir. b_t və μ bu şəklin ölçülmüş BER-idir; σ = 0,03 (dissertasiya skriptinin "
        "alt həddi), çünki bir şəkildə şəkillər arası səpələnmə yoxdur. Fərqli toxumlarla {r} icra.",
    ).format(n=STEPS_PER_REGIME * len(REGIMES), s=STEPS_PER_REGIME, r=60))
    if dynamic.simulation is None:
        if st.button(t("Run the simulation (about 10 s)", "Simulyasiyanı işə sal (təxminən 10 s)"),
                     use_container_width=True, key=f"home_dynamic_sim_{index}"):
            with st.spinner(t("Simulating...", "Simulyasiya olunur...")):
                dynamic.simulation = simulate(measurement, dynamic.utility, runs=60)
            update_entry(index, dynamic=dynamic)
    simulation = dynamic.simulation
    if simulation is not None:
        names = {
            "fixed": t("Fixed α = 15", "Sabit α = 15"),
            "static": t("Static α = {a:g}", "Statik α = {a:g}").format(a=dynamic.static_alpha),
            "continuous": t("Dynamic (continuous)", "Dinamik (davamlı)"),
            "alarm": t("Dynamic (alarm only)", "Dinamik (yalnız anomaliyada)"),
        }
        table = []
        for rule, label in names.items():
            row = {t("Rule", "Qayda"): label}
            for position, regime in enumerate(REGIMES):
                row[t(regime.name_en, regime.name_az)] = f"{simulation.losses[rule][position]:.4f}"
            row[t("Overall", "Ümumi")] = f"{simulation.overall[rule]:.4f}"
            table.append(row)
        st.dataframe(table, hide_index=True, use_container_width=True)
        continuous, static = simulation.overall["continuous"], simulation.overall["static"]
        st.markdown(t(
            "On this photo the continuous update changes the loss against the static rule by **{d}** "
            "(dissertation, protocol 2 with 8 strong attacks: −8.5%; with the 5 standard attacks: +4.2%).",
            "Bu şəkildə davamlı yeniləmə itkini statik qaydaya nisbətən **{d}** dəyişir (dissertasiya, 2-ci "
            "protokol, 8 güclü hücum: −8,5%; 5 standart hücum: +4,2%).",
        ).format(d=_pct_change(continuous, static)))

        steps = np.arange(len(simulation.alpha_trace))
        trace = pd.DataFrame({"step": steps, "alpha": simulation.alpha_trace,
                              "regime": [REGIMES[s // STEPS_PER_REGIME].key for s in steps]})
        line = alt.Chart(trace).mark_line(interpolate="step-after", color=TEAL).encode(
            x=alt.X("step:Q", title=t("Step (attack)", "Addım (hücum)")),
            y=alt.Y("alpha:Q", title="α_t", scale=alt.Scale(domain=[0, max(alphas)])),
            tooltip=["step", "regime", alt.Tooltip("alpha:Q", title="α")],
        )
        borders = alt.Chart(pd.DataFrame({"step": [STEPS_PER_REGIME * i for i in range(1, len(REGIMES))]})).mark_rule(
            strokeDash=[4, 4], color="#888").encode(x="step:Q")
        st.altair_chart((line + borders).properties(height=200), use_container_width=True)
        figure_caption(t(
            "α chosen by the continuous rule in the first run; dashed lines: regime changes R1 → R2 → R3 → R4.",
            "Birinci icrada davamlı qaydanın seçdiyi α; qırıq xətlər: rejim dəyişmələri R1 → R2 → R3 → R4.",
        ))
        detection = []
        for regime in REGIMES[1:]:
            delay = simulation.detection_delay[regime.key]
            detection.append({
                t("Regime change to", "Keçid"): t(regime.name_en, regime.name_az),
                t("Mean detection delay (steps)", "Orta aşkarlama gecikməsi (addım)"):
                    "—" if np.isnan(delay) else f"{delay:.1f}",
                t("Runs without an alarm", "Siqnalsız icralar"): f"{simulation.missed[regime.key]} / {simulation.runs}",
            })
        st.dataframe(detection, hide_index=True, use_container_width=True)
        st.caption(t(
            "False alarms during R1: {f:.2f} per 200 steps (dissertation, strong pool: 0.77).",
            "R1 zamanı yalançı siqnal: 200 addımda {f:.2f} (dissertasiya, güclü hovuz: 0,77).",
        ).format(f=simulation.false_alarms_r1))

    with st.expander(t("Dissertation: Table 4.5.7 (200 images, 60 runs)", "Dissertasiya: Cədvəl 4.5.7 (200 şəkil, 60 icra)")):
        st.dataframe(
            [
                {
                    t("Setting", "Qurulma"): t(en, az),
                    t("Fixed α", "Sabit α"): f"{fixed:.4f}",
                    t("Static adaptive", "Statik adaptiv"): f"{static_value:.4f}",
                    t("Dynamic (continuous)", "Dinamik (davamlı)"): f"{cont:.4f}",
                    t("Dynamic (alarm only)", "Dinamik (anomaliyada)"): f"{alarm:.4f}",
                    t("Continuous vs static", "Davamlı və statik"): change + "%",
                }
                for en, az, fixed, static_value, cont, alarm, change in TABLE_4_5_7
            ],
            hide_index=True, use_container_width=True,
        )
        st.caption(t(
            "Mean loss from the ideal choice (lower is better). The dynamic update helps only when the best α "
            "differs between attack regimes: −27.7% in protocol 1, none with the soft attacks of protocol 2, "
            "−8.5% with the strong pool. In the dissertation μ and σ come from training images and the loss "
            "is measured on other test images; on this page both come from your photo, so the result is "
            "optimistic about how well λ is recognised.",
            "İdeal seçimdən orta itki (kiçik yaxşıdır). Dinamik yeniləmə yalnız ən yaxşı α hücum rejimləri "
            "arasında fərqləndikdə fayda verir: 1-ci protokolda −27,7%, 2-ci protokolun yumşaq hücumlarında "
            "fayda yoxdur, güclü hovuzda −8,5%. Dissertasiyada μ və σ təlim şəkillərindən götürülür, itki isə "
            "başqa sınaq şəkillərində ölçülür; bu səhifədə hər ikisi sizin şəkildəndir, ona görə λ-nın tanınması "
            "baxımından nəticə optimistdir.",
        ))


def show_pareto_chart(result) -> None:
    winner = result.recommendation.winner
    candidates = result.recommendation.candidates.copy()
    candidates["strategy"] = [f"{m}, α = {a:g}" for m, a in zip(candidates["method"], candidates["alpha"])]
    candidates["alpha_text"] = [f"{a:g}" for a in candidates["alpha"]]
    candidates["chosen"] = (candidates["method"] == winner["method"]) & (candidates["alpha"] == winner["alpha"])
    candidates["front"] = np.where(candidates["pareto_optimal"], t("Pareto-optimal", "Pareto-optimal"), t("dominated", "üstələnmiş"))
    base = alt.Chart(candidates).encode(
        x=alt.X("pred_clean_psnr:Q", title=t("Predicted PSNR, dB (→ more invisible)", "Proqnoz PSNR, dB (→ daha görünməz)"),
                scale=alt.Scale(zero=False)),
        y=alt.Y("pred_mean_attack_ber:Q", title=t("Predicted BER after attacks (↑ more robust)",
                                                  "Hücumdan sonra proqnoz BER (↑ daha dayanıqlı)"),
                axis=alt.Axis(format="%"), scale=alt.Scale(zero=False, reverse=True)),
        tooltip=[
            alt.Tooltip("strategy:N", title=t("Strategy", "Strategiya")),
            alt.Tooltip("pred_clean_psnr:Q", title="PSNR (dB)", format=".2f"),
            alt.Tooltip("pred_mean_attack_ber:Q", title="BER", format=".1%"),
            alt.Tooltip("pred_embedding_time_seconds:Q", title=t("Time (s)", "Vaxt (s)"), format=".3f"),
            alt.Tooltip("front:N", title="Pareto"),
        ],
    )
    points = base.mark_point(size=110, filled=True).encode(
        color=alt.Color("method:N", title=t("Method", "Üsul"), sort=TRAINED_METHODS,
                        scale=alt.Scale(range=PALETTE[:5])),
        shape=alt.Shape("front:N", title=None,
                        scale=alt.Scale(domain=[t("Pareto-optimal", "Pareto-optimal"), t("dominated", "üstələnmiş")],
                                        range=["circle", "cross"])),
    )
    labels = base.mark_text(dy=-11, fontSize=10, color=INK).encode(text="alpha_text:N")
    chosen = alt.Chart(candidates[candidates["chosen"]]).mark_point(size=520, stroke=INK, strokeWidth=2.5).encode(
        x="pred_clean_psnr:Q", y="pred_mean_attack_ber:Q"
    )
    st.altair_chart((points + labels + chosen).properties(height=340), use_container_width=True)
    figure_caption(
        t(
            "Each point is one strategy (method, number = α), as predicted for this photo before "
            "embedding. Right and up is better on both axes. The ring marks AWSRE's choice. The "
            "front is computed on three objectives (also time), so a point can be Pareto-optimal "
            "here while looking beaten on these two axes.",
            "Hər nöqtə bir strategiyadır (üsul, rəqəm = α), yeridilmədən əvvəl bu şəkil üçün "
            "proqnozlaşdırılıb. Sağa və yuxarı hər iki oxda daha yaxşıdır. Halqa AWSRE-nin seçimidir. "
            "Cəbhə üç meyar (vaxt da daxil) üzrə hesablanır, ona görə nöqtə bu iki oxda üstələnmiş "
            "görünsə də Pareto-optimal ola bilər.",
        )
    )


def show_choice_explanation(result, weights) -> None:
    candidates = result.recommendation.candidates
    winner = result.recommendation.winner
    position = int(np.flatnonzero((candidates["method"] == winner["method"]) & (candidates["alpha"] == winner["alpha"]))[0])
    facts = explain_choice(candidates, position)
    rank_text = ", ".join(
        t("{o} {r}/{n}", "{o} {r}/{n}").format(o=t(*OBJECTIVE_LABELS[k]).lower(), r=r, n=facts.n_pareto)
        for k, r in facts.ranks.items()
    )
    rule = (
        t("closest to the utopia point (eq. 3.3.3)", "utopiya nöqtəsinə ən yaxın (3.3.3)") if weights is None
        else t("smallest weighted sum with w = ({w}) (eq. 3.3.4)", "w = ({w}) ilə ən kiçik çəkili cəm (3.3.4)").format(
            w="; ".join(f"{w:.2f}" for w in weights))
    )
    st.markdown(
        t(
            "**What the models computed.** Of {n} strategies, {p} are predicted Pareto-optimal. AWSRE's choice, "
            "{rule}: **{m}, α = {a:g}**. Its place among the Pareto-optimal ones (1 = best): {ranks}.",
            "**Modellərin hesabladığı.** {n} strategiyadan {p}-i Pareto-optimal proqnozlaşdırılıb. AWSRE-nin "
            "seçimi, {rule}: **{m}, α = {a:g}**. Pareto-optimallar arasında yeri (1 = ən yaxşı): {ranks}.",
        ).format(n=facts.n_candidates, p=facts.n_pareto, rule=rule, m=winner["method"], a=float(winner["alpha"]),
                 ranks=rank_text)
    )
    lines = [
        t(
            "- {m}, α = {a:g} would be {psnr:+.2f} dB in PSNR, {ber:+.1f} pp in wrong bits and {time:+.3f} s in time.",
            "- {m}, α = {a:g}: PSNR-də {psnr:+.2f} dB, səhv bitlərdə {ber:+.1f} faiz bəndi, vaxtda {time:+.3f} s fərq olardı.",
        ).format(m=a.method, a=a.alpha, psnr=a.psnr_gain_db, ber=-100 * a.ber_gain, time=-a.time_gain_s)
        for a in facts.alternatives
    ]
    if lines:
        st.markdown(t("Nearest alternatives on the front (predicted, compared with the choice):",
                      "Cəbhədəki ən yaxın alternativlər (proqnoz, seçimlə müqayisədə):") + "\n" + "\n".join(lines))

    picks = priority_picks(candidates, weights)
    rule_names = {
        "none": t("No priority (3.3.3)", "Prioritetsiz (3.3.3)"),
        "equal": t("Equal weights (3.3.4)", "Bərabər çəkilər (3.3.4)"),
        "user": t("Your weights (3.3.4)", "Sizin çəkilər (3.3.4)"),
    }
    st.dataframe(
        [
            {
                t("Rule", "Qayda"): rule_names[row.rule],
                "w (MSE; BER; " + t("time", "vaxt") + ")": "—" if row.weights is None else "; ".join(f"{w:.2f}" for w in row.weights),
                t("Choice", "Seçim"): f"{row.method}, α = {row.alpha:g}",
                t("PSNR pred. (dB)", "PSNR proqnoz (dB)"): f"{row.pred_clean_psnr:.2f}",
                t("BER pred.", "BER proqnoz"): f"{row.pred_mean_attack_ber:.1%}",
                t("Time pred. (s)", "Vaxt proqnoz (s)"): f"{row.pred_embedding_time_seconds:.3f}",
            }
            for row in picks.itertuples()
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.caption(t(
        "Dissertation, Table 4.6.13: with random priorities AWSRE deviated 19.1% less from the ideal choice than "
        "the best fixed strategy chosen for each priority; with equal weights and the robustness priority there "
        "is no advantage (the best fixed strategy there is DCT α = 15).",
        "Dissertasiya, Cədvəl 4.6.13: təsadüfi prioritetlərdə AWSRE hər prioritet üçün seçilmiş ən yaxşı sabit "
        "strategiyadan ideal seçimdən 19,1% az sapıb; bərabər çəkilərdə və dayanıqlılıq prioritetində üstünlük "
        "yoxdur (orada ən yaxşı sabit strategiya DCT α = 15-dir).",
    ))

    with st.expander(t("Photo descriptors the models used", "Modellərin istifadə etdiyi təsvir deskriptorları")):
        first = candidates.iloc[0]
        descriptors = [
            ("host_edge_density", t("Edge density", "Kənar sıxlığı")),
            ("host_texture_variance", t("Texture variance", "Tekstura dispersiyası")),
            ("host_brightness", t("Brightness", "Parlaqlıq")),
            ("host_entropy", t("Entropy (bits)", "Entropiya (bit)")),
            ("host_contrast", t("Contrast", "Kontrast")),
            ("host_image_complexity_score", t("Complexity score", "Mürəkkəblik göstəricisi")),
        ]
        st.dataframe(
            [{t("Descriptor", "Deskriptor"): label, t("Value", "Dəyər"): f"{float(first[column]):.4g}"}
             for column, label in descriptors],
            hide_index=True,
            use_container_width=True,
        )
        st.caption(t(
            "Measured on this photo and fed to the models with the mark's features. The dissertation found that "
            "the descriptors' benefit is in the stability of the decision and in following priorities, not in "
            "Pareto hit rate (strategy-only model 96.74% vs full model 96.52%, p = 0.33).",
            "Bu şəkil üzərində ölçülüb və nişanın xüsusiyyətləri ilə birlikdə modellərə verilib. Dissertasiyaya "
            "görə deskriptorların faydası Pareto uyğunluğunda deyil, qərarın sabitliyində və prioritetə uyğun "
            "seçimdədir (yalnız strategiya modeli 96,74%, tam model 96,52%, p = 0,33).",
        ))


# ============================================================
# PRIVACY (three levels) AND METHOD COMPARISON -- both measured
# ============================================================

def show_privacy(index: int, entry, embedded) -> None:
    if entry.get("privacy") is None or getattr(entry["privacy"], "method", None) != embedded.method:
        update_entry(index, privacy=privacy_report(embedded))
        entry = st.session_state["home_protect_batch"]["entries"][index]
    report = entry["privacy"]
    secret = TABLE_4_7_3.get(report.method.upper())
    visual, statistical, keyed = st.columns(3)
    with visual:
        st.markdown(t("**1. Visual invisibility**", "**1. Vizual görünməzlik**"))
        st.metric("PSNR", f"{report.psnr:.1f} dB")
        st.metric("WPSNR", f"{report.wpsnr:.1f} dB")
        st.metric("SSIM", f"{report.ssim:.4f}")
        st.caption(t("Measured on this photo.", "Bu şəkildə ölçülüb."))
    with statistical:
        st.markdown(t("**2. Statistical undetectability**", "**2. Statistik aşkarlanmazlıq**"))
        if report.detection_error_pct is not None:
            st.metric(
                t("Detection error P_E", "Aşkarlanma xətası P_E"), f"{report.detection_error_pct:.1f}%",
                help=t("Share of wrong decisions of a steganalyser telling marked from clean images; "
                       "50% = cannot tell them apart.",
                       "Nişanlı və təmiz təsvirləri ayıran steqanalizatorun səhv qərarlarının payı; "
                       "50% = ayırd edə bilmir."),
            )
            st.metric("AUC", f"{report.detection_auc:.3f}")
            st.caption(t(
                "Dissertation, Table 4.7.1, for {m} α = {a:g}: SPAM-type features, 800 clean and 800 marked "
                "images. Not measured on this photo (one photo is not enough). No method-α pair reaches chance "
                "level (50%).",
                "Dissertasiya, Cədvəl 4.7.1, {m} α = {a:g} üçün: SPAM tipli əlamətlər, 800 təmiz və 800 nişanlı "
                "təsvir. Bu şəkildə ölçülmür (bir şəkil kifayət deyil). Heç bir üsul-α cütü təsadüf səviyyəsinə "
                "(50%) çatmır.",
            ).format(m=report.method, a=report.alpha))
        else:
            st.caption(t(
                "{m} α = {a:g} was not in the dissertation's steganalysis test (Table 4.7.1 covers α = 10–30).",
                "{m} α = {a:g} dissertasiyanın steqanaliz sınağında olmayıb (Cədvəl 4.7.1 α = 10–30-u əhatə edir).",
            ).format(m=report.method, a=report.alpha))
    with keyed:
        st.markdown(t("**3. Protection by secret information**", "**3. Məxfi məlumata görə qorunma**"))
        st.metric(t("BER, right original", "BER, doğru orijinal"), f"{report.right_original_ber:.1%}")
        st.metric(t("BER, wrong original", "BER, yanlış orijinal"), f"{report.wrong_original_ber:.1%}",
                  help=t("Extraction with another photo of the same size given as the original, as in 4.7.2. "
                         "~50% = the mark cannot be read without the real original.",
                         "4.7.2-dəki kimi, orijinal yerinə eyni ölçülü başqa şəkil verilərək çıxarma. "
                         "~50% = nişan əsl orijinal olmadan oxunmur."))
        if secret:
            st.caption(t(
                "Measured on this photo. Table 4.7.3 for {m}: secret needed = {s}; {p}.",
                "Bu şəkildə ölçülüb. {m} üçün Cədvəl 4.7.3: lazım olan məxfi məlumat = {s}; {p}.",
            ).format(m=report.method, s=t(secret[0], secret[1]), p=t(secret[2], secret[3])))
        if report.method.upper() == "DCT-QIM":
            st.caption(t("DCT-QIM is blind: the original is not used, the key is the secret (wrong key: BER 0.500, Table 4.7.2).",
                         "DCT-QIM kor üsuldur: orijinal istifadə olunmur, məxfi olan açardır (yanlış açar: BER 0,500, Cədvəl 4.7.2)."))
    st.warning(t(
        "Not claimed (dissertation 4.7): cryptographic strength of a key, key-recovery attacks, adaptive "
        "steganalysis or active adversarial attacks. AWSRE's decision has no privacy criterion: the DCT α = 15 it "
        "often picks is the easiest to detect (P_E 7.7%). The site's own bit scrambling uses a key that is in the "
        "public code, so it adds no secrecy.",
        "İddia olunmur (dissertasiya 4.7): açarın kriptoqrafik gücü, açarın bərpası hücumları, adaptiv "
        "steqanaliz və ya aktiv düşmənçi hücumlar. AWSRE-nin qərar funksiyasında gizlilik meyarı yoxdur: onun "
        "tez-tez seçdiyi DCT α = 15 ən asan aşkarlanandır (P_E 7,7%). Saytın öz bit qarışdırması açıq koddakı "
        "açardan istifadə edir, ona görə məxfilik əlavə etmir.",
    ))


def show_method_comparison(index: int, entry) -> None:
    _not_trained = [m for m in ALL_METHODS if m not in TRAINED_METHODS]
    st.caption((t(
        "Every method in the code, embedded and attacked for real on this photo with the same mark, "
        "key, α values, 16 training attacks and seed. Measured, not predicted. Only {r} are in "
        "AWSRE's recommender; {o} are measured for comparison. {n} were studied in separate experiments "
        "of the dissertation and are not part of this site's code.",
        "Koddakı bütün üsullar bu şəkil üzərində eyni nişan, açar, α dəyərləri, 16 təlim hücumu və "
        "toxumla həqiqətən yeridilir və hücuma məruz qalır. Ölçülür, proqnozlaşdırılmır. AWSRE-nin "
        "tövsiyə modelində yalnız {r} var; {o} müqayisə üçün ölçülür. {n} dissertasiyanın ayrıca "
        "eksperimentlərində öyrənilib və bu saytın kodunda yoxdur.",
    ) if _not_trained else t(
        "Every method in the code, embedded and attacked for real on this photo with the same mark, "
        "key, α values, 16 training attacks and seed. Measured, not predicted. All of them ({r}) are in "
        "AWSRE's recommender. {n} were studied in separate experiments of the dissertation and are not "
        "part of this site's code.",
        "Koddakı bütün üsullar bu şəkil üzərində eyni nişan, açar, α dəyərləri, 16 təlim hücumu və "
        "toxumla həqiqətən yeridilir və hücuma məruz qalır. Ölçülür, proqnozlaşdırılmır. Hamısı ({r}) "
        "AWSRE-nin tövsiyə modelindədir. {n} dissertasiyanın ayrıca eksperimentlərində öyrənilib və bu "
        "saytın kodunda yoxdur.",
    )).format(
        r=", ".join(TRAINED_METHODS),
        o=", ".join(_not_trained),
        n=t("DFT and DFT-DWT (4.2.4), the autoencoder (2.3)", "DFT və DFT-DWT (4.2.4), avtokodlayıcı (2.3)"),
    ))
    alpha_column, button_column = st.columns([2, 1])
    with alpha_column:
        alphas = st.multiselect(
            t("α values", "α dəyərləri"),
            TRAINED_ALPHAS,
            default=[entry["result"].alpha] if entry["result"].alpha in TRAINED_ALPHAS else [15.0],
            format_func=lambda a: f"{a:g}",
            key=f"home_methods_alphas_{index}",
            placeholder=t("Choose α values", "α dəyərlərini seçin"),
            help=t("All five take about 30 s.", "Beşi birlikdə təxminən 30 s çəkir."),
        )
    with button_column:
        st.write("")
        clicked = st.button(t("Measure all methods", "Bütün üsulları ölç"), use_container_width=True,
                            disabled=not alphas, key=f"home_methods_run_{index}")
    if clicked:
        bar = st.progress(0.0, text=t("Embedding and attacking...", "Yeridilir və hücum edilir..."))
        rows = compare_methods(entry["original"], entry["mark"], sorted(alphas), progress=bar.progress,
                               found_threshold=FOUND_BER_THRESHOLD)
        bar.empty()
        update_entry(index, methods=rows)
        entry = st.session_state["home_protect_batch"]["entries"][index]

    rows = entry.get("methods")
    if not rows:
        return
    chosen = (entry["result"].method, entry["result"].alpha)
    frame = pd.DataFrame([
        {
            "method": r.method, "alpha": r.alpha, "alpha_text": f"{r.alpha:g}",
            "strategy": f"{r.method}, α = {r.alpha:g}",
            "group": t("in AWSRE's recommender", "AWSRE tövsiyə modelində") if r.in_recommender
            else t("measured for comparison only", "yalnız müqayisə üçün ölçülüb"),
            "psnr": r.psnr, "wpsnr": r.wpsnr, "ssim": r.ssim, "ber": r.mean_attack_ber,
            "survived": r.attacks_survived, "seconds": r.embed_seconds,
            "chosen": (r.method, r.alpha) == chosen,
            "in_recommender": r.in_recommender,
        }
        for r in rows
    ])
    base = alt.Chart(frame).encode(
        x=alt.X("psnr:Q", title=t("Measured PSNR, dB (→ more invisible)", "Ölçülən PSNR, dB (→ daha görünməz)"),
                scale=alt.Scale(zero=False)),
        y=alt.Y("ber:Q", title=t("Measured mean BER, 16 attacks (↑ more robust)", "Ölçülən orta BER, 16 hücum (↑ daha dayanıqlı)"),
                axis=alt.Axis(format="%"), scale=alt.Scale(zero=False, reverse=True)),
        tooltip=[
            alt.Tooltip("strategy:N", title=t("Strategy", "Strategiya")),
            alt.Tooltip("psnr:Q", title="PSNR (dB)", format=".2f"),
            alt.Tooltip("ber:Q", title="BER", format=".1%"),
            alt.Tooltip("survived:Q", title=t("Attacks survived (of 16)", "Sağ qaldığı hücum (16-dan)")),
            alt.Tooltip("seconds:Q", title=t("Embed time (s)", "Yeridilmə vaxtı (s)"), format=".3f"),
        ],
    )
    points = base.mark_point(size=120, filled=True).encode(
        color=alt.Color("method:N", title=t("Method", "Üsul"), sort=ALL_METHODS,
                        scale=alt.Scale(domain=ALL_METHODS,
                                        range=PALETTE)),
        shape=alt.Shape("group:N", title=None),
    )
    labels = base.mark_text(dy=-11, fontSize=10, color=INK).encode(text="alpha_text:N")
    ring = alt.Chart(frame[frame["chosen"]]).mark_point(size=520, stroke=INK, strokeWidth=2.5).encode(
        x="psnr:Q", y="ber:Q")
    st.altair_chart((points + labels + ring).properties(height=340), use_container_width=True)
    figure_caption(t(
        "Each point is one strategy (number = α), measured on this photo. Right and up is better. "
        "The ring is AWSRE's choice. α is each method's own strength scale, so equal α does not mean "
        "equal distortion.",
        "Hər nöqtə bir strategiyadır (rəqəm = α), bu şəkil üzərində ölçülüb. Sağa və yuxarı daha "
        "yaxşıdır. Halqa AWSRE-nin seçimidir. α hər üsulun öz güc şkalasıdır, ona görə eyni α eyni "
        "təhrif demək deyil.",
    ))
    st.dataframe(
        [
            {
                t("Method", "Üsul"): ("★ " if r["chosen"] else "") + r["method"],
                "α": r["alpha_text"],
                "PSNR (dB)": f"{r['psnr']:.2f}",
                "WPSNR (dB)": f"{r['wpsnr']:.2f}",
                "SSIM": f"{r['ssim']:.4f}",
                t("Mean BER", "Orta BER"): f"{r['ber']:.1%}",
                t("Survived (of 16)", "Sağ qaldı (16-dan)"): r["survived"],
                t("Embed time (s)", "Yeridilmə (s)"): f"{r['seconds']:.3f}",
                t("In recommender", "Tövsiyə modelində"): "✓" if r["in_recommender"] else "",
            }
            for r in frame.to_dict("records")
        ],
        hide_index=True,
        use_container_width=True,
    )


# ============================================================
# VISUAL CHECK, ATTACK LAB, EXPORT AND REPRODUCIBILITY
# ============================================================

def entry_embedded(entry):
    """The chosen strategy embedded once more (deterministic: identical to
    the protected photo), kept for the attack lab. Not stored in the batch,
    only cached per session, so the session holds one copy."""
    cache = st.session_state.setdefault("home_embedded_cache", {})
    key = entry["session_id"]
    if key not in cache:
        cache.clear()
        cache[key] = embed_luma(entry["original"], entry["mark"], entry["result"].method, entry["result"].alpha)
    return cache[key]


def show_visual_check(index: int, entry, embedded) -> None:
    slider_tab, difference_tab = st.tabs(
        [t("Original ↔ protected", "Orijinal ↔ nişanlı"), t("Difference map", "Fərq xəritəsi")]
    )
    with slider_tab:
        position = st.slider(
            t("Divider position", "Bölücü xəttin yeri"),
            0, 100, 50,
            format="%d%%",
            key=f"home_compare_divider_{index}",
            help=t(
                "Left of the white line: original. Right: protected.",
                "Ağ xəttin solunda orijinal, sağında nişanlı şəkil.",
            ),
        )
        st.image(
            comparison_frame(entry["original"], entry["result"].protected, position / 100),
            caption=t("Left: original · Right: protected", "Sol: orijinal · Sağ: nişanlı"),
            use_container_width=True,
        )
    with difference_tab:
        heat, gain, largest = difference_map(embedded.luma, embedded.marked_luma)
        st.image(heat, use_container_width=True)
        st.caption(
            t(
                "|protected − original| on the luminance channel, where the mark lives. "
                "The largest change is {m:.0f} grey levels out of 255; the map is amplified "
                "×{g:.0f} so it can be seen at all. Bright = changed more.",
                "İşarənin yerləşdiyi parlaqlıq kanalında |nişanlı − orijinal|. Ən böyük "
                "dəyişiklik 255 səviyyədən {m:.0f} səviyyədir; xəritə ümumiyyətlə görünsün "
                "deyə ×{g:.0f} gücləndirilib. Parlaq = daha çox dəyişib.",
            ).format(m=largest, g=gain)
        )


ATTACK_UNITS = {
    "jpeg": ("JPEG quality (100 = best)", "JPEG keyfiyyəti (100 = ən yaxşı)"),
    "gaussian_noise": ("Noise σ (share of 0–255)", "Küy σ (0–255 aralığının payı)"),
    "salt_pepper": ("Share of pixels turned black/white", "Qara/ağ olan piksellərin payı"),
    "gaussian_blur": ("Blur kernel size (px, odd)", "Bulanıqlıq nüvəsi (px, tək)"),
    "scale": ("Shrink factor, then enlarged back", "Kiçiltmə əmsalı, sonra geri böyüdülür"),
    "crop": ("Share of width/height kept (centre)", "Saxlanan en/hündürlük payı (mərkəz)"),
    "rotation": ("Rotation angle (degrees)", "Fırlatma bucağı (dərəcə)"),
    "brightness": ("Brightness shift (grey levels)", "Parlaqlıq sürüşməsi (boz səviyyə)"),
    "contrast": ("Contrast change", "Kontrast dəyişikliyi"),
    "gamma": ("Gamma (1 = unchanged)", "Qamma (1 = dəyişməz)"),
    "sharpen": ("Sharpening strength", "Kəskinləşdirmə gücü"),
}

ATTACK_NAMES = {
    "jpeg": ("JPEG compression", "JPEG sıxma"),
    "gaussian_noise": ("Gaussian noise", "Gauss küyü"),
    "salt_pepper": ("Salt & pepper noise", "Duz-istiot küyü"),
    "gaussian_blur": ("Blur", "Bulanıqlıq"),
    "scale": ("Scaling", "Miqyaslama"),
    "crop": ("Cropping", "Kəsmə"),
    "rotation": ("Rotation", "Fırlatma"),
    "brightness": ("Brightness", "Parlaqlıq"),
    "contrast": ("Contrast", "Kontrast"),
    "gamma": ("Gamma", "Qamma"),
    "sharpen": ("Sharpening", "Kəskinləşdirmə"),
}


def advice_when_lost(attack: str) -> str:
    if attack in ("crop", "rotation"):
        return t(
            "These methods read the mark block by block, so any shift or turn of the "
            "pixel grid loses it. Before checking, bring the copy back to the original "
            "framing; if you know the final size (e.g. Instagram), crop the photo to it "
            "first and protect it afterwards.",
            "Bu üsullar nişanı blok-blok oxuyur, ona görə piksel torunun istənilən "
            "sürüşməsi və ya fırlanması onu itirir. Yoxlamadan əvvəl nüsxəni orijinal "
            "kadra qaytarın; son ölçünü bilirsinizsə (məs. Instagram), şəkli əvvəlcə "
            "ona kəsin, sonra qoruyun.",
        )
    if attack == "scale":
        return t(
            "Too much detail was lost when the photo was shrunk. Protect the photo at "
            "the size it will be published, or compare a stronger α below.",
            "Şəkil kiçildiləndə həddən çox detal itdi. Şəkli dərc olunacağı ölçüdə "
            "qoruyun və ya aşağıda daha güclü α ilə müqayisə edin.",
        )
    return t(
        "Try a stronger α or another method with \"Compare\" above (a stronger α is "
        "more robust but slightly more visible), then test this attack again.",
        "Yuxarıdakı \"Müqayisə et\" ilə daha güclü α və ya başqa üsulu sınayın (güclü α "
        "daha dayanıqlıdır, amma bir az daha görünür), sonra bu hücumu yenidən yoxlayın.",
    )


def show_attack_lab(index: int, entry, embedded) -> None:
    st.caption(
        t(
            "Attack the protected photo yourself. Everything is measured on this "
            "photo with AWSRE's strategy ({m}, α = {a:g}); random attacks use the fixed "
            "seed 2026, so the same setting always gives the same result.",
            "Nişanlı şəkli özünüz hücuma məruz qoyun. Hər şey bu şəkil üzərində AWSRE "
            "strategiyası ({m}, α = {a:g}) ilə ölçülür; təsadüfi hücumlar sabit 2026 "
            "toxumundan istifadə edir, ona görə eyni ayar həmişə eyni nəticəni verir.",
        ).format(m=embedded.method, a=embedded.alpha)
    )
    attack_column, strength_column = st.columns([1, 1.4])
    with attack_column:
        attack_key = st.selectbox(
            t("Attack", "Hücum"),
            [a.key for a in LAB_ATTACKS],
            format_func=lambda k: t(*ATTACK_NAMES[k]),
            key=f"home_lab_attack_{index}",
        )
    spec = LAB_ATTACKS_BY_KEY[attack_key]
    with strength_column:
        is_int = float(spec.step).is_integer() and float(spec.minimum).is_integer()
        cast = int if is_int else float
        parameter = st.slider(
            t(*ATTACK_UNITS[attack_key]),
            cast(spec.minimum), cast(spec.maximum), cast(spec.default), cast(spec.step),
            key=f"home_lab_strength_{index}_{attack_key}",
        )

    outcome = run_attack(embedded, attack_key, float(parameter))
    image_column, mark_column, result_column = st.columns([1.6, 1, 1.2])
    with image_column:
        st.image(
            outcome.attacked_luma,
            caption=t("Attacked copy (luminance)", "Hücumlu nüsxə (parlaqlıq)"),
            use_container_width=True,
        )
    with mark_column:
        st.image(mark_preview(outcome.extracted_mark), caption=t("Extracted mark", "Çıxarılan nişan"), width=128)
        st.image(mark_preview(entry["mark"]), caption=t("Embedded mark", "Yerləşdirilən nişan"), width=128)
    with result_column:
        st.metric(
            t("Wrong bits (BER)", "Səhv bitlər (BER)"),
            f"{outcome.ber:.1%}",
            help=t(
                "Share of the 1,024 bits read back wrong. 0% = perfect; ~50% = chance, the mark is gone.",
                "Geri oxunan 1 024 bitdən səhv olanların payı. 0% = mükəmməl; ~50% = təsadüf, nişan itib.",
            ),
        )
        psnr_text = "∞" if outcome.psnr_attacked == float("inf") else f"{outcome.psnr_attacked:.1f} dB"
        st.metric(
            t("Attack strength (PSNR)", "Hücumun gücü (PSNR)"),
            psnr_text,
            help=t(
                "PSNR of the attacked copy against the protected photo: lower = the attack changed the photo more.",
                "Hücumlu nüsxənin nişanlı şəklə görə PSNR-i: aşağı = hücum şəkli daha çox dəyişib.",
            ),
        )
        if outcome.found:
            st.success(t("Detected", "Aşkarlandı"))
        else:
            st.error(t("Not detected", "Aşkarlanmadı"))
    if not outcome.found:
        st.info(advice_when_lost(attack_key))
    st.caption(
        t(
            "Detected = at most {th:.0%} of the bits wrong, the same rule as Verify "
            "(with no watermark ~50% are wrong).",
            "Aşkarlandı = bitlərin ən çox {th:.0%}-i səhvdir, \"Yoxla\" ilə eyni qayda "
            "(su nişanı olmadıqda ~50%-i səhv olur).",
        ).format(th=FOUND_BER_THRESHOLD)
    )

    if st.button(
        t("Run all attacks (table)", "Bütün hücumları işə sal (cədvəl)"),
        use_container_width=True,
        key=f"home_lab_sweep_{index}",
    ):
        with st.spinner(t("Running every attack...", "Bütün hücumlar tətbiq olunur...")):
            update_entry(index, sweep=attack_sweep(embedded))
        entry = st.session_state["home_protect_batch"]["entries"][index]

    if entry.get("sweep"):
        sweep = entry["sweep"]
        table = pd.DataFrame(
            [
                {
                    t("Attack", "Hücum"): t(*ATTACK_NAMES[o.attack]),
                    t("Setting", "Ayar"): attack_label(o.attack, o.parameter),
                    "BER": f"{o.ber:.1%}",
                    t("Result", "Nəticə"): ("✓ " + t("detected", "aşkarlandı")) if o.found
                    else ("✗ " + t("not detected", "aşkarlanmadı")),
                }
                for o in sweep
            ]
        )
        st.dataframe(table, hide_index=True, use_container_width=True)
        survived = sum(o.found for o in sweep)
        st.caption(
            t(
                "Survived {k} of {n} attack settings. Rotation and cropping are a known "
                "limit of these methods (see Limitations).",
                "{n} hücum ayarından {k}-də sağ qaldı. Fırlatma və kəsmə bu üsulların "
                "məlum məhdudiyyətidir (bax: Məhdudiyyətlər).",
            ).format(k=survived, n=len(sweep))
        )


def show_export(index: int, entry, embedded, wpsnr_value: float) -> None:
    awsre_row = next(row for row in entry["comparison"] if row.is_awsre)
    fingerprint = entry["fingerprint"]
    stem = entry["name"].rsplit(".", 1)[0]
    st.markdown(
        t("Session number: **{s}** · {c}", "Sessiya nömrəsi: **{s}** · {c}").format(
            s=entry["session_id"], c=entry["created_local"]
        ),
        help=t(
            "Quote this number in the dissertation; the CSV and PDF carry it together with "
            "everything needed to repeat the result.",
            "Bu nömrəni dissertasiyada istinad üçün göstərin; CSV və PDF onu nəticəni "
            "təkrarlamaq üçün lazım olan hər şeylə birlikdə saxlayır.",
        ),
    )
    png_column, csv_column, pdf_column = st.columns(3)
    with png_column:
        st.download_button(
            t("Protected photo (PNG)", "Nişanlı şəkil (PNG)"),
            data=protected_png(entry),
            file_name=f"{stem}_awsre.png",
            mime="image/png",
            use_container_width=True,
            key=f"home_export_png_{index}",
        )
    with csv_column:
        st.download_button(
            t("Results (CSV)", "Nəticələr (CSV)"),
            data=results_csv(
                entry["session_id"], entry["created_local"], entry["name"], fingerprint,
                awsre_row, wpsnr_value, entry.get("sweep"), entry.get("methods"), entry.get("privacy"),
            ),
            file_name=f"{entry['session_id']}.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"home_export_csv_{index}",
        )
    with pdf_column:
        if st.button(t("Prepare PDF report", "PDF hesabatı hazırla"), use_container_width=True, key=f"home_export_pdf_make_{index}"):
            heat, gain, _ = difference_map(embedded.luma, embedded.marked_luma)
            with st.spinner(t("Writing the PDF...", "PDF yazılır...")):
                pdf = results_pdf(
                    az=t("en", "az") == "az",
                    session_id=entry["session_id"],
                    created_local=entry["created_local"],
                    photo_name=entry["name"],
                    fingerprint=fingerprint,
                    awsre_row=awsre_row,
                    wpsnr_value=wpsnr_value,
                    candidates=entry["result"].recommendation.candidates,
                    original=entry["original"],
                    protected=entry["result"].protected,
                    difference=heat,
                    difference_gain=gain,
                    attack_label=attack_label,
                    sweep=entry.get("sweep"),
                    methods=entry.get("methods"),
                    privacy=entry.get("privacy"),
                    domain=entry.get("domain"),
                    dynamic=entry.get("dynamic"),
                    awsre_winner=(entry["result"].recommendation.winner["method"],
                                  entry["result"].recommendation.winner["alpha"]),
                    found_threshold=FOUND_BER_THRESHOLD,
                )
            st.session_state[f"home_export_pdf_{index}"] = (entry["session_id"], pdf)
        ready = st.session_state.get(f"home_export_pdf_{index}")
        if ready and ready[0] == entry["session_id"]:
            st.download_button(
                t("Download PDF", "PDF-i endir"),
                data=ready[1],
                file_name=f"{entry['session_id']}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
                key=f"home_export_pdf_{index}_download",
            )
    if entry.get("sweep") is None:
        st.caption(t(
            "Run \"all attacks\" in the attack lab first to include that table in the CSV and PDF.",
            "Həmin cədvəlin CSV və PDF-ə düşməsi üçün əvvəlcə hücum laboratoriyasında \"bütün hücumlar\"ı işə salın.",
        ))

    with st.expander(t("Repeat this result", "Bu nəticəni təkrarla")):
        st.markdown(
            t(
                "Everything that decides the numbers. The same image (by SHA-256), mark, key, "
                "seed and code/model version give the same numbers, here or from a script:",
                "Rəqəmləri müəyyən edən hər şey. Eyni şəkil (SHA-256 ilə), nişan, açar, toxum "
                "və kod/model versiyası eyni rəqəmləri verir, burada da, skriptlə də:",
            )
        )
        st.code(fingerprint_json(fingerprint), language="json")
        st.code(
            f"python scripts/reproduce.py --image \"{entry['name']}\" "
            f"--method {entry['result'].method} --alpha {entry['result'].alpha:g}",
            language="bash",
        )
        if st.button(t("Re-run now and compare", "İndi yenidən işə sal və müqayisə et"), key=f"home_repeat_{index}"):
            with st.spinner(t("Embedding and attacking again...", "Yenidən yerləşdirilir və hücum edilir...")):
                again = measure_strategy(entry["original"], entry["mark"], entry["result"].method, entry["result"].alpha)
            rows = [
                ("PSNR (dB)", awsre_row.psnr, again["psnr"]),
                ("SSIM", awsre_row.ssim, again["ssim"]),
                (t("Mean BER, 16 attacks", "Orta BER, 16 hücum"), awsre_row.mean_attack_ber, again["mean_attack_ber"]),
                (t("BER without attack", "Hücumsuz BER"), awsre_row.clean_ber, again["clean_ber"]),
            ]
            st.dataframe(
                [
                    {
                        t("Metric", "Göstərici"): name,
                        t("First run", "İlk icra"): f"{first:.6g}",
                        t("Re-run", "Təkrar icra"): f"{second:.6g}",
                        t("Same", "Eyni"): "✓" if first == second else "✗",
                    }
                    for name, first, second in rows
                ],
                hide_index=True,
                use_container_width=True,
            )


def show_photo_details(index: int, entry, weights) -> None:
    result = entry["result"]

    if entry["comparison"] is None:
        with st.spinner(t(
            "Checking the prediction against 16 attacks...",
            "Proqnoz 16 hücumla yoxlanılır...",
        )):
            awsre_row = measure_candidate(
                entry["original"], entry["mark"], result.recommendation, result.method, result.alpha,
                attack_model=attack_model, chosen=(result.method, result.alpha),
            )
        update_entry(index, comparison=[awsre_row])
        entry = st.session_state["home_protect_batch"]["entries"][index]

    comparison = entry["comparison"]
    awsre_row = next(row for row in comparison if row.is_awsre)

    st.success(
        t(
            "Protected with {m}, α = {a:g} ({how}). The difference is invisible to the eye.",
            "{m}, α = {a:g} ilə qorundu ({how}). Fərq gözlə görünmür.",
        ).format(m=result.method, a=result.alpha, how=(
            t("dynamic α for {c}, {r}", "{c} üçün dinamik α, {r}").format(
                c=t(entry["domain"].context.name_en, entry["domain"].context.name_az).lower(),
                r=t(entry["dynamic"].regime.name_en, entry["dynamic"].regime.name_az))
            if entry.get("dynamic") is not None and entry["dynamic"].regime is not None else
            t("domain-priority choice for {c}", "{c} üçün domen-prioritetli seçim").format(
                c=t(entry["domain"].context.name_en, entry["domain"].context.name_az).lower())
            if entry.get("domain") is not None else t("AWSRE's choice", "AWSRE-nin seçimi")))
    )
    stem = entry["name"].rsplit(".", 1)[0]
    st.download_button(
        t("Download protected photo (PNG)", "Qorunmuş şəkli endir (PNG)"),
        data=protected_png(entry),
        file_name=f"{stem}_awsre.png",
        mime="image/png",
        type="primary",
        use_container_width=True,
        key=f"home_protect_download_{index}",
    )
    st.caption(t("Keep the original: verification compares against it.", "Orijinalı saxlayın: yoxlama onunla müqayisə edir."))

    embedded = entry_embedded(entry)
    if entry.get("wpsnr") is None:
        update_entry(index, wpsnr=wpsnr(embedded.luma, embedded.marked_luma))
        entry = st.session_state["home_protect_batch"]["entries"][index]

    st.divider()
    st.subheader(t("3. Recommendation: why this strategy?", "3. Tövsiyə: niyə bu strategiya?"))
    if entry.get("domain") is not None:
        show_domain_choice(entry["domain"])
        show_dynamic_alpha(index, entry)
        entry = st.session_state["home_protect_batch"]["entries"][index]
        st.markdown(t(
            "**For comparison: what AWSRE would choose without a domain label** (predicted, nothing embedded):",
            "**Müqayisə üçün: tətbiq etiketi olmadan AWSRE nə seçərdi** (proqnoz, heç nə yeridilməyib):",
        ))
    show_strategy_grid(result)
    show_pareto_chart(result)
    show_choice_explanation(result, weights)
    st.markdown(t("**Prediction vs reality**", "**Proqnoz vs reallıq**"))
    show_measurement_table(comparison)
    show_compare_controls(index, entry)

    st.divider()
    st.subheader(t("4. Embedding and check", "4. Yeridilmə və yoxlama"))
    show_visual_check(index, entry, embedded)
    show_record_written(entry["record"])
    show_metrics(awsre_row, entry["wpsnr"])
    show_extraction(awsre_row, entry["mark"])
    st.markdown(t("#### Hiding: three levels, measured", "#### Gizlilik: üç səviyyə, ölçülüb"))
    show_privacy(index, entry, embedded)
    entry = st.session_state["home_protect_batch"]["entries"][index]

    st.divider()
    st.subheader(t("5. Attacks", "5. Hücumlar"))
    st.markdown(t("**The 16 training attacks: predicted vs measured**", "**16 təlim hücumu: proqnoz və ölçmə**"))
    show_robustness_chart(comparison)
    st.markdown(t("**Attack lab**", "**Hücum laboratoriyası**"))
    show_attack_lab(index, entry, embedded)
    entry = st.session_state["home_protect_batch"]["entries"][index]

    st.divider()
    st.subheader(t("6. Method comparison", "6. Üsulların müqayisəsi"))
    show_method_comparison(index, entry)
    entry = st.session_state["home_protect_batch"]["entries"][index]

    st.divider()
    st.subheader(t("7. Export and reproduce", "7. İxrac və təkrarlama"))
    show_export(index, entry, embedded, entry["wpsnr"])



# ============================================================
# HEADER
# ============================================================

lead(
    t(
        "Add an invisible watermark to your photos, and check later whether a copy carries it.",
        "Şəkillərinizə görünməz su nişanı əlavə edin və sonra hər hansı nüsxədə onun olub-olmadığını yoxlayın.",
    )
)

clean_model, strategy_model, attack_model, _attack_path, model_errors = load_models()
if model_errors:
    st.error(
        t(
            "The trained models were not found. Run experiments/train_performance_models.py first.",
            "Öyrədilmiş modellər tapılmadı. Əvvəlcə experiments/train_performance_models.py-ı işə salın.",
        )
    )
    st.stop()

protect_tab, verify_tab, results_tab, dissertation_tab = st.tabs(
    [
        t("Protect", "Qoru"),
        t("Verify", "Yoxla"),
        t("Research results", "Elmi nəticələr"),
        t("Dissertation", "Dissertasiya"),
    ]
)

with results_tab:
    show_research_results()

with dissertation_tab:
    show_dissertation()


# ============================================================
# PROTECT
# ============================================================

with protect_tab:
    st.subheader(t("1. Photo and watermark", "1. Şəkil və su nişanı"))
    source = st.radio(
        t("Photo source", "Şəklin mənbəyi"),
        ["upload", "sample"],
        format_func=lambda s: t("My own photos", "Öz şəkillərim") if s == "upload"
        else t("Sample photo (demo, no upload)", "Nümunə şəkil (demo, yükləmədən)"),
        horizontal=True,
        key="home_protect_source",
    )
    if source == "sample":
        sample_name = st.selectbox(
            t("Sample photo", "Nümunə şəkil"),
            list(SAMPLE_PHOTOS),
            format_func=lambda n: t(*SAMPLE_PHOTOS[n]),
            key="home_protect_sample",
        )
        photo_inputs = [(f"{sample_name}.png", lambda n=sample_name: sample_photo(n))]
        st.image(sample_photo(sample_name), width=260)
        st.caption(t(
            "Sample photos from scikit-image (public domain / CC0). They were not in the "
            "training data, so the predictions are as uncertain as for your own photos.",
            "Nümunə şəkillər scikit-image-dəndir (ictimai mülkiyyət / CC0). Onlar təlim "
            "verilənlərində olmayıb, ona görə proqnozlar öz şəkilləriniz qədər qeyri-müəyyəndir.",
        ))
    else:
        photo_files = st.file_uploader(
            t("Photos to protect (one or more)", "Qorunacaq şəkillər (bir və ya bir neçə)"),
            type=PHOTO_TYPES,
            accept_multiple_files=True,
            key="home_protect_photos",
        )
        photo_inputs = [(f.name, lambda f=f: read_rgb(f)) for f in photo_files or []]
    st.caption(t(
        "Privacy: photos are processed in this browser session's memory only. They are "
        "not saved on the server or logged, and are gone when you close the tab. "
        "Limit: {mp} megapixels per photo, 25 MB per file.",
        "Məxfilik: şəkillər yalnız bu brauzer sessiyasının yaddaşında emal olunur. "
        "Onlar serverdə saxlanmır və jurnala yazılmır, səhifəni bağlayanda silinir. "
        "Limit: hər şəkil {mp} meqapiksel, hər fayl 25 MB.",
    ).format(mp=MAX_PIXELS // 1_000_000))
    author_column, note_column = st.columns([1, 1.4])
    with author_column:
        protect_author = st.text_input(
            t("Author (your name)", "Müəllif (adınız)"),
            max_chars=120,
            key="home_protect_author",
            placeholder=t("e.g. Jane Doe", "məs. Abdurrahman Vaqifli"),
        )
    with note_column:
        protect_note = st.text_input(
            t("Note (optional)", "Qeyd (istəyə bağlı)"),
            max_chars=200,
            key="home_protect_note",
            placeholder=t("e.g. © 2026, do not reuse", "məs. © 2026, icazəsiz istifadə olunmasın"),
        )
    st.caption(
        t(
            "Saved into the PNG file together with the date, time, method and α, "
            "and shown in the Verify tab.",
            "Tarix, saat, metod və α ilə birlikdə PNG faylına yazılır və "
            "\"Yoxla\" bölməsində göstərilir.",
        )
    )
    protect_mark, _ = custom_mark_input("home_protect_logo")

    context_key, weights, regime_key = priority_panel()
    decision_key = (context_key, weights, regime_key)
    previous = st.session_state.get("home_protect_batch")
    # Live update: once photos are protected, changing the domain or a
    # priority re-runs the choice (and the embedding) for the same photos.
    weights_changed = (
        previous is not None
        and previous["names"] == tuple(name for name, _ in photo_inputs)
        and previous.get("decision_key") != decision_key
    )

    if st.button(
        t("Protect", "Qoru"),
        type="primary",
        use_container_width=True,
        disabled=not photo_inputs,
        key="home_protect_button",
    ) or (weights_changed and photo_inputs):
        entries, skipped, too_large = [], [], []
        progress = st.progress(0.0, text=t("Choosing a strategy for each photo...", "Hər şəkil üçün strategiya seçilir..."))
        for position, (photo_name, load_photo) in enumerate(photo_inputs):
            photo = load_photo()
            if photo.shape[0] * photo.shape[1] > MAX_PIXELS:
                too_large.append(photo_name)
                progress.progress((position + 1) / len(photo_inputs))
                continue
            try:
                domain = dynamic = None
                chosen_alpha = None
                if context_key != UNKNOWN_CONTEXT and min(photo.shape[:2]) >= MIN_SIDE:
                    rows = measure_alphas(photo, protect_mark)
                    domain = choose_alpha(rows, DOMAIN_CONTEXTS_BY_KEY[context_key])
                    chosen_alpha = domain.alpha
                    if regime_key != STANDARD_REGIME:
                        dynamic = choose_dynamic(measure_pool(photo, protect_mark), domain.context, regime_key)
                        chosen_alpha = dynamic.alpha
                result = protect(
                    photo, protect_mark, clean_model, strategy_model, weights=weights,
                    fixed_strategy=None if domain is None else (domain.method, chosen_alpha),
                )
            except ValueError:
                skipped.append(photo_name)
            else:
                fingerprint = run_fingerprint(photo, protect_mark, result.method, result.alpha)
                fingerprint["decision"] = "domain-priority (3.2)" if domain else "AWSRE (3.3)"
                fingerprint["context"] = context_key
                if dynamic is not None:
                    fingerprint["decision"] = "dynamic alpha by attack regime (3.2.6)"
                    fingerprint["attack_regime"] = regime_key
                fingerprint["awsre_priority_w_mse_ber_time"] = None if weights is None else list(weights)
                entries.append({
                    "domain": domain,
                    "dynamic": dynamic,
                    "name": photo_name,
                    "session_id": new_session_id(),
                    "created_local": now_local_text(),
                    "fingerprint": fingerprint,
                    "sweep": None,
                    "wpsnr": None,
                    "original": photo,
                    "mark": protect_mark,
                    "result": result,
                    "comparison": None,
                    "record": make_record(
                        result.protected, protect_author, protect_note,
                        result.method, result.alpha, psnr=result.psnr,
                    ),
                    "png": None,
                })
            progress.progress((position + 1) / len(photo_inputs))
        progress.empty()
        st.session_state["home_protect_batch"] = {
            "names": tuple(name for name, _ in photo_inputs),
            "entries": entries,
            "skipped": skipped,
            "too_large": too_large,
            "weights": weights,
            "decision_key": decision_key,
        }

    batch = st.session_state.get("home_protect_batch")
    current_names = tuple(name for name, _ in photo_inputs)
    if batch is not None and batch["names"] == current_names:
        if batch.get("too_large"):
            st.warning(
                t(
                    "Skipped (larger than {mp} megapixels; please downscale): {names}",
                    "Ötürüldü ({mp} meqapikseldən böyük; zəhmət olmasa kiçildin): {names}",
                ).format(mp=MAX_PIXELS // 1_000_000, names=", ".join(batch["too_large"]))
            )
        if batch["skipped"]:
            st.warning(
                t(
                    "Skipped (smaller than {n} px): {names}",
                    "Ötürüldü ({n} px-dən kiçik): {names}",
                ).format(n=MIN_SIDE, names=", ".join(batch["skipped"]))
            )

        entries = batch["entries"]
        if len(entries) > 1:
            st.markdown(t("#### Each photo got its own strategy", "#### Hər şəkil öz strategiyasını aldı"))
            st.dataframe(
                [
                    {
                        t("Photo", "Şəkil"): entry["name"],
                        t("Size", "Ölçü"): f"{entry['original'].shape[1]}×{entry['original'].shape[0]}",
                        t("AWSRE choice", "AWSRE seçimi"): f"{entry['result'].method}, α = {entry['result'].alpha:g}",
                        t("PSNR predicted", "PSNR proqnoz"): f"{entry['result'].recommendation.winner['pred_clean_psnr']:.1f} dB",
                        t("Wrong bits predicted", "Səhv bitlər proqnoz"): f"{entry['result'].recommendation.winner['pred_mean_attack_ber']:.1%}",
                    }
                    for entry in entries
                ],
                hide_index=True,
                use_container_width=True,
            )
            distinct = len({(e["result"].method, e["result"].alpha) for e in entries})
            st.caption(
                t(
                    "{k} different strategies for {n} photos. Each photo was analysed "
                    "separately from its own features.",
                    "{n} şəkil üçün {k} fərqli strategiya. Hər şəkil öz xüsusiyyətlərinə "
                    "görə ayrıca analiz edildi.",
                ).format(k=distinct, n=len(entries))
            )
            st.download_button(
                t("Download all protected photos (ZIP)", "Bütün qorunmuş şəkilləri endir (ZIP)"),
                data=zip_bytes(entries),
                file_name="awsre_protected.zip",
                mime="application/zip",
                use_container_width=True,
                key="home_protect_zip",
            )
            selected = st.selectbox(
                t("Show details for", "Ətraflı bax"),
                range(len(entries)),
                format_func=lambda i: entries[i]["name"],
                key="home_protect_selected",
            )
            st.divider()
        else:
            selected = 0

        if entries:
            show_photo_details(selected, entries[selected], batch.get("weights"))


# ============================================================
# VERIFY
# ============================================================

with verify_tab:
    suspect_column, original_column = st.columns(2)
    with suspect_column:
        suspect_file = st.file_uploader(
            t("Photo to check", "Yoxlanılacaq şəkil"),
            type=PHOTO_TYPES,
            key="home_verify_suspect",
        )
    with original_column:
        original_file = st.file_uploader(
            t("Your original photo", "Orijinal şəkliniz"),
            type=PHOTO_TYPES,
            key="home_verify_original",
        )

    verify_mark, _ = custom_mark_input("home_verify_logo")
    if suspect_file is not None and original_file is None:
        st.caption(t(
            "Upload your original photo as well to look for the watermark in the pixels.",
            "Su nişanını piksellərdə axtarmaq üçün orijinal şəklinizi də yükləyin.",
        ))

    if st.button(
        t("Verify", "Yoxla"),
        type="primary",
        use_container_width=True,
        disabled=suspect_file is None or original_file is None,
        key="home_verify_button",
    ):
        with st.spinner(t("Looking for the watermark...", "Su nişanı axtarılır...")):
            outcome = verify(read_rgb(suspect_file), read_rgb(original_file), verify_mark)
        st.session_state["home_verify_result"] = {
            "names": (suspect_file.name, original_file.name),
            "outcome": outcome,
            "mark": verify_mark,
        }

    saved = st.session_state.get("home_verify_result")
    current_names = (
        suspect_file.name if suspect_file else None,
        original_file.name if original_file else None,
    )
    record_check = read_record(suspect_file.getvalue()) if suspect_file is not None else None
    has_result = saved is not None and saved["names"] == current_names

    # 1. The verdict, in one line, before any details.
    if has_result:
        outcome = saved["outcome"]
        record_line = record_status_text(record_check)
        if outcome.identical:
            verdict(
                t("This is the original photo itself", "Bu, orijinal şəklin özüdür"),
                t("There is no watermark to find. ", "Tapılacaq su nişanı yoxdur. ") + record_line,
                kind="neutral",
            )
        elif outcome.found:
            verdict(
                t("Watermark found", "Su nişanı tapıldı"),
                t("{m:.0f}% of the 1,024 bits match your mark. ", "1 024 bitin {m:.0f}%-i nişanınızla uyğundur. ").format(
                    m=outcome.match_percent
                ) + record_line,
                kind="positive",
            )
            expected_column, found_column, _ = st.columns([1, 1, 2])
            with expected_column:
                st.image(mark_preview(saved["mark"]), caption=t("Your mark", "Sizin nişan"), width=128)
            with found_column:
                st.image(mark_preview(outcome.extracted_mark), caption=t("Found in the photo", "Şəkildə tapılan"), width=128)
        else:
            verdict(
                t("No watermark found", "Su nişanı tapılmadı"),
                t(
                    "At best {m:.0f}% of the bits match; at least {need:.0f}% are needed. ",
                    "Ən yaxşı halda bitlərin {m:.0f}%-i uyğundur; ən azı {need:.0f}% lazımdır. ",
                ).format(m=outcome.match_percent, need=100 * (1 - FOUND_BER_THRESHOLD)) + record_line
                if np.isfinite(outcome.ber) else record_line,
                kind="negative",
            )
            st.caption(
                t(
                    "Either this copy was never protected with this original, or it was "
                    "cropped or rotated: AWSRE's methods do not survive cropping or rotation.",
                    "Ya bu nüsxə həmin orijinalla qorunmayıb, ya da kəsilib və ya fırladılıb: "
                    "AWSRE metodları kəsmə və fırlatmaya davamlı deyil.",
                )
            )

    # 2. The author record from the file's metadata, as a card.
    if record_check is not None:
        with st.container(border=True):
            show_record_check(record_check)

    if has_result:
        outcome = saved["outcome"]
        with st.expander(t("How this was decided", "Bu necə müəyyən edildi")):
            st.markdown(
                t(
                    "Each trained method's extractor compares the copy with your "
                    "original and reads back 1,024 bits. With no watermark about half "
                    "the bits are wrong (chance). The watermark counts as found when "
                    "at most {th:.0%} are wrong, far below what chance can produce.",
                    "Hər öyrədilmiş metodun çıxarıcısı nüsxəni orijinalınızla müqayisə "
                    "edib 1 024 bit oxuyur. Su nişanı yoxdursa, bitlərin təxminən "
                    "yarısı səhv olur (təsadüf). Səhv bitlər ən çox {th:.0%} olduqda "
                    "su nişanı tapılmış sayılır, bu isə təsadüfən alına bilməz.",
                ).format(th=FOUND_BER_THRESHOLD)
            )
            if outcome.per_method_ber:
                st.dataframe(
                    [
                        {t("Method", "Metod"): method, t("Wrong bits", "Səhv bitlər"): f"{ber:.1%}"}
                        for method, ber in outcome.per_method_ber.items()
                    ],
                    hide_index=True,
                    use_container_width=True,
                )
