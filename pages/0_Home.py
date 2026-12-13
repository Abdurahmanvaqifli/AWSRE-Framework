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
from core.provenance import make_record, png_with_record, read_record
from core.recommender import MODEL_SUMMARY, TRAINED_ALPHAS, TRAINED_METHODS
from core.recommender import load_models as _load_models_uncached
from i18n import t
from research_results import show_research_results

try:
    st.set_page_config(page_title="AWSRE", page_icon="🛡️", layout="centered")
except st.errors.StreamlitAPIException:
    pass

TEAL = "#0A6C70"
ORANGE = "#B0501F"
PHOTO_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"]


# ============================================================
# HELPERS
# ============================================================

@st.cache_resource(show_spinner=False)
def load_models():
    return _load_models_uncached()


def _pareto_hit_text() -> str:
    """Pareto hit rate of the models in use: from model_summary.json for the
    5-method models, the dissertation's 94.7% for the 3-method models."""
    rate = ((MODEL_SUMMARY or {}).get("recommendation") or {}).get("pareto_hit_rate")
    return f"{100 * rate:.1f}%" if rate is not None else "94.7%"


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
    }
    return labels.get(attack, attack + " {p:g}").format(p=parameter)


def strategy_name(row) -> str:
    return ("AWSRE: " if row.is_awsre else "") + f"{row.method}, α = {row.alpha:g}"


def custom_mark_input(key: str):
    """Optional logo upload. Returns (mark, is_custom)."""
    with st.expander(t("Use your own logo (optional)", "Öz loqonuz (istəyə bağlı)")):
        logo = st.file_uploader(
            t("Logo image", "Loqo şəkli"),
            type=["png", "jpg", "jpeg", "bmp"],
            key=key,
        )
        mark = mark_from_image(np.asarray(Image.open(logo).convert("L"))) if logo else default_mark()
        st.image(
            mark_preview(mark),
            caption=t("What gets hidden (32×32)", "Gizlədilən nişan (32×32)"),
            width=128,
        )
        st.caption(
            t(
                "Bold, simple logos work best. Thin text disappears at 32×32.",
                "Qalın, sadə loqolar ən yaxşısıdır. Nazik yazı 32×32-də itir.",
            )
        )
    return mark, logo is not None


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

def show_metrics(awsre_row) -> None:
    psnr_column, ssim_column, ber_column, corr_column = st.columns(4)
    with psnr_column:
        st.metric("PSNR", f"{awsre_row.psnr:.1f} dB", help=t(
            "Invisibility. Above ~40 dB the change cannot be seen.",
            "Görünməzlik. ~40 dB-dən yuxarı dəyişiklik gözlə görünmür.",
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
            "Measured on this photo: PSNR/SSIM against the original, BER and "
            "correlation after the 16 attacks the models were trained on.",
            "Bu şəkil üzərində ölçülüb: PSNR/SSIM orijinala görə, BER və "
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
            "best balance of invisibility, robustness and speed: **{m}, α = {a:g}**.",
            "AWSRE heç nə yerləşdirmədən əvvəl bu şəklin ölçülmüş "
            "xüsusiyyətlərinə görə {n} strategiyanın nəticəsini proqnozlaşdırdı "
            "və görünməzlik, davamlılıq və sürət arasında ən balanslısını "
            "seçdi: **{m}, α = {a:g}**.",
        ).format(n=len(result.recommendation.candidates), m=result.method, a=result.alpha)
    )

    grid = result.recommendation.candidates[
        ["method", "alpha", "pareto_optimal", "pred_clean_psnr", "pred_mean_attack_ber"]
    ].copy()
    grid["alpha_label"] = grid["alpha"].map(lambda a: f"α {a:g}")
    grid["is_winner"] = (grid["method"] == result.method) & (grid["alpha"] == result.alpha)
    # Each cell shows both sides of the trade-off: invisibility on top,
    # robustness below. Showing PSNR alone made the highest-PSNR cell look
    # like the obvious winner.
    grid["label"] = [
        ("🏆 " if win else ("✓ " if pareto else "")) + f"{psnr:.1f} dB"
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
            scale=alt.Scale(scheme=alt.SchemeParams(name="tealblues", extent=[0.05, 0.5]), zero=False),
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
    text = base.mark_text(fontSize=13, fontWeight="bold", dy=-8).encode(text="label:N", color=alt.value("#13201F"))
    ber_text = base.mark_text(fontSize=11, dy=9).encode(text="ber_label:N", color=alt.value("#7A2E0E"))
    st.altair_chart(
        (cells + winner_box + text + ber_text).properties(height=64 * len(shown_methods) + 36),
        use_container_width=True,
    )
    st.caption(
        t(
            "Each cell: predicted PSNR (dB, higher = more invisible) and predicted "
            "wrong bits after attacks (lower = more robust). The highest PSNR is "
            "not automatically best: it usually comes with more wrong bits. ✓ = "
            "Pareto-optimal: no other strategy is "
            "predicted to be at least as good on all three objectives (distortion, "
            "wrong bits after attacks, time) and better on one. 🏆 = among the ✓, "
            "the one closest to the ideal point: AWSRE's choice.",
            "Hər hüceyrə: proqnozlaşdırılan PSNR (dB, yüksək = daha görünməz) və "
            "hücumdan sonra proqnozlaşdırılan səhv bitlər (aşağı = daha davamlı). "
            "Ən yüksək PSNR avtomatik ən yaxşı deyil: adətən daha çox səhv bitlə "
            "gəlir. ✓ = Pareto-optimal: heç bir "
            "başqa strategiyanın üç meyarın (təhrif, hücumdan sonra səhv bitlər, "
            "vaxt) hamısında ən azı onun qədər yaxşı və birində daha yaxşı olacağı "
            "proqnozlaşdırılmır. 🏆 = ✓-lar arasında ideal nöqtəyə ən yaxın olan: "
            "AWSRE-nin seçimi.",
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
        name = ("🏆 " if row.is_awsre else "") + f"{row.method} α{row.alpha:g}"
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
    )
    if not others:
        caption += t(
            "The other strategies were not embedded: AWSRE chose from their "
            "predictions. Compare with any of them below.",
            "Digər strategiyalar yerləşdirilmədi: AWSRE onların proqnozuna görə "
            "seçdi. İstənilən biri ilə aşağıda müqayisə edə bilərsiniz.",
        )
    else:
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


def show_robustness_chart(comparison) -> None:
    order = [attack_label(a, p) for a, p in TRAINING_ATTACKS]
    data = pd.DataFrame(
        [
            {
                "attack": attack_label(outcome.attack, outcome.parameter),
                "strategy": strategy_name(row),
                "ber": outcome.ber,
                "predicted_ber": outcome.predicted_ber,
            }
            for row in comparison
            for outcome in row.attacks
        ]
    )
    strategies = [strategy_name(row) for row in comparison]
    palette = [TEAL, ORANGE, "#6B5CA5", "#8A8F2E", "#A23B72"]
    bars = alt.Chart(data).mark_bar().encode(
        x=alt.X("attack:N", sort=order, title=None, axis=alt.Axis(labelAngle=-45)),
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
    predicted_marks = alt.Chart(data.dropna(subset=["predicted_ber"])).mark_tick(
        color="#13201F", thickness=2, size=10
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
    threshold = alt.Chart(pd.DataFrame({"y": [FOUND_BER_THRESHOLD]})).mark_rule(
        strokeDash=[5, 4], color="#888888"
    ).encode(y="y:Q")
    st.altair_chart((bars + predicted_marks + threshold).properties(height=300), use_container_width=True)
    st.caption(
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
            attack_model=attack_model,
        )
    update_entry(entry_index, comparison=entry["comparison"] + [measured])
    st.rerun()


def update_entry(index: int, **changes) -> None:
    batch = dict(st.session_state["home_protect_batch"])
    entries = list(batch["entries"])
    entries[index] = {**entries[index], **changes}
    batch["entries"] = entries
    st.session_state["home_protect_batch"] = batch


def show_photo_details(index: int, entry) -> None:
    result = entry["result"]

    if entry["comparison"] is None:
        with st.spinner(t(
            "Checking the prediction against 16 attacks...",
            "Proqnoz 16 hücumla yoxlanılır...",
        )):
            awsre_row = measure_candidate(
                entry["original"], entry["mark"], result.recommendation, result.method, result.alpha,
                attack_model=attack_model,
            )
        update_entry(index, comparison=[awsre_row])
        entry = st.session_state["home_protect_batch"]["entries"][index]

    comparison = entry["comparison"]
    awsre_row = next(row for row in comparison if row.is_awsre)

    st.success(
        t(
            "Protected with {m}, α = {a:g}. The difference is invisible to the eye.",
            "{m}, α = {a:g} ilə qorundu. Fərq gözlə görünmür.",
        ).format(m=result.method, a=result.alpha)
    )

    before, after = st.columns(2)
    with before:
        st.image(entry["original"], caption=t("Original", "Orijinal"), use_container_width=True)
    with after:
        st.image(result.protected, caption=t("Protected", "Qorunmuş"), use_container_width=True)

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
    show_record_written(entry["record"])

    show_metrics(awsre_row)

    st.divider()
    st.subheader(t("Why this strategy?", "Niyə bu strategiya?"))
    show_strategy_grid(result)
    st.markdown(t("**Prediction vs reality**", "**Proqnoz vs reallıq**"))
    show_measurement_table(comparison)
    show_compare_controls(index, entry)

    st.divider()
    st.subheader(t("Robustness to attacks", "Hücumlara davamlılıq"))
    show_robustness_chart(comparison)
    show_extraction(awsre_row, entry["mark"])



# ============================================================
# HEADER
# ============================================================

st.title("AWSRE")
st.markdown(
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

protect_tab, verify_tab, results_tab = st.tabs(
    [t("Protect", "Qoru"), t("Verify", "Yoxla"), t("Research results", "Elmi nəticələr")]
)

with results_tab:
    show_research_results()


# ============================================================
# PROTECT
# ============================================================

with protect_tab:
    photo_files = st.file_uploader(
        t("Photos to protect (one or more)", "Qorunacaq şəkillər (bir və ya bir neçə)"),
        type=PHOTO_TYPES,
        accept_multiple_files=True,
        key="home_protect_photos",
    )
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

    if st.button(
        t("Protect", "Qoru"),
        type="primary",
        use_container_width=True,
        disabled=not photo_files,
        key="home_protect_button",
    ):
        entries, skipped = [], []
        progress = st.progress(0.0, text=t("Choosing a strategy for each photo...", "Hər şəkil üçün strategiya seçilir..."))
        for position, photo_file in enumerate(photo_files):
            photo = read_rgb(photo_file)
            try:
                result = protect(photo, protect_mark, clean_model, strategy_model)
            except ValueError:
                skipped.append(photo_file.name)
            else:
                entries.append({
                    "name": photo_file.name,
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
            progress.progress((position + 1) / len(photo_files))
        progress.empty()
        st.session_state["home_protect_batch"] = {
            "names": tuple(f.name for f in photo_files),
            "entries": entries,
            "skipped": skipped,
        }

    batch = st.session_state.get("home_protect_batch")
    current_names = tuple(f.name for f in photo_files) if photo_files else ()
    if batch is not None and batch["names"] == current_names:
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
            show_photo_details(selected, entries[selected])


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

    if suspect_file is not None:
        show_record_check(read_record(suspect_file.getvalue()))
        st.markdown(t("#### Invisible watermark", "#### Görünməz su nişanı"))
        if original_file is None:
            st.caption(t(
                "Upload your original photo as well to look for the watermark in the pixels.",
                "Su nişanını piksellərdə axtarmaq üçün orijinal şəklinizi də yükləyin.",
            ))

    verify_mark, _ = custom_mark_input("home_verify_logo")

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
    if saved is not None and saved["names"] == current_names:
        outcome = saved["outcome"]

        if outcome.identical:
            st.info(
                t(
                    "This is the original photo itself, so there is no watermark to find.",
                    "Bu, orijinal şəklin özüdür, ona görə tapılacaq su nişanı yoxdur.",
                )
            )
        elif outcome.found:
            st.success(t("Watermark found", "Su nişanı tapıldı"))
            match_column, expected_column, found_column = st.columns([1.2, 1, 1])
            with match_column:
                st.metric(t("Match", "Uyğunluq"), f"{outcome.match_percent:.0f}%")
            with expected_column:
                st.image(mark_preview(saved["mark"]), caption=t("Your mark", "Sizin nişan"), width=128)
            with found_column:
                st.image(mark_preview(outcome.extracted_mark), caption=t("Found in the photo", "Şəkildə tapılan"), width=128)
        else:
            st.error(t("No watermark found", "Su nişanı tapılmadı"))
            st.caption(
                t(
                    "Either this copy was never protected with this original, or it was "
                    "cropped or rotated: AWSRE's methods do not survive cropping or rotation.",
                    "Ya bu nüsxə həmin orijinalla qorunmayıb, ya da kəsilib və ya fırladılıb: "
                    "AWSRE metodları kəsmə və fırlatmaya davamlı deyil.",
                )
            )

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
