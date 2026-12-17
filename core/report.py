"""
Export of one protected photo's results: CSV and PDF (no Streamlit).

Both carry the session number and the reproducibility fingerprint
(core/lab.py: run_fingerprint), so a number quoted in the dissertation can
be traced back to the exact image, mark, strategy, seeds and code version.

Only measured values and the models' own predictions are written; no
explanation text is generated here.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"


def _tr(az: bool, en: str, az_text: str) -> str:
    return az_text if az else en


# ============================================================
# CSV
# ============================================================

def results_csv(
    session_id: str,
    created_local: str,
    photo_name: str,
    fingerprint: Dict[str, object],
    awsre_row,
    wpsnr_value: float,
    sweep: Optional[Sequence] = None,
    methods: Optional[Sequence] = None,
    privacy=None,
) -> bytes:
    """One table, one row per value: section, item, parameter, predicted,
    measured, unit. Reads in Excel and pandas alike."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["section", "item", "parameter", "predicted", "measured", "unit"])
    writer.writerow(["session", "session_id", "", "", session_id, ""])
    writer.writerow(["session", "created", "", "", created_local, ""])
    writer.writerow(["session", "photo", "", "", photo_name, ""])
    for name, value in fingerprint.items():
        writer.writerow(["reproduce", name, "", "", value, ""])

    def number(value: float) -> str:
        return "" if value is None or value != value else f"{value:.6g}"

    writer.writerow(["strategy", "method", "", "", awsre_row.method, ""])
    writer.writerow(["strategy", "alpha", "", "", f"{awsre_row.alpha:g}", ""])
    writer.writerow(["quality", "PSNR", "", number(awsre_row.predicted_psnr), number(awsre_row.psnr), "dB"])
    writer.writerow(["quality", "WPSNR", "", "", number(wpsnr_value), "dB"])
    writer.writerow(["quality", "SSIM", "", number(awsre_row.predicted_ssim), number(awsre_row.ssim), ""])
    writer.writerow(["quality", "MSE", "", number(awsre_row.predicted_mse), number(awsre_row.mse), ""])
    writer.writerow(["robustness", "mean_attack_BER_16", "", number(awsre_row.predicted_ber), number(awsre_row.mean_attack_ber), "fraction"])
    writer.writerow(["robustness", "mean_attack_NC_16", "", number(awsre_row.predicted_correlation), number(awsre_row.mean_attack_correlation), ""])
    writer.writerow(["robustness", "clean_BER", "", "", number(awsre_row.clean_ber), "fraction"])
    for outcome in awsre_row.attacks:
        writer.writerow(["training_attack", outcome.attack, f"{outcome.parameter:g}",
                         number(outcome.predicted_ber), number(outcome.ber), "BER"])
    for outcome in sweep or []:
        writer.writerow(["lab_attack", outcome.attack, f"{outcome.parameter:g}", "", number(outcome.ber), "BER"])
    for r in methods or []:
        tag = f"{r.method} a{r.alpha:g}"
        writer.writerow(["method_compare", tag, "PSNR", "", number(r.psnr), "dB"])
        writer.writerow(["method_compare", tag, "WPSNR", "", number(r.wpsnr), "dB"])
        writer.writerow(["method_compare", tag, "SSIM", "", number(r.ssim), ""])
        writer.writerow(["method_compare", tag, "mean_attack_BER_16", "", number(r.mean_attack_ber), "fraction"])
        writer.writerow(["method_compare", tag, "attacks_survived_of_16", "", r.attacks_survived, ""])
        writer.writerow(["method_compare", tag, "embed_seconds", "", number(r.embed_seconds), "s"])
    if privacy is not None:
        for name in ("psnr", "wpsnr", "ssim", "detection_error_pct", "detection_auc",
                     "right_original_ber", "wrong_original_ber"):
            value = getattr(privacy, name)
            writer.writerow(["privacy", name, "", "", "" if value is None else number(float(value)), ""])
    # utf-8-sig: Excel then opens Azerbaijani letters correctly.
    return buffer.getvalue().encode("utf-8-sig")


# ============================================================
# PDF
# ============================================================

def _png(image: np.ndarray, max_side: int = 500) -> io.BytesIO:
    picture = Image.fromarray(np.asarray(image, dtype=np.uint8))
    picture.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def results_pdf(
    *,
    az: bool,
    session_id: str,
    created_local: str,
    photo_name: str,
    fingerprint: Dict[str, object],
    awsre_row,
    wpsnr_value: float,
    candidates,                      # recommendation.candidates (DataFrame)
    original: np.ndarray,
    protected: np.ndarray,
    difference: np.ndarray,
    difference_gain: float,
    attack_label,                    # callable(attack, parameter) -> str
    domain=None,                     # core.domain_priority.DomainChoice or None
    dynamic=None,                    # core.dynamic_alpha.DynamicChoice or None
    awsre_winner=None,               # (method, alpha) AWSRE chose; default: awsre_row
    sweep: Optional[Sequence] = None,
    methods: Optional[Sequence] = None,
    privacy=None,
    found_threshold: float = 0.30,
) -> bytes:
    from fpdf import FPDF

    if awsre_winner is None:
        awsre_winner = (awsre_row.method, awsre_row.alpha)
    awsre_winner = (str(awsre_winner[0]), float(awsre_winner[1]))
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdf.add_page()
    width = pdf.w - pdf.l_margin - pdf.r_margin

    def heading(text: str, size: int = 13) -> None:
        pdf.ln(2)
        pdf.set_font("DejaVu", "B", size)
        pdf.multi_cell(width, 7, text, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("DejaVu", "", 9)

    def paragraph(text: str) -> None:
        pdf.set_font("DejaVu", "", 9)
        pdf.multi_cell(width, 5, text, new_x="LMARGIN", new_y="NEXT")

    def table(header: List[str], rows: List[List[str]], widths: Optional[List[float]] = None) -> None:
        widths = widths or [width / len(header)] * len(header)
        if pdf.get_y() > pdf.h - 35:   # keep a header with at least two rows
            pdf.add_page()
        pdf.set_font("DejaVu", "B", 8)
        pdf.set_fill_color(225, 238, 237)
        for text, cell_width in zip(header, widths):
            pdf.cell(cell_width, 6, text, border=1, fill=True)
        pdf.ln()
        pdf.set_font("DejaVu", "", 8)
        for row in rows:
            for text, cell_width in zip(row, widths):
                pdf.cell(cell_width, 5.5, str(text), border=1)
            pdf.ln()

    pdf.set_font("DejaVu", "B", 16)
    pdf.cell(width, 9, _tr(az, "AWSRE result report", "AWSRE nəticə hesabatı"), new_x="LMARGIN", new_y="NEXT")
    paragraph(
        _tr(az, "Session: {s}   ·   Created: {c}   ·   Photo: {p}",
            "Sessiya: {s}   ·   Tarix: {c}   ·   Şəkil: {p}").format(s=session_id, c=created_local, p=photo_name)
    )

    heading(_tr(az, "1. Recommended strategy", "1. Tövsiyə olunan strategiya"))
    if domain is not None:
        paragraph(_tr(
            az,
            "Domain-priority mode (dissertation 3.2), context: {c}. Block-SVD was embedded and attacked at every "
            "tested α; α* = {a:g} maximises U_c(α) with the weights of Table 3.2.1 (PSNR, SSIM, BER, correlation = {w}).",
            "Domen-prioritetli rejim (dissertasiya 3.2), kontekst: {c}. Block-SVD hər sınanan α ilə yeridilib və "
            "hücuma məruz qalıb; α* = {a:g} Cədvəl 3.2.1-in çəkiləri ilə U_c(α)-nı maksimallaşdırır "
            "(PSNR, SSIM, BER, korrelyasiya = {w}).",
        ).format(c=domain.context.name_en if not az else domain.context.name_az, a=domain.alpha,
                 w=", ".join(f"{w:.3f}" for w in domain.context.weights)))
        table(
            ["α", "PSNR (dB)", "SSIM", "BER", _tr(az, "Corr.", "Korr."), "U_c(α)"],
            [[("► " if r.alpha == domain.alpha else "") + f"{r.alpha:g}", f"{r.psnr:.2f}", f"{r.ssim:.4f}",
              f"{r.ber:.1%}", f"{r.correlation:.3f}", f"{r.utility:.3f}"] for r in domain.rows],
            [24, 30, 30, 30, 30, 30],
        )
        if dynamic is not None and dynamic.regime is not None:
            paragraph(_tr(
                az,
                "Expected attack regime {r} (dissertation 3.2.6): the photo was also attacked with 8 strong attacks "
                "at every α and α_dyn = {a:g} = argmax Σ λ_j·u_j(α) was used for protection instead of α* = {s:g}.",
                "Gözlənilən hücum rejimi {r} (dissertasiya 3.2.6): şəkil hər α-da 8 güclü hücumla da yoxlanılıb və "
                "qoruma üçün α* = {s:g} əvəzinə α_dyn = {a:g} = argmax Σ λ_j·u_j(α) istifadə olunub.",
            ).format(r=dynamic.regime.name_en if not az else dynamic.regime.name_az, a=dynamic.alpha, s=domain.alpha))
        paragraph(_tr(az, "For comparison, AWSRE's predictions without a domain label:",
                      "Müqayisə üçün, tətbiq etiketi olmadan AWSRE proqnozları:"))
    paragraph(
        _tr(
            az,
            "AWSRE predicted {n} strategies (method × α) before embedding and chose {m}, α = {a:g}: "
            "without a priority the Pareto-optimal strategy closest to the utopia point (eq. 3.3.3), with "
            "one the smallest weighted sum (eq. 3.3.4) of predicted distortion (MSE), mean wrong bits after "
            "16 attacks (BER) and embedding time. The priority used is listed at the end.",
            "AWSRE yeridilmədən əvvəl {n} strategiyanı (üsul × α) proqnozlaşdırdı və {m}, α = {a:g} seçdi: "
            "prioritet verilmədikdə utopiya nöqtəsinə ən yaxın Pareto-optimal strategiya (3.3.3), verildikdə "
            "proqnozlaşdırılan təhrif (MSE), 16 hücumdan sonra orta səhv bitlər (BER) və yeridilmə vaxtının "
            "ən kiçik çəkili cəmi (3.3.4). İstifadə olunan prioritet sonda göstərilib.",
        ).format(n=len(candidates), m=awsre_winner[0], a=awsre_winner[1])
    )
    rows = []
    for _, row in candidates.sort_values(["method", "alpha"]).iterrows():
        chosen = row["method"] == awsre_winner[0] and float(row["alpha"]) == awsre_winner[1]
        rows.append([
            ("► " if chosen else "") + str(row["method"]),
            f"{row['alpha']:g}",
            f"{row['pred_clean_psnr']:.2f}",
            f"{row['pred_mean_attack_ber']:.1%}",
            f"{row['pred_embedding_time_seconds']:.3f}",
            "✓" if row.get("pareto_optimal") else "",
        ])
    table(
        [_tr(az, "Method", "Üsul"), "α", _tr(az, "PSNR pred. (dB)", "PSNR proqnoz (dB)"),
         _tr(az, "BER pred.", "BER proqnoz"), _tr(az, "Time pred. (s)", "Vaxt proqnoz (s)"), "Pareto"],
        rows,
        [38, 16, 36, 32, 36, 22],
    )

    heading(_tr(az, "2. Prediction vs measurement (this photo)", "2. Proqnoz və ölçmə (bu şəkil)"))

    def fmt(value: float, template: str) -> str:
        return "—" if value is None or value != value else template.format(value)

    table(
        [_tr(az, "Metric", "Göstərici"), _tr(az, "Predicted", "Proqnoz"), _tr(az, "Measured", "Ölçülən")],
        [
            ["PSNR (dB)", fmt(awsre_row.predicted_psnr, "{:.2f}"), fmt(awsre_row.psnr, "{:.2f}")],
            ["WPSNR (dB)", "—", fmt(wpsnr_value, "{:.2f}")],
            ["SSIM", fmt(awsre_row.predicted_ssim, "{:.4f}"), fmt(awsre_row.ssim, "{:.4f}")],
            ["MSE", fmt(awsre_row.predicted_mse, "{:.3f}"), fmt(awsre_row.mse, "{:.3f}")],
            [_tr(az, "Mean BER, 16 attacks", "Orta BER, 16 hücum"), fmt(awsre_row.predicted_ber, "{:.1%}"), fmt(awsre_row.mean_attack_ber, "{:.1%}")],
            [_tr(az, "Mean NC, 16 attacks", "Orta NC, 16 hücum"), fmt(awsre_row.predicted_correlation, "{:.3f}"), fmt(awsre_row.mean_attack_correlation, "{:.3f}")],
            [_tr(az, "BER without attack", "Hücumsuz BER"), "—", fmt(awsre_row.clean_ber, "{:.1%}")],
        ],
        [80, 50, 50],
    )

    heading(_tr(az, "3. Images", "3. Təsvirlər"))
    image_width = (width - 8) / 3
    top = pdf.get_y()
    for position, picture in enumerate((original, protected, difference)):
        pdf.image(_png(picture), x=pdf.l_margin + position * (image_width + 4), y=top, w=image_width)
    height = image_width * original.shape[0] / original.shape[1]
    pdf.set_y(top + height + 2)
    paragraph(
        _tr(
            az,
            "Left: original. Middle: protected. Right: |protected − original| on luminance, "
            "amplified ×{g:.0f} so it can be seen.",
            "Sol: orijinal. Orta: nişanlı. Sağ: parlaqlıq kanalında |nişanlı − orijinal|, "
            "görünsün deyə ×{g:.0f} gücləndirilib.",
        ).format(g=difference_gain)
    )

    heading(_tr(az, "4. Robustness: the 16 training attacks", "4. Dayanıqlılıq: 16 təlim hücumu"))
    table(
        [_tr(az, "Attack", "Hücum"), _tr(az, "BER predicted", "BER proqnoz"),
         _tr(az, "BER measured", "BER ölçülən"), _tr(az, "Result", "Nəticə")],
        [
            [
                attack_label(o.attack, o.parameter),
                fmt(o.predicted_ber, "{:.1%}"),
                f"{o.ber:.1%}",
                _tr(az, "detected", "aşkarlandı") if o.ber <= found_threshold else _tr(az, "not detected", "aşkarlanmadı"),
            ]
            for o in awsre_row.attacks
        ],
        [60, 40, 40, 40],
    )
    paragraph(
        _tr(
            az,
            "Detected = at most {t:.0%} of the 1,024 bits wrong (chance is ~50%).",
            "Aşkarlandı = 1 024 bitdən ən çox {t:.0%}-i səhvdir (təsadüf ~50%).",
        ).format(t=found_threshold)
    )

    if sweep:
        heading(_tr(az, "5. Attack lab: all attacks", "5. Hücum laboratoriyası: bütün hücumlar"))
        table(
            [_tr(az, "Attack", "Hücum"), "BER", _tr(az, "Result", "Nəticə")],
            [
                [attack_label(o.attack, o.parameter), f"{o.ber:.1%}",
                 _tr(az, "detected", "aşkarlandı") if o.found else _tr(az, "not detected", "aşkarlanmadı")]
                for o in sweep
            ],
            [80, 40, 60],
        )

    if privacy is not None:
        heading(_tr(az, "Hiding: three levels (measured)", "Gizlilik: üç səviyyə (ölçülüb)"))
        stego = ("—" if privacy.detection_error_pct is None
                 else f"{privacy.detection_error_pct:.1f}% / {privacy.detection_auc:.3f}")
        table(
            [_tr(az, "Level", "Səviyyə"), _tr(az, "Measure", "Ölçü"), _tr(az, "Value", "Dəyər")],
            [
                [_tr(az, "Visual", "Vizual"), "PSNR / WPSNR / SSIM", f"{privacy.psnr:.2f} dB / {privacy.wpsnr:.2f} dB / {privacy.ssim:.4f}"],
                [_tr(az, "Statistical", "Statistik"), _tr(az, "P_E / AUC (Table 4.7.1)", "P_E / AUC (Cədvəl 4.7.1)"), stego],
                [_tr(az, "Secret", "Məxfi"), _tr(az, "BER right / wrong original", "BER doğru / yanlış orijinal"),
                 f"{privacy.right_original_ber:.1%} / {privacy.wrong_original_ber:.1%}"],
            ],
            [30, 70, 80],
        )
        paragraph(_tr(
            az,
            "Visual and secret levels measured on this photo; the statistical level is the dissertation's "
            "result for this method and α. Not claimed: cryptographic strength of a key, key-recovery attacks, "
            "adaptive steganalysis, active adversarial attacks.",
            "Vizual və məxfi səviyyələr bu şəkildə ölçülüb; statistik səviyyə bu üsul və α üçün dissertasiyanın "
            "nəticəsidir. İddia olunmur: açarın kriptoqrafik gücü, açarın bərpası hücumları, adaptiv steqanaliz, "
            "aktiv düşmənçi hücumlar.",
        ))

    if methods:
        heading(_tr(az, "Method comparison (measured on this photo)", "Üsulların müqayisəsi (bu şəkildə ölçülüb)"))
        table(
            [_tr(az, "Method", "Üsul"), "α", "PSNR (dB)", "SSIM", _tr(az, "Mean BER", "Orta BER"),
             _tr(az, "Survived/16", "Sağ qaldı/16"), _tr(az, "Recommender", "Tövsiyə modeli")],
            [
                [r.method, f"{r.alpha:g}", f"{r.psnr:.2f}", f"{r.ssim:.4f}", f"{r.mean_attack_ber:.1%}",
                 str(r.attacks_survived), "✓" if r.in_recommender else ""]
                for r in methods
            ],
            [30, 14, 26, 26, 28, 28, 28],
        )
        paragraph(_tr(az, "DFT, DFT-DWT (4.2.4) and the autoencoder (2.3) were studied in separate experiments "
                          "of the dissertation and are not part of the site's code.",
                      "DFT, DFT-DWT (4.2.4) və avtokodlayıcı (2.3) dissertasiyanın ayrıca eksperimentlərində "
                      "öyrənilib və saytın kodunda yoxdur."))

    heading(_tr(az, "Reproduce this result", "Bu nəticəni təkrarlamaq"))
    paragraph(
        _tr(
            az,
            "Same image (SHA-256), same mark, same key and seeds and the same code/model "
            "version give the same numbers: python scripts/reproduce.py --image PHOTO "
            "--method {m} --alpha {a:g}",
            "Eyni şəkil (SHA-256), eyni nişan, eyni açar və toxumlar, eyni kod/model versiyası "
            "eyni rəqəmləri verir: python scripts/reproduce.py --image ŞƏKİL --method {m} --alpha {a:g}",
        ).format(m=awsre_row.method, a=awsre_row.alpha)
    )
    table(
        [_tr(az, "Parameter", "Parametr"), _tr(az, "Value", "Dəyər")],
        [[name, str(value)] for name, value in fingerprint.items()],
        [50, 130],
    )
    return bytes(pdf.output())


def now_local_text(now: Optional[datetime] = None) -> str:
    from core.provenance import BAKU

    now = now or datetime.now(BAKU)
    return now.astimezone(BAKU).strftime("%d.%m.%Y %H:%M:%S") + " (UTC+4)"
