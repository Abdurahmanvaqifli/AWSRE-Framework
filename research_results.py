"""
AWSRE Framework
"Research results" tab of the Home page.

Leads with the dissertation's (v36) key numbers, each with the table it
comes from. Below that, in expanders, the extra Colab analyses that are not
in the dissertation (paired test against fixed DCT a=15 on the frozen split,
single-host literature comparison). The numbers are copied here as
constants so the public site does not need the large result files.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core.recommender import MODEL_SUMMARY, TRAINED_METHODS
from i18n import t
from ui_theme import abstract


def _significance(p: float) -> str:
    return t("Yes", "Bəli") if p < 0.05 else t("No", "Xeyr")


def _vs_fixed_table() -> pd.DataFrame:
    # metric, AWSRE, fixed DCT a=15, difference, better for AWSRE, Holm p
    rows = [
        ("PSNR (dB)", "PSNR (dB)", "42.404", "41.958", "+0.446", True, 1.1e-13),
        ("SSIM", "SSIM", "0.97761", "0.97636", "+0.00125", True, 1.1e-13),
        ("BER (wrong bits after attacks)", "BER (hücumdan sonra səhv bitlər)",
         "0.15456", "0.15192", "+0.00264", False, 1.3e-7),
        ("Distance to ideal point (excess)", "İdeal nöqtəyə məsafə (artıq)",
         "0.01876", "0.02004", "−0.00128", True, 0.263),
        ("Pareto hit rate", "Pareto uğur faizi", "94.69%", "92.81%", "+1.88 pt", True, 0.591),
    ]
    return pd.DataFrame(
        [
            {
                t("Metric", "Metrik"): t(en, az),
                "AWSRE": awsre,
                t("Fixed DCT α=15", "Sabit DCT α=15"): fixed,
                t("Difference", "Fərq"): diff,
                t("Better for AWSRE?", "AWSRE üçün daha yaxşı?"): t("Yes", "Bəli") if better else t("No", "Xeyr"),
                t("Holm p", "Holm p"): f"{p:.2g}",
                t("Significant?", "Əhəmiyyətli?"): _significance(p),
            }
            for en, az, awsre, fixed, diff, better, p in rows
        ]
    )


def _vs_other_baselines_table() -> pd.DataFrame:
    rows = [
        ("AWSRE", "AWSRE", "94.69%", "42.40", "0.1546", "0.0188"),
        ("Fixed DWT α=25", "Sabit DWT α=25", "84.38%", "43.64", "0.1732", "0.0726"),
        ("Fixed DCT-SVD α=25", "Sabit DCT-SVD α=25", "1.25%", "–", "0.2290", "0.864"),
        ("Random choice", "Təsadüfi seçim", "59.38%", "43.13", "0.1956", "0.495"),
    ]
    return pd.DataFrame(
        [
            {
                t("Strategy", "Strategiya"): t(en, az),
                t("Pareto hit rate", "Pareto uğur faizi"): pareto,
                "PSNR (dB)": psnr,
                "BER": ber,
                t("Distance to ideal (excess)", "İdeala məsafə (artıq)"): utopia,
            }
            for en, az, pareto, psnr, ber, utopia in rows
        ]
    )


def _literature_table() -> pd.DataFrame:
    rows = [
        ("AWSRE intelligent (DCT α=20)", "AWSRE intellektual (DCT α=20)", "40.193", "0.980365", "0.1126", "0.0088", "7"),
        ("AWSRE fixed (DCT α=15)", "AWSRE sabit (DCT α=15)", "42.696", "0.988119", "0.1222", "0.0137", "5"),
        ("Abdul Karim, SVD + PSO", "Abdul Karim, SVD + PSO", "45.625", "0.993949", "0.1357", "0.0703", "1"),
        ("Pasagadugula-Kota 2026 (adapted)", "Pasagadugula-Kota 2026 (uyğunlaşdırılmış)", "56.316", "0.999593", "0.1631", "0.0117", "8"),
        ("Dong 2024 (adapted) *", "Dong 2024 (uyğunlaşdırılmış) *", "47.086", "0.999509", "0.0756", "–", "–"),
    ]
    return pd.DataFrame(
        [
            {
                t("Method", "Metod"): t(en, az),
                "PSNR (dB)": psnr,
                "SSIM": ssim,
                t("Mean BER", "Orta BER"): mean_ber,
                t("Median BER", "Median BER"): median_ber,
                t("Attacks with BER 0", "BER 0 olan hücumlar"): zero,
            }
            for en, az, psnr, ssim, mean_ber, median_ber, zero in rows
        ]
    )


def _pct(value) -> str:
    return "—" if value is None else f"{100 * float(value):.1f}%"


def show_current_model_results() -> None:
    """Test-set results of the models the site is using now, read from
    model_summary.json written by research/stronger_models/train_site_models.py.
    Not shown for the dissertation's 3-method models (no such file); nothing
    here is typed in by hand."""
    summary = MODEL_SUMMARY
    if not summary:
        return
    rec = summary.get("recommendation") or {}
    r2 = summary.get("r2") or {}
    best = rec.get("best_fixed_strategy") or {}
    st.subheader(t("Models in use: {k} methods", "İstifadə olunan modellər: {k} metod").format(k=len(summary["methods"])))
    st.markdown(t(
        "The site chooses among **{n} strategies** ({m}; α {a}). Trained on {rows:,} measurements "
        "from {hosts} host images. Tested with 5-fold cross-validation grouped by host image: each of the "
        "{ctx} contexts is predicted by a model that never saw its host image. These models (LightGBM, one "
        "robustness model per attack) were built after the dissertation; they are not its results.",
        "Sayt **{n} strategiya** arasından seçir ({m}; α {a}). {hosts} əsas şəkil üzrə {rows:,} ölçmə ilə "
        "öyrədilib. Şəkilə görə qruplaşdırılmış 5 qatlı çarpaz yoxlama ilə test olunub: {ctx} kontekstin "
        "hər biri öz şəklini heç görməmiş model ilə proqnozlaşdırılıb. Bu modellər (LightGBM, hər hücuma "
        "ayrıca dayanıqlılıq modeli) dissertasiyadan sonra qurulub, dissertasiyanın nəticəsi deyil.",
    ).format(
        n=summary["strategies"], m=", ".join(summary["methods"]),
        a=", ".join(f"{a:g}" for a in summary["alphas"]),
        rows=summary["dataset_rows"], hosts=summary["hosts"], ctx=rec.get("contexts", 0),
    ))
    st.dataframe(pd.DataFrame([
        {t("Prediction", "Proqnoz"): "PSNR", "R²": f"{r2.get('clean_psnr', float('nan')):.3f}"},
        {t("Prediction", "Proqnoz"): "SSIM", "R²": f"{r2.get('clean_ssim', float('nan')):.3f}"},
        {t("Prediction", "Proqnoz"): t("BER after attacks (mean of 16)", "Hücumdan sonra BER (16-nın ortası)"),
         "R²": f"{r2.get('mean_attack_ber', float('nan')):.3f}"},
        {t("Prediction", "Proqnoz"): t("Embedding time", "Yerləşdirmə vaxtı"),
         "R²": f"{r2.get('embedding_time_seconds', float('nan')):.3f}"},
    ]), hide_index=True, use_container_width=True)

    def _excess(value) -> str:
        return "—" if value is None else f"{float(value):.3f}"

    by_hit = rec.get("best_fixed_by_pareto_hit") or {}
    hit_col = t("Pareto hit rate", "Pareto uğur faizi")
    ex_col = t("Distance beyond the ideal choice (lower is better)", "İdeal seçimdən artıq məsafə (az yaxşıdır)")
    rows = [
        {t("Choice", "Seçim"): t("AWSRE (all {k} methods)", "AWSRE (bütün {k} metod)").format(k=len(summary["methods"])),
         hit_col: _pct(rec.get("pareto_hit_rate")), ex_col: _excess(rec.get("mean_utopia_excess"))},
        {t("Choice", "Seçim"): t("Best fixed strategy: {m}, α = {a:g}", "Ən yaxşı sabit strategiya: {m}, α = {a:g}").format(
            m=best.get("method", "?"), a=float(best.get("alpha", 0))),
         hit_col: _pct(best.get("pareto_hit_rate")), ex_col: _excess(best.get("mean_utopia_excess"))},
    ]
    if by_hit:
        rows.append({t("Choice", "Seçim"): t("Fixed {m}, α = {a:g} (highest Pareto hit)",
                                             "Sabit {m}, α = {a:g} (ən yüksək Pareto uğuru)").format(
            m=by_hit.get("method", "?"), a=float(by_hit.get("alpha", 0))),
            hit_col: _pct(by_hit.get("pareto_hit_rate")), ex_col: _excess(by_hit.get("mean_utopia_excess"))})
    rows.append({t("Choice", "Seçim"): t("AWSRE limited to the old 3 methods", "AWSRE yalnız köhnə 3 metodla"),
                 hit_col: _pct(rec.get("old3_only_pareto_hit_rate_within_all")),
                 ex_col: _excess(rec.get("old3_only_mean_utopia_excess"))})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    paired = rec.get("paired_vs_best_fixed") or {}
    shares = rec.get("awsre_pick_share_by_method") or {}
    oracle = rec.get("oracle_pick_share_by_method") or {}
    if paired:
        st.caption(t(
            "Against {m}, α = {a:g} on the same contexts (95% bootstrap interval over host images): Pareto hit "
            "{dh:+.1f} points [{h0:+.1f}; {h1:+.1f}], distance beyond the ideal choice {du:+.4f} [{u0:+.4f}; {u1:+.4f}].",
            "Eyni kontekstlərdə {m}, α = {a:g} ilə müqayisə (şəkillər üzrə bootstrap, 95% interval): Pareto uğuru "
            "{dh:+.1f} bənd [{h0:+.1f}; {h1:+.1f}], ideal seçimdən artıq məsafə {du:+.4f} [{u0:+.4f}; {u1:+.4f}].",
        ).format(m=best.get("method", "?"), a=float(best.get("alpha", 0)),
                 dh=100 * paired["pareto_hit_diff"], h0=100 * paired["pareto_hit_diff_ci95"][0],
                 h1=100 * paired["pareto_hit_diff_ci95"][1], du=paired["utopia_excess_diff"],
                 u0=paired["utopia_excess_diff_ci95"][0], u1=paired["utopia_excess_diff_ci95"][1]))
    st.caption(t(
        "Pareto hit = the chosen strategy is on the real (measured) Pareto front of all {n} strategies. A strategy "
        "at one end of the front (e.g. always the least distortion) gets a high Pareto hit while being far from "
        "a balanced choice, so the distance to the ideal point is shown too: the real normalised distance of "
        "the chosen strategy minus that of the best possible choice (0 = always the ideal choice). With more "
        "strategies the front is larger, so these rates are not directly comparable with the dissertation's "
        "3-method numbers below. How often AWSRE picks each method: {s}. How often each method is the real "
        "ideal choice: {o}.",
        "Pareto uğuru = seçilən strategiya bütün {n} strategiyanın real (ölçülmüş) Pareto cəbhəsindədir. "
        "Cəbhənin bir ucundakı strategiya (məsələn, həmişə ən az təhrif) balanslı seçimdən uzaq olsa da yüksək "
        "Pareto uğuru alır, ona görə ideal nöqtəyə məsafə də göstərilir: seçilən strategiyanın real normallaşdırılmış "
        "məsafəsi çıxılsın mümkün olan ən yaxşı seçiminki (0 = həmişə ideal seçim). Strategiya çox olduqca "
        "cəbhə böyüyür, ona görə bu faizlər aşağıdakı dissertasiya (3 metod) rəqəmləri ilə birbaşa müqayisə "
        "olunmur. AWSRE hər metodu nə qədər seçir: {s}. Real ölçülərə görə hər metod nə qədər ideal seçimdir: {o}.",
    ).format(n=summary["strategies"],
             s=", ".join(f"{k} {100 * v:.0f}%" for k, v in shares.items()),
             o=", ".join(f"{k} {100 * v:.0f}%" for k, v in oracle.items())))
    st.divider()


NBSP = "\u00a0"  # keeps "Cədvəl 4.6.2" on one line

# (claim, value, source) from the dissertation v36.
KEY_RESULTS = (
    ("Domain-priority α vs universal fixed α = 15 (protocol 1 / protocol 2, 2000 splits each)",
     "Domen-prioritetli α universal sabit α = 15-ə qarşı (1-ci / 2-ci protokol, hər biri 2000 bölgü)",
     "+3.39% / +2.23% (100% of splits positive)", "+3,39% / +2,23% (bölgülərin 100%-i müsbət)",
     "Cədvəl 4.5.6"),
    ("Dynamic α update by attack regime vs static α (mean loss from the ideal choice)",
     "Hücum rejiminə görə dinamik α statik α-ya qarşı (ideal seçimdən orta itki)",
     "protocol 1: −27.7% · protocol 2, 5 standard attacks: +4.2% (no gain) · protocol 2, 8 strong attacks: −8.5%",
     "1-ci protokol: −27,7% · 2-ci protokol, 5 standart hücum: +4,2% (fayda yoxdur) · 2-ci protokol, 8 güclü hücum: −8,5%",
     "Cədvəl 4.5.7"),
    ("AWSRE data", "AWSRE verilənləri",
     "800 host images (400 MS-COCO + 400 Oxford-IIIT Pet), 3 methods × 5 α, 17 conditions: 408,000 observations",
     "800 daşıyıcı (400 MS-COCO + 400 Oxford-IIIT Pet), 3 metod × 5 α, 17 şərait: 408 000 müşahidə",
     "4.6, Cədvəl 4.6.1"),
    ("Prediction quality (R², strategy level)", "Proqnoz keyfiyyəti (R², strategiya səviyyəsi)",
     "clean MSE 0.9963 · mean attack BER 0.9080 · embedding time 0.4152",
     "təmiz MSE 0,9963 · orta hücum BER 0,9080 · yeridilmə vaxtı 0,4152", "Cədvəl 4.6.2"),
    ("Pareto hit, frozen test split (320 unseen contexts)", "Pareto uyğunluğu, dondurulmuş sınaq (320 görünməmiş kontekst)",
     "94.69% (303 / 320)", "94,69% (303 / 320)", "Cədvəl 4.6.6"),
    ("Pareto hit, 30 repeated splits", "Pareto uyğunluğu, 30 təkrarlanan bölgü",
     "96.52 ± 0.91% (strategy-only model 96.74 ± 2.23%, p = 0.33: no difference)",
     "96,52 ± 0,91% (yalnız strategiya modeli 96,74 ± 2,23%, p = 0,33: fərq yoxdur)", "Cədvəl 4.6.12"),
    ("Deviation from the ideal choice, random priorities", "İdeal seçimdən sapma, təsadüfi prioritetlər",
     "19.1% less than the best fixed strategy (30 / 30 splits); 4.6× less than fixed DCT α = 15",
     "ən yaxşı sabit strategiyadan 19,1% az (30 / 30 bölgü); sabit DCT α = 15-dən 4,6 dəfə az",
     "Cədvəl 4.6.13"),
    ("Other image types (medical, heritage, natural, satellite)", "Başqa şəkil növləri (tibbi, mədəni irs, təbii, peyk)",
     "advantage over the best fixed strategy is not kept", "ən yaxşı sabit strategiyaya qarşı üstünlük saxlanmır",
     "Cədvəl 4.6.14"),
    ("Statistical undetectability (SPAM steganalysis)", "Statistik aşkarlanmazlıq (SPAM steqanalizi)",
     "no method is fully hidden: detection error 4.3–36.1%", "heç bir üsul tam gizli deyil: aşkarlanma xətası 4,3–36,1%",
     "Cədvəl 4.7.1"),
    ("Watermark presence detection (accuracy)", "Su nişanının mövcudluğunun aşkarlanması (dəqiqlik)",
     "CNN 97.50% · ResNet-50 99.75% · EfficientNet-B0 99.50%", "CNN 97,50% · ResNet-50 99,75% · EfficientNet-B0 99,50%",
     "Cədvəl 4.4.2"),
)

# Table 4.6.13: mean deviation from the ideal choice (30 splits, lower is better).
PRIORITY_DEVIATION = (
    ("Random (200)", "Təsadüfi (200)", "0.0116", "0.0143", "19.1", "30 / 30", "1.9e-9"),
    ("Invisibility (MSE)", "Görünməzlik (MSE)", "0.0078", "0.0107", "27.7", "30 / 30", "1.9e-9"),
    ("Speed (time)", "Sürət (vaxt)", "0.0198", "0.0246", "19.8", "29 / 30", "1.3e-8"),
    ("Robustness (BER)", "Dayanıqlılıq (BER)", "0.0104", "0.0107", "2.8", "20 / 30", "0.047"),
    ("Equal weights", "Bərabər çəkilər", "0.0130", "0.0128", "−1.3", "12 / 30", "0.48"),
)


def show_dissertation_results() -> None:
    st.subheader(t("Key results of the dissertation", "Dissertasiyanın əsas nəticələri"))
    # A Markdown table so that long values wrap instead of being cut off.
    lines = [
        "| {r} | {v} | {s} |".format(r=t("Result", "Nəticə"), v=t("Value", "Qiymət"), s=t("Source", "Mənbə")),
        "|---|---|---|",
    ]
    lines += [f"| {t(c_en, c_az)} | {t(v_en, v_az)} | {source.replace(' ', NBSP)} |" for c_en, c_az, v_en, v_az, source in KEY_RESULTS]
    st.markdown("\n".join(lines))
    st.markdown(t("#### Deviation by priority profile (Table 4.6.13)",
                  "#### Prioritet profillərinə görə sapma (Cədvəl 4.6.13)"))
    st.dataframe(
        pd.DataFrame(
            [
                {
                    t("Priority profile", "Prioritet profili"): t(en, az),
                    "AWSRE": awsre,
                    t("Best fixed", "Ən yaxşı sabit"): fixed,
                    t("Reduction, %", "Azalma, %"): cut,
                    t("Splits where AWSRE is better", "AWSRE yaxşı olan bölgü"): wins,
                    "Wilcoxon p": p,
                }
                for en, az, awsre, fixed, cut, wins, p in PRIORITY_DEVIATION
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(t(
        "Mean deviation from the ideal (measured) choice over 30 splits; lower is better. AWSRE's "
        "value is in choosing by the user's priority: with equal weights it has no advantage, "
        "and with the robustness priority the gain is small. This is why the site's priority "
        "sliders use eq. 3.3.4.",
        "30 bölgü üzrə ideal (ölçülmüş) seçimdən orta sapma; kiçik yaxşıdır. AWSRE-nin dəyəri "
        "istifadəçinin prioritetinə görə seçimdədir: bərabər çəkilərdə üstünlük yoxdur, "
        "dayanıqlılıq prioritetində isə qazanc kiçikdir. Saytdakı prioritet sürgüləri buna görə "
        "3.3.4 düsturu ilə işləyir.",
    ))


ABSTRACT = (
    "In the dissertation the method and strength (α) of an invisible watermark are chosen for each image "
    "instead of being fixed by hand. Two approaches are proposed. When the application domain is known, the "
    "domain-priority algorithm turns the domain's priorities into a weight profile and chooses α; it beat a "
    "universal fixed α = 15 by 3.39% and 2.23% in two protocols (Table 4.5.6). When it is not known, AWSRE "
    "predicts each strategy's distortion, wrong bits after attacks and time before embedding, and picks the "
    "Pareto-optimal strategy nearest the ideal point. On 408,000 observations from 800 host images the "
    "prediction R² is 0.9963 for MSE and 0.9080 for mean attack BER (Table 4.6.2), and the choice lands on the "
    "measured Pareto front in 96.52 ± 0.91% of cases over 30 repeated splits (Table 4.6.12). Under random "
    "user priorities AWSRE deviates 19.1% less from the ideal choice than the best fixed strategy (Table 4.6.13); "
    "with equal weights it has no advantage, and on other image types the advantage is not kept (Table 4.6.14).",
    "Dissertasiyada görünməz su nişanının metodu və gücü (α) əl ilə sabitlənmir, hər şəkil üçün seçilir. "
    "İki yanaşma təklif olunur. Tətbiq sahəsi məlumdursa, domen-prioritetli alqoritm sahənin prioritetlərini "
    "çəki profilinə çevirib α-nı seçir; o, iki protokolda universal sabit α = 15-dən 3,39% və 2,23% yaxşı "
    "nəticə verib (Cədvəl 4.5.6). Sahə məlum deyilsə, AWSRE yeridilmədən əvvəl hər strategiyanın təhrifini, "
    "hücumdan sonrakı səhv bitlərini və vaxtını proqnozlaşdırır və Pareto-optimal strategiyalar arasından "
    "ideal nöqtəyə ən yaxın olanı seçir. 800 daşıyıcı şəkil üzrə 408 000 müşahidədə proqnozun R²-i MSE üçün "
    "0,9963, orta hücum BER üçün 0,9080-dir (Cədvəl 4.6.2); seçim 30 təkrarlanan bölgüdə halların "
    "96,52 ± 0,91%-ində ölçülmüş Pareto cəbhəsinə düşür (Cədvəl 4.6.12). Təsadüfi istifadəçi prioritetlərində AWSRE "
    "ideal seçimdən ən yaxşı sabit strategiyaya nisbətən 19,1% az sapır (Cədvəl 4.6.13); bərabər çəkilərdə "
    "üstünlüyü yoxdur, başqa şəkil növlərində isə üstünlük saxlanmır (Cədvəl 4.6.14).",
)

CITATION_TEXT = (
    "Vagifli, A. AWSRE: Learning to Recommend Image Watermarking Strategies for Content Authentication. "
    "In: Proceedings of the 12th International Conference on Signal and Image Processing (SIGI 2026), "
    "Dubai, UAE, December 26–27, 2026. AIRCC Publishing Corporation."
)

CITATION_BIBTEX = """@inproceedings{vagifli2026awsre,
  author    = {Abdurahman Vagifli},
  title     = {{AWSRE}: Learning to Recommend Image Watermarking Strategies for Content Authentication},
  booktitle = {Proceedings of the 12th International Conference on Signal and Image Processing (SIGI 2026)},
  address   = {Dubai, UAE},
  publisher = {AIRCC Publishing Corporation},
  year      = {2026}
}"""


def show_citation() -> None:
    st.subheader(t("How to cite", "Necə istinad etməli"))
    st.markdown(CITATION_TEXT)
    st.code(CITATION_BIBTEX, language="bibtex")
    st.caption(t(
        "The paper was accepted at SIGI 2026; pages and DOI will be added when the proceedings are published.",
        "Məqalə SIGI 2026-da qəbul olunub; səhifələr və DOI konfrans materialları dərc olunandan sonra əlavə ediləcək.",
    ))


def show_research_results() -> None:
    abstract(t("Abstract", "Xülasə"), t(*ABSTRACT))
    show_current_model_results()
    show_dissertation_results()

    st.divider()
    with st.expander(t(
        "Extra (not in the dissertation): paired test against fixed DCT α = 15 on the frozen split",
        "Əlavə (dissertasiyada yoxdur): dondurulmuş bölgüdə sabit DCT α = 15 ilə cütləşdirilmiş test",
    )):
        show_frozen_split_tests()
    with st.expander(t(
        "Extra (not in the dissertation): comparison with published methods on one image",
        "Əlavə (dissertasiyada yoxdur): bir şəkil üzərində ədəbiyyatdakı metodlarla müqayisə",
    )):
        show_literature_comparison()

    st.divider()
    show_limitations_and_future_work()

    st.divider()
    show_citation()


def show_frozen_split_tests() -> None:
    st.markdown(
        t(
            "The same 320 unseen contexts (160 host images) as Table 4.6.6. AWSRE's per-image choice "
            "is compared with fixed DCT, α = 15. Wilcoxon signed-rank test with Holm correction.",
            "Cədvəl 4.6.6-dakı eyni 320 görünməmiş kontekst (160 əsas şəkil). AWSRE-nin hər şəkil "
            "üçün seçimi sabit DCT, α = 15 ilə müqayisə olunur. Wilcoxon testi, Holm düzəlişi ilə.",
        )
    )
    st.dataframe(_vs_fixed_table(), hide_index=True, use_container_width=True)
    st.markdown(
        t(
            "**In short:** AWSRE gives significantly better image quality (PSNR, SSIM) at the cost of a "
            "very small but significant increase in BER. Its Pareto hit rate is higher (+1.88 points, "
            "95% CI −0.31 to +4.06), but that difference is **not** statistically significant.",
            "**Qısaca:** AWSRE şəkil keyfiyyətini (PSNR, SSIM) əhəmiyyətli dərəcədə yaxşılaşdırır, "
            "əvəzində BER çox az, amma əhəmiyyətli şəkildə artır. Pareto uğur faizi daha yüksəkdir "
            "(+1.88 bənd, 95% CI −0.31 … +4.06), lakin bu fərq statistik əhəmiyyətli **deyil**.",
        )
    )
    st.markdown(t("#### Against other strategies", "#### Digər strategiyalarla müqayisə"))
    st.dataframe(_vs_other_baselines_table(), hide_index=True, use_container_width=True)
    st.caption(
        t(
            "Paired over 160 hosts. AWSRE is significantly better than fixed DWT α=25, fixed DCT-SVD α=25 "
            "and random choice on Pareto hit rate, BER and distance to the ideal point. Fixed DWT α=25 "
            "and random choice have higher PSNR.",
            "160 əsas şəkil üzrə cütləşdirilmiş. AWSRE Pareto uğur faizi, BER və ideal nöqtəyə məsafə "
            "üzrə sabit DWT α=25, sabit DCT-SVD α=25 və təsadüfi seçimdən əhəmiyyətli dərəcədə yaxşıdır. "
            "Sabit DWT α=25 və təsadüfi seçimin PSNR-i daha yüksəkdir.",
        )
    )


def show_literature_comparison() -> None:
    st.info(
        t(
            "Descriptive only: **one host image**, 17 attacks. This is not a statistical test.",
            "Yalnız təsviri: **bir əsas şəkil**, 17 hücum. Bu statistik test deyil.",
        )
    )
    st.dataframe(_literature_table(), hide_index=True, use_container_width=True)
    st.caption(
        t(
            "* Dong 2024's extractor also returns BER 0 on the original, unwatermarked image "
            "(negative control), so its low BER is a false positive and does not mean it is better. "
            "AWSRE vs Pasagadugula-Kota per attack: 8 wins, 3 losses, 6 ties. Kumar 2026 was not "
            "reproduced (paper not available).",
            "* Dong 2024-ün çıxarıcısı su nişanı olmayan orijinal şəkildə də BER 0 verir "
            "(neqativ nəzarət), yəni onun aşağı BER-i yalançı müsbətdir və daha yaxşı olduğunu göstərmir. "
            "AWSRE vs Pasagadugula-Kota hücum üzrə: 8 qələbə, 3 məğlubiyyət, 6 bərabərlik. Kumar 2026 "
            "təkrarlanmadı (məqalə əlçatan deyil).",
        )
    )


def show_limitations_and_future_work() -> None:
    st.subheader(t("Limitations and future work", "Məhdudiyyətlər və gələcək iş"))

    st.markdown(t("#### Limitations (sections 3.6, 4.6, 4.7, 4.9)", "#### Məhdudiyyətlər (3.6, 4.6, 4.7, 4.9)"))
    st.markdown(
        t(
            "- **AWSRE's advantage is confirmed on natural images** (MS-COCO, Oxford-IIIT Pet). On "
            "other image types (medical, heritage, natural, satellite; Table 4.6.14) it no longer beats "
            "the best fixed strategy, although it stays better than fixed DCT α = 15.\n"
            "- **No advantage with equal weights** (Table 4.6.13). The gain appears when the user sets "
            "a priority; the Pareto hit rate itself does not differ from a strategy-only model "
            "(96.74% vs 96.52%, p = 0.33).\n"
            "- **Embedding time is predicted poorly** (R² 0.42 in the dissertation, 0.61 with the site's new "
            "models), so the speed priority rests on a weak prediction. Even the real mean time per method, α "
            "and image size explains only about 73% of the variation: the rest is measurement noise, which no "
            "model can predict.\n"
            "- **The dynamic α update helps only when the best α differs between attack regimes** (Table 4.5.7): "
            "−8.5% loss with 8 strong attacks, none with the 5 standard attacks of protocol 2. On the Protect page "
            "it runs on one photo, with μ and σ from that same photo, so it is a demonstration, not a validation.\n"
            "- **The methods AWSRE chooses from need the original photo to verify** (non-blind; DCT-QIM is "
            "the exception). Without registration, rotation and cropping destroy the mark; at a false-alarm "
            "rate of 10⁻⁶, 74.7% of attack conditions are detected (Appendix F).\n"
            "- **Hiding:** no method is statistically undetectable (detection error 4.3–36.1%, Table 4.7.1), "
            "and only keyed or seeded methods protect the mark by secret information. Cryptographic security, "
            "targeted removal and adaptive attackers are not evaluated; a learned regeneration attack removed "
            "the mark in about 69% of cases in a pilot test.\n"
            "- **New methods are rarely the best choice.** In the dissertation, with 6 methods the BER prediction "
            "got weaker (R² 0.807–0.879 vs 0.888–0.929 with 3 methods, Table 4.6.21). The site now uses stronger "
            "6-method models (BER R² 0.89, see above), but even in the real measurements BLOCK-SVD, DCT-QIM and "
            "DCT-SVD are almost never the ideal choice and DWT-SVD only in about 5% of contexts, so the gain "
            "comes mainly from choosing better between DCT and DWT. A separate blind prototype (32-bit ID) was tried on the site and removed because it was "
            "not reliable on real photos.",
            "- **AWSRE-nin üstünlüyü təbii təsvirlərdə təsdiqlənib** (MS-COCO, Oxford-IIIT Pet). Başqa şəkil "
            "növlərində (tibbi, mədəni irs, təbii, peyk; Cədvəl 4.6.14) ən yaxşı sabit strategiyadan üstün "
            "deyil, lakin sabit DCT α = 15-dən yaxşı qalır.\n"
            "- **Bərabər çəkilərdə üstünlük yoxdur** (Cədvəl 4.6.13). Qazanc istifadəçi prioritet verəndə "
            "yaranır; Pareto uyğunluğunun özü yalnız strategiya modelindən fərqlənmir (96,74% və 96,52%, "
            "p = 0,33).\n"
            "- **Yeridilmə vaxtı zəif proqnozlaşdırılır** (dissertasiyada R² 0,42, saytın yeni modellərində 0,61), "
            "ona görə sürət prioriteti zəif proqnoza əsaslanır. Hətta metod, α və şəkil ölçüsü üzrə real orta vaxt "
            "dəyişkənliyin yalnız ~73%-ni izah edir: qalanı ölçmə küyüdür və onu heç bir model proqnozlaşdıra bilməz.\n"
            "- **Dinamik α yeniləməsi yalnız ən yaxşı α hücum rejimləri arasında fərqləndikdə fayda verir** "
            "(Cədvəl 4.5.7): 8 güclü hücumda itki −8,5%, 2-ci protokolun 5 standart hücumunda fayda yoxdur. "
            "\"Qoru\" səhifəsində o bir şəkil üzərində, μ və σ elə həmin şəkildən götürülməklə işləyir, ona görə "
            "bu, validasiya deyil, nümayişdir.\n"
            "- **AWSRE-nin seçdiyi üsullar yoxlama üçün orijinal şəkil tələb edir** (kor olmayan; DCT-QIM "
            "istisnadır). Qeydiyyat olmadan fırlatma və kəsmə nişanı məhv edir; 10⁻⁶ yalançı həyəcan "
            "ehtimalında hücum şəraitlərinin 74,7%-i aşkarlanır (Əlavə F).\n"
            "- **Gizlilik:** heç bir üsul statistik aşkarlanmadan tam gizli deyil (aşkarlanma xətası "
            "4,3–36,1%, Cədvəl 4.7.1), nişanı məxfi məlumata görə yalnız açarlı və ya toxumlu üsullar qoruyur. "
            "Kriptoqrafik təhlükəsizlik, hədəfli silmə və adaptiv hücumçu qiymətləndirilməyib; pilot "
            "sınaqda öyrənilmiş regenerasiya hücumu nişanı təxminən 69% halda silib.\n"
            "- **Yeni metodlar nadir hallarda ən yaxşı seçimdir.** Dissertasiyada 6 metodda BER proqnozu zəifləyirdi "
            "(R² 0,807–0,879, 3 metodda 0,888–0,929; Cədvəl 4.6.21). Sayt indi daha güclü 6 metodlu modellərlə "
            "işləyir (BER R² 0,89, yuxarıya baxın), amma real ölçülərdə də BLOCK-SVD, DCT-QIM və DCT-SVD demək "
            "olar ki, heç vaxt ideal seçim deyil, DWT-SVD isə kontekstlərin yalnız ~5%-ində. Ona görə qazanc əsasən "
            "DCT və DWT arasında daha yaxşı seçimdən gəlir. Ayrıca kor "
            "prototip (32-bit ID) saytda sınandı və real şəkillərdə etibarlı olmadığı üçün çıxarıldı.",
        )
    )

    st.markdown(t("#### Future work (not implemented)", "#### Gələcək iş (həyata keçirilməyib)"))
    st.markdown(
        t(
            "- **Validation on other image types** (medical, satellite, video) and against adaptive attackers.\n"
            "- **More precise time measurement** (repeat each embedding and take the median), so that the speed "
            "criterion rests on a reliable prediction; and embedding methods that are actually best for some photos.\n"
            "- **Robust blind watermarking:** a mark that is verified without the original and survives JPEG, "
            "cropping, downscaling, rotation and camera capture.\n"
            "- **A unique watermark per user (traceability):** once such a blind mark works, give every "
            "recipient their own ID and keep a register.",
            "- **Başqa şəkil növlərində validasiya** (tibbi, peyk, video) və adaptiv hücumçuya qarşı yoxlama.\n"
            "- **Vaxtın daha dəqiq ölçülməsi** (hər yerləşdirməni bir neçə dəfə ölçüb medianı götürmək), ki sürət "
            "meyarı etibarlı proqnoza əsaslansın; və bəzi şəkillər üçün həqiqətən ən yaxşı olan yeni üsullar.\n"
            "- **Dayanıqlı kor su nişanı:** orijinalsız yoxlanılan və JPEG, kəsmə, kiçiltmə, fırlatma və "
            "kamera ilə çəkilişə dözən nişan.\n"
            "- **Hər istifadəçiyə unikal su nişanı (izlənə bilmə):** belə kor nişan işlədikdən sonra hər "
            "alıcıya öz ID-sini vermək və reyestr saxlamaq.",
        )
    )
