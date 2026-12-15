"""
AWSRE Framework
"Dissertation" tab of the Home page.

Everything here is taken from the dissertation text (v36): title page,
scientific novelty, defended theses, chapter conclusions, Table 4.8.1,
Table 2.1.1 / Figure G.1 (watermark bank), approbation and publications.
The chapter summaries are short paraphrases of each chapter's own
conclusions; the English text is a translation. No new claims are added.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from core.watermark_bank import WATERMARK_BANK, bank_image
from i18n import t

PDF_PATH = Path(__file__).resolve().parent / "assets" / "dissertation" / "dissertation.pdf"

NOVELTY = (
    (
        "A domain-priority algorithm was developed that turns the priorities of an application "
        "domain into a formal weight profile and chooses the embedding strength adaptively.",
        "Tətbiq sahəsinin prioritetlərini formal çəki profilinə çevirən və yeridilmə gücünü "
        "adaptiv seçən domen-prioritetli alqoritm işlənmişdir;",
    ),
    (
        "AWSRE (Adaptive Watermarking Strategy Recommendation Engine) was proposed: it needs no "
        "semantic label, is based on host-image and watermark features and recommends a strategy "
        "by the Pareto principle.",
        "Semantik etiket tələb etməyən, daşıyıcı və su nişanı xüsusiyyətlərinə əsaslanan, Pareto "
        "prinsipi ilə strategiya tövsiyə edən AWSRE (adaptiv su nişanlama strategiyası tövsiyə "
        "sistemi) təklif edilmişdir.",
    ),
)

THESES = (
    (
        "Experimental evidence that invisibility and robustness do not change in the same direction "
        "and that different application priorities do not call for one fixed embedding strength;",
        "Görünməzlik və dayanıqlılıq meyarlarının eyni istiqamətdə dəyişmədiyi və müxtəlif tətbiq "
        "prioritetlərinin vahid sabit yeridilmə gücünü tələb etmədiyinin eksperimental əsaslandırılması;",
    ),
    (
        "The advantage of the domain-priority adaptive α selection algorithm, based on the priorities "
        "of the application domain, over the classical fixed α;",
        "Tətbiq sahəsinin prioritetlərinə əsaslanan domen-prioritetli adaptiv α seçimi alqoritminin "
        "klassik sabit α-dan üstünlüyü;",
    ),
    (
        "The advantage of AWSRE, which recommends a strategy by the Pareto principle from host-image "
        "and watermark features, over the commonly used fixed choice in priority-matched selection "
        "on natural images.",
        "Daşıyıcı və su nişanı xüsusiyyətlərinə əsaslanan, Pareto prinsipi ilə strategiya tövsiyə "
        "edən AWSRE-nin təbii təsvirlərdə prioritetə uyğun seçimdə adətən istifadə olunan sabit "
        "seçimdən üstünlüyü.",
    ),
)

CHAPTERS = (
    (
        "Chapter I. Theoretical foundations",
        "I fəsil. Nəzəri əsaslar",
        "Reviews the copyright-protection problem for digital images, the classes and application "
        "areas of invisible watermarks, and spatial, transform (DCT, DWT, DFT, SVD), hybrid and "
        "machine/deep-learning methods. Conclusion: there is no basis for treating one method and "
        "one fixed embedding strength as universally optimal, because the trade-off depends on the "
        "image, the watermark, the attacks and the application priorities. Two complementary "
        "directions are therefore taken: domain-priority α selection when the domain is known, and "
        "feature-based (method, α) recommendation without a label.",
        "Rəqəmsal təsvirlərin müəllif hüquqlarının qorunması problemi, gizli su nişanlarının "
        "təsnifatı və tətbiq sahələri, fəza, çevirmə (DCT, DWT, DFT, SVD), hibrid və maşın/dərin "
        "öyrənmə əsaslı üsullar təhlil edilir. Nəticə: kompromis təsvirdən, su nişanından, hücum "
        "şəraitindən və tətbiq prioritetlərindən asılı olduğu üçün vahid metodun və sabit yeridilmə "
        "gücünün universal optimal sayılmasına əsas yoxdur. Buna görə iki tamamlayıcı istiqamət "
        "qəbul edilir: tətbiq sahəsi məlum olduqda domen-prioritetli α seçimi və etiket tələb "
        "etmədən xüsusiyyətlər əsasında (metod, α) tövsiyəsi.",
    ),
    (
        "Chapter II. Development of the methods",
        "II fəsil. Üsulların işlənməsi",
        "Gives the general model of an invisible watermarking system (including the 13-mark "
        "watermark bank), the implementation of classical and hybrid methods (DCT, DWT, SVD and "
        "their combinations), an autoencoder-based scheme and automatic detection of a watermark's "
        "presence. These methods are not presented as new transforms: implemented in one "
        "experimental framework, they form the candidate-strategy base for comparison and for the "
        "adaptive decision mechanisms of Chapter III.",
        "Gizli su nişanlama sisteminin ümumi modeli (13 nişanlı su nişanı bankı daxil olmaqla), "
        "klassik və hibrid üsulların (DCT, DWT, SVD və onların birləşmələri) reallaşdırılması, "
        "avtokodlayıcı əsaslı sxem və su nişanının mövcudluğunun avtomatik aşkarlanması verilir. "
        "Bu üsullar yeni riyazi çevirmələr kimi təqdim edilmir: vahid eksperimental reallaşdırma "
        "daxilində onlar müqayisə və III fəsildəki adaptiv qərar mexanizmləri üçün namizəd "
        "strategiya bazasını təşkil edir.",
    ),
    (
        "Chapter III. Methodology of the adaptive systems",
        "III fəsil. Adaptiv sistemlərin metodologiyası",
        "Describes the experimental setup and data, then formulates the two novelties as answers to "
        "the same adaptivity problem under different information: the domain-priority system "
        "chooses α from domain weights (literature-based fuzzy AHP), and AWSRE predicts the "
        "performance of every (method, α) candidate from descriptors and chooses by Pareto "
        "non-dominance. For both models existence, uniqueness and continuous dependence of the "
        "solution (well-posedness in the sense of Hadamard) are proved; the limits of the claims "
        "and the attacker model are stated explicitly.",
        "Eksperimental mühit və verilənlər təsvir edilir, iki elmi yenilik eyni adaptivlik "
        "probleminin fərqli informasiya şəraitində həlli kimi formalaşdırılır: domen-prioritetli "
        "sistem α-nı domen çəkiləri (ədəbiyyat əsaslı qeyri-səlis analitik iyerarxiya) əsasında "
        "seçir, AWSRE isə deskriptorlardan hər (metod, α) namizədinin performansını proqnozlaşdırır "
        "və Pareto qeyri-dominə edilməsi ilə seçir. Hər iki model üçün həllin mövcudluğu, "
        "yeganəliyi və giriş məlumatlarından davamlı asılılığı (Hadamard mənasında korrektlik) "
        "isbat olunur; iddiaların sərhədləri və hücumçu modeli açıq göstərilir.",
    ),
    (
        "Chapter IV. Experimental results and software",
        "IV fəsil. Eksperimental nəticələr və proqram təminatı",
        "Presents the web platform, the comparison of classical and hybrid methods on 800 host "
        "images, robustness under attacks, detection with CNN, ResNet-50 and EfficientNet-B0, the "
        "evaluation of both novelties and the hiding (secrecy) check. Domain-priority selection is "
        "2.2-3.4% better than a universal fixed α. AWSRE reaches the Pareto front in 96.52 ± 0.91% "
        "of cases over 30 splits and, on natural images with random priorities, deviates 19.1% less "
        "than the best fixed strategy; on other image types this advantage is not kept.",
        "Veb platforma, klassik və hibrid üsulların 800 daşıyıcıda müqayisəsi, hücumlar altında "
        "dayanıqlılıq, CNN, ResNet-50 və EfficientNet-B0 ilə aşkarlama, iki yeniliyin "
        "qiymətləndirilməsi və gizliliyin yoxlanması təqdim olunur. Domen-prioritetli seçim "
        "universal sabit α-dan 2,2–3,4% yaxşıdır. AWSRE 30 bölgüdə 96,52 ± 0,91% Pareto "
        "uyğunluğu verir və təbii təsvirlərdə təsadüfi prioritetlərdə ən yaxşı sabit "
        "strategiyadan 19,1% az sapır; başqa şəkil növlərində bu üstünlük saxlanmır.",
    ),
    (
        "Conclusion",
        "Nəticə",
        "Six results: the comparative analysis (invisibility and robustness do not move together; "
        "no method is statistically undetectable, detection error 4.3-36.1%, and only keyed DCT-QIM "
        "and seeded DWT protect the mark by secret information); the domain-priority algorithm; "
        "AWSRE and its scope; proofs of well-posedness for both approaches; the CNN / ResNet-50 / "
        "EfficientNet-B0 detection comparison; and the cost evaluation and software platform. "
        "Extending the results beyond the tested methods and strengths needs further checks.",
        "Altı nəticə: müqayisəli təhlil (görünməzlik və dayanıqlılıq eyni istiqamətdə dəyişmir; heç "
        "bir üsul statistik aşkarlanmadan tam gizli deyil, aşkarlanma xətası 4,3–36,1%, nişanın "
        "məxfi məlumata görə qorunması yalnız açarlı DCT-QIM və toxumlu DWT-də var); domen-"
        "prioritetli alqoritm; AWSRE və onun tətbiq sərhədi; hər iki yanaşma üçün korrektliyin "
        "isbatı; CNN / ResNet-50 / EfficientNet-B0 aşkarlama müqayisəsi; hesablama xərcinin "
        "qiymətləndirilməsi və proqram platforması. Nəticələrin sınaqdan keçirilmiş üsul və "
        "güclərdən kənara çıxarılması əlavə yoxlama tələb edir.",
    ),
)

# Table 4.8.1
APPROACHES = (
    ("Semantic application label", "Semantik tətbiq etiketi", "Required", "Tələb olunur", "Not required", "Tələb olunmur"),
    ("Host-image features", "Daşıyıcı xüsusiyyətləri", "Used", "İstifadə olunur", "Used", "İstifadə olunur"),
    ("Watermark features", "Su nişanı xüsusiyyətləri", "Limited", "Məhdud", "Used directly", "Birbaşa istifadə olunur"),
    ("Decision variable", "Qərar dəyişəni", "Mainly α", "Əsasən α", "Method + α", "Metod + α"),
    ("Multi-criteria choice", "Çoxmeyarlı seçim", "Domain-priority weighted utility",
     "Domen-prioritetli çəkili faydalılıq", "Pareto non-dominance", "Pareto qeyri-dominə edilməsi"),
    ("Main advantage", "Əsas üstünlük", "Simple, explainable domain priorities",
     "Sadəlik və izah edilə bilən domen prioritetləri", "More general, feature-based recommendation",
     "Daha ümumi və xüsusiyyət-əsaslı strategiya tövsiyəsi"),
    ("Use case", "Tətbiq ssenarisi", "Systems whose context is known in advance",
     "Konteksti əvvəlcədən məlum sistemlər", "Mixed or unlabelled contexts", "Qarışıq və ya etiketsiz kontekstlər"),
)

CONFERENCES = (
    "NASCO XXVII, Doktorantların və gənc tədqiqatçıların XXVII Respublika elmi konfransı (Sumqayıt, 2024)",
    "XX International Scientific Conference (London, 2025)",
    "International Conference on Management and Control in Solving Engineering Problems (Bakı, 2025)",
    "Gənc Tədqiqatçıların VIII Respublika Elmi Konfransı (Bakı, 2025)",
    "“Regionların sosial-iqtisadi inkişafı və coğrafi problemləri” Beynəlxalq elmi-praktiki konfrans (Bakı, 2025)",
    "Gənc Tədqiqatçıların II Respublika Elmi Konfransı “Elmi İnkişaf: Uğurlar və Çağırışlar” (2025)",
    "“Müasir incəsənət məkanında süni intellekt: problemlər və perspektivlər” Beynəlxalq elmi-nəzəri konfrans (2025)",
    "UMTEB – XVII International Scientific Research Congress (Prague, 2025)",
    "12th International European Congress on Advanced Studies in Basic Sciences (2025)",
    "IX International Scientific Conference of Young Researchers (Bakı, 2025)",
    "“Süni intellekt: nəzəriyyədən praktikaya” II Beynəlxalq elmi konfrans (Naxçıvan, 2025)",
)

# The 5 journal articles (reference list items 119, 120, 123, 125, 126).
ARTICLES = (
    ("Vagifli, A. Adaptive DWT-SVD watermarking framework with image-dependent alpha optimization // "
     "Universum: технические науки, 2026, №6(147).", "https://7universum.com/ru/tech/archive/item/22781"),
    ("Vagifli, A. Invisible watermarking using DFT and DFT-DWT hybrid techniques at varying embedding "
     "strengths // Universum: технические науки, 2026, №5(146).", "https://doi.org/10.32743/UniTech.2026.146.5.22676"),
    ("Vagifli, A. Autoencoder-based invisible watermarking: a lightweight deep learning approach for robust "
     "embedding and recovery // Informatics and Control Problems, 2025, Vol. 45, №1, p. 44–50.",
     "https://doi.org/10.54381/icp.2025.1.06"),
    ("Vagifli, A. Lightweight and robust CNN-based watermark detection: a comparative study of CNN, "
     "ResNet-50, and EfficientNet-B0 architectures // Problems of Information Society, 2026, Vol. 17, №1, "
     "p. 44–49.", "https://doi.org/10.25045/jpis.v17.i1.05"),
    ("Vagifli, A. Robustness evaluation of DCT-DWT based invisible image watermarking under common image "
     "attacks // Journal of Baku Engineering University – Mathematics and Computer Science, 2024, Vol. 8, "
     "№2, p. 130–134.", "https://doi.org/10.30546/09090.2025.01.2031"),
)


def _bank_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "№": mark.number,
                t("File", "Fayl"): mark.file,
                t("Type", "Növ"): t(mark.kind_en, mark.kind_az),
                t("Parameters", "Parametrlər"): t(mark.params_en, mark.params_az),
            }
            for mark in WATERMARK_BANK
        ]
    )


def show_watermark_bank() -> None:
    st.subheader(t("Watermark bank (Table 2.1.1, Appendix G)", "Su nişanı bankı (Cədvəl 2.1.1, Əlavə G)"))
    st.markdown(t(
        "13 binary marks that differ in fill, edge complexity and topology: 12 generated templates "
        "and 1 real logo. In the experiments each mark is reduced to 32×32 (1024 bits). All of them "
        "can be chosen in **Protect → Watermark**.",
        "Doluluq, kənar mürəkkəbliyi və topologiyaya görə fərqlənən 13 ikilik nişan: proqramla "
        "yaradılmış 12 şablon və 1 real loqo. Eksperimentlərdə hər nişan 32×32 ölçüyə (1024 bit) "
        "gətirilir. Hamısını **Qoru → Su nişanı** bölməsində seçmək olar.",
    ))
    columns = st.columns(7)
    for index, mark in enumerate(WATERMARK_BANK):
        with columns[index % 7]:
            st.image(bank_image(mark.file), caption=f"{mark.number}", use_container_width=True)
    st.dataframe(_bank_table(), hide_index=True, use_container_width=True, height=36 * (len(WATERMARK_BANK) + 1) + 3)
    st.caption(t(
        "White = 1, black = 0. The images were taken from Figure G.1 of the dissertation.",
        "Ağ rəng – 1, qara rəng – 0. Şəkillər dissertasiyanın Şəkil G.1-indən götürülüb.",
    ))


def show_dissertation() -> None:
    st.subheader(t(
        "Methods for creating and embedding invisible watermarks in graphic images",
        "Qrafik təsvirlər üçün gizli su nişanlarının yaradılması və yeridilməsi üsulları",
    ))
    st.markdown(t(
        "PhD dissertation (Doctor of Philosophy), specialty 3338.01 \"System analysis, control and "
        "information processing\", technical sciences.  \n"
        "**Author:** Abdurahman Vugar oglu Vagifli · **Supervisor:** Prof. Khazail Nuraddin oglu Rzayev, "
        "Doctor of Technical Sciences · Azerbaijan Technical University, Baku, 2026.",
        "Fəlsəfə doktoru dissertasiyası, ixtisas 3338.01 – “Sistemli analiz, idarəetmə və informasiyanın "
        "işlənməsi”, texnika elmləri.  \n"
        "**İddiaçı:** Abdurahman Vüqar oğlu Vaqifli · **Elmi rəhbər:** texnika elmləri doktoru, professor "
        "Xəzail Nurəddin oğlu Rzayev · Azərbaycan Texniki Universiteti, Bakı, 2026.",
    ))
    if PDF_PATH.exists():
        st.download_button(
            t("Download the dissertation (PDF)", "Dissertasiyanı yüklə (PDF)"),
            PDF_PATH.read_bytes(),
            file_name="AWSRE_dissertasiya.pdf",
            mime="application/pdf",
        )

    st.markdown(t("#### Scientific novelty", "#### Elmi yenilik"))
    st.markdown("\n".join(f"{i}. {t(en, az)}" for i, (en, az) in enumerate(NOVELTY, start=1)))
    st.markdown(t("#### Main theses defended", "#### Müdafiəyə çıxarılan əsas müddəalar"))
    st.markdown("\n".join(f"{i}. {t(en, az)}" for i, (en, az) in enumerate(THESES, start=1)))
    st.caption(t(
        "Both approaches choose within the tested candidate parameters and strategies; universal "
        "global optimality is not claimed. On this site: domain known → domain-priority mode "
        "(section 3.2), otherwise AWSRE (section 3.3), as in section 3.4.",
        "Hər iki yanaşma sınaqdan keçirilmiş namizəd parametrlər və strategiyalar daxilində seçim "
        "edir; universal qlobal optimallıq iddia edilmir. Bu saytda 3.4-dəki kimi: sahə məlumdursa "
        "domen-prioritetli rejim (3.2), əks halda AWSRE (3.3).",
    ))

    st.markdown(t("#### Chapters in brief", "#### Fəsillər qısaca"))
    for title_en, title_az, text_en, text_az in CHAPTERS:
        with st.expander(t(title_en, title_az)):
            st.markdown(t(text_en, text_az))

    st.markdown(t("#### The two approaches side by side (Table 4.8.1)",
                  "#### İki yanaşmanın müqayisəsi (Cədvəl 4.8.1)"))
    st.dataframe(
        pd.DataFrame(
            [
                {
                    t("Criterion", "Meyar"): t(c_en, c_az),
                    t("Domain-priority system", "Domen-prioritetli sistem"): t(d_en, d_az),
                    "AWSRE": t(a_en, a_az),
                }
                for c_en, c_az, d_en, d_az, a_en, a_az in APPROACHES
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(t(
        "The key numbers with their table numbers are in the \"Research results\" tab.",
        "Cədvəl nömrələri ilə əsas rəqəmlər \"Elmi nəticələr\" bölməsindədir.",
    ))

    st.divider()
    show_watermark_bank()

    st.divider()
    st.subheader(t("Publications and approbation", "Nəşrlər və aprobasiya"))
    st.markdown(t(
        "The main material is published in **5 journal articles**: 2 in the international journal "
        "\"Universum: технические науки\" (Russia) and 3 in journals that meet the requirements of "
        "Azerbaijan's Higher Attestation Commission.",
        "Dissertasiyanın əsas materialları **5 məqalədə** dərc edilib: 2 məqalə Rusiyada nəşr olunan "
        "beynəlxalq “Universum: технические науки” jurnalında, 3 məqalə isə Azərbaycanda AAK-ın "
        "tələblərinə uyğun jurnallarda.",
    ))
    st.markdown("\n".join(f"{i}. {text} [{url}]({url})" for i, (text, url) in enumerate(ARTICLES, start=1)))
    with st.expander(t("Conferences where the results were presented ({n})",
                       "Nəticələrin məruzə edildiyi konfranslar ({n})").format(n=len(CONFERENCES))):
        st.markdown("\n".join(f"- {name}" for name in CONFERENCES))
