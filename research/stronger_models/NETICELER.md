# Daha güclü BER və vaxt modelləri: nəticələr (2026-12-17)

Verilənlər: 800 şəkil (400 MS-COCO + 400 Oxford Pet), hər şəkildə 2 su nişanı = 1600 kontekst.
5 metodlu run: 6 metod × 5 α = 30 strategiya (48 000 sətir). 3 metodlu run (dissertasiya): 15 strategiya (24 000 sətir).
Yoxlama: şəkilə görə qruplaşdırılmış 5 qatlı çarpaz yoxlama (eyni şəkil heç vaxt həm öyrənmədə, həm testdə olmur), bütün 1600 kontekst test olunur.
Seçim qaydası dəyişməyib: Pareto cəbhəsi + ideal nöqtəyə ən yaxın (MSE, orta hücum BER-i, vaxt).

Modellər:
- **köhnə (baseline)**: indiki dizayn, bir ExtraTrees, 3 çıxış, xam hədəflər;
- **yeni (LightGBM)**: log(MSE), log(vaxt), BER üçün hər hücuma ayrıca model (16 model, ortalaması = orta BER), metod×α və şəkil ölçüsü qarşılıqlı xüsusiyyətləri.

## 5 metodlu verilənlər (30 strategiya)

| | köhnə model | yeni model | ən yaxşı sabit (DCT α=15) |
|---|---|---|---|
| BER R² | 0.813 | **0.892** | – |
| BER sıralaması (kontekst daxilində Spearman) | 0.933 | **0.958** | – |
| Vaxt R² | 0.630 | 0.605 | – |
| Vaxt sıralaması (Spearman) | 0.874 | 0.874 | – |
| MSE R² | 0.989 | 0.992 | – |
| Pareto-ya düşmə | 94.4% | **96.5%** | 94.25% |
| Real ideal seçimlə eyni | 52.3% | 54.5% | – |
| İdeal nöqtədən artıq məsafə (0 = mükəmməl) | 0.045 | **0.039** | 0.048 |

Yeni model ilə ən yaxşı sabit strategiya (DCT α=15) arasındakı cüt fərq (şəkillər üzrə bootstrap, 95% CI):
Pareto-ya düşmə +2.25 faiz bəndi [+1.4, +3.1], ideal nöqtədən məsafə −0.009 [−0.013, −0.005]. Hər ikisi statistik əhəmiyyətlidir.
Köhnə model üçün Pareto fərqi +0.13 bənd [−0.37, +0.63], əhəmiyyətli deyil.

Qeyd: sabit DWT α=10 Pareto-ya 100% düşür, amma ideal nöqtədən məsafəsi 0.41-dir (AWSRE-dən 10 dəfə pis).
O, həmişə cəbhənin bir ucundadır (ən az təhrif / ən sürətli). Ona görə də "sabit DWT 100% alır" nəticəsi yalnız Pareto faizinə aiddir.

Yeni model daha müxtəlif seçir: DCT α=15 78%→74%, DWT α=25/30 5%→18%, DWT-SVD 0%→1%.
Real ölçülərlə ideal seçim (oracle): DCT α=15 51%, DWT α=25 17%, DCT α=10 15%, DWT α=30 8%, DWT-SVD ~5%.
Yəni yeni metodlar (BLOCK-SVD, DCT-QIM, DCT-SVD) **real ölçülərdə də** demək olar ki, heç vaxt ən yaxşı deyil: model nə qədər güclü olsa da, onlar seçimi yaxşılaşdıra bilməz. DWT-SVD-nin ~5% payı var.

## 3 metodlu verilənlər (saytdakı strategiyalar)

| | köhnə model | yeni model |
|---|---|---|
| BER R² | 0.876 | **0.933** |
| BER sıralaması | 0.973 | **0.984** |
| Vaxt R² | 0.439 | 0.399 |
| Pareto-ya düşmə | 97.1% | 97.3% |
| Real ideal seçimlə eyni | 53.9% | **60.6%** |
| İdeal nöqtədən məsafə | 0.115 | **0.105** |

## Vaxt modeli niyə yaxşılaşmır

Hətta metod × α × şəkil ölçüsü üzrə real ortalamalar (verilənlərin özündə, proqnoz yox) vaxtın dəyişkənliyinin yalnız 73%-ni (5 metod) və 59%-ni (3 metod) izah edir.
Qalanı ölçmə küyüdür (eyni iş müxtəlif vaxtlarda fərqli müddət çəkir). Heç bir model bu küyü proqnozlaşdıra bilməz.
Vaxtı yaxşılaşdırmağın yolu modeli yox, ölçməni dəyişməkdir: hər yerləşdirməni bir neçə dəfə ölçüb medianı götürmək (yeni run tələb edir).

## Nəticə

1. BER modeli əhəmiyyətli dərəcədə güclənir (R² 0.81→0.89, 5 metod; 0.88→0.93, 3 metod).
2. Bununla AWSRE 5 metodlu verilənlərdə ən yaxşı sabit strategiyanı statistik əhəmiyyətli şəkildə üstələyir (köhnə model üstələmirdi).
3. Vaxt modeli ölçmə küyü ilə məhdudlaşır; model dəyişikliyi kömək etmir.
4. Yeni metodların əksəriyyəti real ölçülərdə də nadir hallarda ən yaxşıdır, ona görə yeni metod əlavə etmək seçimi az dəyişir.

Bu rəqəmlər dissertasiyanın rəqəmləri ilə birbaşa müqayisə edilməməlidir (fərqli bölgü: 5 qatlı CV, bütün 1600 kontekst).

Təkrar etmək: `python research/stronger_models/compare_models.py DATA_DIR five` (DATA_DIR = Colab ixracı, `export_compact_colab.py`). Nəticə faylları: `results/`.
