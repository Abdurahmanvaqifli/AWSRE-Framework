"""
AWSRE Framework
The dissertation's watermark bank (Table 2.1.1, Appendix G, Figure G.1).

13 binary marks: 12 generated templates and 1 real logo. The PNG files in
assets/watermark_bank/ were cut from Figure G.1 of the dissertation (v36) and
stored as 256x256 binary images (white = 1, black = 0), so they are the marks
the dissertation shows. Their fill ratios match Table 2.1.1 (random masks
0.10 / 0.30 / 0.50 / 0.75). When embedded, a mark is reduced to 32x32 with the
same nearest-neighbour rule as an uploaded logo (core.protect.mark_from_image).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from core.protect import mark_from_image

BANK_DIR = Path(__file__).resolve().parent.parent / "assets" / "watermark_bank"


@dataclass(frozen=True)
class BankMark:
    number: int
    file: str
    kind_en: str
    kind_az: str
    params_en: str
    params_az: str


# Table 2.1.1 of the dissertation.
WATERMARK_BANK: tuple[BankMark, ...] = (
    BankMark(1, "01_checker_fine", "Checkerboard", "Şaxmat taxtası", "cell 8 px", "hüceyrə 8 piksel"),
    BankMark(2, "02_checker_coarse", "Checkerboard", "Şaxmat taxtası", "cell 24 px", "hüceyrə 24 piksel"),
    BankMark(3, "03_vertical_stripes", "Vertical stripes", "Şaquli zolaqlar", "period 10 px", "dövr 10 piksel"),
    BankMark(4, "04_diagonal_stripes", "Diagonal stripes", "Diaqonal zolaqlar", "period 12 px", "dövr 12 piksel"),
    BankMark(5, "05_circle", "Circle", "Çevrə", "outline 18 px", "kontur 18 piksel"),
    BankMark(6, "06_rings", "Concentric rings", "Konsentrik halqalar", "radii 35, 65, 95; width 10 px",
             "radiuslar 35, 65, 95; qalınlıq 10 piksel"),
    BankMark(7, "07_cross", "Cross", "Xaç", "arm width 36 px", "qol qalınlığı 36 piksel"),
    BankMark(8, "08_text_awsre", "Text", "Mətn", "\"AWSRE\", thickened strokes", "“AWSRE”, qalınlaşdırılmış ştrixlər"),
    BankMark(9, "09_random_sparse", "Random mask", "Təsadüfi maska", "fill 0.10; seed 2035", "doluluq 0,10; toxum 2035"),
    BankMark(10, "10_random_medium", "Random mask", "Təsadüfi maska", "fill 0.30; seed 2036", "doluluq 0,30; toxum 2036"),
    BankMark(11, "11_random_balanced", "Random mask", "Təsadüfi maska", "fill 0.50; seed 2037", "doluluq 0,50; toxum 2037"),
    BankMark(12, "12_random_dense", "Random mask", "Təsadüfi maska", "fill 0.75; seed 2038", "doluluq 0,75; toxum 2038"),
    BankMark(13, "13_logo", "Real logo", "Real loqo", "copyright sign", "müəllif hüququ işarəsi"),
)

BANK_BY_FILE = {mark.file: mark for mark in WATERMARK_BANK}


def bank_path(file: str) -> Path:
    return BANK_DIR / f"{file}.png"


@lru_cache(maxsize=None)
def bank_image(file: str) -> np.ndarray:
    """The stored 256x256 binary image (0 or 255)."""
    return np.asarray(Image.open(bank_path(file)).convert("L"))


def bank_mark(file: str) -> np.ndarray:
    """The 32x32 binary (0/1) mark that gets embedded."""
    return mark_from_image(bank_image(file))
