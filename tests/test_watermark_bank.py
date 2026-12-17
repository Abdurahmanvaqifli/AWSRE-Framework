import numpy as np
import pytest

from core.watermark_bank import WATERMARK_BANK, bank_image, bank_mark

# Fill ratios of the random masks in Table 2.1.1.
RANDOM_FILL = {"09_random_sparse": 0.10, "10_random_medium": 0.30, "11_random_balanced": 0.50, "12_random_dense": 0.75}


def test_bank_has_13_marks_numbered_in_order():
    assert [mark.number for mark in WATERMARK_BANK] == list(range(1, 14))


@pytest.mark.parametrize("mark", WATERMARK_BANK, ids=lambda m: m.file)
def test_mark_is_binary_and_32x32(mark):
    image = bank_image(mark.file)
    assert image.shape == (256, 256)
    assert set(np.unique(image)) <= {0, 255}
    bits = bank_mark(mark.file)
    assert bits.shape == (32, 32)
    assert set(np.unique(bits)) <= {0, 1}


@pytest.mark.parametrize("file,fill", RANDOM_FILL.items())
def test_random_mask_fill_matches_table(file, fill):
    assert abs(bank_image(file).mean() / 255 - fill) < 0.02
