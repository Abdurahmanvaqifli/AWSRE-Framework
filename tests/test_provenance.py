import io
import json

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from core.provenance import RECORD_KEY, make_record, png_with_record, read_record


def _photo():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8)


def _protected_png(author="Abdurrahman Vaqifli", note="© 2026 şəkil"):
    photo = _photo()
    record = make_record(photo, author, note, "DCT", 15, psnr=47.71)
    return photo, png_with_record(photo, record)


def test_round_trip_reads_author_date_method():
    _, data = _protected_png()
    check = read_record(data)
    assert check.present and not check.broken
    assert check.signature_ok and check.pixels_ok
    assert check.record["author"] == "Abdurrahman Vaqifli"
    assert check.record["note"] == "© 2026 şəkil"
    assert check.record["method"] == "DCT" and check.record["alpha"] == 15.0
    assert check.created_local is not None
    image = Image.open(io.BytesIO(data))
    assert image.text["Author"] == "Abdurrahman Vaqifli"


def test_plain_png_has_no_record():
    buffer = io.BytesIO()
    Image.fromarray(_photo()).save(buffer, format="PNG")
    assert not read_record(buffer.getvalue()).present


def test_jpeg_resave_loses_record():
    _, data = _protected_png()
    buffer = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(buffer, format="JPEG", quality=90)
    assert not read_record(buffer.getvalue()).present


def _rewrite(data, edit_payload=None, edit_pixels=False):
    image = Image.open(io.BytesIO(data))
    payload = json.loads(image.text[RECORD_KEY])
    if edit_payload:
        edit_payload(payload)
    pixels = np.asarray(image.convert("RGB")).copy()
    if edit_pixels:
        pixels[0, 0] = 255 - pixels[0, 0]
    info = PngInfo()
    info.add_itxt(RECORD_KEY, json.dumps(payload))
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", pnginfo=info)
    return buffer.getvalue()


def test_edited_author_breaks_signature():
    _, data = _protected_png()

    def change_author(payload):
        payload["record"]["author"] = "Someone Else"

    check = read_record(_rewrite(data, edit_payload=change_author))
    assert check.present and not check.signature_ok


def test_edited_pixels_are_detected():
    _, data = _protected_png()
    check = read_record(_rewrite(data, edit_pixels=True))
    assert check.signature_ok and check.pixels_ok is False


def test_empty_author_allowed():
    _, data = _protected_png(author="", note="")
    check = read_record(data)
    assert check.signature_ok and check.record["author"] == ""
