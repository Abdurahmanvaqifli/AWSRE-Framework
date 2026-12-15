"""
AWSRE author record (provenance metadata), separate from the watermark.

When a photo is protected, the app writes a small record into the PNG file:
who protected it (the name the user typed), when, with which method and
alpha, and a SHA-256 hash of the protected pixels. The record is signed
with HMAC-SHA256, so a changed record or changed pixels can be detected.

Where it is stored in the PNG:
    iTXt "AWSRE"        the full record as JSON, plus its signature
    iTXt Author / Creation Time / Software / Comment
                        standard PNG keys, so ordinary image tools show
                        the author and date as well
    eXIf                Artist, DateTime, Software, ImageDescription

What it does NOT do (and the site says so):
    * Metadata lives in the file, not in the pixels. Re-saving in another
      editor, a screenshot, or uploading to social media (which strips
      metadata) removes it. The invisible watermark is the part that lives
      in the pixels; the record only labels the file.
    * The author name is whatever the user typed. Nothing checks identity.
    * The signature proves the record was written by this app's key and was
      not changed since. It is only as strong as the key: set the secret
      AWSRE_SIGNING_KEY (Streamlit secrets or environment). Without it the
      app uses a built-in demo key that is visible in this public code, so
      anyone who reads the code could forge a record.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

RECORD_KEY = "AWSRE"
RECORD_VERSION = 1
SOFTWARE = "AWSRE (Adaptive Watermarking Strategy Recommendation Engine)"
SIGNING_ENV = "AWSRE_SIGNING_KEY"
_DEMO_KEY = "awsre-demo-signing-key-not-secret"

# Azerbaijan time (UTC+4, no daylight saving since 2016), used for display.
BAKU = timezone(timedelta(hours=4))

# EXIF tag ids
_EXIF_DESCRIPTION = 0x010E
_EXIF_SOFTWARE = 0x0131
_EXIF_DATETIME = 0x0132
_EXIF_ARTIST = 0x013B
_EXIF_XP_COMMENT = 0x9C9C  # Windows "Comments" (UTF-16LE)
_EXIF_XP_AUTHOR = 0x9C9D   # Windows "Authors" (UTF-16LE)

_ASCII_FOLD = str.maketrans("əƏşŞçÇğĞıİöÖüÜ", "eEsScCgGiIoOuU")

MAX_AUTHOR = 120
MAX_NOTE = 500


# ============================================================
# KEY AND HASHES
# ============================================================

def signing_key() -> tuple[bytes, bool]:
    """(key, is_secret). Streamlit secrets first, then the environment,
    then the public demo key."""
    value = None
    try:
        import streamlit as st

        value = st.secrets.get(SIGNING_ENV)
    except Exception:
        value = None
    value = value or os.environ.get(SIGNING_ENV)
    if value:
        return str(value).encode("utf-8"), True
    return _DEMO_KEY.encode("utf-8"), False


def pixel_hash(rgb: np.ndarray) -> str:
    """SHA-256 of the decoded RGB pixels and the image size. Lossless
    re-encoding (PNG -> PNG) keeps it; any pixel change breaks it."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    digest = hashlib.sha256()
    digest.update(f"{rgb.shape[1]}x{rgb.shape[0]}x{rgb.shape[2] if rgb.ndim == 3 else 1}".encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def _canonical(record: dict) -> bytes:
    return json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _sign(record: dict, key: bytes) -> str:
    return hmac.new(key, _canonical(record), hashlib.sha256).hexdigest()


def _ascii(text: str) -> str:
    """EXIF ASCII fields cannot hold Azerbaijani letters; fold them."""
    return text.translate(_ASCII_FOLD).encode("ascii", "replace").decode("ascii")


def _xp(text: str) -> bytes:
    return text.encode("utf-16-le") + b"\x00\x00"


# ============================================================
# WRITE
# ============================================================

def make_record(
    protected_rgb: np.ndarray,
    author: str,
    note: str,
    method: str,
    alpha: float,
    psnr: Optional[float] = None,
    created: Optional[datetime] = None,
) -> dict:
    created = (created or datetime.now(timezone.utc)).astimezone(timezone.utc)
    record = {
        "v": RECORD_VERSION,
        "author": (author or "").strip()[:MAX_AUTHOR],
        "note": (note or "").strip()[:MAX_NOTE],
        "created_utc": created.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "method": str(method),
        "alpha": float(alpha),
        "width": int(protected_rgb.shape[1]),
        "height": int(protected_rgb.shape[0]),
        "pixel_sha256": pixel_hash(protected_rgb),
    }
    if psnr is not None:
        record["psnr_db"] = round(float(psnr), 2)
    return record


def png_with_record(protected_rgb: np.ndarray, record: dict) -> bytes:
    """Encode the protected photo as PNG with the signed record attached."""
    key, _ = signing_key()
    payload = {"record": record, "hmac_sha256": _sign(record, key)}

    info = PngInfo()
    info.add_itxt(RECORD_KEY, json.dumps(payload, ensure_ascii=False))
    created_local = _parse_utc(record["created_utc"]).astimezone(BAKU)
    if record["author"]:
        info.add_itxt("Author", record["author"])
    info.add_itxt("Creation Time", created_local.isoformat())
    info.add_itxt("Software", SOFTWARE)
    comment = f"Protected with AWSRE: {record['method']}, alpha={record['alpha']:g}"
    if record["note"]:
        comment += f". {record['note']}"
    info.add_itxt("Comment", comment)

    exif = Image.Exif()
    if record["author"]:
        exif[_EXIF_ARTIST] = _ascii(record["author"])
        exif[_EXIF_XP_AUTHOR] = _xp(record["author"])
    exif[_EXIF_DATETIME] = created_local.strftime("%Y:%m:%d %H:%M:%S")
    exif[_EXIF_SOFTWARE] = "AWSRE"
    exif[_EXIF_DESCRIPTION] = _ascii(comment)
    exif[_EXIF_XP_COMMENT] = _xp(comment)

    buffer = io.BytesIO()
    image = Image.fromarray(np.asarray(protected_rgb, dtype=np.uint8))
    try:
        image.save(buffer, format="PNG", pnginfo=info, exif=exif)
    except Exception:
        # Some Pillow builds refuse non-ASCII EXIF text; the iTXt record
        # (which carries everything) is enough.
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", pnginfo=info)
    return buffer.getvalue()


# ============================================================
# READ
# ============================================================

@dataclass
class RecordCheck:
    present: bool                    # an AWSRE record was found in the file
    record: Optional[dict] = None
    signature_ok: bool = False       # record unchanged since this app signed it
    pixels_ok: Optional[bool] = None # pixels identical to when it was signed
    secret_key: bool = False         # checked with a secret key (not the demo key)
    broken: bool = False             # an AWSRE entry exists but cannot be read
    format: str = ""                 # file format of the checked image

    @property
    def created_local(self) -> Optional[datetime]:
        if not self.record or not self.record.get("created_utc"):
            return None
        try:
            return _parse_utc(self.record["created_utc"]).astimezone(BAKU)
        except ValueError:
            return None


def _parse_utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def read_record(file_bytes: bytes) -> RecordCheck:
    """Read and check the AWSRE record of an uploaded image file."""
    try:
        image = Image.open(io.BytesIO(file_bytes))
        image.load()
    except Exception:
        return RecordCheck(present=False)

    fmt = image.format or ""
    raw = (getattr(image, "text", None) or {}).get(RECORD_KEY) or image.info.get(RECORD_KEY)
    if not raw:
        return RecordCheck(present=False, format=fmt)

    try:
        payload = json.loads(str(raw))
        record = payload["record"]
        signature = str(payload["hmac_sha256"])
        if not isinstance(record, dict):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        return RecordCheck(present=True, broken=True, format=fmt)

    key, is_secret = signing_key()
    signature_ok = hmac.compare_digest(_sign(record, key), signature)
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    pixels_ok = pixel_hash(rgb) == record.get("pixel_sha256")
    return RecordCheck(
        present=True,
        record=record,
        signature_ok=signature_ok,
        pixels_ok=pixels_ok,
        secret_key=is_secret,
        format=fmt,
    )
