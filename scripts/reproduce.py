"""
Repeat one AWSRE result from the command line (no website needed).

    python scripts/reproduce.py --image photo.png
    python scripts/reproduce.py --image photo.png --method DCT --alpha 15
    python scripts/reproduce.py --image photo.png --logo logo.png --json out.json

Without --method/--alpha the trained models choose the strategy, exactly as
on the website. The output lists the fingerprint (image and mark SHA-256,
key, seed, code and model version), PSNR, WPSNR, SSIM and the BER after the
16 training attacks and the attack-lab sweep. With the same fingerprint the
numbers match the website's report.

This is also the simplest way for another researcher to test the methods
from a script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.lab import attack_sweep, embed_luma, run_fingerprint, wpsnr  # noqa: E402
from core.protect import DEFAULT_KEY, default_mark, mark_from_image, measure_strategy  # noqa: E402
from watermarking.metrics import calculate_psnr, calculate_ssim  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, help="photo to protect")
    parser.add_argument("--logo", help="logo image (default: the built-in AW mark)")
    parser.add_argument("--method", help="DCT, DWT or DCT-SVD (default: AWSRE chooses)")
    parser.add_argument("--alpha", type=float, help="embedding strength (default: AWSRE chooses)")
    parser.add_argument("--key", type=int, default=DEFAULT_KEY)
    parser.add_argument("--json", help="also write the result to this JSON file")
    args = parser.parse_args()

    photo = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.uint8)
    mark = mark_from_image(np.asarray(Image.open(args.logo).convert("L"))) if args.logo else default_mark()

    method, alpha = args.method, args.alpha
    if method is None or alpha is None:
        from core.protect import protect
        from core.recommender import load_models

        clean_model, strategy_model, _, _, errors = load_models(include_attack_model=False)
        if errors:
            print("\n".join(errors), file=sys.stderr)
            return 1
        result = protect(photo, mark, clean_model, strategy_model, key=args.key)
        method, alpha = result.method, result.alpha

    embedded = embed_luma(photo, mark, method, alpha, key=args.key)
    measured = measure_strategy(photo, mark, method, alpha, key=args.key)
    output = {
        "fingerprint": run_fingerprint(photo, mark, method, alpha, key=args.key),
        "psnr_db": float(calculate_psnr(embedded.luma, embedded.marked_luma)),
        "wpsnr_db": wpsnr(embedded.luma, embedded.marked_luma),
        "ssim": float(calculate_ssim(embedded.luma, embedded.marked_luma)),
        "clean_ber": measured["clean_ber"],
        "mean_attack_ber_16": measured["mean_attack_ber"],
        "training_attacks": [
            {"attack": o.attack, "parameter": o.parameter, "ber": o.ber} for o in measured["attacks"]
        ],
        "lab_attacks": [
            {"attack": o.attack, "parameter": o.parameter, "ber": o.ber, "found": o.found}
            for o in attack_sweep(embedded)
        ],
    }
    text = json.dumps(output, ensure_ascii=False, indent=2)
    print(text)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
