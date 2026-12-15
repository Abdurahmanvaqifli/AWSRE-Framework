"""Tests for core/lab.py (attack lab, WPSNR, visual checks, reproducibility)
and core/report.py (CSV / PDF export)."""

import csv
import io

import numpy as np
import pytest

from core.lab import (
    LAB_ATTACKS,
    attack_sweep,
    comparison_frame,
    difference_map,
    embed_luma,
    new_session_id,
    run_attack,
    run_fingerprint,
    wpsnr,
    wrong_key_ber,
)
from core.protect import default_mark, measure_strategy


@pytest.fixture(scope="module")
def photo():
    rng = np.random.default_rng(0)
    base = np.linspace(0, 255, 320 * 320).reshape(320, 320)
    texture = rng.normal(0, 20, (320, 320))
    grey = np.clip(base + texture, 0, 255).astype(np.uint8)
    return np.stack([grey, np.roll(grey, 7, axis=1), np.roll(grey, 13, axis=0)], axis=2)


@pytest.fixture(scope="module")
def embedded(photo):
    return embed_luma(photo, default_mark(), "DCT", 15.0)


def test_embed_matches_measure_strategy(photo, embedded):
    measured = measure_strategy(photo, default_mark(), "DCT", 15.0)
    from watermarking.metrics import calculate_psnr

    assert calculate_psnr(embedded.luma, embedded.marked_luma) == pytest.approx(measured["psnr"])


def test_no_attack_recovers_mark(embedded):
    outcome = run_attack(embedded, "jpeg", 100)
    assert outcome.found
    assert outcome.ber < 0.05


def test_attacks_are_repeatable(embedded):
    first = run_attack(embedded, "gaussian_noise", 0.02)
    second = run_attack(embedded, "gaussian_noise", 0.02)
    assert first.ber == second.ber
    assert np.array_equal(first.attacked_luma, second.attacked_luma)


def test_rotation_loses_mark(embedded):
    assert not run_attack(embedded, "rotation", 5.0).found


def test_every_lab_attack_runs_at_its_default(embedded):
    for attack in LAB_ATTACKS:
        outcome = run_attack(embedded, attack.key, attack.default)
        assert 0.0 <= outcome.ber <= 1.0
        assert outcome.extracted_mark.shape == (32, 32)


def test_sweep_covers_every_setting(embedded):
    sweep = attack_sweep(embedded)
    assert len(sweep) == sum(len(a.sweep) for a in LAB_ATTACKS)


def test_wrong_key_is_chance(embedded):
    assert 0.4 < wrong_key_ber(embedded) < 0.6


def test_wpsnr_identical_is_infinite_and_weights_texture(photo, embedded):
    assert wpsnr(embedded.luma, embedded.luma) == float("inf")
    from watermarking.metrics import calculate_psnr

    # NVF weights are <= 1, so WPSNR is never below PSNR.
    assert wpsnr(embedded.luma, embedded.marked_luma) >= calculate_psnr(embedded.luma, embedded.marked_luma)


def test_difference_map_and_comparison_frame(photo, embedded):
    heat, gain, largest = difference_map(embedded.luma, embedded.marked_luma)
    assert heat.shape == photo.shape and largest > 0 and gain == pytest.approx(255 / largest)
    frame = comparison_frame(photo, embedded.protected_rgb, 0.0)
    assert frame.shape == photo.shape
    left = comparison_frame(photo, embedded.protected_rgb, 1.0)
    assert np.array_equal(left[:, :-5], photo[:, :-5])


def test_fingerprint_and_session_id(photo):
    first = run_fingerprint(photo, default_mark(), "DCT", 15.0)
    second = run_fingerprint(photo, default_mark(), "DCT", 15.0)
    assert first == second
    assert first["attack_seed"] == 2026 and len(first["image_sha256"]) == 64
    assert new_session_id() != new_session_id()
    assert new_session_id().startswith("AWSRE-")


def test_csv_and_pdf_export(photo, embedded):
    from core.protect import StrategyMeasurement
    from core.report import results_csv, results_pdf
    import pandas as pd

    measured = measure_strategy(photo, default_mark(), "DCT", 15.0)
    row = StrategyMeasurement(
        method="DCT", alpha=15.0, is_awsre=True,
        predicted_psnr=40.0, predicted_ssim=0.98, predicted_mse=6.0,
        predicted_ber=0.1, predicted_correlation=float("nan"), **measured,
    )
    fingerprint = run_fingerprint(photo, default_mark(), "DCT", 15.0)
    sweep = attack_sweep(embedded)

    data = results_csv("AWSRE-TEST", "now", "photo.png", fingerprint, row, 45.0, sweep)
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    assert rows[0]["measured"] == "AWSRE-TEST"
    assert sum(r["section"] == "training_attack" for r in rows) == 16
    assert sum(r["section"] == "lab_attack" for r in rows) == len(sweep)

    candidates = pd.DataFrame([{
        "method": "DCT", "alpha": 15.0, "pred_clean_psnr": 40.0, "pred_mean_attack_ber": 0.1,
        "pred_embedding_time_seconds": 0.05, "pareto_optimal": True,
    }])
    heat, gain, _ = difference_map(embedded.luma, embedded.marked_luma)
    for az in (True, False):
        pdf = results_pdf(
            az=az, session_id="AWSRE-TEST", created_local="now", photo_name="photo.png",
            fingerprint=fingerprint, awsre_row=row, wpsnr_value=45.0, candidates=candidates,
            original=photo, protected=embedded.protected_rgb, difference=heat, difference_gain=gain,
            attack_label=lambda a, p: f"{a} {p:g}", sweep=sweep,
        )
        assert pdf.startswith(b"%PDF")


def test_equal_weights_match_unweighted_rule():
    from core.recommender import select_utopia_candidate

    rng = np.random.default_rng(3)
    objectives = rng.random((15, 3))
    assert select_utopia_candidate(objectives)[0] == select_utopia_candidate(objectives, (2, 2, 2))[0]


def test_weights_only_choose_among_pareto_points():
    from core.recommender import select_utopia_candidate

    # three Pareto points, each best on one objective, plus one dominated point
    objectives = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [2.0, 2.0, 2.0]])
    assert select_utopia_candidate(objectives, (10, 1, 1))[0] == 0
    assert select_utopia_candidate(objectives, (1, 10, 1))[0] == 1
    assert select_utopia_candidate(objectives, (1, 1, 10))[0] == 2
    mask = select_utopia_candidate(objectives, (1, 1, 10))[1]
    assert mask.tolist() == [True, True, True, False]
    with pytest.raises(ValueError):
        select_utopia_candidate(objectives, (0, 0, 0))


def test_scenarios_and_explanation():
    import pandas as pd

    from core.priorities import SCENARIOS, explain_choice, scenario_picks
    from core.recommender import pareto_mask

    candidates = pd.DataFrame({
        "method": ["DCT", "DCT", "DWT", "DWT"],
        "alpha": [10.0, 30.0, 10.0, 30.0],
        "pred_clean_mse": [1.0, 5.0, 0.5, 4.0],
        "pred_mean_attack_ber": [0.30, 0.05, 0.40, 0.10],
        "pred_embedding_time_seconds": [0.05, 0.05, 0.09, 0.09],
        "pred_clean_psnr": [48.0, 41.0, 51.0, 42.0],
    })
    candidates["pareto_optimal"] = pareto_mask(candidates[["pred_clean_mse", "pred_mean_attack_ber",
                                                          "pred_embedding_time_seconds"]].to_numpy())
    picks = scenario_picks(candidates)
    assert len(picks) == len(SCENARIOS)
    chosen = dict(zip(picks["scenario"], zip(picks["method"], picks["alpha"])))
    assert chosen["medical"][1] == 10.0      # invisibility first -> weak alpha
    assert chosen["copyright"][1] == 30.0    # robustness first -> strong alpha
    facts = explain_choice(candidates, 1)
    assert facts.n_candidates == 4 and facts.ranks["robustness"] == 1
    assert all(a.method in ("DCT", "DWT") for a in facts.alternatives)


def test_privacy_report(embedded):
    from core.privacy import privacy_report

    report = privacy_report(embedded)
    assert report.right_key_ber < 0.05
    assert 0.4 < report.wrong_key_mean_ber < 0.6
    assert report.wrong_key_min_ber > 0.30          # no wrong key passes detection
    assert report.histogram_kl_bits >= 0 and report.dct_ac_kl_bits >= 0
    assert report.jpeg90_dct_ac_kl_bits > 0


def test_method_comparison_and_export(photo, embedded):
    from core.methods_compare import ALL_METHODS, compare_methods
    from core.privacy import privacy_report
    from core.report import results_csv
    from core.protect import StrategyMeasurement

    rows = compare_methods(photo, default_mark(), [15.0])
    assert {r.method for r in rows} <= set(ALL_METHODS) and len(rows) >= 3
    assert all(r.in_recommender == (r.method in ("DCT", "DWT", "DCT-SVD")) for r in rows)
    assert all(0 <= r.attacks_survived <= 16 and r.psnr > 20 for r in rows)

    measured = measure_strategy(photo, default_mark(), "DCT", 15.0)
    row = StrategyMeasurement(method="DCT", alpha=15.0, is_awsre=True, predicted_psnr=40.0,
                              predicted_ssim=0.98, predicted_mse=6.0, predicted_ber=0.1,
                              predicted_correlation=float("nan"), **measured)
    data = results_csv("S", "now", "p.png", {}, row, 45.0, None, rows, privacy_report(embedded)).decode("utf-8-sig")
    assert "method_compare" in data and "wrong_key_mean_ber" in data
