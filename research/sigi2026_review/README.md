# SIGI 2026 reviewer analyses (3-method AWSRE)

Material for the camera-ready version of "AWSRE: Learning to Recommend Image
Watermarking Strategies for Content Authentication" (SIGI 2026).

* `split_manifest.csv` – all 800 hosts (dataset, file name, SHA-256 image hash,
  size, the two watermarks paired with the host, and train/test split). The split
  is the host-grouped 80/20 GroupShuffleSplit with seed 2026 (640 train / 160 test).
  Watermarks come from a bank of 13 binary marks (`assets/watermark_bank`, 12
  synthetic patterns and one logo); each host gets two distinct marks drawn
  without replacement with the seed `sha256("wm-pair|dataset|image_hash")[:4] XOR 2026`.
  All 13 marks occur in both splits, so generalisation is over unseen hosts, not
  unseen marks.
* `review_analyses.py DATA_DIR` – re-runs the strategy-performance model and the
  Pareto + ideal-point rule on the compact export of the 3-method run and writes
  `results/` (fixed strategies, three feature sets, alternative evaluations,
  host-level Wilcoxon tests with Holm correction, regret, PSNR-constrained rule).
* `retime.py` – re-times all 15 embeddings (7 repeats) and the AWSRE overhead
  on 20 test contexts; outputs `results/retiming_20_contexts.csv` and
  `results/overhead_20_contexts.csv`.

Key numbers (320 test contexts): AWSRE Pareto hit 94.7 %, utopia excess 0.055,
PSNR 42.21 dB, mean BER 0.1605; fixed DCT α=15: 92.8 %, 0.020, 41.96 dB, 0.1519;
fixed DWT α=15: 100 %, 0.221, 48.03 dB, 0.1992.
