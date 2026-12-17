# AWSRE: böyük nəticə CSV-lərindən kiçik (strategiya səviyyəsində) cədvəllər çıxarır.
# Colab-da bir hücrəyə yapışdırıb işə salın (~5-10 dəq). Heç bir köhnə fayla toxunmur,
# yalnız  MyDrive/AWSRE-Framework-main/experiments/compact_for_models/  qovluğuna yazır.
from google.colab import drive
drive.mount("/content/drive")

import os, glob, gzip, io
import numpy as np, pandas as pd

EXP = "/content/drive/MyDrive/AWSRE-Framework-main/experiments"
OUT = f"{EXP}/compact_for_models"
os.makedirs(OUT, exist_ok=True)
SOURCES = {
    "five": f"{EXP}/scientific_results_5methods_v2/master_scientific_results.csv",
    "three": f"{EXP}/scientific_results_v1_backup_3methods/master_scientific_results.csv",
}
KEYS = ["dataset", "image_hash", "watermark_hash", "method", "alpha"]
LIMIT = 9_000_000  # connector-un 10 MB limitindən kiçik hissələr


def write_parts(df, name):
    """CSV.gz-ni 9 MB-dan kiçik hissələrə bölüb yazır."""
    n_parts = 1
    while True:
        chunks = np.array_split(np.arange(len(df)), n_parts)
        blobs = []
        for idx in chunks:
            buf = io.BytesIO()
            with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9) as gz:
                gz.write(df.iloc[idx].to_csv(index=False, float_format="%.6g").encode())
            blobs.append(buf.getvalue())
        if max(len(b) for b in blobs) < LIMIT:
            break
        n_parts += 1
    for old in glob.glob(f"{OUT}/{name}_part*.csv.gz"):
        os.remove(old)
    for i, b in enumerate(blobs, 1):
        path = f"{OUT}/{name}_part{i}.csv.gz"
        open(path, "wb").write(b)
        print(f"  {path}  {len(b)/1e6:.1f} MB")


for tag, path in SOURCES.items():
    if not os.path.exists(path):
        print("YOXDUR, keçirəm:", path)
        continue
    print(f"[{tag}] oxunur: {path}")
    header = pd.read_csv(path, nrows=0).columns.tolist()
    feat = [c for c in header if (c.startswith("host_") or c.startswith("watermark_"))
            and c not in ("watermark_hash", "watermark_name", "watermark_path", "host_path", "host_name")]
    want = set(KEYS + feat + ["status", "attack_type", "attack_parameter", "image_name",
                              "watermark_name", "actual_watermark_size",
                              "clean_mse", "clean_psnr", "clean_ssim", "clean_ber",
                              "attack_ber", "attack_correlation", "embedding_time_seconds",
                              "clean_extraction_time_seconds", "attack_extraction_time_seconds"])
    use = [c for c in header if c in want]
    clean_parts, attack_parts = [], []
    for chunk in pd.read_csv(path, usecols=use, chunksize=200_000, low_memory=False):
        chunk = chunk[chunk["status"] == "SUCCESS"]
        is_clean = chunk["attack_type"] == "none"
        clean_parts.append(chunk[is_clean])
        a = chunk[~is_clean]
        a = a.assign(attack=a["attack_type"].astype(str) + "_" + a["attack_parameter"].astype(str))
        attack_parts.append(a[KEYS + ["attack", "attack_ber", "attack_correlation",
                                      "attack_extraction_time_seconds"]])
    clean = pd.concat(clean_parts).drop_duplicates(KEYS)
    att = pd.concat(attack_parts).drop_duplicates(KEYS + ["attack"])

    # kontekstlər: şəkil+nişan cütü üçün xüsusiyyətlər (bir dəfə)
    ctx_cols = ["dataset", "image_hash", "watermark_hash"] + \
        [c for c in ["image_name", "watermark_name", "actual_watermark_size"] if c in clean] + feat
    ctx = clean[ctx_cols].drop_duplicates(["dataset", "image_hash", "watermark_hash"]).reset_index(drop=True)
    ctx.insert(0, "ctx_id", np.arange(len(ctx)))
    ctx_id = ctx.set_index(["dataset", "image_hash", "watermark_hash"])["ctx_id"]

    # strategiyalar: hər kontekst × metod × alfa üçün bir sətir, hər hücumun BER-i ayrıca sütun
    ber = att.pivot_table(index=KEYS, columns="attack", values="attack_ber").add_prefix("ber__")
    cor = att.pivot_table(index=KEYS, columns="attack", values="attack_correlation").add_prefix("corr__")
    ext = att.groupby(KEYS)["attack_extraction_time_seconds"].mean().rename("mean_attack_extraction_time")
    obj = [c for c in ["clean_mse", "clean_psnr", "clean_ssim", "clean_ber",
                       "embedding_time_seconds", "clean_extraction_time_seconds"] if c in clean]
    strat = clean.set_index(KEYS)[obj].join([ber, cor, ext], how="inner").reset_index()
    strat.insert(0, "ctx_id", ctx_id.loc[list(zip(strat["dataset"], strat["image_hash"], strat["watermark_hash"]))].to_numpy())
    strat = strat.drop(columns=["dataset", "image_hash", "watermark_hash"])
    print(f"[{tag}] kontekst: {len(ctx)}, strategiya sətri: {len(strat)}, metodlar: {sorted(strat['method'].unique())}")
    write_parts(ctx, f"{tag}_contexts")
    write_parts(strat, f"{tag}_strategies")

print("HAZIR. Qovluq:", OUT)
