import os
import glob
import pandas as pd

RESAMPLE_CACHE_DIR = "data/ml/features_ohlc_realistic_resampled"
SOURCE_DIR = "data/ml/features_ohlc_realistic"
TIMEFRAMES = {
    "5m": "5min",
    "15m": "15min",
    "1h": "1h",
    "4h": "4h",
}


def _is_cache_fresh(cache_path: str, src_files: list[str]) -> bool:
    if not os.path.exists(cache_path):
        return False
    cache_mtime = os.path.getmtime(cache_path)
    src_mtime = max(os.path.getmtime(f) for f in src_files)
    return cache_mtime >= src_mtime


def main() -> None:
    os.makedirs(RESAMPLE_CACHE_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SOURCE_DIR, "*.parquet")))
    if not files:
        raise RuntimeError(f"No OHLC files found in {SOURCE_DIR}")

    requested = os.getenv("IRS_CACHE_TIMEFRAMES")
    if requested:
        tfs = [t.strip() for t in requested.split(",") if t.strip()]
        timeframes = {k: v for k, v in TIMEFRAMES.items() if k in tfs}
    else:
        timeframes = TIMEFRAMES

    data_by_tf = {tf: [] for tf in timeframes}
    for f in files:
        pair = os.path.basename(f).replace("_ohlc.parquet", "")
        if pair == "XTIUSD":
            continue
        df = pd.read_parquet(f, columns=["timestamp", "close"])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").set_index("timestamp")
        for tf_label, rule in timeframes.items():
            cache_path = os.path.join(RESAMPLE_CACHE_DIR, f"prices_{tf_label}.parquet")
            if _is_cache_fresh(cache_path, files):
                continue
            resampled = df["close"].resample(rule).last().to_frame(pair)
            data_by_tf[tf_label].append(resampled)

    for tf_label in timeframes:
        cache_path = os.path.join(RESAMPLE_CACHE_DIR, f"prices_{tf_label}.parquet")
        if _is_cache_fresh(cache_path, files):
            print(f"[cache] {tf_label} up-to-date: {cache_path}")
            continue
        frames = data_by_tf[tf_label]
        if not frames:
            print(f"[cache] {tf_label} already fresh")
            continue
        full_df = pd.concat(frames, axis=1).sort_index()
        full_df.reset_index().to_parquet(cache_path, index=False)
        print(f"[cache] wrote {cache_path} ({len(full_df)} rows, {len(full_df.columns) - 1} pairs)")


if __name__ == "__main__":
    main()
