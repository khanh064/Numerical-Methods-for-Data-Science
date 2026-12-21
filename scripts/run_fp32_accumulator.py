"""Chạy riêng phần FP32Accumulator (Tuấn): python scripts/run_fp32_accumulator.py --config config.yaml

Ghi các dòng của Tuấn vào results/ket_qua.csv (giữ nguyên dòng của người khác) và 2 bảng phụ.
scripts/run_all.py có thể gọi lại run_fp32_accumulator() + write_results() y như dưới.
"""
import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_state_dict  # noqa: E402
from src.fp32_accumulator_exp import run_fp32_accumulator, write_results  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    t0 = time.perf_counter()
    state = load_state_dict(cfg["path"]["model_path"], cfg["path"]["hash_path"])
    rows, details, cis = run_fp32_accumulator(cfg, state)
    write_results(cfg, rows, details, cis)
    print(f"Xong {len(rows)} dong ket qua trong {time.perf_counter() - t0:.1f} s -> {cfg['path']['output_csv']}")


if __name__ == "__main__":
    main()
