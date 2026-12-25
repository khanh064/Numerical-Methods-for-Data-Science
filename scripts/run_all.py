"""Chạy toàn bộ đồ án từ thư mục gốc: python scripts/run_all.py --config config.yaml."""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import metrics
from src.accumulators import disable_tf32, exact_sum_of_products, get_accumulator, ref_dot_fp64
from src.data_loader import generate_adversarial_pair, load_flat_slice, load_layer_pairs, load_state_dict
from src.fp32_accumulator_exp import CSV_COLUMNS, METHOD_SPEC, _write_csv, run_fp32_accumulator
from src.plotting import generate_all


def benchmark_case(cfg, name, w, x, timing, model_bytes):
    """So sánh các phương án trong cfg trên cùng cặp vector w, x của ca name."""
    ref = ref_dot_fp64(w, x)
    rows, details = [], []
    for method in cfg["methods"]:
        fn = get_accumulator(method)
        if method in METHOD_SPEC:
            dtype, mode, *_ = METHOD_SPEC[method]
        else:
            dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[method.split("_")[-1]]
            mode = "symmetric"
        estimate = fn(w, x)
        elapsed, _, _ = metrics.measure_time(fn, w, x, warmup=timing["warmup"],
                                             n_repeats=timing["n_repeats"])
        peak = metrics.measure_peak_memory(fn, w, x)
        ident = dict(phuong_an=method, bai_toan=name, kich_co=len(w))
        if dtype == torch.int8 and mode == "asymmetric":
            rounded = exact_sum_of_products(w, x, dtype, mode)
            split = dict(ref=ref, rounded_ref=rounded, estimate=estimate,
                         err_quant_mul=rounded-ref, err_accum=estimate-rounded,
                         err_total=estimate-ref, overflow_count=0, accum_overflow=0)
        else:
            split = metrics.split_dot_errors(estimate, w, x, dtype)
        details.append({**ident, **split})
        storage = f"model_bytes[{dtype}]={model_bytes[dtype]}"
        if dtype == torch.int8:
            storage += " (luu INT8 doi xung)"
        rows.append(dict(**ident, sai_so=metrics.rel_error(estimate, ref), thoi_gian_s=elapsed,
                         bo_nho_byte=peak, ghi_chu=f"{cfg['owners'][method]}; rel_error FP64; "
                         f"seed={cfg['seed']}; peak Python tracemalloc; {storage}"))
    return rows, details


def layer_intervals(cfg, state, layer):
    """Ước lượng khoảng tin cậy cho sai số tương đối trung bình của từng phương án."""
    unc = cfg["uncertainty"]
    samples = {method: [] for method in cfg["methods"]}
    for seed in unc["seeds"]:
        w, x = load_layer_pairs(state, layer, seed, cfg["experiment"]["row_idx"])
        ref = ref_dot_fp64(w, x)
        for method, errors in samples.items():
            errors.append(metrics.rel_error(get_accumulator(method)(w, x), ref))
    rows = []
    for method, errors in samples.items():
        mean, lo, hi = metrics.confidence_interval_t(errors, unc["confidence"])
        _, boot_lo, boot_hi = metrics.confidence_interval_bootstrap(
            errors, unc["confidence"], unc["n_bootstrap"], cfg["seed"])
        rows.append(dict(phuong_an=method, bai_toan=layer, kich_co=len(w),
                         so_seed=len(errors), trung_vi=np.median(errors), trung_binh=mean,
                         ci_t_duoi=lo, ci_t_tren=hi, ci_boot_duoi=boot_lo, ci_boot_tren=boot_hi))
    return rows


def summarize_slopes(rows, methods):
    """Tính độ dốc log–log của sai số và thời gian theo kích thước vector."""
    slopes = []
    for method in methods:
        for metric in ("sai_so", "thoi_gian_s"):
            points = [(r["kich_co"], r[metric]) for r in rows if r["phuong_an"] == method
                      and math.isfinite(r[metric]) and r[metric] > 0]
            slope = intercept = r2 = None
            if len({n for n, _ in points}) >= 2:
                slope, intercept, r2 = metrics.fit_log_log_slope(*zip(*points))
            slopes.append(dict(phuong_an=method, dai_luong=metric, so_diem=len(points),
                               do_doc=slope, he_so_chan=intercept, r_binh_phuong=r2))
    return slopes


def run_layer_experiments(cfg, state, model_bytes):
    """Đo một hàng trọng số trên mỗi lớp trong cfg["layers"]."""
    rows, details, intervals = [], [], []
    experiment = cfg["experiment"]
    for layer in cfg["layers"]:
        pair = load_layer_pairs(state, layer, cfg["seed"], experiment["row_idx"])
        main, split = benchmark_case(cfg, f"layer:{layer}", *pair, experiment, model_bytes)
        rows.extend(main)
        details.extend(split)
        intervals.extend(layer_intervals(cfg, state, layer))
    return rows, details, intervals


def run_large_scale(cfg, state, model_bytes):
    """Khảo sát ảnh hưởng của độ dài vector trên cùng một lớp trọng số."""
    large = cfg["large_scale"]
    rows, details = [], []
    for size in large["sizes"]:
        print(f"large_scale N={size}", flush=True)
        pair = load_flat_slice(state, large["layer_name"], size, cfg["seed"])
        main, split = benchmark_case(cfg, f"large:{large['layer_name']}", *pair, large, model_bytes)
        rows.extend(main)
        details.extend(split)
    return rows, details, summarize_slopes(rows, cfg["methods"])


def run_adversarial(cfg, model_bytes):
    """Đo hai trường hợp nuốt số khi cộng và tràn FP16 khi nhân."""
    rows, details = [], []
    adv = cfg["adversarial"]
    if adv["enabled"]:
        swamping = generate_adversarial_pair(adv["length"], adv["big_value"], adv["small_value"])
        overflow = np.full(adv["length"], adv["overflow_value"], dtype=np.float32)
        for name, pair in [("nuot_so", swamping), ("tran_fp16", (overflow, overflow))]:
            main, split = benchmark_case(cfg, f"adversarial:{name}", *pair, cfg["experiment"], model_bytes)
            rows.extend(main)
            details.extend(split)
    return rows, details


def write_outputs(cfg, rows, details, intervals, slopes, fp_details, fp_ci):
    """Ghi các bảng CSV rồi vẽ biểu đồ từ bảng chính vừa ghi."""
    paths = cfg["path"]
    result_dir = Path(paths["results_dir"])
    tables = [
        (result_dir / "tach_nguon_sai_so.csv", details),
        (result_dir / "khoang_tin_cay.csv", intervals),
        (result_dir / "tong_hop_do_doc.csv", slopes),
        (Path(cfg["fp32_accumulator"]["detail_csv"]), fp_details),
        (Path(cfg["fp32_accumulator"]["ci_csv"]), fp_ci),
    ]
    for path, records in tables:
        _write_csv(path, records, list(records[0]))
    output = Path(paths["output_csv"])
    _write_csv(output, rows, CSV_COLUMNS)
    generate_all(result_dir, csv_path=output)


def run_all(cfg):
    """Chạy toàn bộ thí nghiệm từ cấu hình cfg đã đọc từ YAML."""
    paths = cfg["path"]
    hash_path = Path(paths["hash_path"])
    if not hash_path.is_file():
        raise FileNotFoundError(hash_path)
    if not cfg["uncertainty"]["seeds"]:
        raise ValueError("uncertainty.seeds phai co it nhat mot seed")
    disable_tf32()
    state = load_state_dict(paths["model_path"], hash_path)
    model_bytes = {dtype: metrics.measure_model_bytes(state, dtype) for dtype in
                   (torch.float32, torch.float16, torch.bfloat16, torch.int8)}
    layer_rows, layer_details, intervals = run_layer_experiments(cfg, state, model_bytes)
    large_rows, large_details, slopes = run_large_scale(cfg, state, model_bytes)
    adv_rows, adv_details = run_adversarial(cfg, model_bytes)
    fp_rows, fp_details, fp_ci = run_fp32_accumulator(cfg, state)
    rows = layer_rows + large_rows + adv_rows + fp_rows
    write_outputs(cfg, rows, layer_details + large_details + adv_details,
                  intervals, slopes, fp_details, fp_ci)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    start = time.perf_counter()
    rows = run_all(cfg)
    print(f"Xong {len(rows)} dong trong {time.perf_counter()-start:.1f} s -> {cfg['path']['output_csv']}")


if __name__ == "__main__":
    main()
