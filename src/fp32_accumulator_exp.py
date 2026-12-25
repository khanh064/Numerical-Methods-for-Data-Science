"""Thí nghiệm phần FP32Accumulator (+ đối chứng FP32 toàn phần) — twns.

Gồm 4 việc, đều dùng lại hàm sẵn có trong `src/`:
  1. Hệ quy chiếu: FP32 IEEE-754 (TF32 tắt) và kiểm chứng chéo FP64.
  2. Tách sai số: tổng = lượng tử hoá đầu vào (+ làm tròn tích) + tích luỹ (cộng dồn),
     cho FP16, BF16, INT8 đối xứng, INT8 bất đối xứng, với N trong config.
  3. Khoảng tin cậy đa hạt giống (confidence_interval_t, confidence_interval_bootstrap).
  4. Thí nghiệm nghịch cho FP32 accumulator.
Kết quả là các dòng 7 cột của results/ket_qua.csv, cộng hai bảng phụ (chi tiết từng seed, khoảng tin cậy).
Mọi thứ tất định theo seed, trừ cột thoi_gian_s.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import torch

from src.accumulators import (
    disable_tf32,
    exact_sum_of_products,
    get_accumulator,
    quantize_asymmetric_int8,
    ref_dot_fp64,
)
from src.data_loader import generate_adversarial_pair, load_flat_slice
from src.metrics import (
    confidence_interval_bootstrap,
    confidence_interval_t,
    measure_time,
    rel_error,
    split_dot_errors,
)

CSV_COLUMNS = ["phuong_an", "bai_toan", "kich_co", "sai_so", "thoi_gian_s", "bo_nho_byte", "ghi_chu"]
OWNER = "Nguyen Hoang Anh Tuan"

# phương án -> (kiểu nhân, chế độ INT8, số byte lưu mỗi phần tử, số byte phụ cho scale/zero-point của 1 vector)
METHOD_SPEC = {
    "naive_fp32": (torch.float32, "symmetric", 4, 0),
    "mixed_fp16_fp32": (torch.float16, "symmetric", 2, 0),
    "mixed_bf16_fp32": (torch.bfloat16, "symmetric", 2, 0),
    "mixed_int8_fp32": (torch.int8, "symmetric", 1, 4),        # scale float32
    "mixed_int8asym_fp32": (torch.int8, "asymmetric", 1, 5),   # scale float32 + zero-point int8
}


def _fmt(v: float) -> str:
    """Định dạng số cố định để hai lần chạy cho cùng chuỗi ký tự."""
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf"
    return f"{v:.6e}"


def outlier_ratio(a: np.ndarray) -> float:
    """Tỉ số ngoại lai r = max|a| / std(a): r càng lớn thì bước lượng tử INT8 (theo max) càng thô."""
    a = np.asarray(a, dtype=np.float64)
    std = a.std()
    return float(np.abs(a).max() / std) if std > 0 else float("inf")


def operand_bytes(method: str, n: int) -> int:
    """Số byte để lưu hai vector w, x (mỗi vector n phần tử) ở định dạng của phương án."""
    _, _, per_elem, extra = METHOD_SPEC[method]
    return 2 * (n * per_elem + extra)


def _asym_clip_count(a: np.ndarray) -> int:
    """Số phần tử bị cắt biên khi lượng tử INT8 bất đối xứng (lệch hơn nửa bước sau clamp)."""
    q, scale, zp = quantize_asymmetric_int8(a)
    a64 = torch.as_tensor(np.asarray(a, dtype=np.float64))
    err = (a64 - (q.double() - zp) * scale).abs()
    return int((err > scale / 2 * (1 + 1e-9)).sum())


def decompose(method: str, w: np.ndarray, x: np.ndarray) -> dict:
    """Chạy phương án trên (w, x) và tách sai số so với chuẩn FP64.

    ref   = ref_dot_fp64(w, x)                          sự thật đối chứng
    exact = exact_sum_of_products(w, x, kiểu nhân)      cùng phép nhân, cộng gần như đúng (fsum)
    est   = get_accumulator(method)(w, x)               kết quả của phương án
    sai số lượng tử = |exact - ref| / |ref|,  sai số tích luỹ = |est - exact| / |ref|.
    FP16/BF16/FP32/INT8 đối xứng đi qua `split_dot_errors` của nhóm; INT8 bất đối xứng tính
    theo đúng công thức đó với `exact_sum_of_products(..., int8_mode="asymmetric")`.
    """
    mul_dtype, int8_mode, _, _ = METHOD_SPEC[method]
    est = float(get_accumulator(method)(w, x))
    if int8_mode == "symmetric":
        parts = split_dot_errors(est, w, x, mul_dtype)
        ref, exact = parts["ref"], parts["rounded_ref"]
        n_clip = int(parts["overflow_count"])
    else:
        ref = ref_dot_fp64(w, x)
        exact = exact_sum_of_products(w, x, mul_dtype, int8_mode=int8_mode)
        n_clip = _asym_clip_count(w) + _asym_clip_count(x)
    denom = abs(ref)
    tot = rel_error(est, ref)
    if math.isfinite(exact) and math.isfinite(est):
        quant = abs(exact - ref) / max(denom, 1e-12)
        accum = abs(est - exact) / max(denom, 1e-12)
    else:
        quant = accum = float("nan")
    return {"ref": ref, "exact": exact, "est": est, "rel_total": tot,
            "rel_quant": quant, "rel_accum": accum, "n_clip": n_clip}


def _ci_note(values: list[float], unc: dict, seed: int) -> tuple[str, dict]:
    vals = [v for v in values if math.isfinite(v)]
    if len(vals) < 2:
        return "CI: khong du so lieu huu han", {}
    m, lo_t, hi_t = confidence_interval_t(vals, confidence=unc["confidence"])
    _, lo_b, hi_b = confidence_interval_bootstrap(
        vals, confidence=unc["confidence"], n_bootstrap=unc["n_bootstrap"], seed=seed)
    note = (f"TB={_fmt(m)}; CI{int(unc['confidence'] * 100)}_t=[{_fmt(lo_t)}..{_fmt(hi_t)}]; "
            f"CI_boot=[{_fmt(lo_b)}..{_fmt(hi_b)}]")
    return note, {"trung_binh": m, "ci_t_duoi": lo_t, "ci_t_tren": hi_t,
                  "ci_boot_duoi": lo_b, "ci_boot_tren": hi_b}


def run_fp32_accumulator(cfg: dict, state: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Chạy toàn bộ phần của Tuấn; trả về (dòng ket_qua.csv, dòng chi tiết từng seed, dòng khoảng tin cậy)."""
    disable_tf32()
    torch.manual_seed(cfg["seed"])
    fc = cfg["fp32_accumulator"]
    unc = cfg["uncertainty"]
    seeds = list(unc["seeds"])
    layer = fc["layer_name"]
    sizes = list(fc["sizes"])
    methods = list(fc["methods"])
    warmup, n_rep = cfg["experiment"]["warmup"], cfg["experiment"]["n_repeats"]
    n_row = state[layer].reshape(state[layer].shape[0], -1).shape[1]

    rows, details, cis = [], [], []

    def add_row(method, bai_toan, n, err, t, mem, note):
        rows.append({"phuong_an": method, "bai_toan": bai_toan, "kich_co": int(n),
                     "sai_so": _fmt(err), "thoi_gian_s": _fmt(t), "bo_nho_byte": int(mem),
                     "ghi_chu": f"{OWNER}; {note}"})

    data_note = (f"w = {{N}} trong so dau cua {layer} (load_flat_slice); x ~ N(0,1) theo seed")

    # ---------- 1 + 2 + 3. Dữ liệu thường (x ~ N(0,1)) và dữ liệu một phía (x = ReLU) ----------
    for bai_toan, transform in (("dot_tong", None), ("dot_x_relu", "relu")):
        for n in sizes:
            pairs = []
            for sd in seeds:
                w, x = load_flat_slice(state, layer, n, seed=sd)
                if transform == "relu":
                    x = np.maximum(x, 0.0).astype(np.float32)
                pairs.append((sd, w, x))
            span = "" if n <= n_row else (
                f"; N>{n_row} (1 hang loc) nen w noi nhieu hang loc lien tiep: micro-benchmark, de xuat chua chot")
            r_w = outlier_ratio(pairs[0][1])
            r_x = float(np.median([outlier_ratio(p[2]) for p in pairs]))

            for method in methods:
                res = [decompose(method, w, x) for _, w, x in pairs]
                for (sd, _, _), d in zip(pairs, res):
                    details.append({"phuong_an": method, "bai_toan": bai_toan, "kich_co": n, "seed": sd,
                                    **{k: _fmt(v) for k, v in d.items()}})
                tot = [d["rel_total"] for d in res]
                qua = [d["rel_quant"] for d in res]
                acc = [d["rel_accum"] for d in res]
                w0, x0 = pairs[0][1], pairs[0][2]
                t_mean, _, _ = measure_time(get_accumulator(method), w0, x0, warmup=warmup, n_repeats=n_rep)
                mem = operand_bytes(method, n)
                ci_note, ci_vals = _ci_note(tot, unc, cfg["seed"])
                share = np.median([a / (a + q) if (a + q) > 0 else 0.0 for a, q in zip(acc, qua)])
                note = (f"trung vi {len(seeds)} seed sai so tuong doi |s^-s|/|s| so voi FP64; {ci_note}; "
                        f"ty_le_tich_luy={_fmt(share)}; cat_bien={sum(d['n_clip'] for d in res)}; "
                        f"r_w={r_w:.2f}; r_x={r_x:.2f}; {data_note}{span}")
                add_row(method, bai_toan, n, float(np.median(tot)), t_mean, mem, note)
                cis.append({"phuong_an": method, "bai_toan": bai_toan, "kich_co": n, "dai_luong": "rel_total",
                            "trung_vi": _fmt(np.median(tot)), **{k: _fmt(v) for k, v in ci_vals.items()}})
                if bai_toan == "dot_tong":
                    for name, vals in (("dot_luong_tu", qua), ("dot_tich_luy", acc)):
                        ci_note, ci_vals = _ci_note(vals, unc, cfg["seed"])
                        what = ("|exact-ref|/|ref|: ep kieu dau vao + lam tron tich"
                                if name == "dot_luong_tu" else "|est-exact|/|ref|: lam tron khi cong don FP32")
                        add_row(method, name, n, float(np.median(vals)), t_mean, mem,
                                f"trung vi {len(seeds)} seed {what}; {ci_note}")
                        cis.append({"phuong_an": method, "bai_toan": name, "kich_co": n, "dai_luong": name,
                                    "trung_vi": _fmt(np.median(vals)),
                                    **{k: _fmt(v) for k, v in ci_vals.items()}})

    # ---------- 1b. Kiểm chứng chéo hệ quy chiếu ----------
    for n in sizes:
        e64, e32 = [], []
        for sd in seeds:
            w, x = load_flat_slice(state, layer, n, seed=sd)
            ref = ref_dot_fp64(w, x)
            w64, x64 = torch.from_numpy(w.astype(np.float64)), torch.from_numpy(x.astype(np.float64))
            e64.append(rel_error(float(torch.dot(w64, x64)), ref))
            e32.append(rel_error(float(torch.matmul(torch.from_numpy(w), torch.from_numpy(x))), ref))
        w, x = load_flat_slice(state, layer, n, seed=seeds[0])
        w64, x64 = torch.from_numpy(w.astype(np.float64)), torch.from_numpy(x.astype(np.float64))
        t64, _, _ = measure_time(torch.dot, w64, x64, warmup=warmup, n_repeats=n_rep)
        tw, tx = torch.from_numpy(w), torch.from_numpy(x)
        t32, _, _ = measure_time(torch.matmul, tw, tx, warmup=warmup, n_repeats=n_rep)
        add_row("kiem_cheo_fp64", "he_quy_chieu", n, max(e64), t64, 16 * n,
                f"max {len(seeds)} seed |torch.dot(FP64) - fsum(FP64)|/|fsum|: hai cach tinh FP64 khop nhau")
        add_row("fp32_toan_phan_tf32_off", "he_quy_chieu", n, float(np.median(e32)), t32, 8 * n,
                f"trung vi {len(seeds)} seed torch.matmul FP32 (TF32=False; BLAS) so voi FP64")

    # ---------- 4. Thí nghiệm nghịch ----------
    adv = cfg["adversarial"]
    if not adv.get("enabled", True):
        return rows, details, cis
    L = int(adv["length"])
    scen = []
    w, x = generate_adversarial_pair(L, adv["big_value"], adv["small_value"])
    scen.append(("nghich_nuot_so", w, x,
                 f"w=[{adv['big_value']},{adv['small_value']},{adv['small_value']},-{adv['big_value']}] lap; x=1"))
    ov = float(adv["overflow_value"])
    scen.append(("nghich_tran_fp16", np.full(L, ov, np.float32), np.full(L, ov, np.float32),
                 f"w=x={ov}: tich {ov * ov:.0f} > 65504 (tran FP16 o phep nhan)"))
    w, x = load_flat_slice(state, layer, L, seed=seeds[0])
    w = w.copy()
    w[0] = float(fc["outlier_factor"]) * float(np.abs(w).max())
    scen.append(("nghich_int8_ngoai_lai", w, x,
                 f"w that, w[0] = {fc['outlier_factor']} x max|w| (r_w={outlier_ratio(w):.1f})"))
    big_n = int(fc["int8_big_sum_length"])
    scen.append(("nghich_int8_tong_vuot_2^24", np.ones(big_n, np.float32), np.ones(big_n, np.float32),
                 f"w=x=1, N={big_n}: tong nguyen INT8 vuot 2^24 nen FP32 het chinh xac"))

    for bai_toan, w, x, desc in scen:
        for method in methods:
            d = decompose(method, w, x)
            t_mean, _, _ = measure_time(get_accumulator(method), w, x, warmup=warmup, n_repeats=n_rep)
            details.append({"phuong_an": method, "bai_toan": bai_toan, "kich_co": len(w), "seed": -1,
                            **{k: _fmt(v) for k, v in d.items()}})
            add_row(method, bai_toan, len(w), d["rel_total"], t_mean, operand_bytes(method, len(w)),
                    f"{desc}; ref={_fmt(d['ref'])}; est={_fmt(d['est'])}; luong_tu={_fmt(d['rel_quant'])}; "
                    f"tich_luy={_fmt(d['rel_accum'])}; cat_bien={d['n_clip']}")

    return rows, details, cis


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=columns)
        wr.writeheader()
        wr.writerows(rows)


def write_results(cfg: dict, rows: list[dict], details: list[dict], cis: list[dict]) -> None:
    """Ghi kết quả. Ở results/ket_qua.csv chỉ thay các dòng của phương án Tuấn, giữ nguyên dòng người khác."""
    fc = cfg["fp32_accumulator"]
    out = Path(cfg["path"]["output_csv"])
    mine = {r["phuong_an"] for r in rows}
    keep = []
    if out.exists():
        with open(out, newline="", encoding="utf-8") as f:
            keep = [r for r in csv.DictReader(f) if r.get("phuong_an") not in mine]
    _write_csv(out, keep + rows, CSV_COLUMNS)
    _write_csv(Path(fc["detail_csv"]), details, list(details[0].keys()))
    _write_csv(Path(fc["ci_csv"]), cis, ["phuong_an", "bai_toan", "kich_co", "dai_luong", "trung_vi",
                                         "trung_binh", "ci_t_duoi", "ci_t_tren", "ci_boot_duoi", "ci_boot_tren"])
