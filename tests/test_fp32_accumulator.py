"""Kiểm thử phần FP32Accumulator (twns)."""
import numpy as np
import pytest
import torch

from src.accumulators import (
    exact_sum_of_products,
    mixed_dot,
    quantize_asymmetric_int8,
    quantize_symmetric_int8,
    ref_dot_fp64,
)
from src.metrics import (
    abs_error,
    confidence_interval_bootstrap,
    confidence_interval_t,
    measure_model_bytes,
    rel_error,
    split_dot_errors,
)

U_FP32 = 2.0 ** -24  # đơn vị làm tròn FP32


# ---------- 1. Ví dụ tính tay ----------

def test_tinh_tay_dot_123_456():
    w = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    x = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    # 1*4 + 2*5 + 3*6 = 32, các số nguyên nhỏ nên FP16/BF16/FP32 đều đúng tuyệt đối
    assert ref_dot_fp64(w, x) == 32.0
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        assert mixed_dot(w, x, dt, torch.float32) == 32.0


def test_tinh_tay_int8_dot_123_456():
    w = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    x = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    # scale_w = 3/127, q_w = round([42.33, 84.67, 127]) = [42, 85, 127]
    # scale_x = 6/127, q_x = round([84.67, 105.83, 127]) = [85, 106, 127]
    # q_w . q_x = 3570 + 9010 + 16129 = 28709 ; kết quả = 28709 * 18 / 16129
    expected = 28709 * 18 / 16129  # = 32.03931...
    assert mixed_dot(w, x, torch.int8) == pytest.approx(expected, rel=1e-6)
    assert exact_sum_of_products(w, x, torch.int8) == pytest.approx(expected, rel=1e-12)


def test_tinh_tay_quantize_symmetric():
    q, scale = quantize_symmetric_int8(np.array([-1.0, 0.5, 0.25, 1.0]))
    # scale = 1/127 ; 0.5*127 = 63.5 -> 64 (làm tròn về số chẵn) ; 0.25*127 = 31.75 -> 32
    assert scale == pytest.approx(1 / 127)
    assert q.dtype == torch.int8
    assert q.tolist() == [-127, 64, 32, 127]


def test_tinh_tay_quantize_asymmetric():
    q, scale, zp = quantize_asymmetric_int8(np.array([0.0, 1.0, 2.55]))
    # lo = 0, hi = 2.55 -> scale = 0.01 ; zero_point = -128 ; q = [-128, -28, 127]
    assert scale == pytest.approx(0.01)
    assert zp == -128
    assert q.tolist() == [-128, -28, 127]


def test_tinh_tay_fp16_lam_tron_tich():
    # FP16 có 10 bit định trị: 0.1 được lưu thành 1638/16384 = 0.0999755859375
    w = np.array([0.1], dtype=np.float32)
    x = np.array([1.0], dtype=np.float32)
    assert exact_sum_of_products(w, x, torch.float16) == 0.0999755859375


def test_fp32_accumulator_khong_nuot_so():
    # 4096 số 1.0: cộng trên thanh ghi FP32 ra đúng 4096 (cộng thuần FP16 sẽ kẹt ở 2048)
    ones = np.ones(4096, dtype=np.float32)
    assert mixed_dot(ones, ones, torch.float16) == 4096.0
    assert mixed_dot(ones, ones, torch.bfloat16) == 4096.0


def test_fp16_tran_so_la_sai_so_cat_bien():
    # 300 * 300 = 90000 > 65504 (số FP16 lớn nhất) -> inf ; BF16 có dải mũ như FP32 nên không tràn
    w = np.array([300.0], dtype=np.float32)
    assert np.isinf(mixed_dot(w, w, torch.float16))
    assert np.isfinite(mixed_dot(w, w, torch.bfloat16))


# ---------- 2. Tính chất luôn đúng ----------

def test_naive_fp32_dung_tung_bit_voi_vong_lap_tuan_tu():
    rng = np.random.default_rng(0)
    w = rng.standard_normal(1000).astype(np.float32)
    x = rng.standard_normal(1000).astype(np.float32)
    s = np.float32(0.0)
    for wi, xi in zip(w, x):
        s = np.float32(s + np.float32(wi * xi))
    assert mixed_dot(w, x, torch.float32, torch.float32) == float(s)


@pytest.mark.parametrize("n", [64, 256, 1024, 4096, 16384])
def test_sai_so_tich_luy_fp32_nam_trong_can_higham(n):
    # |sai số tích luỹ| <= gamma_{N-1} * sum|p_i|, gamma_k = k*u/(1-k*u), u = 2^-24
    rng = np.random.default_rng(n)
    w = rng.standard_normal(n).astype(np.float32)
    x = rng.standard_normal(n).astype(np.float32)
    for dt in (torch.float16, torch.bfloat16):
        p = (torch.as_tensor(w).to(dt) * torch.as_tensor(x).to(dt)).double().numpy()
        k = n - 1
        bound = k * U_FP32 / (1 - k * U_FP32) * np.abs(p).sum()
        acc_err = abs(mixed_dot(w, x, dt) - exact_sum_of_products(w, x, dt))
        assert acc_err <= bound


def test_int8_tich_luy_chinh_xac_khi_tong_rieng_nho():
    # tích số nguyên |q_w q_x| <= 16129, tổng riêng < 2^24 thì cộng FP32 không làm tròn
    rng = np.random.default_rng(1)
    w = rng.standard_normal(4096).astype(np.float32)
    x = rng.standard_normal(4096).astype(np.float32)
    assert mixed_dot(w, x, torch.int8) == pytest.approx(exact_sum_of_products(w, x, torch.int8), rel=1e-15)


def test_quantize_sai_so_toi_da_nua_buoc():
    rng = np.random.default_rng(2)
    a = rng.standard_normal(10000)
    q, scale = quantize_symmetric_int8(a)
    assert int(q.abs().max()) <= 127
    assert np.max(np.abs(a - q.double().numpy() * scale)) <= scale / 2 + 1e-12
    qa, sa, zp = quantize_asymmetric_int8(a)
    assert np.max(np.abs(a - (qa.double().numpy() - zp) * sa)) <= sa / 2 + 1e-12


def test_ref_fp64_kiem_cheo_va_doi_xung():
    rng = np.random.default_rng(3)
    w = rng.standard_normal(16384).astype(np.float32)
    x = rng.standard_normal(16384).astype(np.float32)
    r = ref_dot_fp64(w, x)
    assert r == ref_dot_fp64(x, w)
    assert r == pytest.approx(float(np.dot(w.astype(np.float64), x.astype(np.float64))), rel=1e-12)
    # FP32 đối chứng sai khác FP64 không quá cận gamma_N * sum|w_i x_i|
    bound = 16384 * U_FP32 / (1 - 16384 * U_FP32) * np.abs(w.astype(np.float64) * x).sum()
    assert abs(mixed_dot(w, x, torch.float32, torch.float32) - r) <= bound


def test_rel_abs_error_tinh_tay():
    assert abs_error(10.5, 10.0) == 0.5
    assert rel_error(10.5, 10.0) == pytest.approx(0.05)
    assert rel_error(1e-13, 0.0) == pytest.approx(0.1)  # ref = 0: chia cho eps = 1e-12
    assert rel_error(float("inf"), 1.0) == float("inf")


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.int8])
def test_tach_sai_so_cong_lai_bang_sai_so_tong(dt):
    rng = np.random.default_rng(5)
    w = rng.standard_normal(1024).astype(np.float32)
    x = rng.standard_normal(1024).astype(np.float32)
    parts = split_dot_errors(mixed_dot(w, x, dt), w, x, dt)
    assert parts["err_quant_mul"] + parts["err_accum"] == pytest.approx(
        parts["err_total"], rel=1e-9, abs=1e-15)
    assert parts["overflow_count"] == 0
    assert parts["accum_overflow"] == 0.0
    # FP32 accumulator: sai số cộng dồn nhỏ hơn sai số lượng tử hoá rất nhiều
    assert abs(parts["err_accum"]) < abs(parts["err_quant_mul"])


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32, torch.int8])
def test_kiem_cheo_split_dot_errors_cua_nhom_voi_exact_sum_of_products(dt):
    # Hai đoạn code viết độc lập (metrics.split_dot_errors của nhóm, exact_sum_of_products của Tuấn)
    # phải cho cùng "tổng chính xác của các tích đã làm tròn".
    rng = np.random.default_rng(9)
    w = rng.standard_normal(2048).astype(np.float32) * 0.05
    x = rng.standard_normal(2048).astype(np.float32)
    parts = split_dot_errors(0.0, w, x, dt)
    assert parts["rounded_ref"] == pytest.approx(exact_sum_of_products(w, x, dt), rel=1e-12, abs=1e-15)


def test_dem_tran_bien_fp16():
    w = np.array([300.0, 1.0, 70000.0], dtype=np.float32)
    x = np.array([300.0, 1.0, 1.0], dtype=np.float32)
    # 300*300 = 90000 > 65504 tràn ; 70000 tràn ngay khi ép về FP16 -> 2 tích inf
    fp16 = split_dot_errors(0.0, w, x, torch.float16)
    assert fp16["overflow_count"] == 2
    assert np.isnan(fp16["err_quant_mul"]) and np.isnan(fp16["err_accum"])
    assert split_dot_errors(0.0, w, x, torch.bfloat16)["overflow_count"] == 0


def test_measure_model_bytes_int8_nho_hon_fp32():
    sd = {"fc.weight": torch.randn(64, 64), "fc.bias": torch.randn(64)}
    assert measure_model_bytes(sd, torch.int8) < measure_model_bytes(sd, torch.float32)


def test_tinh_tay_int8_bat_doi_xung_dot():
    # w = [0, 1, 2]: lo = 0, hi = 2, scale = 2/255, zp = -128, q = [-128, round(127.5)-128 = 0, 127]
    #   -> w_hat = (q - zp) * scale = [0, 128*2/255, 2]
    # x = [1, 1, 1]: scale = 1/255, zp = -128, q = 127 -> x_hat = 1 (chính xác)
    w = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    x = np.ones(3, dtype=np.float32)
    expected = (0 + 128 + 255) * (2 / 255) * (1 / 255) * 255
    assert mixed_dot(w, x, torch.int8, int8_mode="asymmetric") == pytest.approx(expected, rel=1e-12)
    assert exact_sum_of_products(w, x, torch.int8, int8_mode="asymmetric") == pytest.approx(expected, rel=1e-12)


def test_int8_bat_doi_xung_tich_luy_fp32_chinh_xac_khi_tong_nho():
    # |(q_w - z_w)(q_x - z_x)| <= 65025; với N = 256 tổng < 2^24 nên cộng FP32 không sai bit nào
    rng = np.random.default_rng(2)
    w = rng.standard_normal(256).astype(np.float32)
    x = np.maximum(rng.standard_normal(256), 0).astype(np.float32)
    assert mixed_dot(w, x, torch.int8, int8_mode="asymmetric") == pytest.approx(
        exact_sum_of_products(w, x, torch.int8, int8_mode="asymmetric"), rel=1e-15)


def test_thi_nghiem_fp32acc_chay_lai_giong_het():
    # Chạy rút gọn trên state_dict giả (không cần tệp mô hình): 2 lần phải ra cùng mọi cột trừ thời gian.
    from src.fp32_accumulator_exp import CSV_COLUMNS, run_fp32_accumulator

    state = {"lop": torch.as_tensor(np.random.default_rng(0).standard_normal((8, 64)), dtype=torch.float32)}
    cfg = {
        "seed": 61,
        "experiment": {"warmup": 0, "n_repeats": 1},
        "uncertainty": {"seeds": [1, 2, 3], "confidence": 0.95, "n_bootstrap": 50},
        "adversarial": {"length": 64, "big_value": 2048.0, "small_value": 0.4, "overflow_value": 300.0},
        "fp32_accumulator": {"layer_name": "lop", "sizes": [64, 256],
                             "methods": ["naive_fp32", "mixed_fp16_fp32", "mixed_int8asym_fp32"],
                             "outlier_factor": 100.0, "int8_big_sum_length": 64},
    }
    a, _, _ = run_fp32_accumulator(cfg, state)
    b, _, _ = run_fp32_accumulator(cfg, state)
    assert list(a[0].keys()) == CSV_COLUMNS
    drop = lambda rows: [{k: v for k, v in r.items() if k != "thoi_gian_s"} for r in rows]
    assert drop(a) == drop(b)


# ---------- 3. Khoảng tin cậy (kiểm hàm trong metrics.py) ----------

def test_ci_t_student_tinh_tay():
    # [1,2,3,4,5]: mean = 3, s = sqrt(2.5), t_{0.975,4} = 2.776445 -> nửa độ rộng = 1.96324
    mean, lo, hi = confidence_interval_t([1, 2, 3, 4, 5])
    assert mean == 3.0
    assert (hi - lo) / 2 == pytest.approx(2.776445 * np.sqrt(2.5) / np.sqrt(5), rel=1e-5)


def test_ci_bootstrap_cung_seed_cung_ket_qua_va_chua_uoc_luong():
    vals = np.random.default_rng(4).standard_normal(10)
    a = confidence_interval_bootstrap(vals, seed=61)
    b = confidence_interval_bootstrap(vals, seed=61)
    assert a == b
    assert a[1] <= a[0] <= a[2]
