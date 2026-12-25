import math
import os
import tempfile
import time
from typing import Callable
import numpy as np
import torch
import scipy
import scipy.stats
import tracemalloc


def _quantize_int8(arr: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Lượng tử hoá đối xứng theo tensor: q = round(x / scale), scale = max|x| / 127."""
    values = arr.to(torch.float64)
    amax = values.abs().max().item() if values.numel() > 0 else 0.0
    scale = amax / 127.0 if amax > 0.0 else 1.0
    q = torch.clamp(torch.round(values / scale), -127, 127).to(torch.int8)
    return q, scale


def _rounded_products_fp64(
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    mul_dtype: torch.dtype,
) -> torch.Tensor:
    """Các tích w[i]·x[i] sau khi ép đầu vào và làm tròn tích ở `mul_dtype`, đưa về float64."""
    if mul_dtype == torch.int8:
        w64 = torch.as_tensor(w, dtype=torch.float64, device="cpu").reshape(-1)
        x64 = torch.as_tensor(x, dtype=torch.float64, device="cpu").reshape(-1)
        qw, scale_w = _quantize_int8(w64)
        qx, scale_x = _quantize_int8(x64)
        products = qw.to(torch.int32) * qx.to(torch.int32)
        return products.to(torch.float64) * (scale_w * scale_x)
    wt = torch.as_tensor(w, dtype=mul_dtype, device="cpu").reshape(-1)
    xt = torch.as_tensor(x, dtype=mul_dtype, device="cpu").reshape(-1)
    return (wt * xt).to(torch.float64)


def abs_error(estimate: float, ref: float) -> float:
    """Tính sai số tuyệt đối |estimate - ref|. Nếu estimate là inf/nan (tràn số) thì trả về inf."""
    estimate, ref = float(estimate), float(ref)
    if not math.isfinite(estimate):
        return float("inf")
    return abs(estimate - ref)


def rel_error(estimate: float, ref: float, eps: float = 1e-12) -> float:
    """Tính sai số tương đối |estimate - ref| / |ref| (tránh chia cho 0 khi ref ≈ 0).

    Mẫu số là max(|ref|, eps). Nếu estimate là inf/nan (tràn số FP16) thì trả về inf.
    """
    return abs_error(estimate, ref) / max(abs(float(ref)), eps)


def split_dot_errors(
    estimate: float,
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    mul_dtype: torch.dtype,
) -> dict[str, float]:
    """Tách tổng sai số thành sai số lượng tử hoá/nhân (kèm đếm tràn biên) và sai số cộng dồn.

    Dùng ba mốc tính của cùng một tích vô hướng:
      ref         : tích và cộng chính xác ở float64 (sự thật đối chứng).
      rounded_ref : ép w, x về `mul_dtype`, nhân ở `mul_dtype`, rồi cộng chính xác ở float64.
      estimate    : kết quả của phương án đang khảo sát (cộng ở độ chính xác thấp).

    Khoá trả về (đều là sai số có dấu, ước lượng trừ chuẩn):
      err_quant_mul  = rounded_ref - ref       (làm tròn đầu vào và phép nhân / lượng tử hoá)
      err_accum      = estimate - rounded_ref  (làm tròn khi cộng dồn)
      err_total      = estimate - ref          (= err_quant_mul + err_accum)
      overflow_count : số tích bị tràn (inf/nan) sau khi nhân ở `mul_dtype`
      accum_overflow : 1.0 nếu không tích nào tràn nhưng `estimate` không hữu hạn (tràn khi cộng dồn)

    Khi có tích bị tràn, rounded_ref không xác định nên err_quant_mul và err_accum là nan.
    """
    w64 = torch.as_tensor(w, dtype=torch.float64, device="cpu").reshape(-1)
    x64 = torch.as_tensor(x, dtype=torch.float64, device="cpu").reshape(-1)
    if w64.numel() != x64.numel():
        raise ValueError("split_dot_errors: w và x phải có cùng số phần tử")

    ref = math.fsum((w64 * x64).tolist())

    products = _rounded_products_fp64(w, x, mul_dtype)
    overflow_count = int((~torch.isfinite(products)).sum().item())
    estimate = float(estimate)

    if overflow_count > 0:
        rounded_ref = float("nan")
        err_quant_mul = float("nan")
        err_accum = float("nan")
    else:
        rounded_ref = math.fsum(products.tolist())
        err_quant_mul = rounded_ref - ref
        err_accum = estimate - rounded_ref

    accum_overflow = 1.0 if (overflow_count == 0 and not math.isfinite(estimate)) else 0.0

    return {
        "ref": ref,
        "rounded_ref": rounded_ref,
        "estimate": estimate,
        "err_quant_mul": err_quant_mul,
        "err_accum": err_accum,
        "err_total": estimate - ref,
        "overflow_count": float(overflow_count),
        "accum_overflow": accum_overflow,
    }


def measure_time(
    fn: Callable,
    *args,
    warmup: int = 1,
    n_repeats: int = 5,
    **kwargs,
) -> tuple[float, float, list[float]]:
    """Đo thời gian chạy bằng time.perf_counter sau warmup lần chạy nháp; trả về (mean, std, times)."""
    # (viết tạm để có cột thoi_gian_s)
    for _ in range(warmup):
        fn(*args, **kwargs)
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    arr = np.asarray(times, dtype=float)
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return float(arr.mean()), std, times


def measure_peak_memory(fn: Callable, *args, **kwargs) -> int:
    """Đo bộ nhớ đỉnh (byte) của một lần gọi `fn` bằng tracemalloc."""
    tracemalloc.start()
    try:
        fn(*args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return int(peak)


def measure_model_bytes(state_dict: dict, dtype: torch.dtype) -> int:
    """Lưu tạm `state_dict` ở `dtype` và trả về dung lượng tệp thực tế (byte).

    - `dtype` là kiểu số thực (float32, float16, bfloat16): ép mọi tensor số thực sang `dtype`.
    - `torch.int8`: tensor có từ 2 chiều trở lên (trọng số conv, fc) được lượng tử hoá đối xứng
      theo tensor và lưu kèm hệ số tỉ lệ float32; tensor còn lại (BatchNorm, bias) giữ float32.
    - Tensor không phải số thực (ví dụ num_batches_tracked) được giữ nguyên.
    """
    if dtype != torch.int8 and not dtype.is_floating_point:
        raise ValueError(f"measure_model_bytes: kiểu lưu trữ không hỗ trợ: {dtype}")

    to_save = {}
    for name, tensor in state_dict.items():
        if not torch.is_floating_point(tensor):
            to_save[name] = tensor.detach().clone()
        elif dtype == torch.int8:
            if tensor.ndim >= 2:
                q, scale = _quantize_int8(tensor.detach())
                to_save[name] = q
                to_save[name + ".scale"] = torch.tensor(scale, dtype=torch.float32)
            else:
                to_save[name] = tensor.detach().to(torch.float32)
        else:
            to_save[name] = tensor.detach().to(dtype)

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = os.path.join(tmp_dir, "state_dict.pt")
        torch.save(to_save, path)
        return int(os.path.getsize(path))


def fit_log_log_slope(
    sizes: list[int] | np.ndarray,
    values: list[float] | np.ndarray,
) -> tuple[float, float, float]:
    """Hồi quy tuyến tính log(values) theo log(sizes); trả về (slope, intercept, r_squared)."""
    log_x = np.log(np.asarray(sizes, dtype=float))
    log_y = np.log(np.asarray(values, dtype=float))
    slope, intercept = np.polyfit(log_x, log_y, 1)
    line = slope * log_x + intercept

    ss_res = np.sum((log_y - line) ** 2)
    ss_tot = np.sum((log_y - log_y.mean()) ** 2)
    r_sqr = 1 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return float(slope), float(intercept), float(r_sqr)

def confidence_interval_t(
    samples: list[float] | np.ndarray,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Tính khoảng tin cậy theo phân phối t-Student; trả về (mean, lower, upper)."""
    n = len(samples)
    x = np.asarray(samples)
    mean = x.mean()
    if n < 2:
        return float(mean), float(mean), float(mean)
    
    std = np.sqrt(np.sum((x - mean) ** 2) / (n - 1))
    t_crit = scipy.stats.t.ppf(((1 + confidence) / 2), df = n - 1)

    lower = float(mean - t_crit * std / np.sqrt(n))
    upper = float(mean + t_crit * std / np.sqrt(n))
    return float(mean), float(lower), float(upper)


def confidence_interval_bootstrap(
    samples: list[float] | np.ndarray,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 61,
) -> tuple[float, float, float]:
    """Tính khoảng tin cậy bằng bootstrap theo `seed`; trả về (mean, lower, upper)."""
    x = np.asarray(samples, dtype=float)
    n = len(x)
    mean = x.mean()
    if n < 2:
        return float(mean), float(mean), float(mean)

    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(x, size=len(x), replace=True)
        means.append(sample.mean())
    alpha = 1.0 - confidence
    lower = np.percentile(means, 100 * alpha / 2)
    upper = np.percentile(means, 100 * (1 - alpha / 2))
    return float(mean), float(lower), float(upper)
    


if __name__ == "__main__":
    ...
