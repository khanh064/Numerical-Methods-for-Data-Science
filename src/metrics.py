from typing import Callable
import numpy as np
import torch
import scipy
import scipy.stats

from src.accumulators import exact_sum_of_products, quantize_symmetric_int8, ref_dot_fp64


#twns
# Viết: abs_error, rel_error, split_dot_errors
def abs_error(estimate: float, ref: float) -> float:
    """Tính sai số tuyệt đối |estimate - ref|."""
    return abs(float(estimate) - float(ref))


def rel_error(estimate: float, ref: float, eps: float = 1e-12) -> float:
    """Tính sai số tương đối |estimate - ref| / |ref| (tránh chia cho 0 khi ref ≈ 0).

    Mẫu số là max(|ref|, eps). Nếu estimate là inf/nan (tràn số FP16) thì trả về inf.
    """
    estimate, ref = float(estimate), float(ref)
    if not np.isfinite(estimate):
        return float("inf")
    return abs(estimate - ref) / max(abs(ref), eps)

def split_dot_errors(
    estimate: float,
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    mul_dtype: torch.dtype,
) -> dict[str, float]:
    """Tách tổng sai số thành sai số lượng tử hoá/nhân (kèm đếm tràn biên) và sai số cộng dồn.

    - ref   = ref_dot_fp64(w, x)                      (sự thật đối chứng)
    - exact = exact_sum_of_products(w, x, mul_dtype)  (cùng phép nhân, cộng gần như đúng)
    Đẳng thức:  estimate - ref = (exact - ref) + (estimate - exact)
                  sai số tổng  = lượng tử hoá + nhân + sai số cộng dồn
    Các sai số trả về là sai số CÓ DẤU, chia cho max(|ref|, 1e-12), nên cộng lại đúng bằng tổng.
    `so_tran_bien`: số phần tử bị cắt biên — với FP16/BF16 là số w_i, x_i hoặc tích w_i*x_i
    thành inf/nan sau khi ép kiểu; với INT8 đối xứng là số phần tử chạm biên ±127 mà vẫn
    lệch hơn nửa bước (luôn 0 vì scale lấy theo max|a|).
    """
    ref = ref_dot_fp64(w, x)
    exact = exact_sum_of_products(w, x, mul_dtype)
    denom = max(abs(ref), 1e-12)
    wt = torch.as_tensor(w).detach().to(torch.float32).reshape(-1)
    xt = torch.as_tensor(x).detach().to(torch.float32).reshape(-1)

    if mul_dtype == torch.int8:
        n_clip = 0
        for arr in (wt, xt):
            q, scale = quantize_symmetric_int8(arr)
            err = (arr.double() - q.double() * scale).abs()
            n_clip += int(((q.abs() == 127) & (err > scale / 2 + 1e-12)).sum())
    else:
        wl, xl = wt.to(mul_dtype), xt.to(mul_dtype)
        bad = ~torch.isfinite(wl) | ~torch.isfinite(xl) | ~torch.isfinite(wl * xl)
        n_clip = int(bad.sum())

    estimate = float(estimate)
    return {
        "ref": ref,
        "sai_so_tong": (estimate - ref) / denom,
        "sai_so_luong_tu_hoa_nhan": (exact - ref) / denom,
        "sai_so_cong_don": (estimate - exact) / denom,
        "so_tran_bien": n_clip,
    }


def measure_time(
    fn: Callable,
    *args,
    warmup: int = 1,
    n_repeats: int = 5,
    **kwargs,
) -> tuple[float, float, list[float]]:
    """Đo thời gian chạy bằng time.perf_counter sau warmup lần chạy nháp; trả về (mean, std, times)."""
    pass


def measure_peak_memory(fn: Callable, *args, **kwargs) -> int:
    """Đo bộ nhớ đỉnh (byte) của một lần gọi `fn` bằng tracemalloc."""
    pass


def measure_model_bytes(state_dict: dict, dtype: torch.dtype) -> int:
    """Lưu tạm `state_dict` ở `dtype` và trả về dung lượng tệp thực tế (byte)."""
    pass


def fit_log_log_slope(
    sizes: list[int] | np.ndarray,
    values: list[float] | np.ndarray,
) -> tuple[float, float, float]:
    """Hồi quy tuyến tính log(values) theo log(sizes); trả về (slope, intercept, r_squared)."""
    pass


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
