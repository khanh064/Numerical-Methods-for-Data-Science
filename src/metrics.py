from typing import Callable
import numpy as np
import torch
import scipy


def abs_error(estimate: float, ref: float) -> float:
    """Tính sai số tuyệt đối |estimate - ref|."""
    pass


def rel_error(estimate: float, ref: float, eps: float = 1e-12) -> float:
    """Tính sai số tương đối |estimate - ref| / |ref| (tránh chia cho 0 khi ref ≈ 0)."""
    pass


def split_dot_errors(
    estimate: float,
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    mul_dtype: torch.dtype,
) -> dict[str, float]:
    """Tách tổng sai số thành sai số lượng tử hoá/nhân (kèm đếm tràn biên) và sai số cộng dồn."""
    pass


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
