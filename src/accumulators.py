from functools import partial
from typing import Callable
import numpy as np
import torch

def ref_dot_fp64(w: np.ndarray | torch.Tensor, x: np.ndarray | torch.Tensor) -> float:
    """Tính tích vô hướng chuẩn đối chứng ở float64."""
    pass


def quantize_symmetric_int8(arr: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, float]:
    """Lượng tử hoá đối xứng sang torch.int8 ([-127, 127]), trả về (q_int8, scale)."""
    pass


def exact_sum_of_products(
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    mul_dtype: torch.dtype,
) -> float:
    """Nhân từng phần tử ở `mul_dtype` rồi cộng ở float64 để tách nguồn sai số."""
    pass

def naive_sum(arr: np.ndarray | torch.Tensor, dtype: torch.dtype = torch.float16) -> float:
    """Cộng tuần tự từ trái sang phải hoàn toàn ở `dtype`."""
    values = torch.as_tensor(arr, dtype=dtype, device="cpu").reshape(-1)
    total = values.new_zeros(())
    for value in values:
        total = total + value
    return total.item()


def naive_dot(
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    dtype: torch.dtype = torch.float16,
) -> float:
    """Tích vô hướng w · x: nhân và cộng tuần tự ở cùng `dtype`."""
    weights = torch.as_tensor(w, dtype=dtype, device="cpu").reshape(-1)
    inputs = torch.as_tensor(x, dtype=dtype, device="cpu").reshape(-1)
    if weights.numel() != inputs.numel():
        raise ValueError("naive_dot: w và x phải có cùng số phần tử")
    return naive_sum(weights * inputs, dtype=dtype)

def mixed_dot(
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    mul_dtype: torch.dtype = torch.float16,
    acc_dtype: torch.dtype = torch.float32,
) -> float:
    """Tích vô hướng hỗn hợp: nhân ở `mul_dtype` (float16/bfloat16/int8), cộng dồn ở `acc_dtype`."""
    pass

def pairwise_sum(arr: np.ndarray | torch.Tensor, dtype: torch.dtype = torch.float16,
    ) -> float:
    """Cộng theo cặp với kiểu `dtype`."""
    t = torch.as_tensor(arr, dtype=dtype).reshape(-1)
    if t.numel() == 0:
        return 0.0

    current = list(t)
    while len(current) > 1:
        next_level = []
        for i in range(0, len(current), 2):
            if i + 1 < len(current):
                next_level.append(current[i] + current[i + 1])
            else:
                next_level.append(current[i])
        current = next_level
    return current[0].item()


def pairwise_dot(w: np.ndarray | torch.Tensor, x: np.ndarray | torch.Tensor, dtype: torch.dtype = torch.float16,
    ) -> float:
    """Tích vô hướng w · x: nhân và cộng theo cặp ở `dtype`."""
    wt = torch.as_tensor(w, dtype = dtype).reshape(-1)
    xt = torch.as_tensor(x, dtype = dtype).reshape(-1)
    if wt.numel() != xt.numel():
        raise ValueError(f"pairwise_dot: do dai x va w khong khop")
    return pairwise_sum(wt * xt, dtype = dtype)


def kahan_sum(arr: np.ndarray | torch.Tensor, dtype: torch.dtype = torch.float16) -> float:
    """Cộng bù trừ Kahan ở `dtype` dùng biến bù sai số c."""
    values = torch.as_tensor(arr, dtype=dtype, device="cpu").reshape(-1)
    total = values.new_zeros(())
    compensation = values.new_zeros(())
    for value in values:
        corrected = value - compensation
        updated = total + corrected
        compensation = (updated - total) - corrected
        total = updated
    return total.item()


def kahan_dot(
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    dtype: torch.dtype = torch.float16,
) -> float:
    """Tích vô hướng w · x: nhân và cộng bù Kahan ở `dtype`."""
    weights = torch.as_tensor(w, dtype=dtype, device="cpu").reshape(-1)
    inputs = torch.as_tensor(x, dtype=dtype, device="cpu").reshape(-1)
    if weights.numel() != inputs.numel():
        raise ValueError("kahan_dot: w và x phải có cùng số phần tử")
    return kahan_sum(weights * inputs, dtype=dtype)


_ACCUMULATORS = {
    "naive_fp16": partial(naive_dot, dtype=torch.float16),
    "naive_bf16": partial(naive_dot, dtype=torch.bfloat16),
    "naive_fp32": partial(naive_dot, dtype=torch.float32),
    "mixed_fp16_fp32": partial(mixed_dot, mul_dtype=torch.float16, acc_dtype=torch.float32),
    "mixed_bf16_fp32": partial(mixed_dot, mul_dtype=torch.bfloat16, acc_dtype=torch.float32),
    "mixed_int8_fp32": partial(mixed_dot, mul_dtype=torch.int8, acc_dtype=torch.float32),
    "pairwise_fp16": partial(pairwise_dot, dtype=torch.float16),
    "pairwise_bf16": partial(pairwise_dot, dtype=torch.bfloat16),
    "kahan_fp16": partial(kahan_dot, dtype=torch.float16),
    "kahan_bf16": partial(kahan_dot, dtype=torch.bfloat16),
}


def get_accumulator(
    method_name: str,
) -> Callable[[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor], float]:
    """Ánh xạ `method_name` trong config.yaml sang hàm tích vô hướng tương ứng."""
    try:
        return _ACCUMULATORS[method_name]
    except KeyError:
        raise ValueError(f"Phương án tích luỹ không hợp lệ: {method_name!r}") from None
