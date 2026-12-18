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
    pass


def naive_dot(
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    dtype: torch.dtype = torch.float16,
) -> float:
    """Tích vô hướng w · x: nhân và cộng tuần tự ở cùng `dtype`."""
    pass

def mixed_dot(
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    mul_dtype: torch.dtype = torch.float16,
    acc_dtype: torch.dtype = torch.float32,
) -> float:
    """Tích vô hướng hỗn hợp: nhân ở `mul_dtype` (float16/bfloat16/int8), cộng dồn ở `acc_dtype`."""
    pass

def pairwise_sum(
    arr: np.ndarray | torch.Tensor,
    dtype: torch.dtype = torch.float16,
    base_size: int = 1,
) -> float:
    """Cộng theo cặp chia để trị theo cây nhị phân cân bằng ở `dtype`."""
    pass


def pairwise_dot(
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    dtype: torch.dtype = torch.float16,
    base_size: int = 1,
) -> float:
    """Tích vô hướng w · x: nhân và cộng theo cặp ở `dtype`."""
    pass


def kahan_sum(arr: np.ndarray | torch.Tensor, dtype: torch.dtype = torch.float16) -> float:
    """Cộng bù trừ Kahan ở `dtype` dùng biến bù sai số c."""
    pass


def kahan_dot(
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    dtype: torch.dtype = torch.float16,
) -> float:
    """Tích vô hướng w · x: nhân và cộng bù Kahan ở `dtype`."""
    pass

def get_accumulator(
    method_name: str,
) -> Callable[[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor], float]:
    """Ánh xạ `method_name` trong config.yaml sang hàm tích vô hướng tương ứng."""
    pass
