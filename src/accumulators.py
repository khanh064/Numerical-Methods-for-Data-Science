import numpy as np
def naive_sum_fp16(arr: np.ndarray) -> float:
    """Cong tuan tu tu trai sang phai o float 16"""
    arr16 = np.asarray(arr, dtype = np.float16)
    res = np.float16(0.0)
    for v in arr16:
        res = np.float16(res + v)
    return float(res)

def naive_fp16(w: np.ndarray, x: np.ndarray) -> float:
    """Tinh tich vo huong <w, x> va cong don o float16"""
    if len(w) != len(x):
        raise ValueError(f"naive_fp16: do dai w va x khong khop")
    w16 = np.asarray(w, dtype = np.float16)
    x16 = np.asarray(x, dtype = np.float16)
    return naive_sum_fp16(w16 * x16)

def mixed_fp16_fp32(w: np.ndarray, x: np.ndarray) -> float:
    ...

def naive_fp32(w: np.ndarray, x: np.ndarray) -> float:
    ...

def pairwise_fp16(w: np.ndarray, x: np.ndarray) -> float:
    ...

def kahan_fp16(w: np.ndarray, x: np.ndarray) -> float:
    ...