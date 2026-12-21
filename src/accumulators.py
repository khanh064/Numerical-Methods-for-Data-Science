import math
from functools import partial
from typing import Callable
import numpy as np
import torch
#twns viết:
# Gồm: disable_tf32, _flat, ref_dot_fp64, quantize_symmetric_int8, quantize_asymmetric_int8,
#      exact_sum_of_products, mixed_dot (mixed_fp16/bf16/int8_fp32 và đối chứng naive_fp32).

INT8_QMAX = 127  # INT8 đối xứng dùng [-127, 127] (bỏ -128 để dải hai phía bằng nhau)


def disable_tf32() -> None:
    """Tắt TF32 để mọi phép tính float32 đúng chuẩn IEEE-754 (24 bit định trị).

    TF32 chỉ có trên GPU NVIDIA (Ampere trở lên); trên CPU lệnh này không đổi kết quả,
    nhưng vẫn gọi để đúng quy định đồ án "FP32 với TF32=False".
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def _flat(arr: np.ndarray | torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Đổi mảng NumPy/Tensor thành tensor 1 chiều kiểu `dtype` trên CPU."""
    return torch.as_tensor(arr).detach().to(device="cpu", dtype=dtype).reshape(-1)


def _check_same_length(wt: torch.Tensor, xt: torch.Tensor, name: str) -> None:
    if wt.numel() != xt.numel():
        raise ValueError(f"{name}: do dai w ({wt.numel()}) va x ({xt.numel()}) khong khop")

def ref_dot_fp64(w: np.ndarray | torch.Tensor, x: np.ndarray | torch.Tensor) -> float:
    """Tính tích vô hướng chuẩn đối chứng ở float64.

    - Mỗi tích w_i * x_i tính ở float64. Nếu w, x là float32 (24 bit định trị) thì tích có
      tối đa 48 bit <= 53 bit của float64, nên tích được biểu diễn CHÍNH XÁC (không làm tròn).
    - Tổng cộng bằng `math.fsum` (thuật toán Shewchuk): kết quả là tổng đúng làm tròn ĐÚNG MỘT
      lần về float64, sai số tương đối <= 2^-53 ~ 1.1e-16, không phụ thuộc N hay thứ tự cộng.
    """
    wt = _flat(w, torch.float64)
    xt = _flat(x, torch.float64)
    _check_same_length(wt, xt, "ref_dot_fp64")
    products = (wt * xt).numpy()
    return float(math.fsum(products.tolist()))

def quantize_symmetric_int8(arr: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, float]:
    """Lượng tử hoá đối xứng sang torch.int8 ([-127, 127]), trả về (q_int8, scale).

    Công thức (per-tensor, zero-point = 0):
        scale = max|a| / 127          (bước lượng tử: khoảng cách giữa 2 mức liền kề)
        q     = clamp(round(a / scale), -127, 127)
        a_hat = q * scale             (giải lượng tử)
    Sai số làm tròn mỗi phần tử: |a - a_hat| <= scale / 2.
    Vì scale lấy theo max|a| nên không có phần tử nào bị cắt biên (clipping = 0);
    `torch.round` làm tròn nửa về số chẵn (63.5 -> 64, 62.5 -> 62).
    Nếu mảng toàn số 0 thì dùng scale = 1.0 để tránh chia cho 0.
    """
    a = _flat(arr, torch.float64)
    max_abs = float(a.abs().max()) if a.numel() > 0 else 0.0
    scale = max_abs / INT8_QMAX if max_abs > 0.0 else 1.0
    q = torch.clamp(torch.round(a / scale), -INT8_QMAX, INT8_QMAX).to(torch.int8)
    return q, float(scale)


def quantize_asymmetric_int8(arr: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, float, int]:
    """Lượng tử hoá bất đối xứng sang torch.int8 ([-128, 127]), trả về (q_int8, scale, zero_point).

    Công thức (per-tensor):
        lo = min(min(a), 0),  hi = max(max(a), 0)    (luôn chứa số 0 để 0 biểu diễn chính xác)
        scale      = (hi - lo) / 255
        zero_point = clamp(round(-128 - lo / scale), -128, 127)
        q          = clamp(round(a / scale) + zero_point, -128, 127)
        a_hat      = (q - zero_point) * scale
    Dùng hết 256 mức cho dải [lo, hi], nên khi dữ liệu lệch một phía (ví dụ toàn dương sau ReLU)
    bước lượng tử nhỏ hơn đối xứng gần 2 lần.
    """
    a = _flat(arr, torch.float64)
    if a.numel() == 0:
        return torch.zeros(0, dtype=torch.int8), 1.0, 0
    lo = min(float(a.min()), 0.0)
    hi = max(float(a.max()), 0.0)
    scale = (hi - lo) / 255.0 if hi > lo else 1.0
    zero_point = int(min(max(round(-128.0 - lo / scale), -128), 127))
    q = torch.clamp(torch.round(a / scale) + zero_point, -128, 127).to(torch.int8)
    return q, float(scale), zero_point


def _int8_products(
    wt: torch.Tensor, xt: torch.Tensor, int8_mode: str = "symmetric"
) -> tuple[torch.Tensor, float]:
    """Lượng tử hoá w, x sang INT8 rồi nhân số nguyên: trả về (tích nguyên ở int32, scale_w*scale_x).

    - "symmetric" : tích q_w * q_x,  |q_w * q_x| <= 127 * 127 = 16129.
    - "asymmetric": tích (q_w - z_w) * (q_x - z_x),  mỗi thừa số trong [-255, 255]
      nên |tích| <= 255 * 255 = 65025.
    Cả hai đều CHÍNH XÁC trong int32 và < 2^24 nên đổi sang FP32 không mất bit.
    """
    if int8_mode == "symmetric":
        qw, sw = quantize_symmetric_int8(wt)
        qx, sx = quantize_symmetric_int8(xt)
        return qw.to(torch.int32) * qx.to(torch.int32), sw * sx
    if int8_mode == "asymmetric":
        qw, sw, zw = quantize_asymmetric_int8(wt)
        qx, sx, zx = quantize_asymmetric_int8(xt)
        return (qw.to(torch.int32) - zw) * (qx.to(torch.int32) - zx), sw * sx
    raise ValueError(f"int8_mode phai la 'symmetric' hoac 'asymmetric', nhan {int8_mode!r}")


def exact_sum_of_products(
    w: np.ndarray | torch.Tensor,
    x: np.ndarray | torch.Tensor,
    mul_dtype: torch.dtype,
    int8_mode: str = "symmetric",
) -> float:
    """Nhân từng phần tử ở `mul_dtype` rồi cộng ở float64 để tách nguồn sai số.

    Phép nhân giống hệt `mixed_dot` (cùng sai số ép kiểu đầu vào + làm tròn tích), nhưng phép cộng
    gần như không có sai số (`math.fsum`). Vì vậy:
        exact_sum_of_products - ref_dot_fp64  = sai số LƯỢNG TỬ HOÁ đầu vào + làm tròn TÍCH
        mixed_dot - exact_sum_of_products     = sai số TÍCH LUỸ (cộng dồn) thuần
    - float16/bfloat16/float32: ép w, x về `mul_dtype`, nhân trong `mul_dtype` (tích bị làm tròn
      về `mul_dtype`, có thể thành inf nếu vượt 65504 ở FP16), rồi đổi tích sang float64 (chính xác).
    - int8: lượng tử hoá w, x (`int8_mode` = "symmetric" hoặc "asymmetric"); tích số nguyên
      cộng chính xác ở int64; nhân scale_w*scale_x.
    """
    if mul_dtype == torch.int8:
        wt = _flat(w, torch.float32)
        xt = _flat(x, torch.float32)
        _check_same_length(wt, xt, "exact_sum_of_products")
        prod_int, s = _int8_products(wt, xt, int8_mode)
        return float(int(prod_int.to(torch.int64).sum()) * s)

    if mul_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError(f"exact_sum_of_products: khong ho tro mul_dtype={mul_dtype}")
    wt = _flat(w, mul_dtype)
    xt = _flat(x, mul_dtype)
    _check_same_length(wt, xt, "exact_sum_of_products")
    products = (wt * xt).to(torch.float64).numpy()
    if not np.all(np.isfinite(products)):
        return float(np.sum(products))  # có inf/nan (tràn FP16): fsum báo lỗi nên trả inf/nan
    return float(math.fsum(products.tolist()))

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
    int8_mode: str = "symmetric",
) -> float:
    """Tích vô hướng hỗn hợp: nhân ở `mul_dtype` (float16/bfloat16/int8), cộng dồn ở `acc_dtype`.

    Các bước:
      1. Ép w, x về `mul_dtype` và nhân từng phần tử (tích làm tròn về `mul_dtype`).
         Với int8: lượng tử hoá đối xứng (`int8_mode="symmetric"`, tích q_w*q_x) hoặc bất đối
         xứng (`int8_mode="asymmetric"`, tích (q_w-z_w)*(q_x-z_x)); tích nguyên chính xác ở int32.
      2. Đổi tích sang `acc_dtype` (FP16/BF16/int -> FP32 là chính xác, không mất bit).
      3. Cộng dồn TUẦN TỰ từ trái sang phải trong thanh ghi `acc_dtype`
         (`np.add.accumulate` cộng đúng thứ tự s_k = fl(s_{k-1} + p_k), không cộng theo cặp
         như `np.sum`, không đổi sang float64 như `torch.cumsum` trên CPU).
      4. Với int8: nhân tổng với scale_w * scale_x (một lần, ở float64).
    Gọi mixed_dot(w, x, torch.float32, torch.float32) là nhân và cộng tuần tự hoàn toàn ở
    IEEE-754 FP32 (TF32 tắt): dùng để kiểm chứng chéo phương án `naive_fp32`.
    """
    disable_tf32()
    np_acc = {torch.float32: np.float32, torch.float64: np.float64}.get(acc_dtype)
    if np_acc is None:
        raise ValueError(f"mixed_dot: acc_dtype chi ho tro float32/float64, nhan {acc_dtype}")

    if mul_dtype == torch.int8:
        wt = _flat(w, torch.float32)
        xt = _flat(x, torch.float32)
        _check_same_length(wt, xt, "mixed_dot")
        prod_int, s = _int8_products(wt, xt, int8_mode)
        products = prod_int.numpy().astype(np_acc)
    elif mul_dtype in (torch.float16, torch.bfloat16, torch.float32):
        wt = _flat(w, mul_dtype)
        xt = _flat(x, mul_dtype)
        _check_same_length(wt, xt, "mixed_dot")
        products = (wt * xt).to(acc_dtype).numpy()
        s = 1.0
    else:
        raise ValueError(f"mixed_dot: khong ho tro mul_dtype={mul_dtype}")

    if products.size == 0:
        return 0.0
    acc = np.add.accumulate(products, dtype=np_acc)[-1]
    return float(acc) * s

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
    "mixed_int8asym_fp32": partial(
        mixed_dot, mul_dtype=torch.int8, acc_dtype=torch.float32, int8_mode="asymmetric"
    ),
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
