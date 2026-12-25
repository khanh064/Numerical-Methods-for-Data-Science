import numpy as np
from src.data_loader import generate_input
from src.accumulators import *
from src.metrics import *
import pytest

def test_generate_input_deterministics():
    """Kiem tra input co co dinh voi seed cho truoc hay khong"""
    x1 = generate_input(128, seed=67)
    x2 = generate_input(128, seed=36)
    x3 = generate_input(128, seed=67)
    assert np.array_equal(x1, x3)
    assert not np.array_equal(x1, x2)

def test_dot_and_errors():
    """Test sai so cac bo tinh voi mot so thuc bieu dien duoc o he nhi phan"""
    w = np.array([1.0, 2.0, 3.0])
    x = np.array([4.0, 5.0, 6.0])
    #dot prod of w, x is 32.0 = 2^5 so there wont be floating point err

    assert ref_dot_fp64(w, x) == 32.0
    for acc in ("naive_fp16", "naive_bf16", "naive_fp32", "mixed_fp16_fp32", "pairwise_fp16", "kahan_fp16"):
        calculator = get_accumulator(acc)
        assert calculator(w, x) == 32.

    assert math.isclose(abs_error(31.5, 32.0), 0.5)
    assert math.isclose(rel_error(31.5, 32.0), 0.5 / 32.0)

def test_swamping_loglog():
    """Kiem tra hien tuong nuot so va hoi quy log log"""
    # Nuot so
    ones = np.ones(4096, dtype=np.float32)
    assert naive_sum(ones, torch.float16) == 2048.0
    assert naive_sum(ones, torch.bfloat16) == 256.0
    assert pairwise_sum(ones, torch.float16) == 4096.0
    assert kahan_sum(ones, torch.float16) == 4096.0

    # Hoi quy loglog
    # kq la slope = 1.5, r2 = 1.0
    sizes = [10 ** k for k in range(2, 6)]
    vals = [3.0 * (n ** 1.5) for n in sizes]
    slope, _, r2 = fit_log_log_slope(sizes, vals)
    assert math.isclose(slope, 1.5, rel_tol=1e-9)
    assert math.isclose(r2, 1.0, rel_tol=1e-9)

def test_intentional_errors():
    """Kiem tra raise ValueError khi co y truyen tham so sai"""
    w = np.ones(10, dtype=np.float32)
    x = np.ones(12, dtype=np.float32)
    with pytest.raises(ValueError):
        pairwise_dot(w, x, torch.float16)
    with pytest.raises(ValueError):
        get_accumulator("khong_ton_tai")

    #abs_error phai phat hien duoc sai so > 0
    bad_est = ref_dot_fp64(np.ones(8), np.ones(8)) + 1e-6
    assert math.isclose(abs_error(bad_est, 8.0), 1e-6, rel_tol=1e-9)