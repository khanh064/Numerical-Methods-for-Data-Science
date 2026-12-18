import hashlib
from pathlib import Path
import numpy as np
import torch

def check_hash(model_path: Path, hash_path: Path) -> None:
    """Kiem tra ma SHA-256 xem co trung voi ma da tai ve hay khong"""
    expected = hash_path.read_text(encoding = "utf-8").strip().split()[0]
    got = hashlib.sha256(model_path.read_bytes()).hexdigest()

    if expected != got:
        raise ValueError(f"SHA-256 khong khop! Expected: {expected}, got: {got}")

def load_state_dict(model_path: str | Path, hash_path: str | Path | None = None) -> dict:
    """Tra ve state_dict tu data"""
    P = Path(model_path)
    if not P.exists():
        raise FileNotFoundError(f"Khong tim thay mo hinh: {P}")

    if hash_path is not None:
        hash_P = Path(hash_path)
        if hash_P.exists():
            check_hash(P, hash_P)
    return torch.load(P, map_location = "cpu", weights_only = True)

def generate_input(length: int, seed: int) -> np.ndarray:
    """Sinh vector dau vao x theo seed duoc doc tu config.yaml"""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(length).astype(np.float32)

def load_layer_pairs(state: dict, layer_name: str, seed: int, row_idx: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
    tensor = state[layer_name].numpy().astype(np.float32)
    flat = tensor.reshape(tensor.shape[0], -1)
    w = flat[row_idx].copy()
    x = generate_input(len(w), seed=seed)
    return w, x

def load_flat_slice(state: dict, layer_name: str, length: int, seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
    """Bien tensor thanh mang phang va lay length phan tu dau tien"""
    w_all = state[layer_name].numpy().astype(np.float32).ravel()
    if length > len(w_all):
        raise ValueError(f"Lop {layer_name} khong du {length} phan tu, toi da la: {len(w_all)}")

    w = w_all[:length].copy()
    x = generate_input(length, seed=seed)
    return w, x

def generate_adversarial_pair(length: int, big_value: float = 2048.0, small_value: float = 0.67,
    ) -> tuple[np.ndarray, np.ndarray]:
    """Sinh mang lam thi nghiem nghich"""
    if length % 4 != 0:
        raise ValueError("Nen de length la boi so cua 4!")
    pattern = np.array([big_value, small_value, -big_value, -small_value], dtype = np.float32)
    w = np.tile(pattern, length // 4)
    x = np.ones(length, dtype = np.float32)
    return w, x

if __name__ == "__main__":
    import yaml
    path = Path("config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    print(cfg)

#     state = load_state_dict("data/resnet18_fp32.pt")
#     print(type(state))
#     print(f"tensor: {len(state)}")
#     for name, tensor in state.items():
#         if "weight" in name and tensor.ndim >= 2:
#             print(f"{name}, {str(tuple(tensor.shape))}")