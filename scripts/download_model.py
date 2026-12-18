import hashlib
from pathlib import Path
import torch
from torchvision.models import resnet18, ResNet18_Weights

def download_model():
	OUT_DIR = Path("data")
	OUT_DIR.mkdir(parents=True, exist_ok=True)
	MODEL_PATH = OUT_DIR / "resnet18_fp32.pt"
	HASH_PATH = OUT_DIR / "resnet18_fp32.sha256"

	model = resnet18(weights=ResNet18_Weights.DEFAULT)
	model.eval()
	torch.save(model.state_dict(), MODEL_PATH)

	data = MODEL_PATH.read_bytes()
	sha256 = hashlib.sha256(data).hexdigest()
	HASH_PATH.write_text(f"{sha256}  {MODEL_PATH.name}\n", encoding="utf-8")

	print(f"Đã lưu: {MODEL_PATH}")
	print(f"Dung lượng thực tế: {len(data)} bytes")
	print(f"SHA-256: {sha256}")

if __name__ == "__main__":
	download_model()