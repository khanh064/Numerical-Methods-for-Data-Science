# Dữ liệu và mô hình đầu vào (`data/`)

Thư mục này chỉ đọctrong suốt quá trình chạy thí nghiệm.

## 1. Trọng số mô hình `resnet18_fp32.pt`

- **Nguồn gốc:** Mô hình ResNet-18 tiền huấn luyện trên ImageNet-1K, trích xuất `state_dict` ở định dạng `float32` từ `torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)` (`torchvision==0.29.2`, `torch==2.16.0`).
- **Tập lệnh tải về:** `scripts/download_model.py` (chỉ chạy một lần để chuẩn bị; quá trình chạy `scripts/run_all.py` hoàn toàn cục bộ và không truy cập mạng).
- **Giấy phép (License):** BSD-3-Clause License (theo giấy phép mã nguồn mở của PyTorch / `torchvision`; trọng số huấn luyện từ ImageNet-1K dùng cho mục đích nghiên cứu và học thuật).
- **Kiểm tra toàn vẹn:** Đối chiếu tự động qua `data/resnet18_fp32.sha256` trước khi nạp:
  ```text
  a1217affe42724bfeb5dca8b66fc860afddca9802c10a2b0c793cca99917c19a  resnet18_fp32.pt
  ```

## 2. Dữ liệu đầu vào thí nghiệm

- **Vector đầu vào $x$:** Sinh tất định bằng `numpy.random.default_rng(seed).standard_normal(length).astype(np.float32)` với hạt giống `seed` đọc từ `config.yaml` (không sử dụng tập dữ liệu ngoài).
- **Dữ liệu thí nghiệm nghịch:** Sinh tất định từ tham số `adversarial` trong `config.yaml` bởi `src/data_loader.py`.
