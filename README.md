# Đề tài A5 — Độ chính xác của bộ tích lũy

- **Mã đề tài:** A5 — Độ chính xác của bộ tích lũy (Hướng A: Lượng tử hóa mô hình học sâu)
- **Mã nhóm:** 06
- **Mô hình cố định:** ResNet-18 (`data/resnet18_fp32.pt`, kiểm tra toàn vẹn bằng `data/resnet18_fp32.sha256`)

## Thành viên và phương án phụ trách

| Thành viên | MSSV | Phương án phụ trách |
| :--- | :--- | :--- |
| `Nguyễn Đình Bách` | `24110003` | **LowPrecisionSequential:** `naive_fp16`, `naive_bf16` |
| `Nguyễn Hoàng Anh Tuấn` | `24110070` | **FP32Accumulator (+ đối chứng FP32):** `mixed_fp16_fp32`, `mixed_bf16_fp32`, `mixed_int8_fp32`, `naive_fp32` |
| `Vương Nhật Hào` | `24110015` | **PairwiseSummation:** `pairwise_fp16`, `pairwise_bf16` |
| `Nguyễn Hữu Khánh| `24110029` | **KahanSummation:** `kahan_fp16`, `kahan_bf16` |

## Cây thư mục
```text
doan-A5-<MaNhom>/
├── README.md                 # cách cài, cách chạy, thời gian chạy, kết quả chính
├── requirements.txt          # mọi gói Python kèm phiên bản
├── config.yaml               # mọi tham số và hạt giống ngẫu nhiên
├── data/                     # dữ liệu và mô hình đầu vào, chỉ đọc
│   ├── resnet18_fp32.pt      # trọng số gốc đã tải
│   ├── resnet18_fp32.sha256  # mã kiểm tra toàn vẹn
│   └── README.md             # ghi chú nguồn gốc & giấy phép của mô hình/dữ liệu
├── src/                      # hàm tính toán (tách khỏi notebook)
│   ├── data_loader.py        # nạp mô hình cục bộ, trích xuất lớp, sinh x
│   ├── accumulators.py       # naive fp16/fp32, hỗn hợp, pairwise, kahan
│   ├── metrics.py            # đo sai số, thời gian, bộ nhớ, độ dốc log-log
│   └── plotting.py           # vẽ biểu đồ kết quả
├── scripts/
│   ├── download_model.py     # tải mô hình một lần (không chạy khi chấm)
│   └── run_all.py            # điểm vào duy nhất: sinh lại toàn bộ results/
├── results/                  # ket_qua.csv, các bảng, các hình, nhật ký chạy
│   ├── ket_qua.csv           # bảng kết quả chính (đủ 7 cột bắt buộc)
│   └── *.png                 # các hình vẽ đưa vào báo cáo
├── tests/                    # kiểm thử (pytest -q)
│   └── test_accumulators.py
└── report/                   # báo cáo, du_doan.md, phan_cong.md
    ├── du_doan.md
    ├── phan_cong.md
    ├── bao_cao.tex           
    └── bao_cao.pdf           # bản PDF xuất ra
```

## Cách cài đặt

Yêu cầu Python `<3.x>` (khuyến nghị tạo môi trường ảo riêng):

```bash
pip install -r requirements.txt
```

Nếu chưa có trọng số mô hình trong `data/resnet18_fp32.pt` (chỉ chạy một lần trước khi nộp/kiểm thử; không cần mạng khi chấm):

```bash
python scripts/download_model.py
```

## Cách chạy

Từ thư mục gốc dự án, chạy toàn bộ thí nghiệm và sinh lại toàn bộ thư mục `results/`:

```bash
python scripts/run_all.py --config config.yaml
```

Chạy bộ kiểm thử tự động:

```bash
pytest -q
```

## Thời gian chạy đã đo
## Thư viện và phiên bản dùng cho phần thuật toán
## Kết quả chính
## Hạn chế đã biết




