# TODO — Đồ án A5: Độ chính xác của bộ tích luỹ (ResNet-18, Nhóm 06)

- **Hạn nộp:** `23:59` Chủ nhật **27/12/2026** (dán link repo Git **công khai** vào cột L; không commit sau hạn).
- **Bảo vệ:** `08:00` sáng thứ Năm **31/12/2026** (online, 15' trình bày + 10' hỏi đáp; mở sẵn `Nhom06_DoAn.ipynb` chạy live).

---

## 1. Phần đã hoàn thành
- [x] Mô hình cố định **ResNet-18** (`float32`), `scripts/download_model.py`, `data/resnet18_fp32.pt`, `data/resnet18_fp32.sha256`, `data/README.md`.
- [x] Cấu trúc thư mục chuẩn (`data/`, `src/`, `scripts/`, `results/`, `tests/`, `report/`), `src/__init__.py`, `config.yaml`, `report/phan_cong.md`, khung `README.md`.
- [x] Hoàn thiện **`report/du_doan.md`** (đủ cả 4 nhóm `naive`, `mixed`, `pairwise`, `kahan`, dung lượng, độ dốc log–log, thí nghiệm nghịch, bất định) — **đóng băng, không sửa sau khi chạy số liệu**.
- [x] Hoàn thiện **`src/data_loader.py`** (`load_state_dict`, `generate_input`, `load_layer_pairs`, `load_flat_slice`, `generate_adversarial_pair`).
- [x] Hoàn thiện toàn bộ **`src/accumulators.py`** (11 phương án: `naive_fp16/bf16/fp32`, `mixed_fp16/bf16/int8/int8asym_fp32`, `pairwise_fp16/bf16`, `kahan_fp16/bf16` + `ref_dot_fp64`, `quantize_*_int8`, `exact_sum_of_products`, `get_accumulator`).
- [x] Hoàn thiện **`src/plotting.py`** (`err_plot`, `time_plot`, `adversarial_plot`, `generate_all`).
- [x] Hoàn thiện phần thí nghiệm & kiểm thử riêng cho `FP32Accumulator`: `src/fp32_accumulator_exp.py`, `scripts/run_fp32_accumulator.py`, `tests/test_fp32_accumulator.py`.
- [x] Hoàn thiện toàn bộ 9/9 hàm trong **`src/metrics.py`** (`abs_error`, `rel_error`, `split_dot_errors`, `measure_time`, `measure_peak_memory`, `measure_model_bytes`, `fit_log_log_slope`, `confidence_interval_t`, `confidence_interval_bootstrap`).

---

## 2. Tự động hoá, Kiểm thử & Notebook (Làm ngay — 25/12)
- [ ] Viết **`scripts/run_all.py`** (điểm vào duy nhất: `python scripts/run_all.py --config config.yaml`):
  - [ ] Chạy toàn bộ phương án trong `config.yaml` (theo lớp, đa hạt giống CI, `large_scale`, thí nghiệm nghịch, đo dung lượng byte thực).
  - [ ] Xuất `results/ket_qua.csv` đủ **7 cột bắt buộc**: `phuong_an`, `bai_toan`, `kich_co`, `sai_so`, `thoi_gian_s`, `bo_nho_byte`, `ghi_chu` (khớp `owners` trong `config.yaml`).
  - [ ] Xuất bảng phụ (`tach_nguon_sai_so.csv`, `tong_hop_do_doc.csv`, `khoang_tin_cay.csv`) và gọi `generate_all()` xuất toàn bộ `results/*.png`.
  - [ ] Đảm bảo chạy xong `< 15` phút trên CPU, không truy cập mạng.
- [ ] Hoàn thiện kiểm thử **`tests/test_accumulators.py`** (bên cạnh `tests/test_fp32_accumulator.py` đã có):
  - [ ] Kiểm thử tính xác định (`data_loader`), tính tay nhỏ (`naive`/`pairwise`/`kahan`/`metrics`), tính chất bất biến (`4096` số `1.0`), và bắt lỗi cố ý.
  - [ ] Xoá file nháp `tests/view_model.py`.
- [ ] Tạo sổ tay Jupyter **`Nhom06_DoAn.ipynb`**:
  - [ ] Vỏ mỏng gọi lại `src/` & `scripts/run_all.py`, hiển thị bảng `ket_qua.csv`, đánh dấu rõ **1 kết quả chính**, nhúng các hình `.png`, chạy *Restart & Run All* `< 15` phút.

---

## 3. Báo cáo & Tài liệu (26/12 – sáng 27/12)
- [ ] Cài `pytest` (và `jupyter`/`ipykernel` nếu cần) vào `.venv`, ghim bản `==` trong `requirements.txt`.
- [ ] Cập nhật số liệu thực tế (phiên bản thư viện, thời gian chạy đo được, kết quả chính, hạn chế) vào `README.md`.
- [ ] Viết báo cáo nguồn và xuất **`Nhom06_BaoCao.pdf`** (**tối đa 10 trang**, phần lập luận số học $\ge 1/3$ số trang, đủ 8 mục bắt buộc, đánh dấu rõ **1 bảng hoặc 1 đồ thị là kết quả chính**):
  - [ ] Mục 1 & Mục 3 (Bách)
  - [ ] Mục 2 & Mục 7 (Tuấn)
  - [ ] Mục 4 & Mục 6 (Hào)
  - [ ] Mục 5 & Mục 8 (Khánh)

---

## 4. Tự kiểm cuối cùng trước khi nộp (trước 23:59 ngày 27/12/2026)
- [ ] Chạy `python scripts/run_all.py --config config.yaml` **2 lần liên tiếp**: `results/ket_qua.csv` giống hệt nhau ở mọi cột trừ `thoi_gian_s` và `bo_nho_byte`.
- [ ] Chạy `pytest -q` pass sạch toàn bộ trong `< 3` phút.
- [ ] Mở **`Nhom06_DoAn.ipynb`** chạy *Restart & Run All* sạch từ đầu đến cuối `< 15` phút.
- [ ] Mọi con số trong **`Nhom06_BaoCao.pdf`** đều truy ngược được về `results/`.
- [ ] Không có đường dẫn tuyệt đối, không truy cập mạng khi chạy.
- [ ] Repo Git ở chế độ **Public**, không chứa `.venv/`, `__pycache__/`, `.pytest_cache/`, đã dán link vào cột L **trước 23:59 ngày 27/12/2026**.
