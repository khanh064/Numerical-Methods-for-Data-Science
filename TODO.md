# TODO — Đồ án A5: Độ chính xác của bộ tích luỹ (ResNet-18, Nhóm 06)

- **Hạn nộp:** `23:59` Chủ nhật **27/12/2026** (dán link repo Git **công khai** vào cột L; không commit sau hạn).
- **Bảo vệ:** `08:00` sáng thứ Năm **31/12/2026** (online, 15' trình bày + 10' hỏi đáp; mở sẵn `Nhom06_DoAn.ipynb` chạy live).

---

## 1. Phần đã hoàn thành
- [x] Chọn mô hình cố định **ResNet-18** (`float32`), viết `scripts/download_model.py`, tải `data/resnet18_fp32.pt` kèm `data/resnet18_fp32.sha256` và `data/README.md`.
- [x] Tạo đủ cây thư mục chuẩn (`data/`, `src/`, `scripts/`, `results/`, `tests/`, `report/`) và `src/__init__.py`.
- [x] Hoàn thiện `config.yaml` (đường dẫn tương đối, `seed`, 5 lớp, `large_scale`, `adversarial`, `uncertainty`, 10 phương án và `owners`).
- [x] Hoàn thiện `src/data_loader.py` (nạp cục bộ, kiểm tra SHA-256, `generate_input`, `load_layer_pairs`, `load_flat_slice`, `generate_adversarial_pair` mẫu `[big, small, small, -big]`).
- [x] Hoàn thiện `src/plotting.py` (`err_plot`, `time_plot`, `adversarial_plot`, `generate_all`) và ghim `matplotlib==3.11.2` trong `requirements.txt`.
- [x] Hoàn thiện một phần `src/accumulators.py`:
  - [x] **PairwiseSummation (Hào):** `pairwise_sum`, `pairwise_dot`.
  - [x] **KahanSummation (Khánh):** `kahan_sum`, `kahan_dot`, `get_accumulator`.
- [x] Hoàn thiện một phần `src/metrics.py`:
  - [x] `confidence_interval_t`, `confidence_interval_bootstrap`.
- [x] Tạo khung `report/phan_cong.md` và `README.md` đủ thông tin nhóm `06`.

---

## 2. Hoàn thiện `report/du_doan.md` (Chốt TRƯỚC khi chạy số liệu)
- [x] `naive` (`FP16`, `BF16`, `FP32`) + dung lượng lưu trữ & bộ nhớ (Bách).
- [x] `pairwise` (`FP16`, `BF16`) + độ phức tạp thời gian & độ dốc log–log + thí nghiệm nghịch của `pairwise` (Hào).
- [x] `mixed` (`FP16–FP32`, `BF16–FP32`, `INT8–FP32`) + tách nguồn sai số & độ dốc log–log + thí nghiệm nghịch (Tuấn).
- [x] `kahan` (`FP16`, `BF16`) + cận sai số lý thuyết & điều kiện áp dụng + thí nghiệm nghịch (Khánh).
- [ ] Bổ sung phần dự đoán còn trống: thứ hạng sai số & tách nguồn.

---

## 3. Hoàn thiện mã nguồn `src/`
- [x] `src/accumulators.py`:
  - [x] **LowPrecisionSequential (Bách):** `naive_sum`, `naive_dot`.
  - [x] **FP32Accumulator (Tuấn):** `ref_dot_fp64`, `quantize_symmetric_int8`, `exact_sum_of_products`, `mixed_dot`.
- [ ] `src/metrics.py`:
  - [x] `abs_error`, `rel_error`, `split_dot_errors`.
  - [ ] `measure_time`, `measure_peak_memory`, `measure_model_bytes`.
  - [ ] `fit_log_log_slope`.

---

## 4. Tự động hoá, Kiểm thử & Notebook
- [ ] Viết `scripts/run_all.py`:
  - [ ] Nhận `--config config.yaml`, chạy cục bộ không truy cập mạng, thời gian `< 15` phút trên CPU.
  - [ ] Xuất `results/ket_qua.csv` đủ **7 cột bắt buộc**: `phuong_an`, `bai_toan`, `kich_co`, `sai_so`, `thoi_gian_s`, `bo_nho_byte`, `ghi_chu` (khớp `owners` trong `config.yaml`).
  - [ ] Xuất bảng phụ (`tach_nguon_sai_so.csv`, `tong_hop_do_doc.csv`, `khoang_tin_cay.csv`) và gọi `generate_all()` trong `src/plotting.py`.
- [ ] Viết `tests/test_accumulators.py` (`pytest -q` không lỗi, `< 3` phút):
  - [ ] Test 1: cùng `seed` cho cùng dữ liệu `w, x`.
  - [ ] Test 2: kiểm tra bộ tích luỹ và hàm đo sai số trên trường hợp nhỏ tính tay.
  - [ ] Test 3: tính chất bất biến (vd: `4096` số `1.0` ở `fp16`/`bf16`; lượng tử hoá `int8`).
  - [ ] Test 4: bắt lỗi cố ý (ăn điểm T1 Xuất sắc).
- [ ] Tạo sổ tay Jupyter **`Nhom06_DoAn.ipynb`** *(vỏ mỏng gọi lại hàm từ `src/`, chạy *Restart & Run All* `< 15` phút, đánh dấu rõ kết quả chính)*.

---

## 5. Báo cáo & Tài liệu
- [ ] Cài `pytest` (và `jupyter`/`ipykernel` nếu cần) vào `.venv`, ghim phiên bản `==` trong `requirements.txt`.
- [ ] Cập nhật số liệu thực tế (phiên bản gói, thời gian chạy đo được, kết quả chính, hạn chế) vào `README.md`.
- [ ] Viết báo cáo nguồn (`report/bao_cao.tex` hoặc `.md`) và xuất **`Nhom06_BaoCao.pdf`** (**tối đa 10 trang**, phần lập luận số học $\ge 1/3$ số trang, đủ 8 mục bắt buộc, đánh dấu rõ **1 bảng hoặc 1 đồ thị là kết quả chính**):
  - [ ] Mục 1 & Mục 3 (Bách)
  - [ ] Mục 2 & Mục 7 (Tuấn)
  - [ ] Mục 4 & Mục 6 (Hào)
  - [ ] Mục 5 & Mục 8 (Khánh)

---

## 6. Tự kiểm cuối cùng trước khi nộp (27/12/2026)
- [ ] Xoá file nháp `tests/view_model.py` (hoặc chuyển ra khỏi `tests/`).
- [ ] Chạy `python scripts/run_all.py --config config.yaml` **2 lần liên tiếp**: `results/ket_qua.csv` giống hệt nhau ở mọi cột trừ `thoi_gian_s` và `bo_nho_byte`.
- [ ] Chạy `pytest -q` pass sạch toàn bộ trong `< 3` phút.
- [ ] Mở **`Nhom06_DoAn.ipynb`** chạy *Restart & Run All* sạch từ đầu đến cuối `< 15` phút.
- [ ] Mọi con số trong **`Nhom06_BaoCao.pdf`** đều truy ngược được về `results/`.
- [ ] Không có đường dẫn tuyệt đối, không truy cập mạng khi chạy.
- [ ] Repo Git ở chế độ **Public**, không chứa `.venv/`, `__pycache__/`, `.pytest_cache/`, đã dán link vào cột L **trước 23:59 ngày 27/12/2026**.
