# TODO — Đồ án A5: Độ chính xác của bộ tích luỹ (ResNet-18, Nhóm 06)

- **Hạn nộp:** `23:59` Chủ nhật **27/12/2026** (dán link repo Git **công khai** vào cột L; không commit sau hạn).
- **Bảo vệ:** `08:00` sáng thứ Năm **31/12/2026** (online, 15' trình bày + 10' hỏi đáp; mở sẵn `Nhom06_DoAn.ipynb` chạy live).

---

## 1. Phần đã hoàn thành (100% mã nguồn, kiểm thử, số liệu & notebook)
- [x] Mô hình cố định **ResNet-18** (`float32`), `scripts/download_model.py`, `data/resnet18_fp32.pt`, `data/resnet18_fp32.sha256`, `data/README.md`.
- [x] Cấu trúc thư mục chuẩn (`data/`, `src/`, `scripts/`, `results/`, `tests/`, `report/`), `src/__init__.py`, `config.yaml`, `report/phan_cong.md`.
- [x] Chốt & đóng băng **`report/du_doan.md`** (đủ cả 4 thành viên, không sửa sau khi chạy số liệu).
- [x] Hoàn thiện toàn bộ **`src/`**: `data_loader.py`, `accumulators.py` (cả 11 phương án thống nhất vòng lặp Python PyTorch CPU), `metrics.py` (9/9 hàm), `plotting.py` (11 màu + 4 marker riêng, legend ngoài lề phải), `fp32_accumulator_exp.py`.
- [x] Hoàn thiện **`scripts/run_all.py`** và sinh toàn bộ **`results/`** (`ket_qua.csv` 251 dòng đủ 7 cột, `khoang_tin_cay.csv`, `tach_nguon_sai_so.csv`, `tong_hop_do_doc.csv`, 3 hình `.png` trong `292.5 s` < 15 phút).
- [x] Hoàn thiện **`tests/test_accumulators.py`** và `tests/test_fp32_accumulator.py` (`pytest -q`: **35/35 passed** trong `2.34 s`).
- [x] Tạo sổ tay Jupyter **`Nhom06_DoAn.ipynb`** (đã kiểm thử chạy sạch toàn bộ các cell).
- [x] Ghim phiên bản chính xác trong **`requirements.txt`** (`pytest==9.2.0`, `matplotlib==3.11.2`, ...) và điền số liệu thật vào **`README.md`** (chờ Khánh điền thêm mục *Hạn chế đã biết*).

---

## 2. Hoàn thiện báo cáo & chốt nộp (26–27/12/2026)
- [ ] Hoàn thiện báo cáo LaTeX (chuyển `results/bao_cao.tex` $\to$ `report/bao_cao.tex`) và xuất **`Nhom06_BaoCao.pdf`**:
  - [x] Mục 1 & Mục 3 (Bách)
  - [x] Mục 4 & Mục 6 (Hào)
  - [ ] Mục 2 & Mục 7 (Tuấn)
  - [ ] Mục 5 & Mục 8 (Khánh)
- [ ] Điền nốt mục **Hạn chế đã biết** trong `README.md` (Khánh).
- [ ] Xoá file nháp `tests/view_model.py` và xoá bản nháp `results/bao_cao.tex` sau khi chuyển sang `report/`.
- [ ] Mở **`Nhom06_DoAn.ipynb`** chạy *Restart & Run All* + **Save** để lưu sẵn bảng & hình hiển thị trên GitHub.

---

## 3. Tự kiểm cuối cùng trước `23:59` ngày 27/12/2026
- [ ] Kiểm tra mọi con số trong **`Nhom06_BaoCao.pdf`** khớp 100% với bản `results/` cuối cùng trên repo.
- [ ] Chạy `pytest -q` pass sạch toàn bộ trong `< 3` phút.
- [ ] Không có đường dẫn tuyệt đối, không truy cập mạng khi chạy `run_all.py` / `Nhom06_DoAn.ipynb`.
- [ ] Repo Git ở chế độ **Public**, không chứa `.venv/`, `__pycache__/`, `.pytest_cache/`, đã dán link vào **cột L trước 23:59 ngày 27/12/2026** (không commit thêm sau hạn).
