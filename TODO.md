# TODO — Đồ án A5: Độ chính xác của bộ tích luỹ (ResNet-18)

Danh sách công việc bám sát cấu trúc thư mục Mục 4, quy định mã nguồn Mục 5, phân công nhóm (`report/phan_cong.md`) và danh sách tự kiểm Mục 8.

---

## 1. Phần đã hoàn thành
- [x] Chọn mô hình cố định: **ResNet-18** (`float32`), làm nguồn cung cấp trọng số thực tế.
- [x] Viết tập lệnh tải mô hình một lần: `scripts/download_model.py`.
- [x] Tải trọng số về `data/resnet18_fp32.pt` và tạo mã kiểm tra toàn vẹn `data/resnet18_fp32.sha256`.
- [x] Tạo đủ cây thư mục chuẩn: `data/`, `src/`, `scripts/`, `results/`, `tests/`, `report/`.
- [x] Hoàn thiện `config.yaml` (đường dẫn tương đối, `seed`, 5 lớp thí nghiệm, `large_scale`, `adversarial`, `uncertainty`, 10 phương án FP16/BF16/INT8/FP32 và mục `owners`).
- [x] Viết `src/data_loader.py` (nạp cục bộ không truy cập mạng, kiểm tra SHA-256, `generate_input`, `load_layer_pairs`, `load_flat_slice`, `generate_adversarial_pair`).
- [x] Tạo khung hàm và docstring trong `src/accumulators.py` khớp 1–1 với `config.yaml`.
- [x] Tạo khung `report/phan_cong.md` và `README.md` đủ mục theo Mục 3.4 & Mục 5.6.

---

## 2. Hoàn thiện chuẩn bị trước khi chạy thí nghiệm
- [ ] Hoàn thiện `report/du_doan.md` (**bắt buộc chốt TRƯỚC khi chạy ra số liệu và không sửa về sau**):
  - [x] Đánh giá `naive` (cận xấu nhất $O(N u)$ và trung bình $O(\sqrt{N} u)$ cho FP16).
  - [x] Đánh giá `pairwise` (cận xấu nhất $O(u \log_2 N)$, trung bình $O(u \sqrt{\log_2 N})$, cả FP16 & BF16).
  - [ ] Hoàn thiện đánh giá `kahan`, `mixed`, `naive` (BF16/FP32).
  - [ ] Ghi dự đoán thứ hạng sai số, độ dốc thời gian log–log ($\approx 1.0$) và kết quả thí nghiệm nghịch.
- [x] Điền thông tin thật của nhóm (`06`, 4 thành viên + MSSV) vào `config.yaml`, `report/phan_cong.md`, và `README.md`.
- [x] Tạo `data/README.md` ghi rõ nguồn gốc & giấy phép của mô hình ResNet-18 (`torchvision`, BSD-3-Clause).
- [ ] Cài `matplotlib`, `pytest` vào `.venv` và ghim bản `==` chính xác trong `requirements.txt`.
- [ ] Tinh chỉnh `generate_adversarial_pair` trong `src/data_loader.py` (đảm bảo tổng đúng $\neq 0$ để tính được sai số tương đối, và thêm trường hợp tràn biên FP16 $> 65504$).

---

## 3. Mã nguồn `src/`
- [ ] Hoàn thiện thân hàm trong `src/accumulators.py` (dùng thống nhất `torch.dtype`):
  - [ ] **Chuẩn đối chứng & hỗ trợ:** `ref_dot_fp64`, `quantize_symmetric_int8`, `exact_sum_of_products`, `get_accumulator`.
  - [ ] **LowPrecisionSequential:** `naive_sum`, `naive_dot` (`torch.float16`, `torch.bfloat16`, `torch.float32`).
  - [ ] **FP32Accumulator:** `mixed_dot` (`mul_dtype` $\in$ `float16`/`bfloat16`/`int8`, `acc_dtype=torch.float32`).
  - [x] **PairwiseSummation:** `pairwise_sum`, `pairwise_dot` (`torch.float16`, `torch.bfloat16`).
  - [ ] **KahanSummation:** `kahan_sum`, `kahan_dot` (`torch.float16`, `torch.bfloat16`).
- [ ] Hoàn thiện thân hàm `src/metrics.py` *(đã tạo khung hàm & docstring)*:
  - [ ] Sai số tuyệt đối và sai số tương đối so với `ref_dot_fp64`.
  - [ ] Tách nguồn sai số: sai số cắt biên/tràn số vs. sai số làm tròn lượng tử hoá/nhân vs. sai số cộng dồn.
  - [ ] Đo thời gian chạy (`time.perf_counter`, có warm-up + lặp `n_repeats`) và bộ nhớ đỉnh (`tracemalloc`).
  - [ ] Đo dung lượng tệp byte thực của trọng số mô hình ở các chế độ lưu trữ (`fp32`, `fp16`, `bf16`, `int8`).
  - [ ] Hồi quy tuyến tính trên thang log–log để ước lượng độ dốc thời gian & sai số theo $N$ (kèm $R^2$).
  - [ ] Tính khoảng tin cậy 95% (t-student / bootstrap đa hạt giống, kèm nêu rõ phương pháp và giả định).
- [ ] Viết `src/plotting.py`:
  - [ ] Biểu đồ sai số theo kích thước $N$ kèm khoảng tin cậy & tách nguồn sai số (`results/*.png`).
  - [ ] Biểu đồ log–log thời gian chạy theo $N$ kèm đường hồi quy và độ dốc (`results/*.png`).
  - [ ] Biểu đồ so sánh thí nghiệm nghịch giữa các phương án (`results/*.png`).

---

## 4. Tự động hoá & Kiểm thử
- [ ] Viết `scripts/run_all.py`:
  - [ ] Nhận tham số `--config config.yaml`, không truy cập mạng, chỉ dùng đường dẫn tương đối.
  - [ ] Chạy đủ 4 phần: theo hàng 5 lớp ResNet-18 (+ đa hạt giống cho CI), `large_scale`, thí nghiệm nghịch, và đo dung lượng tệp byte thực.
  - [ ] Xuất `results/ket_qua.csv` đủ **7 cột bắt buộc**: `phuong_an`, `bai_toan`, `kich_co`, `sai_so`, `thoi_gian_s`, `bo_nho_byte`, `ghi_chu` (có tên người phụ trách từ `config.yaml`).
  - [ ] Xuất bảng phụ (`tong_hop_do_doc.csv`, `tach_nguon_sai_so.csv`, `khoang_tin_cay.csv`) và gọi `src/plotting.py` sinh toàn bộ `results/*.png`.
  - [ ] Kiểm tra thời gian chạy toàn bộ `< 15` phút trên CPU.
- [ ] Viết `tests/test_accumulators.py` (`pytest -q` không lỗi, `< 3` phút):
  - [ ] Test 1 (Tính xác định): cùng `seed` cho ra cùng dữ liệu `w, x`.
  - [ ] Test 2 (Đáp án tính tay): kiểm tra bộ tích luỹ và hàm đo sai số trên mảng nhỏ có đáp án tính tay.
  - [ ] Test 3 (Tính chất bất biến): ví dụ kinh điển `float16` (cộng 4096 số `1.0`: `naive_fp16` kẹt ở `2048.0`, `pairwise_fp16` và `kahan_fp16` ra `4096.0`), và tính chất lượng tử hoá `int8`.
  - [ ] Test 4 (Bắt lỗi cố ý — ăn điểm T1 Xuất sắc): chứng minh kiểm thử bắt được sai lệch khi đưa lỗi đo cố ý vào.

---

## 5. Báo cáo & Tài liệu (`report/` và `README.md`)
- [ ] Cập nhật số liệu thực tế (phiên bản thư viện, thời gian chạy, kết quả chính, hạn chế) vào `README.md`.
- [ ] Viết báo cáo `report/bao_cao.tex` và xuất `report/bao_cao.pdf` (**tối đa 12 trang**, giữ nguyên thứ tự 8 mục bắt buộc):
  - [ ] Mục 1: Bài toán, dữ liệu và sự thật đối chứng (`float64` & `float32`).
  - [ ] Mục 2: Các phương án số học được so sánh (cơ chế, cài đặt, người phụ trách).
  - [ ] Mục 3: Độ chính xác: sai số đo được và nguồn gốc (tách nguồn sai số).
  - [ ] Mục 4: Độ phức tạp và chi phí (bậc lý thuyết $O(N)$ vs. độ dốc đo được & giải thích chênh lệch).
  - [ ] Mục 5: Ưu điểm và nhược điểm (bảng đối chiếu, mỗi ô có số liệu bằng chứng).
  - [ ] Mục 6: Bảng quyết định ($\ge 3$ dòng từ số liệu) và thí nghiệm nghịch.
  - [ ] Mục 7: Định lượng bất định (khoảng tin cậy, phương pháp, giả định, hoàn cảnh mất tin cậy).
  - [ ] Mục 8: Hạn chế, dự đoán sai (đối chiếu `report/du_doan.md`) và điều sẽ làm khác.
  - [ ] Kiểm tra Mục 3 + 4 + 5 chiếm ít nhất nửa số trang; chỉ định rõ đúng 1 bảng hoặc 1 hình là **kết quả chính**.

---

## 6. Tự kiểm cuối cùng trước khi nộp
- [ ] Chạy `python scripts/run_all.py --config config.yaml` **2 lần liên tiếp**: `results/ket_qua.csv` giống hệt nhau ở mọi cột trừ `thoi_gian_s` và `bo_nho_byte`.
- [ ] Chạy `pytest -q` qua sạch toàn bộ kiểm thử trong `< 3` phút.
- [ ] Mọi con số xuất hiện trong báo cáo đều truy ngược được về `results/`.
- [ ] Không có đường dẫn tuyệt đối, không truy cập mạng khi chạy `run_all.py`.
- [ ] `report/du_doan.md` không bị chỉnh sửa sau khi đã chạy số liệu.
- [ ] Đóng gói `MaNhom_A5.zip` **< 100 MB** (không chứa `.venv/`, `__pycache__/`, `.pytest_cache/` và không nộp tệp trọng số lớn nếu vượt giới hạn — nộp kèm `scripts/download_model.py` và `.sha256`).
