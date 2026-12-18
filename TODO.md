# TODO — Đồ án A5: Độ chính xác của bộ tích luỹ (ResNet-18)

Danh sách công việc bám sát cấu trúc thư mục Mục 4, quy định mã nguồn Mục 5 và danh sách tự kiểm Mục 8 của hướng dẫn đồ án.

---

## 1. Phần đã hoàn thành
- [x] Chọn mô hình cố định: **ResNet-18** (`float32`), làm nguồn cung cấp trọng số thực tế.
- [x] Viết tập lệnh tải mô hình một lần: `scripts/download_model.py`.
- [x] Tải trọng số về `data/resnet18_fp32.pt` và tạo mã kiểm tra toàn vẹn `data/resnet18_fp32.sha256`.
- [x] Kiểm tra cấu trúc `state_dict` (122 tensor, 21 lớp trọng số chính `Conv2d`/`Linear`).
- [x] Nắm vững bản chất: cộng tuần tự (`naive`), độ chính xác hỗn hợp (`mixed`), cộng theo cặp (`pairwise`), cộng bù (`kahan`), và chuẩn đối chứng (`float64`).

---

## 2. Thiết lập khung thư mục & cấu hình (Làm ngay)
- [ ] Tạo đủ cây thư mục chuẩn: `data/`, `src/`, `scripts/`, `results/`, `tests/`, `report/`.
- [ ] Thêm tệp `data/README.md` ghi chú nguồn gốc và giấy phép của ResNet-18 (PyTorch / torchvision).
- [ ] Tạo `requirements.txt` ghi rõ tên gói và phiên bản cụ thể (`numpy`, `torch`, `torchvision`, `pyyaml`, `matplotlib`, `pytest`).
- [ ] Tạo `config.yaml` chứa toàn bộ tham số thí nghiệm (không ghi cứng trong mã):
  - [ ] Đường dẫn tương đối tới `data/resnet18_fp32.pt` và `data/resnet18_fp32.sha256`.
  - [ ] Hạt giống ngẫu nhiên (`seed`).
  - [ ] Danh sách ít nhất 4 lớp đại diện có chiều dài cộng dồn $N$ tăng dần (ví dụ: `fc.weight` $N=512$, `layer1.0.conv1.weight` $N=576$, `layer2.0.conv2.weight` $N=1152$, `layer3.0.conv2.weight` $N=2304$, `layer4.0.conv2.weight` $N=4608$).
  - [ ] Tham số cho thí nghiệm nghịch (ví dụ: mảng xen kẽ $[M, \delta, -M, \delta, \dots]$ và trường hợp tràn số `fp16` $> 65504$).
- [ ] Viết `report/du_doan.md` (**bắt buộc ghi TRƯỚC khi chạy số liệu, không sửa về sau**).

---

## 3. Mã nguồn tính toán trong `src/` (Viết hàm `def` gọn gàng, không cần OOP)
- [ ] `src/data_loader.py`:
  - [ ] Hàm nạp `state_dict` cục bộ (tuyệt đối không truy cập mạng).
  - [ ] Hàm kiểm tra mã SHA-256 đối chiếu với `data/resnet18_fp32.sha256`.
  - [ ] Hàm trích xuất vector trọng số `w` theo tên lớp và trải phẳng `Conv2d`.
  - [ ] Hàm sinh đầu vào `x` cố định theo `seed` từ `config.yaml`.
- [ ] `src/accumulators.py`:
  - [ ] `ref_dot_fp64`: chuẩn đối chứng `float64`.
  - [ ] `naive_sum_fp16`: nhân và cộng tuần tự ở `fp16`.
  - [ ] `mixed_sum_fp16_fp32`: nhân ở `fp16`, tích luỹ ở `fp32`.
  - [ ] `naive_sum_fp32`: nhân và cộng tuần tự ở `fp32`.
  - [ ] `dot_pairwise_fp16`: cộng theo cặp (`pairwise`) ở `fp16`.
  - [ ] `kahan_sum_fp16`: cộng bù Kahan ở `fp16`.
- [ ] `src/metrics.py`:
  - [ ] Tính sai số tuyệt đối và sai số tương đối so với `float64`.
  - [ ] Tách 2 nguồn sai số: sai số cắt biên/tràn số vs. sai số làm tròn.
  - [ ] Đo thời gian chạy (`time.perf_counter`) và bộ nhớ đỉnh (`tracemalloc`).
  - [ ] Hồi quy tuyến tính trên thang log–log để ước lượng độ dốc thời gian theo $N$.
  - [ ] Tính khoảng tin cậy (kèm nêu rõ phương pháp và giả định).
- [ ] `src/plotting.py`:
  - [ ] Vẽ biểu đồ sai số theo kích thước $N$ (xuất ra `results/*.png`).
  - [ ] Vẽ biểu đồ log–log thời gian chạy và độ dốc hồi quy (xuất ra `results/*.png`).
  - [ ] Vẽ biểu đồ so sánh thí nghiệm nghịch (xuất ra `results/*.png`).

---

## 4. Tự động hoá & Kiểm thử
- [ ] `scripts/run_all.py`:
  - [ ] Chạy được bằng đúng 1 lệnh: `python scripts/run_all.py --config config.yaml`.
  - [ ] Tự động sinh lại toàn bộ thư mục `results/` dưới 15 phút trên CPU.
  - [ ] Xuất `results/ket_qua.csv` có đủ **7 cột bắt buộc**: `phuong_an`, `bai_toan`, `kich_co`, `sai_so`, `thoi_gian_s`, `bo_nho_byte`, `ghi_chu`.
  - [ ] Đảm bảo cột `ghi_chu` có ghi tên người phụ trách khớp với `report/phan_cong.md`.
- [ ] `tests/test_accumulators.py` (chạy `pytest -q` không lỗi, dưới 3 phút):
  - [ ] Test 1 (Tính xác định): hàm sinh dữ liệu với cùng `seed` cho ra cùng mảng đầu vào.
  - [ ] Test 2 (Đo sai số): kiểm tra hàm tính sai số trên một trường hợp nhỏ tính được bằng tay.
  - [ ] Test 3 (Tính chất toán học): kiểm tra ví dụ kinh điển `float16` (như cộng 4096 số `1.0`: `naive` kẹt ở `2048.0`, `pairwise` ra `4096.0`) hoặc tính chất của `kahan`/`ref_dot_fp64`.

---

## 5. Báo cáo & Tài liệu (`report/` và `README.md`)
- [ ] `report/phan_cong.md`: Phân công rõ từng thành viên phụ trách ít nhất 1 phương án tích luỹ.
- [ ] `README.md` ở thư mục gốc: ghi rõ mã đề tài (A5), thành viên, cách cài, cách chạy, thời gian chạy đo được, phiên bản thư viện, kết quả chính và hạn chế.
- [ ] Báo cáo chính `report/bao_cao.md` (hoặc `.tex`) và xuất `report/bao_cao.pdf` (**tối đa 12 trang**, giữ đúng 8 mục bắt buộc):
  - [ ] Mục 1: Bài toán, dữ liệu và sự thật đối chứng (`float64`).
  - [ ] Mục 2: Các phương án số học được so sánh (cơ chế, cài đặt, người phụ trách).
  - [ ] Mục 3: Độ chính xác: sai số đo được và nguồn gốc (tách nguồn).
  - [ ] Mục 4: Độ phức tạp và chi phí (bậc lý thuyết $O(N)$ vs. độ dốc đo được).
  - [ ] Mục 5: Ưu điểm và nhược điểm (bảng đối chiếu kèm số liệu bằng chứng).
  - [ ] Mục 6: Bảng quyết định (ít nhất 3 dòng từ số liệu) và thí nghiệm nghịch.
  - [ ] Mục 7: Định lượng bất định (khoảng tin cậy, phương pháp, giả định).
  - [ ] Mục 8: Hạn chế, dự đoán sai (đối chiếu `report/du_doan.md`) và điều sẽ làm khác.
  - [ ] Đảm bảo ba mục 3, 4, 5 chiếm ít nhất một nửa báo cáo.

---

## 6. Tự kiểm cuối cùng trước khi nộp
- [ ] Chạy `python scripts/run_all.py --config config.yaml` 2 lần liên tiếp: `results/ket_qua.csv` giống hệt nhau ở mọi cột trừ `thoi_gian_s` và `bo_nho_byte`.
- [ ] Chạy `pytest -q` qua sạch toàn bộ test.
- [ ] Mọi con số xuất hiện trong báo cáo đều tìm thấy được trong `results/`.
- [ ] Không có đường dẫn tuyệt đối, không truy cập mạng khi chạy `run_all.py`.
- [ ] Chỉ định rõ đúng 1 bảng hoặc 1 hình là kết quả chính.
- [ ] Tệp nén nộp bài **< 100 MB** (đã xoá môi trường ảo `.venv`, `__pycache__`, và các tệp thừa).