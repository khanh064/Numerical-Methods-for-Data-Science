# Phân công — Đồ án cuối kỳ (Đề tài A5)

- **Học phần:** Phương pháp số cho Khoa học Dữ liệu
- **Đề tài:** A5 — Độ chính xác của bộ tích luỹ (Hướng A: Lượng tử hoá mô hình học sâu, mô hình cố định: ResNet-18)
- **Mã nhóm:** `06`
- **Chuẩn đối chứng:** `float32` là chuẩn tham chiếu của mô hình ResNet-18 gốc; `float64` (`ref_dot_fp64`) là sự thật đối chứng số học để đo sai số cho mọi phương án tích luỹ.
- **Kiểu dữ liệu thống nhất:** Mọi hàm tích luỹ trong `src/accumulators.py` nhận trực tiếp `torch.dtype` (`torch.float16`, `torch.bfloat16`, `torch.float32`, `torch.int8`) trên cùng backend PyTorch CPU để so sánh thời gian và độ dốc log–log công bằng.

## 1. Bảng phân công phương án số học và phần báo cáo

| Thành viên (MSSV) | Nhóm phương án phụ trách | Mã `phuong_an` trong `ket_qua.csv` | Hàm phụ trách (`src/accumulators.py`) & nhiệm vụ thí nghiệm | Phần báo cáo phụ trách |
| :--- | :--- | :--- | :--- | :--- |
| `Nguyễn Đình Bách` (`24110003`) | **LowPrecisionSequential** | `naive_fp16`, `naive_bf16` | Cài `naive_sum`, `naive_dot` (`torch.float16`, `torch.bfloat16`, `torch.float32`); đo sai số tăng tuyến tính $O(N \cdot u)$ và hiện tượng nuốt số (*swamping*); tách sai số cắt biên vs. làm tròn; đo dung lượng tệp byte thực của mô hình ở các chế độ lưu trữ. | **Mục 1** (Bài toán, dữ liệu, đối chứng) & **Mục 3** (Độ chính xác & tách nguồn sai số) |
| `Nguyễn Hoàng Anh Tuấn` (`24110070`) | **FP32Accumulator (+ đối chứng FP32)** | `mixed_fp16_fp32`, `mixed_bf16_fp32`, `mixed_int8_fp32`, `naive_fp32` | Cài `ref_dot_fp64`, `quantize_symmetric_int8`, `exact_sum_of_products`, `mixed_dot` (`mul_dtype` $\in$ FP16/BF16/INT8, `acc_dtype=torch.float32`) và đối chứng `naive_fp32`; tách sai số lượng tử hoá đầu vào khỏi sai số tích luỹ; dựng khung định lượng bất định (khoảng tin cậy đa hạt giống) trong `src/metrics.py`. | **Mục 2** (Các phương án số học) & **Mục 7** (Định lượng bất định) |
| `Vương Nhật Hào` (`24110015`) | **PairwiseSummation** | `pairwise_fp16`, `pairwise_bf16` | Cài `pairwise_sum`, `pairwise_dot` (`torch.float16`, `torch.bfloat16`) theo cây nhị phân cân bằng để giảm cận sai số xuống $O(u \log_2 N)$; dựng bộ sinh dữ liệu đối kháng (thí nghiệm nghịch sắp xếp cặp triệt tiêu/nuốt số theo tầng cây); ước lượng độ dốc chi phí trên thang log–log (`fit_log_log_slope`, `measure_peak_memory`), vẽ biểu đồ (`src/plotting.py`) và viết bộ kiểm thử `tests/test_accumulators.py` (kiểm chứng tính tay nhỏ, tính xác định, tính chất bất biến, bắt lỗi cố ý). | **Mục 4** (Độ phức tạp & chi phí) & **Mục 6** (Bảng quyết định & thí nghiệm nghịch) |
| `Nguyễn Hữu Khánh` (`24110029`) | **KahanSummation** | `kahan_fp16`, `kahan_bf16` | Cài `kahan_sum`, `kahan_dot` (`torch.float16`, `torch.bfloat16`) và hàm điều phối `get_accumulator`; rà soát tích hợp và hoàn thiện điểm vào `scripts/run_all.py`. | **Mục 5** (Ưu điểm & nhược điểm) & **Mục 8** (Hạn chế, đối chiếu `du_doan.md`) |
