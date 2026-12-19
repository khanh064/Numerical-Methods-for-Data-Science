# Đánh giá bậc sai số
Ta sẽ đánh giá dựa trên $fl(a + b) = (a + b)(1 + \delta)$ với $|\delta| \leq u = 2^{-11}$ (FP16) hoặc $u = 2^{-8}$ (BF16).

**Bổ đề 3.1 (Higham):** Với $|\delta_k| \leq u$ ($k = 1, \dots, m$) và $m u < 1$, ta có:

$$\prod_{k=1}^{m} (1 + \delta_k) = 1 + \theta_m, \qquad |\theta_m| \leq \gamma_m = \frac{m u}{1 - m u} \approx m u \quad (\text{khi } m u \ll 1)$$

*Chứng minh ngắn:* Từ $(1 - u)^m - 1 \leq \prod_{k=1}^{m}(1 + \delta_k) - 1 \leq (1 + u)^m - 1$ và $1 - (1 - u)^m \leq (1 + u)^m - 1$, suy ra:

$$\left|\prod_{k=1}^{m}(1 + \delta_k) - 1\right| \leq (1 + u)^m - 1 = \sum_{j=1}^{m}\binom{m}{j}u^j \leq \sum_{j=1}^{m}(m u)^j < \sum_{j=1}^{\infty}(m u)^j = \frac{m u}{1 - m u} = \gamma_m.$$

# Cộng tuần tự (naive)
Cứ sau mỗi phép cộng thứ $k$, toàn bộ tổng tích luỹ hiện tại bị nhân thêm hệ số $(1 + \delta_k)$ với $|\delta_k| \leq u$:
- Bước 1: $\hat{s}_2 = (x_1 + x_2)(1 + \delta_2)$
- Bước 2: $\hat{s}_3 = (\hat{s}_2 + x_3)(1 + \delta_3) = x_1(1+\delta_2)(1+\delta_3) + x_2(1+\delta_2)(1+\delta_3) + x_3(1+\delta_3)$
- Lặp lại đến bước $N - 1$, ta thu được:

$$\hat{s}_N = x_1 \prod_{k = 2}^{N} (1 + \delta_k) + \sum_{i = 2}^{N} x_i \prod_{k = i}^{N} (1 + \delta_k)$$

Ta thấy $x_1$ và $x_2$ cùng tham gia từ phép cộng đầu tiên nên đều chịu sai số làm tròn đúng $N - 1$ lần, $x_3$ chịu $N - 2$ lần, ..., và $x_N$ chịu $1$ lần.

Áp dụng bổ đề 3.1, ta có cận trên sai số trong trường hợp xấu nhất:

$$|\hat{s}_N - s_N| \leq \gamma_{N - 1} \sum_{i = 1}^{N} |x_i| \approx (N - 1) u \sum_{i = 1}^{N} |x_i|$$

Do đó bậc sai số tương đối trong trường hợp xấu nhất là $O(N \cdot u)$ (với dữ liệu ngẫu nhiên hai dấu như trọng số ResNet-18, các sai số làm tròn triệt tiêu một phần nên sai số thực nghiệm trung bình dự kiến tăng chậm hơn, ở mức $O(\sqrt{N} \cdot u)$), cụ thể:
- Xấp xỉ bậc nhất: $\prod_{k=2}^{N}(1 + \delta_k) - 1 \approx \sum_{k=2}^{N} \delta_k$.
- Trong trường hợp xấu nhất, mọi $\delta_k$ cùng dấu và đạt cực đại $u$ nên tổng sai số tăng tuyến tính $O(N \cdot u)$.
- Với dữ liệu ngẫu nhiên hai dấu và chế độ làm tròn đến số gần nhất, các $\delta_k$ có thể xem gần đúng như các biến ngẫu nhiên độc lập có $\mathbb{E}[\delta_k] = 0$ và $\operatorname{Var}(\delta_k) \leq u^2$ (tương tự bước đi ngẫu nhiên). Khi đó phương sai tổng tỉ lệ với $N u^2$, nên độ lệch chuẩn (cỡ sai số điển hình) chỉ tăng theo $\sqrt{\operatorname{Var}} = O(\sqrt{N} \cdot u)$.

Với dữ liệu ngẫu nhiên, ta giả sử sai số tuân theo phân phối chuẩn $\delta_i \sim \mathcal{N}(0, \sigma^2)$ (với $\sigma \leq u$).
## FP16

## BF16

## FP32 (đối chứng)

# Chế độ hỗn hợp (mixed)
## FP16–FP32

## BF16–FP32

## INT8–FP32

# Cộng theo cặp (pairwise)
Giả sử mảng $x$ có độ dài $N = 2^h$ (với trường hợp tổng quát, số lần gọi đệ quy không quá $h = \lceil \log_2(N) \rceil$).
```python
pairwise_sum(x):
    if len(x) <= 1: return x[0] (hoặc 0 nếu rỗng)
    mid = len(x) // 2
    return fl(pairwise_sum(x[:mid]) + pairwise_sum(x[mid:]))
```
Ta xét các nút kề nhau ở tầng lá, ta có:
$$y_i^{(1)} = (x_{2i} + x_{2i + 1})(1 + \delta_{1, i})$$
Nhận thấy rằng cứ mỗi lần phép cộng xảy ra từ lá lên gốc (qua $h = \lceil \log_2(N) \rceil$ tầng), mỗi phần tử $x_i$ đều đi qua tối đa $h$ phép làm tròn:
$$\hat{s}_N = \sum_{i = 1}^{N} x_i \prod_{k = 1}^{h} (1 + \delta_{i, k}), \qquad |\delta_{i, k}| \leq u$$

Trừ đi tổng đúng $s_N = \sum_{i=1}^{N} x_i$ và áp dụng Bổ đề 3.1 của Higham, ta có được cận trên của sai số:
$$|\hat{s}_N - s_N| \leq \gamma_{\lceil \log_2(N) \rceil} \sum_{i = 1}^{N} |x_i| \approx \lceil \log_2(N) \rceil \, u \sum_{i = 1}^{N} |x_i|$$
Do đó trong trường hợp xấu nhất, bậc sai số tương đối là $O(u \log_2(N))$.

Với dữ liệu ngẫu nhiên hai dấu, sai số thực nghiệm kỳ vọng tăng rất chậm ở mức $O(u \sqrt{\log_2(N)})$, cụ thể:
- Xấp xỉ bậc nhất dọc theo đường đi từ lá lên gốc của mỗi phần tử $x_i$: $\prod_{k=1}^{h}(1 + \delta_{i,k}) - 1 \approx \sum_{k=1}^{h} \delta_{i,k}$, trong đó $h = \lceil \log_2(N) \rceil$.
- Giả sử các $\delta_{i,k}$ gần như độc lập với $\mathbb{E}[\delta_{i,k}] = 0$ và $\operatorname{Var}(\delta_{i,k}) = \mathbb{E}[\delta_{i,k}^2] \leq u^2$. Khi khai triển phương sai của tổng (tương tự hằng đẳng thức $(a+b)^2 = a^2 + b^2 + 2ab$):

$$\operatorname{Var}\!\left(\sum_{k=1}^{h}\delta_{i,k}\right) = \mathbb{E}\!\left[\left(\sum_{k=1}^{h}\delta_{i,k}\right)^2\right] = \sum_{k=1}^{h}\mathbb{E}[\delta_{i,k}^2] + 2\sum_{1 \leq k < j \leq h}\mathbb{E}[\delta_{i,k}\,\delta_{i,j}]$$

- Do tính độc lập nên mọi số hạng chéo $\mathbb{E}[\delta_{i,k}\,\delta_{i,j}] = \mathbb{E}[\delta_{i,k}]\,\mathbb{E}[\delta_{i,j}] = 0$ ($k \neq j$), suy ra:

$$\operatorname{Var}\!\left(\sum_{k=1}^{h}\delta_{i,k}\right) = \sum_{k=1}^{h}\operatorname{Var}(\delta_{i,k}) \leq h u^2 = \lceil \log_2(N) \rceil u^2$$
- Suy ra độ lệch chuẩn là $\sqrt{\operatorname{Var}} \leq u \sqrt{\lceil \log_2(N) \rceil} = O(u \sqrt{\log_2(N)})$. *(Lưu ý: các phần tử cùng nhánh vẫn dùng chung các $\delta$ gần gốc nên trên thực nghiệm đường sai số cộng dồn thường gần như phẳng theo $N$.)*

## FP16
- $u = 2^{-11} \approx 4.88 \times 10^{-4}$.
- Với $N = 10^6$, chiều sâu cây là $h = \lceil \log_2(10^6) \rceil = 20$, nên $h u \approx 0.0098 \ll 1$: điều kiện Bổ đề 3.1 vẫn an toàn, cận xấu nhất $\gamma_{20} \approx 0.0099$ ($\approx 1\%$).
- Trong phép tích vô hướng $w \cdot x$, sai số cộng dồn dự kiến gần như phẳng theo $N$ và dễ bị chặn dưới bởi sai số lượng tử hoá & phép nhân FP16 ($O(u)$).

## BF16
- $u = 2^{-8} \approx 3.91 \times 10^{-3}$ (lớn gấp $8$ lần FP16).
- Với $N = 10^6$ ($h = 20$), ta có $h u \approx 0.078 < 1$, cận xấu nhất $\gamma_{20} \approx 0.085$ ($\approx 8.5\%$) — vẫn hợp lệ, khác với `naive_bf16` (điều kiện $N u < 1$ sai khi $N = 256$).
- Dự kiến sai số thực nghiệm lớn hơn `pairwise_fp16` xấp xỉ $8$ lần trên dữ liệu thường, nhưng tránh được tràn số nếu tích vượt $65{,}504$.

# Cộng Kahan (kahan)
## FP16

## BF16

# Dự đoán thứ hạng sai số và tách nguồn sai số

# Dự đoán độ phức tạp thời gian và độ dốc log-log

# Dự đoán dung lượng lưu trữ và bộ nhớ

# Dự đoán thí nghiệm nghịch

# Dự đoán định lượng bất định (khoảng tin cậy đa hạt giống)
