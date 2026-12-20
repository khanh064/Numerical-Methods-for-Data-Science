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
- Với dữ liệu ngẫu nhiên hai dấu và chế độ làm tròn đến số gần nhất, các $\delta_k$ có thể xem gần đúng như các biến ngẫu nhiên độc lập có $\mathbb{E}[\delta_k] = 0$ và $\mathrm{Var}(\delta_k) \leq u^2$ (tương tự bước đi ngẫu nhiên). Khi đó phương sai tổng tỉ lệ với $N u^2$, nên độ lệch chuẩn (cỡ sai số điển hình) chỉ tăng theo $\sqrt{\mathrm{Var}} = O(\sqrt{N} \cdot u)$.

Với dữ liệu ngẫu nhiên, ta giả sử sai số tuân theo phân phối chuẩn $\delta_i \sim \mathcal{N}(0, \sigma^2)$ (với $\sigma \leq u$).
## Quy ước và mô hình kỳ vọng cho `naive` (FP16, BF16, FP32)
- $s = \sum_i w_i x_i$ tính ở float64 (`ref_dot_fp64`); $\hat{s}$ là kết quả của `naive_dot`. Sai số tương đối $\varepsilon = |\hat{s} - s| / |s|$, báo cáo bằng **trung vị trên 10 hạt giống** (vì $|s|$ ngẫu nhiên, từng hạt giống có thể lệch hệ số $\approx 3$ khi $|s|$ tình cờ nhỏ).
- $x \sim \mathcal{N}(0,1)$ (theo `generate_input`), nên các tích $p_i = w_i x_i$ có dấu ngẫu nhiên, tổng riêng $s_k$ là một bước đi ngẫu nhiên: $|s_k| \sim \sigma_p \sqrt{k}$ và $|s| \sim \sigma_p \sqrt{N}$, với $\sigma_p$ là độ lệch chuẩn của $p_i$.
- Làm tròn gần nhất khi cộng vào $s_k$ cho sai số tuyệt đối xấp xỉ đều trong $\pm\tfrac12\mathrm{ulp}(s_k)$, độ lệch chuẩn $\approx \mathrm{ulp}(s_k)/\sqrt{12}$. Vì $\mathrm{ulp}(s)/|s| \in (u, 2u]$ (trung bình $\approx 1.4u$), độ lệch chuẩn mỗi bước $\approx 0.41\,u\,|s_k|$. Cộng phương sai các bước:
$$\mathrm{Var}(\hat{s}_N - s_N) \approx \sum_{k=1}^{N} (0.41\,u)^2 \sigma_p^2 k \approx 0.084\,u^2 \sigma_p^2 N^2 \;\Rightarrow\; \text{độ lệch chuẩn} \approx 0.29\,u\,\sigma_p N$$
- Hệ quả (khi chưa có nuốt số):
  - sai số **tuyệt đối** tăng theo $N$ (cùng $\sigma_p$), không phải theo $\sqrt{N}$;
  - sai số **tương đối theo $|s|$**: $\varepsilon \approx c\,u\sqrt{N}$ với $c \approx 0.29$ (khoảng chấp nhận $0.15 \le c \le 0.6$), tức độ dốc log–log của $\varepsilon$ theo $N$ là $\approx 0.5$ (khoảng $0.35$–$0.65$);
  - sai số chuẩn hoá theo $\sum_i |p_i| \approx 0.8\,\sigma_p N$ gần như **phẳng** theo $N$ ($\approx 0.36\,u$). Câu "$O(\sqrt{N}\,u)$" ở trên được hiểu theo chuẩn hoá $|s|$; theo chuẩn hoá $\sum|p_i|$ thì không tăng.
- Cận xấu nhất $\gamma_{N-1}$ chỉ hợp lệ khi $(N-1)u < 1$. Với các $N$ trong `config.yaml` (512, 576, 1152, 2304, 4608; thêm 50 000 đến 1 000 000), điều kiện này **sai** với FP16 từ $N \ge 2049$ và với BF16 từ $N \ge 257$ (tức mọi $N$ đang thử), nên cận xấu nhất không dùng được ở đó và sai số đo được dự kiến thấp hơn cận hợp lệ cả hai bậc độ lớn.
- Nguồn sai số, tách theo nhóm:
  - **cắt biên/tràn số:** với dữ liệu ngẫu nhiên bằng 0 (tổng riêng cỡ $\sigma_p \sqrt{N} \ll 65504$; tích dưới ngưỡng chuẩn hoá FP16 $6.1\times10^{-5}$ chỉ chiếm vài phần nghìn và không đáng kể); chỉ xuất hiện ở thí nghiệm nghịch tràn biên;
  - **làm tròn đầu vào và phép nhân** (ép $w, x$ về kiểu thấp và làm tròn tích): mỗi số hạng sai số tương đối cỡ $0.7u$, cộng lại cho $\varepsilon_0 \approx 0.7u$, **không đổi theo $N$**;
  - **làm tròn khi cộng dồn:** $\approx 0.29\,u\sqrt{N}$. Tỉ lệ (làm tròn đầu vào và nhân) / (cộng dồn) $\approx 2.4/\sqrt{N}$, tức khoảng $0.11$ ở $N=512$ và $0.035$ ở $N=4608$. Dự đoán sai số cộng dồn chiếm trên $95\%$ phương sai sai số tổng ở mọi $N \ge 512$.

## FP16
- $u = 2^{-11} \approx 4.88\times10^{-4}$.
- Dự đoán $\varepsilon$ (trung vị 10 hạt giống) theo công thức $\varepsilon \approx 0.29\,u\sqrt{N}$:

| $N$ | cận xấu nhất $\gamma_{N-1}$ | $\varepsilon$ dự đoán |
| :--- | :--- | :--- |
| 512 | $0.33$ | $3.2\times10^{-3}$ |
| 576 | $0.39$ | $3.4\times10^{-3}$ |
| 1152 | $1.28$ (vô nghĩa) | $4.8\times10^{-3}$ |
| 2304 | không áp dụng ($(N-1)u > 1$) | $6.8\times10^{-3}$ |
| 4608 | không áp dụng | $9.6\times10^{-3}$ |

  Tức khoảng $0.3\%$ đến $1\%$, tăng chừng $3$ lần khi $N$ tăng $9$ lần.
- Nuốt số: số hạng cỡ $\sigma_p$ bắt đầu bị nuốt khi $\sigma_p < \tfrac12\mathrm{ulp}(s_k) \approx u\,\sigma_p\sqrt{N}$, tức $N \gtrsim 4\times10^6$. Với $N \le 10^6$ ta có $u\sqrt{N} \le 0.49$ nên chỉ một phần số hạng nhỏ bị nuốt, **không kẹt hẳn**. Dự đoán ở quy mô lớn: $\varepsilon \approx 0.03$ ($N=5\times10^4$), $0.06$ ($2\times10^5$), $0.10$ ($5\times10^5$), và $0.1$ đến $0.3$ ở $N = 10^6$ (cao hơn công thức do nuốt số).
- Độ dốc log–log của $\varepsilon$ theo $N$ trên 5 lớp: $\approx 0.5$ (nhiễu do mỗi lớp có $\sigma_p$ khác nhau); trên dải quy mô lớn cùng một lớp: $0.5$ đến $0.8$.
- Ví dụ kinh điển: cộng 4096 số `1.0` thì `naive_fp16` kẹt ở `2048.0` (vì $2048+1=2049$ nằm đúng giữa hai số FP16 liền kề $2048$ và $2050$, làm tròn về chẵn thành $2048$).
- Thí nghiệm nghịch, mẫu $[M, \delta, -M, -\delta]$ lặp lại với $M = 2048$ và $\delta = 0.4$ theo `config.yaml`: $\mathrm{ulp}(2048) = 2$ nên $2048 + 0.4$ làm tròn về $2048$ (số nhỏ bị nuốt hoàn toàn khi $\delta < 1$). Mỗi khối `[2048, 0.4, -2048, -0.4]` kết thúc ở $\approx -0.4$ rồi lặp lại y hệt, nên với tổng thật $= 0$, **sai số tuyệt đối $\approx 0.4$, không tăng theo số khối** và sai số tương đối không xác định. Nếu sửa mẫu để tổng thật khác $0$ (chỉ giữ số nhỏ dương sau khối), dự đoán `naive_fp16` mất $100\%$ phần đóng góp của số nhỏ.
- Tràn biên: nếu một tích hoặc tổng riêng vượt $65504$ (ví dụ `overflow_value` $= 300$, $300 \times 300 = 90000$) thì kết quả là `inf` (hoặc `nan` nếu cộng $+\infty$ với $-\infty$). Đây là nguồn sai số cắt biên duy nhất của `naive_fp16`.

## BF16
- $u = 2^{-8} \approx 3.91\times10^{-3}$ (lớn gấp $8$ lần FP16); khoảng giá trị bằng FP32 (tối đa $\approx 3.4\times10^{38}$) nên **không tràn** ở các thí nghiệm này.
- Dự đoán $\varepsilon \approx 0.29\,u\sqrt{N}$: $N=512$: $2.6\times10^{-2}$; $576$: $2.7\times10^{-2}$; $1152$: $3.8\times10^{-2}$; $2304$: $5.4\times10^{-2}$; $4608$: $7.7\times10^{-2}$ (khoảng $3\%$ đến $8\%$). Tỉ số BF16 / FP16 $\approx 8$ (khoảng $6$ đến $10$) ở $N \le 4608$.
- Nuốt số xuất hiện sớm hơn: $u\sqrt{N} \approx 1$ ở $N \approx 6.5\times10^4$. Ở quy mô lớn dự đoán $\varepsilon$ tăng rồi **bão hoà** quanh bậc $1$: $\approx 0.25$ ($5\times10^4$), $0.5$ ($2\times10^5$), và $\ge 0.5$ ở $N = 10^6$ (không còn chữ số đáng tin; tỉ số BF16 / FP16 giảm xuống dưới $8$). Độ dốc log–log trên dải quy mô lớn thấp hơn FP16, $\le 0.4$.
- Thí nghiệm nghịch: $\mathrm{ulp}(2048) = 16$ nên số nhỏ ($\delta < 8$) bị nuốt; kết quả cho tổng thật $= 0$ cũng là sai số tuyệt đối $\approx 0.4$, không đổi theo số khối (cùng bản chất FP16 nhưng ngưỡng nuốt cao hơn nhiều). Ngoài ra `overflow_value` $= 300$ **không** tràn ở BF16: kết quả hữu hạn, sai số tương đối cỡ $u$.

## FP32 (đối chứng)
- $u = 2^{-24} \approx 5.96\times10^{-8}$. Dữ liệu đầu vào đã là float32 nên không có sai số ép kiểu đầu vào; chỉ còn làm tròn tích và cộng dồn.
- Dự đoán $\varepsilon \approx 0.29\,u\sqrt{N}$: $N=512$: $3.9\times10^{-7}$; $576$: $4.1\times10^{-7}$; $1152$: $5.9\times10^{-7}$; $2304$: $8.3\times10^{-7}$; $4608$: $1.2\times10^{-6}$. Quy mô lớn: $3.9\times10^{-6}$ ($5\times10^4$), $7.7\times10^{-6}$ ($2\times10^5$), $1.2\times10^{-5}$ ($5\times10^5$), $1.7\times10^{-5}$ ($10^6$). Không có nuốt số ($u\sqrt{N} \le 6\times10^{-5}$).
- Tỉ số FP16 / FP32 $\approx 2^{13} = 8192$ (khoảng $4000$ đến $16000$) ở $N \le 4608$.
- Cận xấu nhất $\gamma_{N-1}$ hợp lệ ở mọi $N$ thử ($\approx 2.7\times10^{-4}$ tại $N=4608$, $0.06$ tại $N=10^6$); sai số đo được dự kiến thấp hơn cận khoảng $2$ bậc độ lớn.
- Độ tin cậy của chuẩn đối chứng: tích của hai float32 biểu diễn **chính xác** trong float64 ($24+24 = 48 \le 53$ bit), nên `ref_dot_fp64` chỉ sai do cộng dồn float64: $\varepsilon_{\mathrm{ref}} \lesssim 3\times10^{-14}$ ở $N = 10^6$, nhỏ hơn sai số FP32 hơn $7$ bậc, đủ làm "sự thật đối chứng".
- Thí nghiệm nghịch: $\mathrm{ulp}(2048) = 2^{-12} \approx 2.4\times10^{-4} \ll 0.4$ nên không nuốt số; dự đoán sai số tuyệt đối cỡ $10^{-3}$ đến $10^{-2}$ (do sai số làm tròn lặp lại qua các khối), thấp hơn FP16 và BF16 ít nhất khoảng $10$ lần. Không tràn với `overflow_value` $= 300$.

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
- Giả sử các $\delta_{i,k}$ gần như độc lập với $\mathbb{E}[\delta_{i,k}] = 0$ và $\mathrm{Var}(\delta_{i,k}) = \mathbb{E}[\delta_{i,k}^2] \leq u^2$. Khi khai triển phương sai của tổng (tương tự hằng đẳng thức $(a+b)^2 = a^2 + b^2 + 2ab$):

$$\mathrm{Var}\!\left(\sum_{k=1}^{h}\delta_{i,k}\right) = \mathbb{E}\!\left[\left(\sum_{k=1}^{h}\delta_{i,k}\right)^2\right] = \sum_{k=1}^{h}\mathbb{E}[\delta_{i,k}^2] + 2\sum_{1 \leq k < j \leq h}\mathbb{E}[\delta_{i,k}\,\delta_{i,j}]$$

- Do tính độc lập nên mọi số hạng chéo $\mathbb{E}[\delta_{i,k}\,\delta_{i,j}] = \mathbb{E}[\delta_{i,k}]\,\mathbb{E}[\delta_{i,j}] = 0$ ($k \neq j$), suy ra:

$$\mathrm{Var}\!\left(\sum_{k=1}^{h}\delta_{i,k}\right) = \sum_{k=1}^{h}\mathrm{Var}(\delta_{i,k}) \leq h u^2 = \lceil \log_2(N) \rceil u^2$$
- Suy ra độ lệch chuẩn là $\sqrt{\mathrm{Var}} \leq u \sqrt{\lceil \log_2(N) \rceil} = O(u \sqrt{\log_2(N)})$. *(Lưu ý: các phần tử cùng nhánh vẫn dùng chung các $\delta$ gần gốc nên trên thực nghiệm đường sai số cộng dồn thường gần như phẳng theo $N$.)*

## FP16
- $u = 2^{-11} \approx 4.88 \times 10^{-4}$.
- Với $N = 10^6$, chiều sâu cây là $h = \lceil \log_2(10^6) \rceil = 20$, nên $h u \approx 0.0098 \ll 1$: điều kiện Bổ đề 3.1 vẫn an toàn, cận xấu nhất $\gamma_{20} \approx 0.0099$ ($\approx 1\%$).
- Trong phép tích vô hướng $w \cdot x$, sai số cộng dồn dự kiến gần như phẳng theo $N$ và dễ bị chặn dưới bởi sai số lượng tử hoá & phép nhân FP16 ($O(u)$).

## BF16
- $u = 2^{-8} \approx 3.91 \times 10^{-3}$ (lớn gấp $8$ lần FP16).
- Với $N = 10^6$ ($h = 20$), ta có $h u \approx 0.078 < 1$, cận xấu nhất $\gamma_{20} \approx 0.085$ ($\approx 8.5\%$) — vẫn hợp lệ, khác với `naive_bf16` (điều kiện $N u < 1$ sai khi $N = 256$).
- Dự kiến sai số thực nghiệm lớn hơn `pairwise_fp16` xấp xỉ $8$ lần trên dữ liệu thường, nhưng tránh được tràn số nếu tích vượt $65{,}504$.

# Cộng Kahan (kahan)

Thuật toán Kahan sử dụng thêm biến bù sai số $c$ để ghi nhận phần sai số làm tròn sau mỗi phép cộng và hiệu chỉnh số hạng tiếp theo.
```python
def kahan_sum(values):
    s = fl(0)
    c = fl(0)
    for value in values:
        y = fl(value - c)
        t = fl(s + y)
        c = fl(fl(t - s) - y)
        s = t
    return s
```

**Đại lượng sai số.**

Gọi $p_i$ là tích thứ $i$ sau khi ép kiểu hai đầu vào và nhân ở FP16 hoặc BF16. Với $P=\sum_i p_i$ là tổng chính xác của dãy tích này, $\hat s$ là kết quả Kahan và $u$ là đơn vị làm tròn, cận sai số cộng dồn khi làm tròn gần nhất, không tràn hay hụt số, có dạng:

$$|\hat s-P|\leq \bigl(2u+O(Nu^2)\bigr)\sum_i|p_i|.$$
<p align="center">
  <sub><a href="https://nhigham.com/wp-content/uploads/2023/10/high93s.pdf#page=9">Higham, <em>The Accuracy of Floating Point Summation</em>, mục 3</a></sub>
</p>

Với $O(Nu^2) = u \times \gamma_N = u \cdot \frac{Nu}{1 - Nu} = \frac{Nu^2}{1 - Nu}$

$$\bigl(2u+O(Nu^2)\bigr) \approx 2u + \frac{Nu^2}{1 - Nu} \quad (\text{khi } Nu \ll 1)$$

Trong trường hợp xấu nhất bậc sai số tương đối là $O(u + N u^2)$ và trường hợp ngẫu nhiên 2 dấu là $O(u + \sqrt{N} u^2)$.

## FP16

- **Khi $Nu < 1$ ($N < 2048$):** Bổ đề Higham được đảm bảo. Với hệ số sai số xấp xỉ $f(N, u) = 2u + \frac{Nu^2}{1 - Nu}$, giá trị lớn nhất trong miền này xấp xỉ:
  $$f_{\max} = 2u + \frac{2047 u^2}{1 - 2047 u} \approx 1.0005.$$
- Trong phép tích vô hướng $\mathbf{w} \cdot \mathbf{x}$, nếu chia khối $N_{\text{block}} < 2048$ hoặc chạy trên dữ liệu ngẫu nhiên hai dấu với bậc sai số $O\bigl(u + \sqrt{N}u^2\bigr)$, sai số cộng dồn giữ ở mức phẳng và bị chặn dưới bởi sai số làm tròn bậc nhất cùng sai số lượng tử hóa đầu vào $O(u)$.
- Thí nghiệm nghịch: Mẫu $[M, \delta, -M, -\delta]$, chọn $M = 2048$ (tại đây $\text{ulp}(2048) = 2.0$), chọn $\delta = 0.5$ ($\delta < \frac{1}{2}\text{ulp}(M)$). Biến bù $c$ giữ lại trọn vẹn $-0.5$ và triệt tiêu đúng với $-\delta$ ở cuối chu kỳ, giữ $\hat s = 0$ (sai số bằng $0$ trên mọi $N$).
## BF16

- **Khi $Nu < 1$ ($N < 256$):** Bổ đề Higham được đảm bảo. Với hệ số sai số xấp xỉ $f(N, u) = 2u + \frac{Nu^2}{1 - Nu}$, giá trị lớn nhất trong miền này xấp xỉ:
  $$f_{\max} = 2u + \frac{255 u^2}{1 - 255 u} \approx 1.0039.$$
- Dự kiến sai số thực nghiệm lớn hơn FP16 xấp xỉ $8$ lần trên dữ liệu thường, nhưng tránh được hiện tượng tràn số (`Inf`) khi các tích trung gian vượt ngưỡng $65{,}504$.
- Thí nghiệm nghịch: Mẫu $[M, \delta, -M, -\delta]$, chọn tham số $M = 256$ (tại đây $\text{ulp}(256) = 2.0$), $\text{ulp}(10^5) = 512$, chọn $\delta = 0.5$ (với $M=256$). Biến bù $c$ bắt trọn phần lẻ bị rơi rớt và khử sạch với $-\delta$, duy trì $\hat s = 0$ ngay cả khi $M$ vượt ngưỡng $65{,}504$ của FP16.

# Dự đoán thứ hạng sai số và tách nguồn sai số

# Dự đoán độ phức tạp thời gian và độ dốc log-log
- **Lý thuyết:** Tất cả các phương án cộng (`naive`, `mixed`, `pairwise`, `kahan`) đều có độ phức tạp thời gian là **$O(N)$**, do đó từ $T(N) \approx c \cdot N^p \implies \log T(N) \approx p \log N + \log c$, dự đoán **độ dốc hồi quy log–log $p \approx 1.0$**.
  - `naive`, `mixed_fp16_fp32`, `mixed_bf16_fp32`: duyệt mảng 1 lượt, 1 phép cộng mỗi phần tử.
  - `mixed_int8_fp32`: thêm 1 lượt quét tìm $\max(|x|)$ để tính `scale`, vẫn là $O(N)$.
  - `kahan`: duyệt mảng 1 lượt nhưng mỗi bước có 4 phép cộng/trừ và biến bù $c$.
  - `pairwise` (khử đệ quy): tổng số phép cộng là $\frac{N}{2} + \frac{N}{4} + \dots + 1 = N - 1$, vẫn là $O(N)$.
- **Chênh lệch hằng số ẩn $c$:** `kahan` chậm nhất; `pairwise` có thêm chi phí cấp phát bộ nhớ để tạo list `next_level` ở mỗi tầng; `naive` và `mixed` nhanh hơn.
- **Độ lệch khi đo thực tế:** Độ dốc đo được có thể lệch nhẹ khỏi $1.0$ do tốc độ thông dịch Python, chi phí phụ cố định (khởi tạo tensor, gọi hàm) ở $N$ nhỏ và ảnh hưởng cache RAM ở $N$ lớn.

# Dự đoán dung lượng lưu trữ và bộ nhớ
- Mốc FP32: `data/resnet18_fp32.pt` $= 46\,836\,299$ byte ($\approx 46.8$ MB), gồm $\approx 11.69\times10^6$ tham số $\times 4$ byte cộng bộ đệm BatchNorm và khoảng $40$ KB phụ phí định dạng `torch.save`.
- Dự đoán khi lưu lại cùng `state_dict` ở các chế độ (ép kiểu mọi tensor số thực):
  - FP16: $\approx 23.4$ MB (khoảng $23.40$ đến $23.46$ MB), tỉ lệ so với FP32 $\approx 0.500$ (khoảng $0.500$ đến $0.505$);
  - BF16: **bằng FP16** (chênh dưới $0.01\%$, cùng $2$ byte mỗi phần tử);
  - INT8: $\approx 11.7$ đến $11.8$ MB (tỉ lệ $0.250$ đến $0.253$), trong đó phần hệ số tỉ lệ (scale) và các tensor BatchNorm giữ ở FP32 chỉ thêm dưới $1\%$.
- Dung lượng tệp tỉ lệ theo số byte mỗi phần tử, **không** đổi theo $N$ hay phương án tích luỹ; phương án tích luỹ chỉ đổi bộ nhớ đỉnh lúc tính. Với `naive`, bộ nhớ đỉnh phụ thêm là $O(N)$ (bản sao $w, x$ và mảng tích ở kiểu thấp) cộng $O(1)$ cho biến tích luỹ, nhỏ hơn dung lượng mô hình nhiều bậc.

# Dự đoán thí nghiệm nghịch
Dữ liệu mẫu: $w = [2048, 0.4, 0.4, -2048]$ lặp lại 256 lần, $x[i] = 1$ với mọi $i$. Tích vô hướng $<w, x>$ đúng bằng $204.8$.

Lý do chọn bộ dữ liệu này: $2048 = 2^{11}$ nên nửa bước lưới của $FP16$ ở mốc này là $1$, của $BF16$ là $8$ nên các phép cộng thực hiểu ở kiểu $FP16$ và $BF16$ đều sụp đổ.
## Pairwise
Tổng ra $0.0$ vì khi cộng hai phần tử kề nhau ở lượt đầu tiên, $2048$ được cộng với $0.4$, vì bước lưới ở mốc $2048$ của $FP16$ và $BF16$ đều lớn hơn hoặc bằng 1 nên xảy ra hiện tượng nuốt số, sai số tương đối là $100\%$.

# Dự đoán định lượng bất định (khoảng tin cậy đa hạt giống)
