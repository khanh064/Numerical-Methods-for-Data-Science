# Đánh giá bậc sai số
Ta sẽ đánh giá dựa trên $fl(a + b) = (a + b)(1 + \delta)$ với $|\delta| \leq u = 2^{-11}$

# Cộng tuần tự (naive\_fp16)

Cứ sau mỗi phép cộng thứ $k$, toàn bộ tổng tích luỹ hiện tại bị nhân thêm hệ số $(1 + \delta_k)$ với $|\delta_k| \leq u$:
- Bước 1: $\hat{s}_2 = (x_1 + x_2)(1 + \delta_2)$
- Bước 2: $\hat{s}_3 = (\hat{s}_2 + x_3)(1 + \delta_3) = x_1(1+\delta_2)(1+\delta_3) + x_2(1+\delta_2)(1+\delta_3) + x_3(1+\delta_3)$
- Lặp lại đến bước $N - 1$, ta thu được:

$$\hat{s}_N = x_1 \prod_{k = 2}^{N} (1 + \delta_k) + \sum_{i = 2}^{N} x_i \prod_{k = i}^{N} (1 + \delta_k)$$

Ta thấy $x_1$ và $x_2$ cùng tham gia từ phép cộng đầu tiên nên đều chịu sai số làm tròn đúng $N - 1$ lần, $x_3$ chịu $N - 2$ lần, ..., và $x_N$ chịu $1$ lần.

Áp dụng bất đẳng thức $\left|\prod_{k=1}^{m}(1 + \delta_k) - 1\right| \leq \gamma_m = \frac{m u}{1 - m u} \approx m u$ (với $m u \ll 1$), ta có cận trên sai số trong trường hợp xấu nhất:

$$|\hat{s}_N - s_N| \leq \gamma_{N - 1} \sum_{i = 1}^{N} |x_i| \approx (N - 1) u \sum_{i = 1}^{N} |x_i|$$

Do đó bậc sai số tương đối trong trường hợp xấu nhất là $O(N \cdot u)$ (với dữ liệu ngẫu nhiên hai dấu như trọng số ResNet-18, các sai số làm tròn triệt tiêu một phần nên sai số thực nghiệm trung bình dự kiến tăng chậm hơn, ở mức $O(\sqrt{N} \cdot u)$)., cụ thể:

# Cộng theo cặp (pairwise\_fp16)
Mỗi lần đệ quy, mảng $N$ phần tử được chia đôi thành hai nửa bằng nhau, do khi thực hiện phép cộng từ lá lên gốc của cây đệ quy, mỗi phần tử sẽ tham gia vào phép cộng khoảng $log_2(N)$ lần