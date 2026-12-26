# bresc-lab

Mô hình hữu hạn **chính xác** (số hữu tỉ `Fraction`, thư viện chuẩn thuần)
của remasking trong masked diffusion kiểu BReSC, tự hình thức hoá từ
abstract của bài
[MCMC-Guided Remasking for Discrete Diffusion: Bias-Controlled Parallel Inference](https://arxiv.org/abs/2612.39913)
(Yuchen Lou, Xiaotian Wang, Minshuo Chen, Chang-Han Rhee,
arXiv:2612.39913, nộp 23/12/2026).

> Chỉ đọc abstract. Sampler BReSC gốc, chứng minh của bài báo và benchmark
> OpenWebText/LLaDA **không** được tái lập ở đây. Mọi con số dưới đây là
> của mô hình nhỏ tự định nghĩa trong repo.

## Mô hình

- Trạng thái: chuỗi nhị phân `x ∈ {0,1}^n`, `n = 1..4`. Đích
  `π(x) ∝ Π_i h_i(x_i) · Π_{i<j} J_ij^[x_i = x_j]` (kiểu Ising), mọi tham
  số là `Fraction`.
- Denoiser lý tưởng hoá: refill một tọa độ đã remask lấy mẫu từ conditional
  thật `p_i(·|x_-i)`; biến thể lỗi model trộn conditional với uniform.
- Kernel (ma trận chuyển exact): Gibbs random-scan / systematic, Gibbs
  song song (mọi tọa độ cập nhật đồng thời từ ngữ cảnh cũ), remasking
  tuần tự với xác suất remask `ρ_i(x)` thuộc các họ: ngây thơ theo độ tin
  cậy `ρ = 1 − p_i(x_i|x_-i)`, ngây thơ theo danh tính token, cân bằng
  `ρ = u_i/(u_i+c)` với `u_i = 1 − Σ_v p_i(v|x_-i)²` (chỉ phụ thuộc ngữ
  cảnh), hằng số; remasking song song; cập nhật block một tập con tọa độ;
  hỗn hợp lồi các kernel.
- Phân phối dừng giải exact bằng khử Gauss `Fraction`; đo TV tới `π` và
  detailed-balance residual `max |π(x)P(x,y) − π(y)P(y,x)|`.

## Phát hiện chính (exact, census/ma trận chuyển)

- **Điều kiện cân bằng là sắc**: kernel remask một tọa độ thỏa detailed
  balance ⟺ `ρ_i(x)` không phụ thuộc token hiện tại `x_i` khi cố định ngữ
  cảnh `x_-i` (vì `π(x)p_i(y_i|x_-i)` đối xứng theo `x_i, y_i`). Census
  300 bảng `ρ` ngẫu nhiên (n=2): tương đương đúng 300/300, 0 vi phạm;
  200 bảng chỉ-theo-ngữ-cảnh đều DB residual đúng 0. Remask theo độ tin
  cậy vi phạm điều kiện này — đó là drift bias.
- **Drift không cần coupling**: đích độc lập nhưng lệch marginal, Gibbs
  song song exact (TV dừng 0) trong khi remask ngây thơ theo độ tin cậy
  lệch TV 0,2200. Với n=1, odds dừng đúng bằng `ρ(0)p(1)/(ρ(1)p(0))`
  (đích odds 3, remask token 1 gấp ba token 0 → odds dừng 1).
- **Làm chậm remask ngây thơ không giảm drift chút nào**: nhân `ρ` với
  `b` cho kernel lazy đúng `(1−b)I + bP` (kiểm chứng exact từng phần tử)
  — cùng phân phối dừng TV 0,2458 ở chuỗi n=3 J=4 với mọi `b`, chỉ trộn
  chậm hơn; DB residual co theo `b` nên residual nhỏ không có nghĩa bias
  nhỏ. Chỉ phần cân bằng cộng thêm mới pha loãng được drift:
  `ρ = 1/2 + b(1−conf)`, TV dừng 0 → 0,0315 → 0,0557 → 0,0908 khi
  `b = 0, 1/8, 1/4, 1/2`.
- **Cân bằng chữa drift, không chữa staleness**: remask cân bằng tuần tự
  exact mọi J, nhưng bản song song vẫn lệch TV 0,0760/0,0922/0,0724 tại
  J=2/4/9. Gibbs song song lệch 1/6, 3/10, 2/5 — tăng theo coupling;
  remask ngây thơ tuần tự không đơn điệu (0,1956 → 0,2458 → 0,1658) vì
  coupling mạnh làm độ tin cậy cao, ít remask nhầm hơn.
- **Suppress cập nhật song song chỉ giảm bias tuyến tính**: remask song
  song mỗi tọa độ xác suất `q`, TV dừng 0,3000/0,0738/0,0307/0,0142/
  0,0068 tại `q = 1, 1/2, 1/4, 1/8, 1/16` — tỉ lệ TV/q tiến về ~0,11,
  không phải `q²`, vì tốc độ trộn cũng chậm đi theo `q`. Giảm song song
  mua bias rẻ hơn đúng theo hệ số làm chậm, không có bữa trưa miễn phí.
- **Cập nhật cùng nhau tọa độ nào mới quan trọng**: chuỗi n=4 J=4, chọn
  ngẫu nhiên một lớp màu `{0,2}` hoặc `{1,3}` (2 cập nhật/bước) exact
  hoàn toàn (TV dừng 0, DB residual 0), trong khi mỗi tọa độ cập nhật độc
  lập `q=1/2` (kỳ vọng cũng 2 cập nhật/bước) lệch TV 0,0893. Block
  2-màu: TV 0,3960 → 0,0476 → 0,0033 sau 2 sweep, so cao nguyên song
  song toàn bộ 0,3960.
- **Hướng phân bổ đảo ngược khi song song**: ở ngân sách remask kỳ vọng
  ~2/vòng, phân bổ theo bất định (cân bằng) trộn tuần tự nhanh hơn hằng
  số một chút (TV@10 0,0133 so 0,0135) nhưng bias dừng song song tệ hơn
  (0,1250 so 0,1156), và phân bổ ngược — suppress tọa độ bất định khi
  cập nhật song song — tốt nhất (0,0950). Tọa độ bất định chính là tọa độ
  liên kết mạnh; remask chúng đồng thời là nguồn staleness.
- **Remask ngây thơ có điểm dừng tối ưu**: từ khởi tạo tích marginal, TV
  của remask ngây thơ giảm xuống 0,0321/0,0395/0,0269/0,0190 tại bước
  2/3/5/6 (J=2/4/9/16) rồi tăng ngược lên cao nguyên dừng
  0,1956/0,2458/0,1658/0,1064. Thêm vòng remask sau điểm tối ưu làm kết
  quả tệ đi; bản cân bằng giảm đơn điệu về 0.
- **Drift có thể triệt tiêu lỗi denoiser**: conditional trộn uniform tỉ
  lệ `eps`, Gibbs/balanced lệch tăng theo `eps` (0,2352 tại `eps=1/2`)
  trong khi remask ngây thơ giảm (0,2458 → 0,1325) và thắng từ
  `eps ≳ 1/3` — bias kéo về token tự tin bù bias kéo về uniform. Song
  song luôn tệ nhất (0,3675 tại `eps=1/2`).
- **DB residual không xếp hạng được bias**: Gibbs systematic có residual
  0,0240 lớn hơn Gibbs song song 0,0226 (J=4) nhưng exact, còn song song
  lệch TV 0,3000. Census 120 đích hữu tỉ ngẫu nhiên n=3: song song tệ hơn
  ngây thơ 51/120, ngây thơ tệ hơn 69/120 (max TV 0,6575 so 0,3429);
  remask cân bằng song song thắng cả hai ở 119/120 mỗi phía.
- **Hiện tượng đối xứng che giấu transient**: chuỗi đối xứng n=3 J=4,
  systematic chạm đúng `π` sau 2 sweep và Gibbs song song chạm phân phối
  dừng ngay bước đầu từ khởi tạo tích marginal; thêm trường lệch phá cả
  hai (TV sau 2 sweep 0,0091, không còn exact). Benchmark đối xứng làm
  sampler trông hội tụ nhanh hơn thật.

## Chạy

```bash
python3 -m unittest discover -s tests   # 18 test
python3 -m benchmarks.bench             # 10 bảng, ~1-2 giây
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact rational model of remasking samplers for masked diffusion,
self-formalised from the BReSC abstract (arXiv:2612.39913; abstract only,
no reproduction of the paper's sampler or benchmarks). Binary sequences
with Ising-type rational targets; exact transition matrices for
sequential/parallel Gibbs and naive vs entropy-balanced remasking;
stationary laws by exact Gaussian elimination. Findings: detailed balance
holds iff the remask probability is context-only (census-verified);
slowing naive remasking is exactly lazification and does not reduce drift
bias; staleness suppression reduces stationary bias only linearly in the
update probability; updating an independent set is exact at the same
expected update count where independent per-coordinate updates are biased;
uncertainty-weighted allocation helps sequential mixing slightly but hurts
parallel bias, where suppressing uncertain coordinates wins; naive
remasking has a finite optimal stopping point before drifting to its
biased stationary law, and its drift can cancel denoiser model error
beyond a crossover noise level.

## Giấy phép

MIT — xem `LICENSE`.
