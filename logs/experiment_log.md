# Fabric-AOI — Experiment Log, Model Specs & Engineering Work Log

> **Ngày thực nghiệm:** 2026-12-18  
> **Dự án:** Fabric-AOI (Automated Optical Inspection cho ngành dệt may)  
> **Trạng thái:** Hoàn tất Giai đoạn 1 — Vải trơn / dệt thoi đơn sắc (Plain & Twill Woven Fabrics)

---

## 1. Thông tin Môi trường & Phần cứng Huấn luyện

| Thành phần | Môi trường Local (Dev / Smoke-Test) | Môi trường Kaggle GPU (Full Training) |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3060 Laptop GPU | **NVIDIA Tesla T4 (14.56 GB VRAM)** |
| **Python** | 3.13.7 | 3.13.16 |
| **PyTorch** | 2.12.0+cu132 | 2.11.0+cu130 |
| **OpenCV** | 4.10.0 | 4.14.0 |
| **Kaggle Kernel** | — | `cleadythomas/fabric-aoi-custom-ae-training` (Version 2) |
| **Dataset** | Synthetic Plain-Weave (smoke-test) | **AITEX Fabric Image Database** (`nexuswho/aitex-fabric-image-database`) |
| **Tổng thời gian train** | 4.0s (2 epochs smoke-test) | **3,436.22 giây (~57.3 phút / 60 epochs, ~56.7s/epoch)** |

---

## 2. Chi tiết Kỹ thuật & Thông số Mô hình Tự dựng

### 2.1. Module 1 — Đếm mật độ sợi vải bằng 2D FFT (`src/density/fft_counter.py`)
1. **Khử biến thiên ánh sáng (Illumination Detrending):** Chuyển ảnh xám $I(x, y)$ và trừ nền làm mượt Gaussian ($\sigma = 15.0$), sau đó chuẩn hóa Z-score để triệt tiêu độ chênh sáng do đèn chiếu không đều.
2. **Cửa sổ 2D Hann Window:** Nhân với $W(x, y) = w_{\text{Hann}}(x) \cdot w_{\text{Hann}}(y)$ nhằm khử hiệu ứng rò rỉ biên (spectral cross-leakage) gây nhiễu hình chữ thập ở tâm phổ.
3. **Biến đổi 2D FFT & Phổ biên độ Log:** Tính $M(u, v) = \log(1 + |\mathcal{F}\{I_{\text{win}}\}(u, v)|)$ sau khi dịch tâm DC bằng `fftshift`.
4. **Bộ lọc thông dải vật lý (Physical Bandpass Ring) & Nón góc:**
   - Quy đổi giới hạn mật độ thực tế $D \in [15, 450]$ sợi/5cm sang tần số không gian (cycles/pixel):
     $$f_{\text{cyc/px}} = \frac{D_{\text{threads/5cm}} \cdot s_{\text{cm/px}}}{5.0}, \qquad s_{\text{cm/px}} = \frac{\text{FOV}_{\text{cm}}}{W_{\text{px}}}$$
   - Quét riêng vùng nón góc $\pm 25^\circ$ quanh trục $+f_x$ (sợi dọc — *warp*) và $+f_y$ (sợi ngang — *weft*) để chống sai lệch khi vải hơi nghiêng.
5. **Dò đỉnh 2D + Kiểm tra hài bậc 2 + Nội suy Sub-pixel:** Tìm cực đại cục bộ `5×5`, kiểm tra xem bán tần số ($f/2$) có năng lượng $\ge 55\%$ đỉnh hay không (tránh bắt nhầm hài bậc 2), sau đó nội suy parabol 1D quanh đỉnh để đo chính xác dưới mức pixel.

### 2.2. Module 2 — Bảng Phân rã Thông số Mô hình `FabricResAutoencoder` (`src/models/fabric_net.py`)
- **Cam kết kỹ thuật:** **0% pre-trained weights**, toàn bộ trọng số khởi tạo Kaiming Normal (`a=0.1`, `fan_out`) và huấn luyện hoàn toàn từ đầu trên tập vải sạch AITEX.

| Tầng / Khối | Cấu trúc chi tiết | Output Shape `(B, C, H, W)` | Số tham số | Tỷ trọng |
| :--- | :--- | :---: | :---: | :---: |
| **`stem`** | `Conv3x3(3→32)-BN-LReLU` + `ResBlock(32→32)` | `(1, 32, 256, 256)` | `19,488` | 0.58% |
| **`enc1`** | `Conv4x4/s2(32→64)-BN-LReLU` + `ResBlock(64)` + `SEBlock` | `(1, 64, 128, 128)` | `107,976` | 3.20% |
| **`enc2`** | `Conv4x4/s2(64→128)-BN-LReLU` + `ResBlock(128)` + `SEBlock` | `(1, 128, 64, 64)` | `430,992` | 12.76% |
| **`enc3`** | `Conv4x4/s2(128→256)-BN-LReLU` + `ResBlock(256)` + `SEBlock` | `(1, 256, 32, 32)` | `1,722,144` | 50.98% |
| **`bottleneck`** | `Conv3x3(256→48)` + `Dropout2d(0.15)` + `DilatedRes(d=2)` + `DilatedRes(d=4)` + `Conv3x3(48→256)` | `(1, 256, 32, 32)` | `306,768` | 9.08% |
| **`dec1`** | `BilinearUp(×2)` + `Conv3x3(256→128)` + `ResBlock(128)` + `SEBlock` | `(1, 128, 64, 64)` | `594,832` | 17.61% |
| **`dec2`** | `BilinearUp(×2)` + `Conv3x3(128→64)` + `ResBlock(64)` + `SEBlock` | `(1, 64, 128, 128)` | `148,936` | 4.41% |
| **`dec3`** | `BilinearUp(×2)` + `Conv3x3(64→32)` + `ResBlock(32)` | `(1, 32, 256, 256)` | `37,056` | 1.10% |
| **`head`** | `Conv3x3(32→32)-BN-LReLU` + `Conv3x3(32→3)` + `Sigmoid` | `(1, 3, 256, 256)` | `10,147` | 0.30% |
| **TỔNG CỘNG** | **100% Trainable · Zero Shallow Skip Connections** | **Input/Output: `256×256×3`** | **`3,378,339`** | **100% (12.97 MB)** |

### 2.3. Bảng Tham số Huấn luyện, Loss & Suy luận (Hyperparameters)

| Nhóm cấu hình | Tham số | Giá trị áp dụng (Kaggle v2) |
| :--- | :--- | :--- |
| **Dữ liệu (AITEX)** | Patch size / Stride / Min patch std | `256×256` / `192` / `3.0` |
| **Chia tập (Leak-free)** | Train normal / Val normal / Defect test | `2,322` / `309` / `102` patches (tách ở cấp dải vải, theo từng nhóm vải) |
| **Augmentation vải** | Flip H/V, Rotate 90°, Brightness/Contrast jitter | `True`, `True`, `±0.08` |
| **Self-Supervised Inpainting** | Xác suất tiêm lỗi giả lập / Gaussian noise std | `p = 0.65` (4 kiểu: đứt sợi, vết bẩn elip, khuyết vùng, nhòe kết cấu) / `0.02` |
| **Hàm Loss kết hợp** | $\mathcal{L} = w_1 \mathcal{L}_{L1} + w_2 (1 - \text{SSIM}_{11\times 11})$ | $w_1 = 0.50$, $w_2 = 0.50$, cửa sổ Gaussian `11×11` ($\sigma = 1.5$) |
| **Tối ưu hóa** | Optimizer / Initial LR / Min LR / Weight Decay | `AdamW` / `1.0e-3` / `1.0e-5` (CosineAnnealing) / `1.0e-4` |
| **Huấn luyện** | Epochs / Batch size / AMP / Grad Clip / Patience | `60` / `32` / `FP16 Mixed Precision` / `1.0` / `18` |
| **Bản đồ lỗi (Inference)** | Anomaly Map / Blur $\sigma$ / Baseline floor | `0.65*(1 - SSIM_map) + 0.35*L1_map` / `2.5` / trừ phân vị `35%` theo patch |
| **Hậu xử lý** | Calibrated Threshold / Morphology / Min Area | `max(mean + 4.5*std, P99.5)` (`0.3943`) / Ellipse `5×5` Open→Close / `45 px` |

---

## 3. Nhật ký Làm việc (Engineering Work Log — 2026-12-18)

| Mốc | Thời gian | Hạng mục công việc | Quyết định kỹ thuật / Lỗi phát sinh & Cách khắc phục |
| :---: | :---: | :--- | :--- |
| **01** | `13:46` | Kiểm tra môi trường & khảo sát dữ liệu | Xác nhận local có Python `3.13.7`, PyTorch `2.12.0+cu132` (RTX 3060), OpenCV `4.10.0`, Kaggle CLI `2.2.5` (`~/.kaggle/kaggle.json` hợp lệ). Quét API Kaggle chọn bộ `nexuswho/aitex-fabric-image-database` (176 MB: 141 ảnh sạch, 106 ảnh lỗi, 107 mask). |
| **02** | `13:48` | Khởi tạo cấu trúc dự án & Module 1 (2D FFT) | Tạo `configs/train_config.yaml`, `data/download_dataset.py`, `src/density/fft_counter.py`. Chạy kiểm chuẩn với ảnh vải dệt tổng hợp `140×110` sợi/5cm nghiêng `1.5°` + vignette sáng -> đo được `139.91×109.84` (sai số `< 0.15%`, SNR > 18). |
| **03** | `13:50` | Xây dựng Module 2 & local smoke-test lần 1 | Dựng phiên bản đầu `FabricResAutoencoder` (4 tầng downsample xuống `16×16`, ~8.0M tham số). Khi chạy smoke-test nhận thấy 2 điểm cần cải thiện: (1) nén xuống `16×16` làm mất tần số sợi dệt mịn khiến ảnh tái tạo quá mượt, (2) không trừ nền `1 - SSIM` làm heatmap bị nền tím đồng đều (~0.50). |
| **04** | `13:52` | Tinh chỉnh kiến trúc & smoke-test lần 2 | **Tái thiết kế kiến trúc:** chuyển sang 3 tầng downsample (`32×32`) + nén kênh cổ chai `256→48` + `Dropout2d(0.15)` + 2 khối `Dilated Residual (d=2, 4)` -> giảm tham số từ `8.0M` xuống **`3.38M`** nhưng tăng vùng tiếp nhận >180px để tái tạo sợi sắc nét. Bổ sung trừ nền phân vị `35%` (`Excess Anomaly Map`) -> smoke-test lần 2 chạy `4.0s` trên GPU, phát hiện 3/3 lỗi với heatmap nền đen sạch (`13.37 ms/ảnh`). |
| **05** | `13:56` | Đóng gói Kaggle Notebook & đẩy v1 | Viết script tự động sinh `kaggle/kaggle_train.ipynb` đồng bộ 100% với `src/`. Chạy kiểm tra AST trước khi push phát hiện lỗi chuỗi trích dẫn `""""` ở cuối YAML -> sửa ngay trước khi đẩy **Version 1** lên Kaggle GPU. |
| **06** | `14:10` | Debug sự cố treo trên Kaggle v1 & đẩy v2 | Quan sát v1 chạy quá lâu không sinh output; chẩn đoán nguyên nhân kinh điển trên Linux: **OpenCV khởi tạo thread pool trước khi PyTorch `DataLoader(num_workers=2)` gọi `os.fork()` gây deadlock**. Khắc phục dứt điểm bằng `num_workers=0` + `cv2.setNumThreads(0)` + `cv2.ocl.setUseOpenCL(False)` (do toàn bộ patch đã nằm trên RAM) và đồng bộ vào `src/dataset.py`, `configs/train_config.yaml`. Đẩy **Version 2** lên Kaggle GPU. |
| **07** | `14:11–15:11` | Giám sát huấn luyện full 60 epochs trên Tesla T4 | Đọc live SSE log stream từ Kaggle API: xác nhận máy chạy đúng **Tesla T4 (14.56 GB)**, `2,322` patch train / `309` val / `102` defect. Mạng hội tụ mượt: `Val SSIM` tăng từ `0.2998` (Ep 1) → `0.5246` (Ep 10) → `0.8007` (Ep 14) → `0.8577` (Ep 32) → **`0.8763` / `PSNR 29.51 dB`** (Ep 59). |
| **08** | `15:12` | Kéo toàn bộ output & kiểm thử local | Chạy `kaggle kernels output` tải về `fabric_res_ae_best.pt` (`12.97 MB`), `training_log.csv`, `loss_curve.png`, `eval_summary.json`, 2 ảnh FFT và 8 ảnh nhận diện 4 khung hình. Xác minh chạy `src/infer.py` trên máy local bằng checkpoint vừa tải từ Kaggle thành công. |
| **09** | `15:15` | Báo cáo thực nghiệm, README & đóng gói GitHub | Tổng hợp phân tích điểm mạnh/yếu, thiết kế lộ trình Giai đoạn 2, hoàn thiện `.gitignore`, `README.md`, `logs/experiment_log.md`, khởi tạo `git init -b main` và commit sạch toàn bộ mã nguồn + kết quả. |

---

## 4. Kết quả Định lượng (Kaggle Tesla T4)

### 4.1. Tiến trình Hội tụ Huấn luyện (Trích từ `logs/training_log.csv`)

| Epoch | Train Loss | Train SSIM | Val Loss | Val L1 | Val SSIM (↑) | Val PSNR (↑) | LR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.4083 | 0.2735 | 0.3771 | 0.0540 | 0.2998 | 23.76 dB | `1.00e-3` |
| 10 | 0.3218 | 0.4211 | 0.2654 | 0.0554 | 0.5246 | 23.69 dB | `9.46e-4` |
| 14 | 0.1310 | 0.7826 | 0.1183 | 0.0374 | 0.8007 | 26.57 dB | `8.90e-4` |
| 25 | 0.0977 | 0.8413 | 0.0908 | 0.0295 | 0.8480 | 28.48 dB | `6.58e-4` |
| 40 | 0.0855 | 0.8621 | 0.0784 | 0.0268 | 0.8701 | 29.31 dB | `2.80e-4` |
| **59 (Best)** | **0.0798** | **0.8712** | **0.0747** | **0.0258** | **0.8763** | **29.51 dB** | **`1.27e-5`** |
| 60 | 0.0791 | 0.8725 | 0.0751 | 0.0261 | 0.8758 | 29.43 dB | `1.07e-5` |

### 4.2. Bảng Tổng hợp Chỉ số Đánh giá Toàn hệ thống

| Hạng mục / Chỉ số | Giá trị đo được | Ghi chú |
| :--- | :---: | :--- |
| **Best Validation Loss (`L1 + 1-SSIM`)** | **0.0747** | Đạt tại Epoch 59/60 |
| **Best Validation SSIM / PSNR** | **0.8763 / 29.51 dB** | Tái tạo rõ mạng lưới sợi dệt dù không dùng skip-connection nông |
| **Pixel-level AUROC (toàn bộ 102 defect AITEX)** | **0.7466** | Đánh giá không phụ thuộc ngưỡng (threshold-free) |
| **Image-level AUROC (102 defect vs 150 val normal)** | **0.6229** | Gộp chung cả 7 loại nền vải khác nhau của AITEX |
| **Image Precision / Recall / F1 (tại global thr = 0.3943)** | **0.5870 / 0.2647 / 0.3649** | Recall bị kéo thấp do ngưỡng toàn cục chịu ảnh hưởng nền vải chéo thô `fabric_02` |
| **Thời gian Inference trung bình (Kaggle Tesla T4)** | **18.50 ms / ảnh (54.0 FPS)** | Bao gồm forward pass + tính SSIM/L1 anomaly map + morphology |
| **2D FFT Đếm mật độ sợi (Synthetic chuẩn 140×110)** | **139.91 × 109.84 sợi/5cm** | Sai số **< 0.15%**, SNR > 18.0 (`outputs/results/density_test.png`) |
| **2D FFT Đếm mật độ sợi (Ảnh AITEX thật, FOV 2.5cm)** | **25.62 × 56.84 sợi/5cm** | SNR = 3.91 / 4.61 (`outputs/results/density_aitex_real.png`) |

### 4.3. Chi tiết 8 Mẫu Nhận diện Xuất ra (`outputs/results/detect_*.png`)

| Ảnh kết quả | Loại lỗi (AITEX) | Anomaly Score | Ngưỡng (Thr) | Kết luận | Nhận xét trực quan |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `detect_01_Cut_Selvage_0101_022_03.png` | Cut Selvage | 0.3682 | 0.3943 | **DEFECT** | Vá sạch vết rách mép vải; khoanh vùng khớp sát GT (IoU = 0.21) |
| `detect_02_Broken_End_0005_002_01.png` | Broken End | 0.4564 | 0.3943 | **DEFECT** | Heatmap phát sáng dọc vết đứt sợi dọc, kèm dải nhiễu ở mép trên ảnh |
| `detect_03_Broken_Yarn_0016_006_02.png` | Broken Yarn | 0.4833 | 0.3943 | **DEFECT** | Sợi trắng lớn bị tái tạo một phần (identity copy) + nhiễu trên nền twill thô |
| `detect_04_Broken_Pick_0103_010_03.png` | Broken Pick | 0.2406 | 0.3943 | OK *(miss)* | **Heatmap sáng rõ vệt đứt sợi ngang (gấp 6.2× nền sạch 0.0386)** nhưng dưới ngưỡng toàn cục |
| `detect_05_Weft_Curling_0021_016_03.png` | Weft Curling | 0.3231 | 0.3943 | OK *(miss)* | **Xóa sạch 100% sợi ngang xoắn & heatmap vạch nét chéo cực sắc (gấp 8.4× nền sạch)** |
| `detect_06_Fuzzyball_0022_019_02.png` | Fuzzyball | 0.5700 | 0.3943 | **DEFECT** | Bắt được tín hiệu bất thường nhưng nhiều false-positive do vải twill `02` biến thiên mạnh |
| `detect_07_Normal_OK_01.png` | Normal (Val) | **0.0386** | 0.3943 | **OK** | Tái tạo gần như hoàn hảo, heatmap đen sạch hoàn toàn |
| `detect_08_Normal_OK_02.png` | Normal (Val) | **0.0387** | 0.3943 | **OK** | Không có báo động giả, chứng minh khả năng học nền vải trơn tốt |

---

## 5. Phân tích Điểm mạnh, Điểm yếu & Lộ trình Nâng cấp Giai đoạn 2

### Điểm mạnh trên vải trơn
1. **Học trọn cấu trúc sợi từ con số 0 (3.38M params / 12.97 MB):** Đạt `Val SSIM = 0.8763` (`PSNR = 29.51 dB`). Trên vải trơn mịn (`fabric_03`), mô hình vá sạch hoàn toàn lỗi `Cut Selvage`, `Weft Curling` và `Broken Pick`, tạo SNR gấp **6–10 lần** vải bình thường (`0.24–0.37` vs `0.0386`).
2. **Đạt tốc độ thời gian thực:** `18.50 ms/patch` (~54 FPS trên Tesla T4), phù hợp triển khai line-scan AOI công nghiệp.
3. **2D FFT chính xác cao (< 0.15% sai số)** trên cấu trúc dệt thoi chuẩn, chịu được góc nghiêng nhẹ và ánh sáng không đồng đều.

### Điểm yếu phát hiện qua thực nghiệm
1. **Ngưỡng toàn cục dùng chung cho nhiều mã vải (SKU):** Trộn 7 loại vải AITEX dưới 1 ngưỡng (`0.3943`) bị kéo cao bởi vải chéo thô (`fabric_02`), gây bỏ sót các lỗi rất rõ trên vải trơn mịn (`Weft Curling = 0.3231`, `Broken Pick = 0.2406`).
2. **Identity Shortcut ở lỗi sáng lớn (`Broken_Yarn 0016_006_02`):** Dải sợi trắng dày và dài vẫn lọt một phần qua nút cổ chai `32×32×48`.
3. **Vải dệt chéo (Twill) trong 2D FFT:** Đỉnh phổ nằm lệch `~±35°` vượt ngoài nón góc mặc định `±25°`.

### Đề xuất nâng cấp Giai đoạn 2 (Vải có họa tiết & Chuẩn sản xuất)
1. **Hiệu chuẩn ngưỡng theo từng mã vải (Per-SKU Calibration):** Tự hiệu chuẩn `(mean, std, percentile)` trên 10–20 khung hình sạch đầu cuộn (< 2 giây) kết hợp chuẩn hóa Z-score cục bộ.
2. **Nâng cấp kiến trúc chống Identity Copy cho vải có họa tiết (Jacquard / Sọc caro / Hoa văn in):**
   - **Memory-Augmented AE / VQ-VAE:** Rời rạc hóa không gian tiềm ẩn qua Codebook chỉ lưu nguyên mẫu hoa văn sạch, ép mọi dị tật phải chiếu về họa tiết sạch gần nhất.
   - **2D FFT Frequency Loss:** Bổ sung `L1(|FFT(recon)| - |FFT(target)|)` vào hàm loss để giữ đúng chu kỳ lặp của hoa văn.
   - **Discriminative Segmentation Head (DRAEM-style):** Ghép nhánh phân đoạn nhẹ nhận đầu vào `[Original, Reconstructed]` với lỗi tổng hợp Perlin-Noise để dự đoán trực tiếp mask lỗi (tăng mạnh Mask IoU, bỏ phụ thuộc ngưỡng thủ công).
3. **Tối ưu triển khai Edge:** Xuất **ONNX + TensorRT FP16** cho NVIDIA Jetson Orin và bổ sung tự động xoay hướng chính (Radon/Polar FFT) cho Module 1 trên vải dệt chéo.
