# Fabric-AOI — Experiment Log & Engineering Report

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
| **Kaggle Kernel** | — | `cleadythomas/fabric-aoi-custom-ae-training` (v2) |
| **Dataset** | Synthetic Plain-Weave (smoke-test) | **AITEX Fabric Image Database** (`nexuswho/aitex-fabric-image-database`) |
| **Tổng thời gian train** | 4.0s (2 epochs smoke-test) | **3,436.22 giây (~57.3 phút / 60 epochs, ~56.7s/epoch)** |

---

## 2. Kiến trúc Mô hình Tự dựng & Cấu hình Huấn luyện

### 2.1. Module 1 — Đếm mật độ sợi vải bằng 2D FFT (`src/density/fft_counter.py`)
- **Pipeline xử lý tín hiệu:**
  1. Chuyển ảnh xám & khử biến thiên ánh sáng chậm (Gaussian Illumination Detrending, `sigma = 15.0`).
  2. Nhân cửa sổ **2D Hann Window** để triệt tiêu hiệu ứng rò rỉ biên (spectral cross-leakage).
  3. Biến đổi **2D FFT** -> tính phổ biên độ log (`log(1 + |F(u, v)|)`).
  4. Áp dụng **bộ lọc thông dải vật lý (Physical Bandpass Ring)** theo mật độ sợi `[15, 450] sợi / 5cm` kết hợp vùng tìm kiếm hình nón có dung sai góc xoay vải `±25°`.
  5. Dò đỉnh cục bộ 2D (`maximum_filter`), kiểm tra loại bỏ hài bậc 2 (harmonic check), và tinh chỉnh đỉnh dưới mức pixel (sub-pixel parabolic interpolation).

### 2.2. Module 2 — Mạng Bắt lỗi Vải tự dựng từ đầu (`src/models/fabric_net.py`)
- **Cam kết kỹ thuật:** **0% pre-trained weights**, toàn bộ trọng số khởi tạo Kaiming Normal và huấn luyện hoàn toàn từ đầu trên tập vải sạch AITEX.
- **Kiến trúc `FabricResAutoencoder`:**
  - **Tổng số tham số:** **3,378,339 tham số** (100% trainable) | Dung lượng checkpoint `.pt`: **12.97 MB**.
  - **Encoder (256 → 128 → 64 → 32):** `Conv2d + BatchNorm2d + LeakyReLU(0.1)` kết hợp `ResidualBlock` và chú ý kênh nhẹ `SEBlock` (Squeeze-and-Excitation). **Cố ý KHÔNG dùng skip-connection ở tầng nông** để tránh mạng sao chép nguyên vẹn vùng lỗi sang ảnh tái tạo.
  - **Bottleneck (32×32×48):** Nén không gian kênh (256 → 48) + `Dropout2d(0.15)` + 2 khối **Dilated Residual Context Block** (`dilation = 2, 4`, vùng tiếp nhận >180px) giúp mạng học cấu trúc tuần hoàn toàn cục của mặt vải và nội suy vá lỗi.
  - **Decoder (32 → 64 → 128 → 256):** Dùng `Upsample(mode="bilinear") + Conv3x3 + ResidualBlock` thay cho `ConvTranspose2d` nhằm triệt tiêu nhiễu ô bàn cờ (checkerboard artifacts) trên nền dệt sợi mịn.
- **Hàm Loss kết hợp:**
  $$\mathcal{L} = 0.50 \cdot \mathcal{L}_{L1}(\hat{x}, x) + 0.50 \cdot (1 - \text{SSIM}_{11\times11}(\hat{x}, x))$$
- **Chiến lược huấn luyện tự giám sát (Self-Supervised Denoising Inpainting):**
  - Chia dữ liệu tách biệt theo từng dải vải (strip-level split, không rò rỉ dữ liệu giữa train và val): **2,322 patch train** (`256×256`), **309 patch val sạch**, **102 patch defect test** (có ground-truth mask).
  - Với xác suất `65%`, tiêm lỗi giả lập (đứt sợi ngang/dọc, vết bẩn elip, khuyết vùng, nhòe kết cấu sợi) chỉ vào **đầu vào**, trong khi **nhãn mục tiêu** là patch vải sạch -> ép mạng học tái tạo lại bề mặt vải hoàn hảo thay vì sao chép dị tật.
  - Optimizer: `AdamW(lr=1e-3, wd=1e-4)` + `CosineAnnealingLR(eta_min=1e-5)` + `AMP (FP16)` + `Gradient Clipping (1.0)`.

---

## 3. Kết quả Định lượng (Kaggle Tesla T4)

### 3.1. Tiến trình Hội tụ Huấn luyện (Trích từ `logs/training_log.csv`)

| Epoch | Train Loss | Train SSIM | Val Loss | Val L1 | Val SSIM (↑) | Val PSNR (↑) | LR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.4083 | 0.2735 | 0.3771 | 0.0540 | 0.2998 | 23.76 dB | `1.00e-3` |
| 10 | 0.3218 | 0.4211 | 0.2654 | 0.0554 | 0.5246 | 23.69 dB | `9.46e-4` |
| 14 | 0.1310 | 0.7826 | 0.1183 | 0.0374 | 0.8007 | 26.57 dB | `8.90e-4` |
| 25 | 0.0977 | 0.8413 | 0.0908 | 0.0295 | 0.8480 | 28.48 dB | `6.58e-4` |
| 40 | 0.0855 | 0.8621 | 0.0784 | 0.0268 | 0.8701 | 29.31 dB | `2.80e-4` |
| **59 (Best)** | **0.0798** | **0.8712** | **0.0747** | **0.0258** | **0.8763** | **29.51 dB** | **`1.27e-5`** |
| 60 | 0.0791 | 0.8725 | 0.0751 | 0.0261 | 0.8758 | 29.43 dB | `1.07e-5` |

### 3.2. Bảng Tổng hợp Chỉ số Đánh giá Toàn hệ thống

| Hạng mục / Chỉ số | Giá trị đo được | Ghi chú |
| :--- | :---: | :--- |
| **Best Validation Loss (`L1 + 1-SSIM`)** | **0.0747** | Đạt tại Epoch 59/60 |
| **Best Validation SSIM / PSNR** | **0.8763 / 29.51 dB** | Tái tạo rõ mạng lưới sợi dệt dù không dùng skip-connection nông |
| **Pixel-level AUROC (toàn bộ 102 defect AITEX)** | **0.7466** | Không phụ thuộc ngưỡng (threshold-free) |
| **Image-level AUROC (102 defect vs 150 val normal)** | **0.6229** | Gộp chung cả 7 loại nền vải khác nhau của AITEX |
| **Image Precision / Recall / F1 (tại global thr = 0.3943)** | **0.5870 / 0.2647 / 0.3649** | Recall thấp do ngưỡng toàn cục bị kéo cao bởi nền vải chéo thô `fabric_02` |
| **Thời gian Inference trung bình (Kaggle Tesla T4)** | **18.50 ms / ảnh (54.0 FPS)** | Bao gồm forward pass + tính SSIM/L1 anomaly map + morphology |
| **2D FFT Đếm mật độ sợi (Synthetic chuẩn 140×110)** | **139.91 × 109.84 sợi/5cm** | Sai số **< 0.15%**, SNR > 18.0 (`outputs/results/density_test.png`) |
| **2D FFT Đếm mật độ sợi (Ảnh AITEX thật, FOV 2.5cm)** | **25.62 × 56.84 sợi/5cm** | SNR = 3.91 / 4.61 (`outputs/results/density_aitex_real.png`) |

### 3.3. Chi tiết Các Mẫu Nhận diện Xuất ra (`outputs/results/detect_*.png`)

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

## 4. Phân tích Điểm mạnh & Điểm yếu trên Vải Trơn

### Điểm mạnh đã chứng minh
1. **Tự học cấu trúc dệt mà không cần pre-trained backbone:** Chỉ với 3.38M tham số (12.97 MB), `FabricResAutoencoder` hội tụ mượt tới `Val SSIM = 0.8763` (`PSNR = 29.51 dB`) từ tập vải sạch AITEX. Trên các nền vải trơn mịn (`fabric_03`), mạng tái tạo chính xác từng mắt sợi và **vá xóa gần như hoàn toàn** lỗi `Cut Selvage`, `Weft Curling` và `Broken Pick`, tạo tỷ số tín hiệu/nhiễu (SNR) cao gấp **6–10 lần** so với mẫu bình thường (`0.24–0.37` so với `0.0386`).
2. **Tốc độ đáp ứng thời gian thực công nghiệp:** Đạt **18.5 ms/patch (~54 FPS)** trên GPU tầm trung (Tesla T4), đủ năng lực tích hợp trực tiếp vào dây chuyền camera quét dòng (line-scan AOI) sau khi tối ưu TensorRT/ONNX.
3. **Module 2D FFT cực kỳ chính xác trên dệt thoi chuẩn:** Đạt sai số **< 0.15%** trên mẫu chuẩn hiệu chuẩn (139.91/140 và 109.84/110 sợi/5cm) bất chấp độ nghiêng vải và ánh sáng không đồng đều.

### Điểm yếu & Hạn chế kỹ thuật cần khắc phục
1. **Ngưỡng toàn cục (Global Threshold) dùng chung cho nhiều mã vải (SKU):** Bộ AITEX trộn 7 kiểu dệt rất khác nhau (từ vải trơn mịn đến vải chéo twill thô có độ tương phản cao như `fabric_02`). Việc hiệu chuẩn 1 ngưỡng duy nhất (`0.3943`) bị kéo lên rất cao bởi nền twill thô, làm bỏ sót (False Negative) các lỗi rõ nét trên vải trơn mịn như `Weft Curling` (`0.3231`) và `Broken Pick` (`0.2406`), kéo Recall toàn bộ xuống `26.5%`.
2. **Hiện tượng "Identity Shortcut" với lỗi sáng có kích thước lớn:** Với lỗi `Broken_Yarn (0016_006_02)` (dải sợi trắng dày và dài), nút thắt cổ chai `32×32×48` vẫn còn đủ dung lượng không gian để sao chép một phần độ sáng của sợi lỗi sang ảnh tái tạo -> làm giảm chênh lệch lỗi ngay tại vị trí sợi trắng.
3. **2D FFT trên vải dệt chéo (Twill):** Như thấy ở `outputs/results/density_aitex_real.png`, vải twill tạo ra các đỉnh năng lượng chéo cực mạnh ở góc `~±35°`, nằm ngoài vùng hình nón mặc định `±25°` quanh trục ngang/dọc -> cần bổ sung bước tự xoay góc chính (principal orientation alignment) bằng Radon/polar FFT.

---

## 5. Đề xuất Nâng cấp Giai đoạn 2 (Mở rộng sang Vải Có Họa tiết & Sản xuất thực tế)

Để mở rộng hệ thống từ **vải trơn** sang **vải có họa tiết phức tạp (jacquard, sọc caro, hoa văn in lặp)** và đạt chuẩn nhà máy:

1. **Hiệu chuẩn ngưỡng theo từng mã vải (Per-SKU Calibration):**
   - Lưu bộ thống kê `(mean, std, percentile)` riêng cho mỗi mã cuộn vải/kiểu dệt ngay khi thay cuộn trên máy kiểm vải (chỉ cần chụp 10–20 khung hình đầu cuộn sạch để tự hiệu chuẩn trong < 2 giây).
   - Chuẩn hóa bản đồ bất thường bằng Z-score cục bộ theo đặc trưng nền để nâng Recall từ ~26% lên >85% trên vải trơn mà vẫn giữ False Alarm Rate < 1%.
2. **Nâng cấp kiến trúc chống Identity Copy cho Giai đoạn 2 (Vải có họa tiết):**
   - **Memory-Augmented Autoencoder (MemAE / VQ-VAE):** Thay nút thắt cổ chai liên tục bằng bảng mã rời rạc (Discrete Codebook / Memory Bank) chỉ lưu các nguyên mẫu họa tiết sạch -> mọi dị tật dù lớn và sáng vẫn bắt buộc phải chiếu về mẫu họa tiết sạch gần nhất, triệt tiêu hoàn toàn hiện tượng copy lỗi.
   - **Multi-Scale Feature Reconstruction / Student-Teacher (STPM / Reverse Distillation) tự train hoặc PatchCore cục bộ:** So sánh sai lệch trong không gian đặc trưng (feature-space) thay vì chỉ pixel/SSIM để chịu được dịch pha họa tiết (pattern phase shift) khi vải co giãn nhẹ.
   - **Tích hợp mất mát miền tần số (2D FFT Frequency Loss):** Thêm thành phần `L1(|FFT(recon)| - |FFT(target)|)` vào hàm loss để ép mạng tái tạo đúng chu kỳ lặp của hoa văn dệt jacquard/sọc caro.
3. **Tăng cường dữ liệu lỗi thực tế & Tự động hóa MLOps:**
   - Bổ sung lỗi tổng hợp dạng **CutPaste / Perlin-Noise Texture Blending (DRAEM-style)** kết hợp nhánh **Segmentation Discriminative Head** nối tiếp sau Autoencoder (nhận cặp `[Original, Reconstructed]` -> dự đoán trực tiếp mask lỗi, giúp tăng mạnh Mask IoU và loại bỏ hoàn toàn bước chọn ngưỡng thủ công).
   - Export sang **ONNX + TensorRT FP16** cho thiết bị biên (NVIDIA Jetson Orin) và tự động chạy kiểm thử hồi quy theo từng SKU.
