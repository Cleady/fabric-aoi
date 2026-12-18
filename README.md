# Fabric-AOI — Automated Optical Inspection for Textile Manufacturing

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch From Scratch](https://img.shields.io/badge/PyTorch-Custom%20From%20Scratch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV 2D FFT](https://img.shields.io/badge/OpenCV-2D%20FFT%20Density-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Trained on Kaggle GPU](https://img.shields.io/badge/Kaggle%20GPU-Tesla%20T4-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/)

Hệ thống **Kiểm tra Quang học Tự động (Automated Optical Inspection — AOI)** cho ngành dệt may, xây dựng hoàn toàn từ đầu cho bài toán kiểm tra vải trơn/dệt thoi gồm 2 module cốt lõi:

1. **Module 1 — Đo mật độ sợi vải (Warp/Weft Thread Density Counter):** Thuật toán xử lý tín hiệu **2D Fast Fourier Transform (2D FFT)** kết hợp khử biến thiên sáng, cửa sổ 2D Hann, bộ lọc thông dải vật lý (Bandpass Ring), kiểm tra hài bậc 2 và nội suy đỉnh sub-pixel để đếm chính xác số sợi dọc/sợi ngang trên **5 cm**.
2. **Module 2 — Phát hiện & Khoanh vùng lỗi vải không giám sát (Unsupervised Defect Detection):** Tự dựng hoàn toàn kiến trúc mạng **`FabricResAutoencoder`** bằng `torch.nn.Module` (**0% pre-trained weights**), huấn luyện tự giám sát kiểu *Denoising Inpainting* trên tập vải sạch **AITEX Fabric Image Database** với hàm loss kết hợp `L1 + (1 - SSIM)` trên **Kaggle Tesla T4 GPU**.

---

## Cấu trúc Thư mục (Project Structure)

```text
fabric-aoi/
├── configs/
│   └── train_config.yaml         # Cấu hình hyperparameters, augmentation, inference & FFT
├── data/
│   ├── samples/                  # Ảnh mẫu 256x256 (AITEX thật + vải chuẩn hóa) để test nhanh local
│   └── download_dataset.py       # Script tải dataset vải công khai từ Kaggle (AITEX / MVTec AD)
├── src/
│   ├── density/
│   │   └── fft_counter.py        # Module 1: Đếm mật độ sợi (sợi/5cm) bằng 2D FFT + peak detection
│   ├── models/
│   │   └── fabric_net.py         # Module 2: Custom FabricResAutoencoder + SEBlock + L1/SSIM Loss
│   ├── dataset.py                # Leak-free Patch Dataset & Self-Supervised Pseudo-Defect Augmentation
│   ├── train.py                  # Script huấn luyện độc lập (hỗ trợ local smoke-test & Kaggle GPU)
│   └── infer.py                  # Script nhận diện 4 khung hình (Original | Recon | Heatmap | BBox)
├── kaggle/
│   ├── kernel-metadata.json      # Metadata đẩy notebook tự động lên Kaggle GPU + gắn dataset AITEX
│   └── kaggle_train.ipynb        # Notebook huấn luyện & đánh giá hoàn chỉnh trên Kaggle Tesla T4
├── logs/
│   ├── training_log.csv          # Log chi tiết 60 epochs (Loss, L1, SSIM, PSNR, LR, thời gian)
│   └── experiment_log.md         # Báo cáo thực nghiệm, phân tích sâu & nhật ký làm việc chi tiết
├── outputs/
│   ├── checkpoints/
│   │   └── fabric_res_ae_best.pt # Best model weights tự train trên Kaggle GPU (12.97 MB)
│   └── results/                  # Biểu đồ loss, kết quả 2D FFT, và 8 ảnh nhận diện 4 khung hình
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Chi tiết Kỹ thuật (Technical Methodology)

### 1. Module 1 — Thuật toán 2D FFT Đếm mật độ sợi (`src/density/fft_counter.py`)
- **Khử nền chiếu sáng & cửa sổ hóa:** Áp dụng Gaussian Illumination Detrending ($\sigma = 15.0$) kết hợp cửa sổ **2D Hann Window** nhằm loại bỏ nhiễu ánh sáng không đều và triệt tiêu rò rỉ biên (spectral leakage) dạng chữ thập trên phổ 2D.
- **Lọc thông dải vật lý (Physical Bandpass Ring):** Quy đổi mật độ sợi mục tiêu $D \in [15, 450]$ sợi/5cm sang miền tần số không gian:

$$f = \frac{D \cdot s}{5.0}, \qquad s = \frac{\text{FOV (cm)}}{W \text{ (px)}}$$

  sau đó tìm đỉnh độc lập trong 2 nón góc $\pm 25^\circ$ quanh trục $+f_x$ (sợi dọc — *warp*) và $+f_y$ (sợi ngang — *weft*).
- **Chống nhầm hài & tinh chỉnh sub-pixel:** Kiểm tra năng lượng tại bán tần số $f/2$ để tránh bắt nhầm hài bậc 2, sau đó nội suy parabol 1D dưới mức pixel để đạt độ chính xác cao.

### 2. Module 2 — Kiến trúc & Cơ chế Bắt lỗi Tự dựng (`src/models/fabric_net.py`, `src/infer.py`)
- **Không dùng pre-trained backbone & không dùng shallow skip-connection:** Toàn bộ mạng khởi tạo Kaiming Normal và huấn luyện từ đầu trên tập ảnh vải sạch; loại bỏ skip-connection nông để ngăn mô hình sao chép trực tiếp vùng lỗi sang ảnh tái tạo.
- **Self-Supervised Denoising Inpainting (`src/dataset.py`):** Trong lúc huấn luyện, tiêm ngẫu nhiên 4 dạng dị tật giả lập (đứt sợi dọc/ngang, vết bẩn elip, khuyết sợi/lỗ thủng, nhòe kết cấu) vào **65% ảnh đầu vào** trong khi nhãn mục tiêu là **ảnh vải sạch** — buộc mạng học tái tạo đúng mạng lưới sợi và vá lỗi.
- **Hàm Loss kết hợp** nhạy đồng thời với sai lệch độ sáng lẫn cấu trúc sợi dệt:

$$\mathcal{L}(\hat{x}, x) = 0.50 \cdot \mathcal{L}_{1}(\hat{x}, x) + 0.50 \cdot \bigl(1 - \text{SSIM}_{11\times 11}(\hat{x}, x)\bigr)$$
- **Tạo bản đồ lỗi & Khoanh vùng (`src/infer.py`):** Tính `0.65*(1 - SSIM_map) + 0.35*L1_map` → làm mượt Gaussian ($\sigma=2.5$) → trừ sàn nền sạch phân vị `35%` theo từng patch (`Excess Anomaly Map`) → phân ngưỡng hiệu chuẩn trên tập validation → lọc hình thái học (`MORPH_OPEN` → `MORPH_CLOSE`, kernel `5×5`) → trích xuất contour/bounding box (diện tích $\ge 45$ px).

---

## Thông số Mô hình & Cấu hình Huấn luyện (Model Specifications)

### 1. Phân rã Tham số Từng tầng của `FabricResAutoencoder`

```text
Input Patch (3 x 256 x 256)
   ├─► Stem (Conv3x3 + ResBlock)                                   ──► 32  x 256 x 256   [   19,488 params]
   ├─► Enc1 (Conv4x4/s2 + ResBlock + SEBlock)                      ──► 64  x 128 x 128   [  107,976 params]
   ├─► Enc2 (Conv4x4/s2 + ResBlock + SEBlock)                      ──► 128 x  64 x  64   [  430,992 params]
   ├─► Enc3 (Conv4x4/s2 + ResBlock + SEBlock)                      ──► 256 x  32 x  32   [1,722,144 params]
   ├─► Bottleneck (256→48 + Dropout2d(0.15) + DilatedRes d=2,4)    ──► 256 x  32 x  32   [  306,768 params]
   ├─► Dec1 (BilinearUp x2 + Conv3x3 + ResBlock + SEBlock)         ──► 128 x  64 x  64   [  594,832 params]
   ├─► Dec2 (BilinearUp x2 + Conv3x3 + ResBlock + SEBlock)         ──► 64  x 128 x 128   [  148,936 params]
   ├─► Dec3 (BilinearUp x2 + Conv3x3 + ResBlock)                   ──► 32  x 256 x 256   [   37,056 params]
   └─► Head (Conv3x3-BN-LReLU + Conv3x3 + Sigmoid)                 ──► 3   x 256 x 256   [   10,147 params]
                                                              TOTAL: 3,378,339 params (12.97 MB .pt)
```

### 2. Bảng Tham số Huấn luyện & Môi trường

| Hạng mục | Thông số chi tiết |
| :--- | :--- |
| **Tên kiến trúc** | `FabricResAutoencoder` (Custom From Scratch, 0% pre-trained) |
| **Tổng số tham số / Trọng lượng** | **`3,378,339` tham số** (100% trainable) · Checkpoint **`12.97 MB`** |
| **Phần cứng Kaggle GPU** | **NVIDIA Tesla T4 (14.56 GB VRAM)** · PyTorch `2.11.0+cu130` · Python `3.13.16` |
| **Bộ dữ liệu** | **AITEX Fabric Image Database** (`nexuswho/aitex-fabric-image-database`) |
| **Chia tập (Leak-free strip split)** | `2,322` train normal / `309` val normal / `102` defect test (`256×256`, stride `192`) |
| **Optimizer & LR Schedule** | `AdamW(lr=1e-3, wd=1e-4)` + `CosineAnnealingLR(eta_min=1e-5)` + `GradClip(1.0)` |
| **Huấn luyện & Precision** | `60 epochs`, `batch_size=32`, `AMP (FP16)`, tổng thời gian **`57.3 phút` (`3,436.2s`)** |
| **Hiệu năng suy luận** | **`18.50 ms / ảnh` (~54.0 FPS trên Tesla T4)** |

---

## Kết quả Huấn luyện & Đánh giá trên Kaggle GPU

### 1. Biểu đồ Hội tụ Loss, SSIM & PSNR (60 Epochs — AITEX)

![Loss Curve](outputs/results/loss_curve.png)

### 2. Bảng Tóm tắt Chỉ số Qua Các Mốc Epoch (`logs/training_log.csv`)

| Epoch | Train Loss | Train SSIM | Val Loss | Val L1 | Val SSIM (↑) | Val PSNR (↑) | Learning Rate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.4083 | 0.2735 | 0.3771 | 0.0540 | 0.2998 | 23.76 dB | `1.00e-3` |
| 10 | 0.3218 | 0.4211 | 0.2654 | 0.0554 | 0.5246 | 23.69 dB | `9.46e-4` |
| 14 | 0.1310 | 0.7826 | 0.1183 | 0.0374 | 0.8007 | 26.57 dB | `8.90e-4` |
| 25 | 0.0977 | 0.8413 | 0.0908 | 0.0295 | 0.8480 | 28.48 dB | `6.58e-4` |
| 40 | 0.0855 | 0.8621 | 0.0784 | 0.0268 | 0.8701 | 29.31 dB | `2.80e-4` |
| **59 (Best)** | **0.0798** | **0.8712** | **0.0747** | **0.0258** | **0.8763** | **29.51 dB** | **`1.27e-5`** |

- **Pixel-level AUROC (toàn bộ 102 lỗi AITEX):** **`0.7466`** · **Image-level AUROC:** `0.6229` *(gộp cả 7 mã vải khác nhau)*.
- **Độ chính xác 2D FFT (mẫu chuẩn `140×110` sợi/5cm):** Đo được **`139.91 × 109.84` sợi/5cm** (**sai số < 0.15%**, SNR > 18).

---

## Nhật ký Làm việc (Engineering Work Log — 2026-12-18)

| Bước | Mốc giờ | Công việc thực hiện | Ghi nhận kỹ thuật & Xử lý sự cố |
| :---: | :---: | :--- | :--- |
| **1** | `13:46` | Kiểm tra môi trường & dataset | Xác nhận local Python 3.13, PyTorch 2.12 CUDA (RTX 3060), Kaggle CLI 2.2.5; khảo sát chọn **AITEX** (141 dải vải sạch, 106 dải lỗi, 107 mask). |
| **2** | `13:48` | Dựng cấu trúc & Module 1 (2D FFT) | Triển khai `fft_counter.py` (detrending + Hann + bandpass + sub-pixel peak); kiểm chuẩn đạt sai số **< 0.15%**. |
| **3** | `13:50–13:53` | Dựng & tối ưu Module 2 qua smoke-test | Smoke-test bản 1 (`16×16` bottleneck, 8.0M params) làm mờ nền sợi và nền heatmap cao (~0.50) → tái thiết kế sang `32×32` + kênh nén `48` + `Dilated ResBlock (d=2,4)` (`3.38M` params) kết hợp trừ nền phân vị `35%` → smoke-test bản 2 chạy `4.0s`, bắt trúng 3/3 lỗi (`13.4 ms/ảnh`). |
| **4** | `13:56–14:10` | Đẩy Kaggle GPU & debug lỗi Linux fork | Tự động sinh `kaggle_train.ipynb`, bắt sớm lỗi AST YAML trước khi push. Bản chạy Kaggle v1 bị treo do **deadlock kinh điển giữa OpenCV thread pool và PyTorch `DataLoader(num_workers=2)` khi `fork()` trên Linux** → khắc phục bằng `num_workers=0` + `cv2.setNumThreads(0)` và đẩy **v2**. |
| **5** | `14:11–15:11` | Huấn luyện full 60 epochs (Tesla T4) | Giám sát live SSE log stream: `Val SSIM` tăng liên tục từ `0.2998` → `0.8007` (Ep 14) → **`0.8763` / `PSNR 29.51 dB`** (Ep 59). |
| **6** | `15:12–15:18` | Kéo kết quả, đánh giá & đóng gói GitHub | Tải checkpoint `12.97 MB`, `training_log.csv`, biểu đồ loss và 8 ảnh nhận diện; xác minh chạy `src/infer.py` local; phân tích điểm mạnh/yếu & lộ trình Giai đoạn 2 tại [`logs/experiment_log.md`](logs/experiment_log.md). |

---

## Kết quả Trực quan (Visual Showcase)

### Module 1 — Đo mật độ sợi bằng 2D FFT (`outputs/results/density_test.png`)

![2D FFT Thread Density Test](outputs/results/density_test.png)

### Module 2 — Nhận diện & Khoanh vùng lỗi trên Tập AITEX Thực tế

> Mỗi ảnh gồm 4 khung: `[1. Ảnh gốc] | [2. Ảnh tái tạo] | [3. Heatmap lỗi] | [4. Khoanh vùng lỗi (Đỏ=Dự đoán, Xanh lá=Ground Truth)]`.

#### Phát hiện vết rách mép vải (`Cut_Selvage`) — Mô hình tự vá sạch vết rách & khoanh trúng vùng lỗi
![Cut Selvage Detection](outputs/results/detect_01_Cut_Selvage_0101_022_03.png)

#### Lỗi sợi ngang xoắn (`Weft_Curling`) — Xóa sạch sợi xoắn, heatmap nổi vệt chéo gấp 8.4× nền sạch
![Weft Curling Detection](outputs/results/detect_05_Weft_Curling_0021_016_03.png)

#### Lỗi đứt sợi ngang (`Broken_Pick`) — Heatmap sáng rõ dải đứt ngang (gấp 6.2× nền sạch)
![Broken Pick Detection](outputs/results/detect_04_Broken_Pick_0103_010_03.png)

#### Lỗi đứt sợi dọc (`Broken_End`) & Sợi trắng lớn (`Broken_Yarn`)
![Broken End Detection](outputs/results/detect_02_Broken_End_0005_002_01.png)
![Broken Yarn Detection](outputs/results/detect_03_Broken_Yarn_0016_006_02.png)

#### Vải sạch bình thường (`Normal_OK`) — Tái tạo khớp cấu trúc dệt, heatmap sạch hoàn toàn (`Score = 0.0386`)
![Normal Fabric OK](outputs/results/detect_07_Normal_OK_01.png)

---

## Hướng dẫn Cài đặt & Sử dụng (Quick Start)

### 1. Cài đặt môi trường
```bash
pip install -r requirements.txt
```

### 2. Chạy Module 1 — Đếm mật độ sợi vải bằng 2D FFT
```bash
# Test nhanh trên ảnh vải dệt chuẩn hóa (FOV = 2.5 cm)
python src/density/fft_counter.py --fov-width-cm 2.5 --output outputs/results/density_test.png

# Chạy trên ảnh vải thực tế của bạn
python src/density/fft_counter.py --image data/samples/aitex_normal_02.png --fov-width-cm 2.5 --output outputs/results/density_custom.png
```

### 3. Chạy Kiểm thử cục bộ (Local Smoke-Test)
```bash
python src/train.py --smoke-test
```

### 4. Tải Dataset AITEX & Huấn luyện đầy đủ
```bash
# Tải bộ AITEX từ Kaggle (yêu cầu ~/.kaggle/kaggle.json)
python data/download_dataset.py --dataset aitex --output-dir data/raw/aitex --export-samples

# Huấn luyện trên máy local có GPU
python src/train.py --config configs/train_config.yaml --data-dir data/raw/aitex

# Hoặc đẩy tự động lên Kaggle GPU (Tesla T4 / P100)
kaggle kernels push -p kaggle/
kaggle kernels status <username>/fabric-aoi-custom-ae-training
kaggle kernels output <username>/fabric-aoi-custom-ae-training -p kaggle/output_tmp
```

### 5. Chạy Nhận diện Thử nghiệm (`infer.py`) với Checkpoint đã huấn luyện
```bash
python src/infer.py \
  --checkpoint outputs/checkpoints/fabric_res_ae_best.pt \
  --input data/samples/ \
  --output-dir outputs/results \
  --threshold 0.16
```
