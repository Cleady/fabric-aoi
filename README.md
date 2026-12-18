# Fabric-AOI — Automated Optical Inspection for Textile Manufacturing

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch From Scratch](https://img.shields.io/badge/PyTorch-Custom%20From%20Scratch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV 2D FFT](https://img.shields.io/badge/OpenCV-2D%20FFT%20Density-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Trained on Kaggle GPU](https://img.shields.io/badge/Kaggle%20GPU-Tesla%20T4-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/)

Hệ thống **Kiểm tra Quang học Tự động (Automated Optical Inspection — AOI)** cho ngành dệt may, xây dựng hoàn toàn từ đầu cho bài toán kiểm tra vải trơn/dệt thoi gồm 2 module cốt lõi:

1. **Module 1 — Đo mật độ sợi vải (Warp/Weft Thread Density Counter):** Thuật toán xử lý tín hiệu **2D Fast Fourier Transform (2D FFT)** kết hợp khử biến thiên sáng, cửa sổ 2D Hann, bộ lọc thông dải vật lý (Bandpass Ring), và nội suy đỉnh dưới mức pixel để đếm chính xác số sợi dọc/sợi ngang trên **5 cm**.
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
│   └── experiment_log.md         # Báo cáo thực nghiệm chi tiết & định hướng Giai đoạn 2
├── outputs/
│   ├── checkpoints/
│   │   └── fabric_res_ae_best.pt # Best model weights tự train trên Kaggle GPU (12.97 MB)
│   └── results/                  # Biểu đồ loss, kết quả 2D FFT, và 8 ảnh nhận diện 4 khung hình
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Kiến trúc Mô hình Tự dựng (`FabricResAutoencoder`)

Mô hình được thiết kế **từ đầu bằng PyTorch (`src/models/fabric_net.py`)**, không phụ thuộc bất kỳ backbone pre-trained nào:

```text
Input Patch (3 x 256 x 256)
   │
   ├─► Stem (Conv3x3-BN-LeakyReLU + ResBlock)                      ──► 32  x 256 x 256
   ├─► Enc1 (Conv4x4/s2 + ResBlock + SEBlock)                      ──► 64  x 128 x 128
   ├─► Enc2 (Conv4x4/s2 + ResBlock + SEBlock)                      ──► 128 x  64 x  64
   ├─► Enc3 (Conv4x4/s2 + ResBlock + SEBlock)                      ──► 256 x  32 x  32
   │       [Không dùng shallow skip-connection để chặn sao chép lỗi]
   ├─► Bottleneck: Compress(256→48) + Dropout2d(0.15)
   │               + Dilated ResBlock (d=2, d=4; RF > 180px)       ──► 256 x  32 x  32
   ├─► Dec1 (Bilinear Up x2 + Conv3x3 + ResBlock + SEBlock)        ──► 128 x  64 x  64
   ├─► Dec2 (Bilinear Up x2 + Conv3x3 + ResBlock + SEBlock)        ──► 64  x 128 x 128
   ├─► Dec3 (Bilinear Up x2 + Conv3x3 + ResBlock)                  ──► 32  x 256 x 256
   └─► Head (Conv3x3-BN-LeakyReLU + Conv3x3 + Sigmoid)             ──► 3   x 256 x 256
```

- **Tổng số tham số:** `3,378,339` (100% trainable) | **Kích thước weights:** `12.97 MB`.
- **Hàm Loss:** `0.50 * L1(recon, target) + 0.50 * (1 - SSIM_11x11(recon, target))`.
- **Cơ chế chống copy lỗi:** Kết hợp nút thắt cổ chai hẹp + `Dropout2d` + huấn luyện **Self-Supervised Denoising Inpainting** (tiêm ngẫu nhiên vết đứt sợi, vết bẩn, khuyết sợi vào 65% ảnh đầu vào và buộc mạng tái tạo ảnh vải sạch ban đầu).
- **Cơ chế tạo bản đồ lỗi (`src/infer.py`):** Trừ nền tối ưu theo từng patch (`baseline_percentile = 35%`) trên tổ hợp `0.65*(1 - SSIM_map) + 0.35*L1_map`, làm mượt Gaussian, phân ngưỡng tự hiệu chuẩn và lọc nhiễu hình thái học (`MORPH_OPEN` + `MORPH_CLOSE`) để khoanh vùng contour/bounding box.

---

## Kết quả Huấn luyện trên Kaggle GPU (Tesla T4)

### 1. Biểu đồ Hội tụ Loss, SSIM & PSNR (60 Epochs — AITEX)

![Loss Curve](outputs/results/loss_curve.png)

### 2. Bảng Tóm tắt Nhật ký Huấn luyện (`logs/training_log.csv`)

| Epoch | Train Loss | Train SSIM | Val Loss | Val L1 | Val SSIM (↑) | Val PSNR (↑) | Learning Rate |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.4083 | 0.2735 | 0.3771 | 0.0540 | 0.2998 | 23.76 dB | `1.00e-3` |
| 10 | 0.3218 | 0.4211 | 0.2654 | 0.0554 | 0.5246 | 23.69 dB | `9.46e-4` |
| 14 | 0.1310 | 0.7826 | 0.1183 | 0.0374 | 0.8007 | 26.57 dB | `8.90e-4` |
| 25 | 0.0977 | 0.8413 | 0.0908 | 0.0295 | 0.8480 | 28.48 dB | `6.58e-4` |
| 40 | 0.0855 | 0.8621 | 0.0784 | 0.0268 | 0.8701 | 29.31 dB | `2.80e-4` |
| **59 (Best)** | **0.0798** | **0.8712** | **0.0747** | **0.0258** | **0.8763** | **29.51 dB** | **`1.27e-5`** |

| Chỉ số tổng quan (Kaggle Tesla T4 — 14.56 GB VRAM) | Giá trị |
| :--- | :--- |
| Dữ liệu huấn luyện (AITEX — leak-free strip split) | `2,322` train normal / `309` val normal / `102` defect test |
| Tổng thời gian huấn luyện (60 epochs) | `57.3 phút` (`3,436.2s`, ~56.7s/epoch) |
| **Pixel-level AUROC / Image-level AUROC** | **`0.7466`** / `0.6229` *(toàn bộ 7 mã vải AITEX)* |
| **Tốc độ Inference trung bình** | **`18.50 ms / ảnh` (~54.0 FPS)** |

> Xem phân tích chi tiết điểm mạnh, điểm yếu và lộ trình nâng cấp Giai đoạn 2 cho vải có họa tiết tại [`logs/experiment_log.md`](logs/experiment_log.md).

---

## Kết quả Trực quan (Visual Showcase)

### Module 1 — Đo mật độ sợi bằng 2D FFT (Sai số < 0.15% trên mẫu chuẩn 140×110 sợi/5cm)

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
