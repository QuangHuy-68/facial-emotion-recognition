# Facial Emotion Recognition

Nhận diện cảm xúc khuôn mặt bằng Deep Learning trên bộ dữ liệu FER-2013.
Mô hình nhận ảnh khuôn mặt và phân loại vào 1 trong 7 cảm xúc:

`angry` · `disgusted` · `fearful` · `happy` · `neutral` · `sad` · `surprised`

> **Trạng thái:** đang phát triển. Mới có cấu trúc thư mục, các module trong `src/` chưa được cài đặt.

---

## Dữ liệu

### Tải dữ liệu

Ảnh **không** được lưu trong repo này. Tải bộ FER-2013 (dạng thư mục ảnh PNG) từ Kaggle:
https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer

Giải nén vào `data/` sao cho đúng cấu trúc sau:

```
data/
├── train/
│   ├── angry/       im0.png, im1.png, ...
│   ├── disgusted/
│   ├── fearful/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprised/
└── test/
    └── (7 thư mục giống train)
```

### Thống kê

Mọi ảnh đều là PNG **48×48, grayscale (1 kênh)**, tổng cộng 35.887 ảnh (~149 MB).

| Cảm xúc   | Train  | Test  |
|-----------|-------:|------:|
| angry     |  3.995 |   958 |
| disgusted |    436 |   111 |
| fearful   |  4.097 | 1.024 |
| happy     |  7.215 | 1.774 |
| neutral   |  4.965 | 1.233 |
| sad       |  4.830 | 1.247 |
| surprised |  3.171 |   831 |
| **Tổng**  | **28.709** | **7.178** |

### Các vấn đề của dữ liệu

- **Mất cân bằng lớp:** `disgusted` ít hơn `happy` khoảng 16 lần. Cần dùng class weights hoặc oversampling khi train.
- **Không có tập validation:** cần tách stratified từ tập train.
- **Ảnh trùng lặp:** có 1.853 ảnh trùng. Trong đó:
  - 531 nhóm xuất hiện ở cả train và test. Không xử lý thì kết quả test sẽ cao hơn thực tế.
  - 57 nhóm là cùng một ảnh nhưng khác nhãn.

---

## Cấu trúc dự án

```
facial-emotion-recognition/
├── app/
│   └── webcam_demo.py        # Demo nhận diện qua webcam
├── configs/
│   └── config.yaml           # Siêu tham số và đường dẫn
├── data/
│   ├── train/, test/         # Ảnh gốc (tải về, không commit)
│   ├── splits/               # File CSV chia train/val/test
│   └── processed/            # Mảng numpy đã tiền xử lý
├── models/                   # Checkpoint sau khi train
├── notebooks/                # Khám phá dữ liệu (EDA), thử nghiệm
├── outputs/
│   ├── figures/              # Biểu đồ loss/accuracy, ma trận nhầm lẫn
│   ├── logs/                 # Log huấn luyện
│   ├── predictions/          # Kết quả dự đoán
│   └── reports/              # Báo cáo kiểm tra dữ liệu
├── scripts/                  # Script chạy nhanh
├── src/
│   ├── data/
│   │   ├── audit.py          # Tìm ảnh trùng, rò rỉ train/test, nhãn mâu thuẫn
│   │   ├── split.py          # Tách validation theo tỉ lệ lớp
│   │   ├── preprocess.py     # Gom ảnh thành mảng numpy
│   │   ├── dataset.py        # Lớp Dataset để nạp dữ liệu
│   │   └── transforms.py     # Tăng cường và chuẩn hoá ảnh
│   ├── models/
│   │   ├── cnn.py            # CNN tự xây cho ảnh 1×48×48
│   │   └── transfer.py       # Transfer learning (ResNet, ...)
│   ├── utils/
│   │   ├── class_weights.py  # Trọng số bù mất cân bằng lớp
│   │   ├── metrics.py        # Accuracy, F1, ma trận nhầm lẫn
│   │   └── visualize.py      # Vẽ biểu đồ
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
└── requirements.txt
```

---

## Cài đặt

Yêu cầu: Python 3.12

```bash
git clone https://github.com/QuangHuy-68/facial-emotion-recognition.git
cd facial-emotion-recognition

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Sử dụng (dự kiến)

Chạy lần lượt các bước:

```bash
# 1. Kiểm tra dữ liệu: tìm ảnh trùng và rò rỉ train/test
python -m src.data.audit

# 2. Tách tập validation từ train
python -m src.data.split

# 3. Tiền xử lý thành mảng numpy
python -m src.data.preprocess

# 4. Huấn luyện
python -m src.train --config configs/config.yaml

# 5. Đánh giá trên tập test
python -m src.evaluate --checkpoint models/best.pt

# 6. Dự đoán một ảnh
python -m src.predict --image path/to/face.png

# 7. Demo webcam
python app/webcam_demo.py
```

---

## Kết quả

Sẽ cập nhật sau khi huấn luyện.

| Mô hình | Val accuracy | Test accuracy | Macro F1 |
|---------|-------------:|--------------:|---------:|
| CNN     | –            | –             | –        |
| ResNet  | –            | –             | –        |

---

## Tác giả

QuangHuy-68
