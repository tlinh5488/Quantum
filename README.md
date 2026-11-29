# Mạng nơ-ron lượng tử với Data Re-uploading dự báo nhiệt độ theo giờ

Dự án tái hiện phương pháp của bài báo *"Quantum neural networks with data re-uploading for urban traffic time series forecasting"* (Schetakis et al., *Scientific Reports* 15:19400, 2025) trên **một bộ dữ liệu khác miền: nhiệt độ không khí 2 m theo giờ từ Open-Meteo** (khu vực Quy Nhơn, 2020–2025). Mục tiêu là kiểm tra xem xu hướng bài báo quan sát được trên dữ liệu giao thông (lớp lượng tử kém lớp FC cổ điển, nhưng vượt LSTM khi có data re-uploading) có lặp lại trên chuỗi nhiệt độ hay không.

---

## 1. Ý tưởng chính

Dự báo một bước: dùng cửa sổ **w = 20 giờ** liền trước để dự báo nhiệt độ giờ kế tiếp (t+1). Mọi mô hình dùng chung hai khối:

1. **Autoencoder LSTM tiền huấn luyện** (encoder: LSTM 32 đơn vị + FC thu về Nq chiều, activation tanh) nén cửa sổ 20 điểm thành vector nhúng `e` gồm Nq thành phần. Encoder được đóng băng sau khi huấn luyện.
2. **Bộ hồi quy** nhận `e` và cho giá trị dự báo. Classic và hybrid chỉ khác nhau ở **lớp đầu tiên**:

| Kịch bản | Tiêu chí "tương đương" | Lớp classic | Lớp hybrid (Nq qubit) |
|---|---|---|---|
| **A** | lượng thông tin mã hóa | FC với 2^Nq nơ-ron (ReLU) | 1 khối: RX embedding → Rot (3 tham số/qubit) → CNOT vòng → đo Pauli-Z |
| **B** | số lần đệ quy | LSTM Nq đơn vị (đệ quy Nq lần trên `e`) | **Nq khối re-upload**: mỗi khối nạp lại toàn bộ `e` (RX) → Rot → CNOT vòng; đo Pauli-Z |

Sau lớp đầu là một nơ-ron tuyến tính cho giá trị dự báo. Lớp lượng tử được **mô phỏng chính xác bằng vector trạng thái trên JAX** (không nhiễu), đã đối chiếu với PennyLane `default.qubit` bằng selftest (sai lệch ~1e-7, trong giới hạn float32).

Hai mô hình tham chiếu ngoài bài báo: **Persistence** (giá trị cuối cửa sổ) và **AR(20)** (hồi quy tuyến tính, 21 tham số).

## 2. Thiết lập thực nghiệm (theo bài báo)

| Mục | Giá trị |
|---|---|
| Dữ liệu | 52.608 điểm (01/01/2020 00:00 → 31/12/2025 23:00, 1 giờ/điểm) |
| Cửa sổ / bước dự báo | w = 20 giờ → t+1 |
| Nq | Kịch bản A: 2, 4, 6, 10, 12, 14 · Kịch bản B: 2, 4, 6, 10 |
| Tối ưu | Adam, lr = 0,0005 cố định, MSE, batch 32, 20 epoch, không early stopping |
| Autoencoder | MSE, Adam lr 0,0005, batch 32, 10 epoch |
| Kiểm định | 5-fold **gap cross-validation** (vùng đệm 20 điểm hai bên tập test; validation luôn đứng trước test; train có thể nằm trước/sau test; cửa sổ tạo **sau** khi chia để không rò rỉ) |
| Chuẩn hóa | min–max, tính **riêng trên tập train của từng fold** |
| Chỉ số | MSE, MAE, R² (trung vị và IQR trên 5 fold test), thêm số fold hybrid thắng classic |

Các lựa chọn bài báo không nêu rõ, đã tự chọn (đổi được bằng tham số dòng lệnh): hệ số góc nhập dữ liệu `RX(π·e)`, 10 epoch autoencoder, tanh ở encoder / ReLU ở decoder và lớp FC, CNOT nối vòng, khởi tạo tham số lượng tử U[0, 2π), kích thước validation bằng 1/2 test, vùng đệm = w.

## 3. Cấu trúc thư mục

```
.
├── README.md
├── dbctg.ipynb                       # notebook chạy toàn bộ: dữ liệu → huấn luyện → phân tích → biểu đồ
├── open-meteo-13_81N109_19E13m.csv   # dữ liệu gốc tải từ Open-Meteo
├── temp_local.csv                    # dữ liệu đã chuẩn hóa định dạng (tạo ở bước 4.1)
├── qnn_temp_paper.py                 # mã thực nghiệm (notebook tự ghi ra bằng %%writefile)
├── paper_*.csv                       # kết quả theo từng (kịch bản, Nq, loại, fold)
├── paper_*_curves.json               # đường mất mát huấn luyện/validation theo epoch
├── pred_q10_pred_f2.npz              # dự đoán fold 3, B Q10 (cho biểu đồ 7 ngày)
├── log_*.txt                         # log huấn luyện
└── s41598-025-04546-8.pdf            # bài báo gốc
```

## 4. Cách chạy

### 4.1 Chuẩn bị dữ liệu

File Open-Meteo tải về có **3 dòng metadata ở đầu** và cột tên `temperature_2m (°C)`, trong khi script đọc cột tên `temperature_2m`. Chuyển định dạng một lần:

```python
import pandas as pd
d = pd.read_csv("open-meteo-13_81N109_19E13m.csv", skiprows=3)   # bỏ metadata
d.columns = ["time", "temperature_2m"]
assert len(d) == 52608 and d.temperature_2m.notna().all()
d.to_csv("temp_local.csv", index=False)
```

(Cell "1. Dữ liệu" của notebook cũng tự tải từ Open-Meteo Archive API nếu chưa có `temp_local.csv`; cần bật Internet.)

### 4.2 Môi trường

Python 3.10+, GPU khuyến nghị (Kaggle/Colab đều được; CPU vẫn chạy nhưng rất chậm với Q12/Q14).

```bash
pip install jax optax pandas numpy matplotlib scipy
pip install pennylane          # chỉ dùng cho selftest
```

Trên Kaggle, **không import jax trong kernel notebook** trong lúc job GPU chạy (tránh giữ bộ nhớ GPU); notebook gọi script qua tiến trình riêng.

### 4.3 Chạy bằng notebook

Mở `dbctg.ipynb` và chạy từ trên xuống: cài đặt → dữ liệu → ghi `qnn_temp_paper.py` → selftest → chạy thực nghiệm → phân tích. Mọi lệnh huấn luyện có `--resume` nên nếu phiên bị ngắt, chỉ cần chạy lại đúng cell.

### 4.4 Chạy bằng dòng lệnh

```bash
# kiểm tra: mô phỏng JAX khớp PennyLane, chia fold đúng khoảng đệm
python qnn_temp_paper.py --selftest

# Nq nhỏ, cả hai kịch bản
python qnn_temp_paper.py --csv temp_local.csv --nq 2 4 6 10 --scenarios A B --out paper_q2_10 --resume

# Q12, Q14: chỉ Kịch bản A (Kịch bản B quá tốn: Nq² phép toán trên trạng thái 2^Nq chiều)
python qnn_temp_paper.py --csv temp_local.csv --nq 12 14 --scenarios A --out paper_q12_14 --resume

# lưu dự đoán một fold (cho biểu đồ 7 ngày)
python qnn_temp_paper.py --csv temp_local.csv --nq 10 --scenarios B --only-folds 2 --out pred_q10 --save-pred
```

Tham số hữu ích: `--epochs`, `--ae-epochs`, `--bs`, `--lr`, `--angle-scale`, `--window`, `--gap`, `--folds`, `--only-folds`, `--seeds` (nhiều hạt giống), `--seed`, `--last N` (chỉ dùng N điểm cuối, để chạy thử nhanh).



## 5. Lưu ý về dữ liệu

Open-Meteo gán tọa độ yêu cầu vào **ô lưới gần nhất**. File `open-meteo-13_81N109_19E13m.csv` ghi tọa độ ô lưới thực tế **13,8137 °N, 109,1912 °E, cao độ 13 m, múi giờ Asia/Bangkok (UTC+7)**, trong khi script tải qua API dùng tọa độ yêu cầu 13,7651 °N, 109,22 °E. 

## Author: Thuy Linh

GitHub: https://github.com/tlinh5488
