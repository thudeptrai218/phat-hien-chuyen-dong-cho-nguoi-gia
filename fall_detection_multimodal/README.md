# Phát hiện té ngã đa phương thức

Dự án mẫu cho bài toán **phát hiện té ngã từ dữ liệu gia tốc và video** trong hệ thống chăm sóc người cao tuổi.

Dự án gồm:

- Xử lý dữ liệu gia tốc `x, y, z`
- Tính magnitude và chia cửa sổ thời gian
- Mô hình `1D CNN` cho dữ liệu gia tốc
- Trích xuất keypoints cơ thể từ video bằng MediaPipe Pose
- Mô hình `LSTM` cho chuỗi pose
- Hợp nhất kết quả bằng late fusion
- Ứng dụng web tải video lên và xuất video kết quả
- Logic heuristic dự phòng khi chưa có model pose

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Nếu máy không có GPU, dự án vẫn chạy được bằng CPU.

## Chạy ứng dụng upload video

```bash
python app.py
```

Sau đó mở trình duyệt:

```text
http://127.0.0.1:5000
```

Mặc định app tìm model pose tại:

```text
models\pose_lstm.pt
```

Nếu chưa có file model này, app tự chuyển sang chế độ heuristic để phân loại tạm thời.

## Trích pose từ video

```bash
python src/extract_pose.py --video path\to\video.mp4 --out data\pose_sequence.csv --label 0
```

Trong đó:

- `label 0`: không té
- `label 1`: té ngã

Nếu có nhiều video, hãy trích thành nhiều file CSV rồi gộp lại để train.

## Train model pose

```bash
python src/train_pose.py --csv data\pose_sequence.csv --model-out models\pose_lstm.pt
```

## Demo nhận diện từ video bằng dòng lệnh

```bash
python src/realtime_demo.py --video path\to\video.mp4 --pose-model models\pose_lstm.pt
```

## Chạy nhanh với dữ liệu gia tốc mẫu

Sinh dataset gia tốc giả lập:

```bash
python src/generate_sample_accel.py --out data/sample_accel.csv
```

Train mô hình gia tốc:

```bash
python src/train_accel.py --csv data/sample_accel.csv --model-out models/accel_cnn.pt
```

Dự đoán trên file CSV:

```bash
python src/predict_accel.py --csv data/sample_accel.csv --model models/accel_cnn.pt
```

## Định dạng CSV gia tốc

File CSV cần có các cột:

```text
timestamp,x,y,z,label
```

`label`:

- `0`: không té
- `1`: té ngã

Nếu không có `timestamp`, script vẫn có thể chạy, nhưng nên có để quản lý dữ liệu tốt hơn.

## Hướng phát triển cho đồ án

1. Train riêng model gia tốc.
2. Train riêng model pose/video.
3. Hợp nhất bằng late fusion:

```text
final_score = 0.6 * accel_score + 0.4 * video_score
```

4. Đánh giá bằng accuracy, precision, recall và F1-score.
5. Cảnh báo khi điểm té ngã vượt ngưỡng trong nhiều frame liên tiếp để giảm báo động giả.
