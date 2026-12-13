# Hệ thống Xác thực Sinh trắc học Đa khuôn mặt Chống giả mạo & Nhận diện Chữ vẽ trên không (Edge AI - Jetson Nano)

Hệ thống vận hành thời gian thực trên **NVIDIA Jetson Nano**, kết hợp xác thực khuôn mặt tăng tốc TensorRT (**SCRFD + ArcFace**), chống giả mạo theo chuỗi thời gian 3D (**M4 Temporal Anti-Spoofing**) và nhận diện ký tự vẽ tay trên không (**MediaPipe + Hybrid CNN-GRU**) ở tốc độ ổn định **15 FPS**.

---

## Cấu trúc thư mục & Phân công 4 thành viên

| Thư mục | Thành viên phụ trách | Nhiệm vụ chính |
| :--- | :--- | :--- |
| **Viet_System_Pipeline/** | **Việt** | Kiến trúc xử lý đa luồng, kết nối luồng camera IP RTSP, theo dõi quang lưu (Optical Flow) và chuyển chế độ động (Dynamic Mode Switching) đạt 15 FPS. |
| **Tuan_Face_Recognition/** | **Tuấn** | Phát hiện khuôn mặt + căn chỉnh 5 điểm mốc (SCRFD), trích xuất đặc trưng định danh 512 chiều (ArcFace TensorRT) và quản lý cơ sở dữ liệu người dùng. |
| **Cong_AntiSpoofing_M4/** | **Công** | Chống giả mạo sinh trắc học theo chuỗi thời gian 15 khung hình (M4), trích xuất 56 đặc trưng hình học 3D qua SQPnP + FaceMesh phân biệt người thật với ảnh/màn hình. |
| **Dung_AirWriting_Gesture/** | **Dũng** | Nhận diện cử chỉ vẽ chữ trên không (MediaPipe + One-Euro Filter + mạng lai CNN-GRU), cơ chế khóa độc quyền First-Pinch Lock và chống thế chỗ người dùng. |

---

## Lưu ý về trọng số TensorRT lớn
* Tệp trọng số ArcFace TensorRT (w600k_r50_fp32.engine, dung lượng ~336 MB) vượt giới hạn 100 MB/tệp của GitHub nên được lưu trữ dự phòng ngoài repository và tự động biên dịch từ mô hình ONNX tương ứng trên thiết bị Jetson Nano.
