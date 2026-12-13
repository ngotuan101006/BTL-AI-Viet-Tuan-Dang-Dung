# Hệ thống Xác thực Sinh trắc học Đa khuôn mặt Chống giả mạo & Nhận diện Chữ vẽ trên không (Edge AI - Jetson Nano)

Hệ thống vận hành thời gian thực hoàn toàn độc lập trên thiết bị biên **NVIDIA Jetson Nano**, kết hợp xác thực khuôn mặt tăng tốc TensorRT (**SCRFD + ArcFace**), chống giả mạo sinh trắc học theo chuỗi thời gian 3D (**M4 Temporal Anti-Spoofing**) và nhận diện ký tự vẽ tay trên không (**MediaPipe + Hybrid CNN-GRU**) ở tốc độ ổn định **15 FPS**.

---

## 1. Tổng quan kiến trúc & Nguyên lý hoạt động

Hệ thống được thiết kế theo mô hình **đường ống xử lý đa luồng thời gian thực (Multi-threaded Real-time Pipeline)** gồm 5 giai đoạn khép kín:

1. **Thu nhận luồng hình ảnh (RTSP Stream Ingestion):**
   * Camera IP (EZVIZ H6c) truyền video trực tiếp qua mạng nội bộ bằng giao thức **RTSP (cổng 554)**.
   * Luồng đọc ảnh chuyên biệt (Camera Reader Thread) liên tục kéo khung hình mới nhất và ghi đè bộ đệm (drop-frame buffer) để triệt tiêu độ trễ tích lũy mạng.

2. **Phát hiện, Bám đuổi & Xác thực danh tính (Detection, Tracking & Recognition):**
   * **Phát hiện khuôn mặt (SCRFD TensorRT):** Xác định tọa độ khung khuôn mặt (*bounding box*) và trích xuất đồng thời **5 điểm mốc giải phẫu** (2 tâm mắt, chóp mũi, 2 khóe miệng).
   * **Căn chỉnh hình học (Face Alignment):** Dùng phép biến đổi đồng dạng (Affine/Similarity Transform) dựa trên 5 điểm mốc để xoay thẳng khuôn mặt bị nghiêng/cúi về góc chính diện chuẩn 112x112.
   * **Nhận diện danh tính (ArcFace TensorRT):** Đưa khuôn mặt đã căn chỉnh qua mạng ResNet50 để trích xuất **vector đặc trưng 512 chiều (Embedding)**, sau đó tính độ tương đồng Cosine với cơ sở dữ liệu đã đăng ký (Tuan, Khanh).
   * **Bám đuổi giữa các khung hình (Optical Flow Tracker):** Sử dụng thuật toán quang lưu Lucas-Kanade để bám theo chuyển động khuôn mặt trong các khung hình trung gian, giảm tải cho GPU.

3. **Kiểm tra chống giả mạo theo chuỗi thời gian 3D (M4 Temporal Anti-Spoofing):**
   * Mỗi khuôn mặt được cấp một bộ đệm trượt gồm **15 khung hình liên tiếp (~1.2 giây)**.
   * Ở mỗi mẫu, hệ thống trích xuất **468 điểm mốc khuôn mặt 3D (MediaPipe FaceMesh)**, giải bài toán hình học không gian **SQPnP** để tính góc xoay đầu thực tế (Yaw, Pitch, Roll), tỷ lệ mở mắt/miệng (EAR, MAR), độ sắc nét bề mặt (Laplacian variance) và tạo thành **vector 56 đặc trưng**.
   * Mô hình M4 (m4_face_quality_model_v1.npz) phân tích chuỗi biến thiên 3D này để kết luận khuôn mặt là người thật (**REAL**) hay ảnh/màn hình phẳng (**SPOOF**). Chỉ người đạt đồng thời **đúng danh tính + REAL** mới được cấp quyền mở khóa.

4. **Chuyển chế độ động sang vẽ chữ (Dynamic Mode Switching -> 15 FPS):**
   * Ở chế độ giám sát mặc định (SCAN MODE), hệ thống phân bổ tài nguyên cho cả phát hiện mặt, nhận diện và chống giả mạo.
   * Ngay khi người dùng hợp lệ thực hiện cử chỉ chụm ngón trỏ và ngón cái (**Pinch Gesture**), hệ thống chuyển sang **DRAW MODE**: tạm dừng các tác vụ nhận diện mặt nặng không cần thiết, dồn toàn bộ tài nguyên sang luồng theo dõi bàn tay để đạt tốc độ **15 FPS** mượt mà, đồng thời khóa chặt ID người đang vẽ để ngăn người khác thế chỗ.

5. **Nhận diện chữ vẽ trên không & Xuất mã lệnh (Air-Writing & Command Gate):**
   * Tọa độ đầu ngón trỏ (khớp số 8 của MediaPipe Hands) được làm mượt theo thời gian thực bằng bộ lọc thích nghi **One-Euro Filter**.
   * Chuỗi tọa độ nét vẽ được chuẩn hóa theo tỷ lệ khung vẽ và đưa vào mô hình lai **CNN-GRU** (irletters_hybrid_v5_4d.onnx) để phân loại thành ký tự chữ cái tương ứng (A–Z).
   * Ký tự sau khi xác nhận được ánh xạ qua command_map.py và kiểm duyệt qua cổng an toàn motor_gate.py trước khi xuất lệnh điều khiển.

---

## 2. Quy trình thu thập dữ liệu & Cấu trúc dữ liệu

### A. Dữ liệu nhận diện khuôn mặt (Tuan_Face_Recognition/database_sample/)
* **Cách thức thu thập:** Sử dụng công cụ egister_face.py trực tiếp qua camera thực tế trên Jetson Nano. Người dùng đứng trước camera ở nhiều góc nghiêng nhẹ và điều kiện ánh sáng khác nhau; hệ thống tự động phát hiện mặt bằng SCRFD, căn chỉnh 5 điểm mốc và trích xuất vector đặc trưng qua ArcFace.
* **Cấu trúc & Nội dung:**
  * Chia thành các thư mục định danh riêng biệt (Tuan/, Khanh/).
  * Lưu trữ dưới dạng các tệp vector đặc trưng **embeddings/*.npy** (mỗi vector gồm **512 giá trị float32** chuẩn hóa L2) kèm tệp **metadata.json** lưu tên người dùng, thời gian đăng ký và số lượng mẫu.

### B. Dữ liệu chữ vẽ trên không (Dung_AirWriting_Gesture/jetson_dataset_v3.zip & ir_drawing_train/)
* **Cách thức thu thập:** Sử dụng kịch bản chuyên dụng **Collect airdraw1.py** (chạy qua Run airdraw1.sh) trực tiếp trên Jetson Nano. Người thu mẫu chụm ngón cái và ngón trỏ (Pinch) để bắt đầu nét vẽ, di chuyển đầu ngón trỏ tạo hình chữ cái trong không gian và thả tay để kết thúc mẫu.
* **Nội dung dữ liệu:** Lưu dưới dạng **chuỗi tọa độ quỹ đạo đa chiều (Time-series Trajectory Data)** $[t_1, t_2, \dots, t_N]$. Tại mỗi thời điểm $ gồm **4 đặc trưng (4D input)** khớp với đầu vào của mạng irletters_hybrid_v5_4d.onnx:
  1. Tọa độ ngang chuẩn hóa  \in [0, 1]$ (tịnh tiến về tâm và co giãn theo khung bao nét vẽ).
  2. Tọa độ dọc chuẩn hóa  \in [0, 1]$.
  3. Vận tốc tức thời theo phương ngang $\Delta x_i = x_i - x_{i-1}$.
  4. Vận tốc tức thời theo phương dọc $\Delta y_i = y_i - y_{i-1}$.

---

## 3. Phân công chi tiết 4 thành viên

| Thư mục | Thành viên | Vai trò chính | Chi tiết công việc & Tệp phụ trách |
| :--- | :--- | :--- | :--- |
| **Viet_System_Pipeline/** | **Việt** | **Kiến trúc đa luồng, Thu nhận ảnh & Tối ưu Edge AI (15 FPS)** | • Xây dựng kiến trúc đa luồng bất đồng bộ (Camera Reader, TRT Worker, M4 Batch Worker, Gesture Worker) chống nghẽn cổ chai.<br>• Thiết kế cơ chế chuyển chế độ động (Dynamic Mode Switching) nâng tốc độ khung hình lên **15 FPS** khi vẽ chữ.<br>• Tích hợp bám đuổi quang lưu (optical_flow_tracker_v2.py), kết nối RTSP (camera/rtsp_config.py) và script khởi chạy (un_face_v7.sh). |
| **Tuan_Face_Recognition/** | **Tuấn** | **Phát hiện, Căn chỉnh & Nhận diện danh tính khuôn mặt (TensorRT)** | • Tối ưu hóa pipeline nhận diện mặt trên GPU Jetson Nano qua **NVIDIA TensorRT**: **SCRFD** (det_2.5g_640_fp32.engine) + **ArcFace** (w600k_r50_fp32.engine).<br>• Xây dựng quy trình căn chỉnh hình học 5 điểm mốc (*Face Alignment*), công cụ đăng ký người dùng (inference/register_face.py) và quản lý cơ sở dữ liệu vector 512 chiều.<br>• Thiết kế bộ quản lý phiên xác thực **AuthManager** (uth_manager.py). |
| **Cong_AntiSpoofing_M4/** | **Công** | **Chống giả mạo sinh trắc học theo chuỗi thời gian 3D (M4)** | • Xây dựng mô-đun trích xuất **56 đặc trưng hình học 3D & chất lượng ảnh** từ 468 điểm FaceMesh kết hợp giải bài toán **SQPnP** (eatures_sqpnp_v1.py, scrfd_features_sqpnp_v1.py) để đo góc xoay đầu (Yaw, Pitch, Roll), độ chớp mắt/miệng (EAR/MAR) và độ sắc nét.<br>• Triển khai bộ đệm trượt **15 khung hình (~1.2s)** (live_m4_temporal_v2.py, m4_batch_worker_v2.py) và trọng số m4_face_quality_model_v1.npz phân loại REAL / SPOOF. |
| **Dung_AirWriting_Gesture/** | **Dũng** | **Nhận diện chữ vẽ trên không & Khóa an toàn đa người dùng** | • Xây dựng công cụ thu thập dữ liệu (Collect airdraw1.py), thu mẫu jetson_dataset_v3.zip và huấn luyện mạng lai **CNN-GRU** (irletters_hybrid_v5_4d.onnx).<br>• Tích hợp bộ lọc chống rung thích nghi **One-Euro Filter** (ecognizer_v5.py).<br>• Thiết kế cơ chế an toàn đa người dùng (gesture_system.py): ghép tay theo khuôn mặt (ssign_hands_to_faces), khóa độc quyền **First-Pinch Lock** và khóa chống thế chỗ trong DRAW MODE, cùng tầng ánh xạ lệnh (command_map.py, motor_gate.py). |

---

## 4. Lưu ý về trọng số TensorRT lớn
* Tệp trọng số ArcFace TensorRT (w600k_r50_fp32.engine, dung lượng ~336 MB) vượt giới hạn 100 MB/tệp của GitHub nên được lưu trữ dự phòng ngoài repository và biên dịch trực tiếp từ mô hình ONNX tương ứng thông qua 	rtexec trên thiết bị Jetson Nano.
