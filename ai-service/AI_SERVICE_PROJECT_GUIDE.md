# Lecture MCQ --- AI Service Project Guide

## 1. Mục tiêu dự án

Đây là AI Service cho đề tài:

**Nghiên cứu phương pháp phát hiện điểm kiến thức và xác định thời điểm
phù hợp sinh câu hỏi trắc nghiệm theo thời gian từ video bài giảng.**

Mục tiêu hệ thống:

```text
Video bài giảng
      ↓
Xử lý video
      ↓
Speech-to-Text + Timestamp
      ↓
Phân đoạn nội dung
      ↓
Phát hiện Knowledge Point
      ↓
Xác định timestamp phù hợp
      ↓
Sinh câu hỏi trắc nghiệm (MCQ)
      ↓
Kết quả cho Web
```

---

## 2. Kiến trúc toàn bộ project

Project là monorepo:

```text
lecture-mcq/
│
├── ai-service/          ← AI/ML chính, Python
├── data/                ← dữ liệu nghiên cứu
├── notebooks/           ← thử nghiệm/phân tích
│
└── web/
    ├── backend/         ← ASP.NET Core 8
    └── frontend/        ← Vue.js
```

AI Service được deploy độc lập và được ASP.NET Core Backend gọi qua HTTP
API.

```text
Vue.js
   ↓
ASP.NET Core 8
   ↓ HTTP
Python AI Service
   ↓
AI/ML Pipeline
```

---

## 3. Cấu trúc AI Service

Cấu trúc đích:

```text
ai-service/
│
├── src/
│   ├── video/
│   │   ├── __init__.py
│   │   ├── video_reader.py
│   │   ├── frame_extractor.py
│   │   └── audio_extractor.py
│   │
│   ├── speech/
│   │   ├── __init__.py
│   │   ├── transcription.py
│   │   └── timestamp.py
│   │
│   ├── knowledge/
│   │   ├── __init__.py
│   │   ├── segmentation.py
│   │   └── knowledge_point.py
│   │
│   ├── question/
│   │   ├── __init__.py
│   │   ├── generator.py
│   │   └── validator.py
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py
│   │
│   ├── config.py
│   └── pipeline.py
│
├── models/
│   ├── pretrained/
│   └── checkpoints/
│
├── experiments/
│   ├── 01_transcription/
│   ├── 02_segmentation/
│   ├── 03_knowledge_point/
│   └── 04_question_generation/
│
├── tests/
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

### Tuy nhiên không tạo tất cả ngay từ đầu.

Phát triển theo kiểu:

**Học tới đâu → làm project tới đó.**

Cấu trúc ban đầu tối thiểu:

```text
ai-service/
│
├── src/
│   └── video/
│       ├── __init__.py
│       └── video_reader.py
│
├── experiments/
├── tests/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

Các module tiếp theo chỉ tạo khi bắt đầu học/chạy phần đó.

---

## 4. Vai trò từng module

### `src/video/`

Xử lý video đầu vào.

- `video_reader.py`: mở video, đọc metadata, frame cơ bản.
- `frame_extractor.py`: trích xuất frame.
- `audio_extractor.py`: tách audio từ video.

### `src/speech/`

Speech-to-Text và timestamp.

- `transcription.py`: chuyển tiếng nói thành văn bản.
- `timestamp.py`: quản lý/chuẩn hóa timestamp của transcript.

### `src/knowledge/`

Phần nghiên cứu quan trọng của đề tài.

- `segmentation.py`: chia transcript/nội dung thành các đoạn.
- `knowledge_point.py`: phát hiện/xác định Knowledge Point.

### `src/question/`

Sinh và kiểm tra MCQ.

- `generator.py`: sinh câu hỏi.
- `validator.py`: kiểm tra chất lượng/cấu trúc câu hỏi.

### `src/api/`

API cho ASP.NET Core gọi.

`api/` chỉ chịu trách nhiệm nhận request, gọi pipeline và trả response;
không chứa logic AI chính.

### `pipeline.py`

Điều phối toàn bộ quy trình AI:

```text
Video
 ↓
Video Processing
 ↓
Speech-to-Text
 ↓
Segmentation
 ↓
Knowledge Point Detection
 ↓
Timestamp Selection
 ↓
Question Generation
 ↓
Result
```

### `models/`

Model pretrained và checkpoint model tự huấn luyện/fine-tune.

### `experiments/`

Các thí nghiệm phục vụ NCKH. Đây là nơi thử nghiệm phương pháp, so sánh
model, lưu kết quả và đánh giá; không phải production code.

### `tests/`

Unit test/integration test cho AI Service.

### `main.py`

Entry point để chạy AI Service, về sau có thể khởi chạy FastAPI.

---

## 5. Nguyên tắc phát triển

Không học xong toàn bộ lý thuyết rồi mới làm project.

Quy trình:

```text
Học kiến thức
    ↓
Code ví dụ nhỏ
    ↓
Đưa vào AI Service
    ↓
Chạy trên video thật
    ↓
Đánh giá kết quả
    ↓
Phát hiện vấn đề
    ↓
Học kiến thức tiếp theo
```

Các chương 1--6 trước đây chỉ là **project nháp/luyện tập**, không phải
cấu trúc chính của project.

Từ thời điểm này, `ai-service` là project AI chính.

---

## 6. Thứ tự phát triển

### Giai đoạn 1 --- Video

```text
video_reader.py
      ↓
frame_extractor.py
      ↓
audio_extractor.py
```

### Giai đoạn 2 --- Speech

```text
audio
 ↓
Speech-to-Text
 ↓
transcript + timestamp
```

### Giai đoạn 3 --- Knowledge Point

```text
transcript
 ↓
segmentation
 ↓
knowledge point detection
 ↓
timestamp selection
```

### Giai đoạn 4 --- MCQ

```text
knowledge point
 ↓
question generation
 ↓
validation
```

### Giai đoạn 5 --- AI API

```text
ASP.NET Core
      ↓ HTTP
FastAPI
      ↓
pipeline.py
```

### Giai đoạn 6 --- Web Demo

```text
Vue.js
   ↓
ASP.NET Core 8
   ↓
AI Service
```

---

## 7. Những gì cần train và những gì có thể gọi model/API

Không mặc định tự train tất cả.

Trong quá trình làm sẽ phân loại:

```text
Model có sẵn
    ↓
Có thể dùng trực tiếp
```

hoặc:

```text
Model có sẵn
    ↓
Fine-tune
```

hoặc:

```text
Phương pháp nghiên cứu
    ↓
Tự xây dựng / huấn luyện
```

Đặc biệt, việc sinh MCQ không nhất thiết phải tự train một LLM từ đầu.
Có thể sử dụng model/LLM có sẵn và tập trung đóng góp nghiên cứu vào:

- phát hiện Knowledge Point;
- phân đoạn nội dung;
- xác định timestamp phù hợp;
- chiến lược sinh câu hỏi;
- phương pháp đánh giá/chọn câu hỏi.

Quyết định cuối cùng sẽ dựa trên kết quả thí nghiệm.

---

## 8. Deployment

Project có thể deploy dưới dạng monorepo trên Railway.

Các service:

```text
Railway Project
│
├── Frontend
│   └── /web/frontend
│
├── Backend
│   └── /web/backend
│
└── AI Service
    └── /ai-service
```

AI Service chạy độc lập với Backend.

```text
Frontend
   ↓
ASP.NET Core 8
   ↓ HTTP
Python AI Service
```

AI Service có thể bắt đầu bằng CPU để nghiên cứu/demo. Nếu model sau này
cần GPU, có thể chuyển AI Service sang GPU cloud khác mà không cần thay
đổi kiến trúc Frontend/Backend.

---

## 9. Quy tắc khi tiếp tục phát triển với AI assistant

Nếu cần nhắc lại định hướng project, hãy đưa file này cho AI assistant
và yêu cầu đọc trước khi tiếp tục.

Các điểm cần nhớ:

1. `ai-service` là phần AI/ML chính của đề tài.
2. Python được dùng cho AI Service.
3. Frontend là Vue.js.
4. Backend là ASP.NET Core 8.
5. AI Service và Web Backend là hai service độc lập.
6. Học tới đâu triển khai vào project tới đó.
7. Không quay lại cách tổ chức theo `chapter1`, `chapter2`, ... cho
   project chính.
8. Không tạo hàng loạt file rỗng khi chưa cần.
9. `knowledge/` là một khu vực nghiên cứu quan trọng.
10. `experiments/` dùng cho các thí nghiệm NCKH, không trộn với
    production code.
11. Không mặc định phải tự train toàn bộ AI; phải xác định model nào
    dùng pretrained, model nào fine-tune và phần nào là đóng góp nghiên
    cứu.
12. Mục tiêu cuối cùng là một AI pipeline có thể được ASP.NET Core gọi
    và được Vue.js sử dụng thông qua Web Backend.

---

## 10. Trạng thái hiện tại

**Current focus:** bắt đầu xây AI Service từ phần xử lý video.

Bước tiếp theo:

```text
src/video/video_reader.py
```

Mục tiêu đầu tiên:

```text
video.mp4
   ↓
OpenCV
   ↓
Đọc video
   ↓
FPS
Frame count
Duration
Resolution
```

Sau khi phần này hoạt động ổn định mới chuyển sang bước tiếp theo.

Điểm đóng góp và đáng nghiên cứu

Phương pháp truyền thống (phổ biến nhất là **TextTiling** hoặc **Sequential Cosine Gap** ) hoạt động theo nguyên lý "so sánh trượt" (sliding window): tính độ tương đồng giữa đoạn văn bản **$A$** và đoạn văn bản **$B$** ngay kề sau nó. Nếu điểm tương đồng bị rơi xuống một "thung lũng" (drop/valley) vượt quá ngưỡng chỉ định, hệ thống sẽ đánh dấu đó là điểm chuyển tiếp (Boundary).

So với cách làm này, phương pháp **Hộp kiến thức (Knowledge Box)** của bạn sở hữu những ưu điểm vượt trội cả về mặt kỹ thuật thuật toán lẫn ứng dụng thực tế trong EdTech:

### 1. Khắc phục lỗi "Nói lan man / Nhắc lại" (Semantic Drift & Recurrence)

- **Phương pháp cũ:** Chỉ so sánh câu **$N$** với câu **$N+1$**. Nếu giảng viên đang nói về _Phương trình bậc 2_ , sau đó chèn 1 câu ví dụ ngoài lề ( _"Bài này hôm qua thầy đã dặn rồi..."_ ), phương pháp cũ sẽ thấy sự sụt giảm độ tương đồng và ngay lập tức ngắt thành một điểm chuyển tiếp sai.
- **Phương pháp Hộp ngăn:** So sánh câu **$N$** với **Prototype (Vector đại diện tổng thể)** của toàn bộ Hộp. Một câu nói lệch hướng ngắn chưa đủ sức làm sụp đổ giá trị Prototype của Hộp, giúp hệ thống không bị ngắt vụn (Over-segmentation) bởi các câu giao tiếp/ví dụ ngắn.

### 2. Định hình được "Lõi kiến thức" (Knowledge Context) để sinh câu hỏi chất lượng

- **Phương pháp cũ:** Chỉ tìm ra được **mốc thời gian ngắt** (ví dụ: ngắt ở phút 03:15). Khi muốn sinh câu hỏi trắc nghiệm, nó phải "đoán" xem nên cắt lấy bao nhiêu câu đằng trước phút 03:15 để gửi cho LLM. Cắt ngắn quá thì thiếu thông tin, cắt dài quá thì dính sang bài cũ.
- **Phương pháp Hộp ngăn:** Bản thân Hộp ngăn vừa làm nhiệm vụ **tìm điểm ngắt** (khi Đóng Hộp), vừa đóng vai trò là một **Gói ngữ cảnh (Context Container)** hoàn chỉnh chứa toàn bộ nội dung của chủ đề đó. Bạn chỉ cần lấy toàn bộ `text_content` trong Hộp đưa cho LLM, đảm bảo LLM có đủ dữ liệu để tạo ra câu hỏi sát thực tế và đúng trọng tâm.

### 3. Tự điều chỉnh và tích lũy thông tin (Dynamic Updating)

- **Phương pháp cũ:** Tĩnh (Static). Mỗi câu nói đứng độc lập, không có cơ chế học hay tích lũy ngữ nghĩa của đoạn văn vừa trôi qua.
- **Phương pháp Hộp ngăn:** Động (Dynamic). Thông qua thuật toán **Moving Average** , mỗi khi nhận thêm 1 câu đúng chủ đề, `Prototype` của Hộp lại được "củng cố" và cập nhật. Hộp càng chứa nhiều thông tin, đại diện ngữ nghĩa của nó càng chính xác, giúp việc nhận diện thời điểm kết thúc chủ đề đạt độ tin cậy cao hơn.


### So sánh tổng quan giữa 2 phương pháp

| **Tiêu chí**               | **Phương pháp cũ (Sequential Gap Detection)**                                     | **Phương pháp đề xuất (Knowledge Box)**                                        |
| ---------------------------------- | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| **Cơ chế so sánh**        | So sánh cục bộ giữa 2 cửa sổ/câu kề nhau (**$S_i$**vs**$S_{i+1}$**) | So sánh câu mới với**Vector trung bình đại diện**cho toàn bộ Hộp          |
| **Khả năng chống nhiễu** | Kém (dễ ngắt vô lý khi thầy cô nói đùa, chêm câu giao tiếp)                    | Tốt (Vector Prototype giữ vững trọng tâm ngữ nghĩa)                                 |
| **Đầu ra (Output)**        | Chỉ trả về vị trí/thời điểm ngắt (Timestamps)                                      | Trả về cả**Thời điểm ngắt + Khối nội dung hoàn chỉnh**để sinh câu hỏi |
| **Độ nhạy ngữ cảnh**    | Dễ bị ảnh hưởng bởi biến động từ ngữ ngắn hạn                                  | Bắt được mạch kiến thức tổng thể của cả đoạn bài giảng                      |
