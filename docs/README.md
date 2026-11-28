# Tóm tắt bài báo: *Unsupervised Audio-Visual Lecture Segmentation*

| | |
|---|---|
| **Tác giả** | Darshan Singh S\*, Anchit Gupta\*, C. V. Jawahar, Makarand Tapaswi (CVIT, IIIT Hyderabad) — \* đóng góp ngang nhau |
| **Hội nghị** | IEEE/CVF Winter Conference on Applications of Computer Vision (**WACV 2023**), tr. 5232–5241 |
| **Bản đọc** | [arXiv:2210.16644](https://arxiv.org/abs/2210.16644) · [CVF Open Access](https://openaccess.thecvf.com/content/WACV2023/html/S._Unsupervised_Audio-Visual_Lecture_Segmentation_WACV_2023_paper.html) · bản PDF trong thư mục này |
| **Trang dự án** | <https://cvit.iiit.ac.in/research/projects/cvit-projects/avlectures> |
| **Liên quan tới đề tài** | Phần **"xác định thời điểm phù hợp để sinh câu hỏi"**: chia video bài giảng thành các đoạn chủ đề (≈ hộp kiến thức); cuối mỗi đoạn là thời điểm chèn câu hỏi trắc nghiệm |

---

## 1. Bài toán và động lực

- **Bài toán:** cho một video bài giảng dài, chia nó theo thời gian thành các đoạn ngắn, mỗi đoạn là **một chủ đề con** (*lecture segmentation*). Phương pháp **không giám sát**: không cần nhãn ranh giới để huấn luyện.
- **Vì sao khó hơn chia cảnh phim hay video nấu ăn:** giữa hai chủ đề, hình ảnh thay đổi rất ít (vẫn là giảng viên và cái bảng). Ranh giới chỉ là những thay đổi tinh tế như *xoá bảng* hay *chuyển slide*, còn lời giảng thì chuyển dần sang chủ đề khác.
- **Động lực:** nghiên cứu trên EdX cho thấy sinh viên hoàn thành khoá học chỉ xem trung bình **4,4 phút** của một clip 12–15 phút, nên cần chia nhỏ để dễ điều hướng. Phân đoạn còn là bước đầu cho mục lục đa phương thức, tóm tắt bài giảng và **chèn câu hỏi kiểu quiz giữa bài giảng** (bài báo nêu rõ ứng dụng này ở phần giới thiệu và hướng phát triển).

## 2. Đóng góp chính

1. **Bộ dữ liệu AVLectures**: 86 khoá học, hơn 2.350 bài giảng STEM, khoảng 2.200 giờ (nguồn MIT OpenCourseWare).
2. **Đặt bài toán và xây dựng benchmark** cho phân đoạn bài giảng không giám sát.
3. **Phương pháp** gồm ba bước:
   - học biểu diễn clip đa phương thức (hình ảnh + OCR + lời giảng) bằng tác vụ tự giám sát *ghép lời giảng với hình ảnh cùng thời điểm*;
   - phân cụm bằng **TW-FINCH**, một thuật toán 1-láng-giềng-gần-nhất cho cụm liên tục theo thời gian;
   - kết quả tốt hơn mọi baseline thị giác và văn bản.

## 3. Bộ dữ liệu AVLectures

- Mỗi bài giảng có: video, transcript, kết quả OCR các frame (Google Cloud Vision, **1 frame / 10 giây**, vì nội dung hình ít khi đổi đột ngột). Tuỳ bài có thêm slide, ghi chú bài giảng, bài tập.
- Độ dài trung bình khoảng 55 phút. Có 4 kiểu trình bày: bảng đen, slide, bảng số (digital board), kết hợp. Từ vựng khoảng 13.000 từ, tổng 7,1 triệu từ.
- **CwS (Courses with Segmentation):** 15 khoá, 350 bài giảng có ranh giới chủ đề (ground truth), mỗi bài trung bình 3,2–9,4 đoạn tuỳ khoá. Ground truth lấy theo hai cách:
  - mục lục có mốc thời gian (5 khoá);
  - ghép lại các video ngắn đã được chia sẵn thành bài giảng gốc, sau khi cắt intro/outro (10 khoá).
- **CwoS (Courses without Segmentation):** 71 khoá còn lại, không có nhãn, dùng để pre-train.

## 4. Phương pháp

```
 (a) Chia video thành clip 10–15 s           (b) Joint text-video embedding          (c) Phân đoạn
 ┌─────────────────────────────────┐        ┌──────────────────────────────┐       ┌─────────────────────┐
 │ 2D  ResNet-152, 1 fps  → v2d    │        │ c = [v2d; v3d; o]  → f(c)    │       │ φ_i = [f(c_i),g(t_i)]│
 │ 3D  ResNeXt-101, 1.5/s → v3d    │──────▶ │ t                  → g(t)    │─────▶ │ TW-FINCH (1-NN graph │
 │ OCR text → MPNet → FC  → o      │        │ Context Gating + Max-margin  │       │ + khoảng cách thời   │
 │ Transcript → MPNet → FC → t     │        │ (tự giám sát: ghép clip ↔ lời)│       │ gian) → các segment  │
 └─────────────────────────────────┘        └──────────────────────────────┘       └─────────────────────┘
   (feature extractor bị đóng băng)
```

### 4.1. Chia clip và trích xuất đặc trưng (Sec. 4.1)

- Chia bài giảng thành **clip 10–15 giây, không cắt ngang phụ đề**. Clip là đơn vị nhỏ nhất: ranh giới đoạn chỉ có thể đặt giữa các clip.
- **2D:** ResNet-152 (ImageNet) chạy 1 fps, **max-pooling theo thời gian** thành vector 2048-d (`v2d`).
- **3D:** ResNeXt-101 (Kinetics), 1,5 feature/giây, max-pool thành 2048-d (`v3d`).
- **OCR:** chữ OCR được encode bằng sentence-transformer **MPNet** (`all-mpnet-base-v2`) thành 768-d.
- **Text:** lời giảng (phụ đề) của clip, dùng cùng mô hình MPNet, 768-d.
- Các mô hình trích xuất **không được fine-tune**.

### 4.2. Học joint text-video embedding (Sec. 4.2)

- OCR (768-d) đi qua một lớp FC thành `o` (2048-d), rồi nối với `v2d` và `v3d` thành **`c`** (6144-d). Text đi qua một lớp FC thành **`t`** (4096-d).
- **Context Gating** (Eq. 1, 2):

  `f(c) = (W₁ᶜc + b₁ᶜ) ⊙ σ(W₂ᶜ(W₁ᶜc + b₁ᶜ) + b₂ᶜ)`, và `g(t)` tương tự. `f(c)`, `g(t)` là các vector 4096-d.
- **Max-margin ranking loss** (Eq. 3), với `s_ij = ⟨f(c_i), g(t_j)⟩`:

  `L = Σ_{i∈B} Σ_{j∈N(i)} max(0, δ + s_ij − s_ii) + max(0, δ + s_ji − s_ii)`

  Cặp (clip, lời giảng) cùng thời điểm phải có điểm cao hơn cặp lệch ít nhất δ = 0,1. Một nửa số negative lấy **từ cùng bài giảng** (hard negative), nửa còn lại từ bài giảng khác. Mini-batch |B| = 32.
- **Huấn luyện (Supp. E):** Adam, lr 1e-4, lr decay 0,9, GPU 1080Ti. **Pre-train trên CwoS, rồi fine-tune không giám sát trên CwS.** Vì không cần nhãn, có thể fine-tune trên chính khoá học cần phân đoạn.

### 4.3. Phân đoạn bằng TW-FINCH (Sec. 4.3)

- Biểu diễn mỗi clip bằng **`φ_i = [f(c_i), g(t_i)]`**.
- Khoảng cách giữa hai clip m và n:
  - đặc trưng: `E_s(m,n) = 1 − ⟨φ_m, φ_n⟩` (Eq. 4);
  - thời gian: `E_τ(m,n) = |τ_m − τ_n| / T`, với τ là timestamp của clip và T là độ dài bài giảng (Eq. 5);
  - kết hợp: **`E(m,n) = E_s(m,n) · E_τ(m,n)^α`** (Eq. 6).
- Giữ cho mỗi đỉnh một cạnh tới láng giềng gần nhất (đồ thị 1-NN); mỗi thành phần liên thông là một cụm. TW-FINCH gộp đệ quy, lấy trung bình cả đặc trưng lẫn timestamp, cho tới khi còn đúng số cụm mong muốn.
- **Liên tục theo thời gian:** nhãn phải có dạng `[0,0,1,1,1,2,2]`, không phải `[0,1,0,2,2,1,1]`. TW-FINCH gốc tương đương α = 1. Với embedding đã học, đôi khi kết quả chưa liên tục, nên **tăng α thêm 0,1 mỗi lần** cho tới khi đạt.
- **Số đoạn:** bài báo dùng **số đoạn của ground truth**. Supp. D.1: khi không biết số đoạn, lấy **partition thứ 3 từ cuối** trong hierarchy của TW-FINCH. Cách này gần GT hơn partition thứ 2 từ cuối (sai số số cụm L1 = 4,6 so với 8,6), nhưng vẫn kém hẳn so với dùng số đoạn GT (NMI 72,1 so với 79,8).

## 5. Thực nghiệm

**Thước đo:**

| Thước đo | Ý nghĩa |
|---|---|
| **NMI** | Normalized Mutual Information |
| **MoF** | Mean over Frames |
| **IoU** | Jaccard |
| **F1** | F1 theo segment |
| **BS@k** | Tỉ lệ ranh giới dự đoán khớp ranh giới GT trong ±k giây |

Bài báo chọn **k = 30** vì giảng viên thường mất 25–30 giây (trả lời câu hỏi, xoá bảng…) trước khi sang chủ đề mới. Mọi phương pháp dùng **số đoạn của GT**, trừ TextTiling (không đặt được số đoạn).

**Table 1 — 350 bài giảng của 15 khoá CwS:**

| # | Phương pháp | Dữ liệu dùng | NMI | MoF | IoU | F1 | BS@30 |
|---|---|---|---|---|---|---|---|
| 1 | Naive (chia đều) | – | 71,8 | 75,5 | 62,7 | 74,0 | 32,5 |
| 2 | Content-Aware Detector (PySceneDetect) | hình | 72,9 | 73,3 | 59,4 | 65,9 | 57,0 |
| 3 | TextTiling (NLTK) | transcript | 67,9 | 64,7 | 46,3 | 50,9 | 33,7 |
| 4 | LDA + TW-FINCH | transcript | 70,0 | 72,4 | 57,6 | 68,2 | 38,8 |
| 5 | K-Means | embedding đã học | 63,9 | 66,8 | 48,2 | 55,7 | 44,9 |
| 6 | CTE | embedding đã học | 67,2 | 67,3 | 48,1 | 57,3 | 41,5 |
| 7 | Vanilla TW-FINCH | feature hình | 71,6 | 71,3 | 56,5 | 66,4 | 46,9 |
| 8 | Vanilla TW-FINCH | feature text | 74,6 | 75,4 | 62,0 | 71,2 | 48,9 |
| 9 | Vanilla TW-FINCH | hình + text | 74,9 | 75,1 | 61,7 | 70,9 | 52,1 |
| **10** | **Ours (joint embedding + TW-FINCH)** | **embedding đã học** | **79,8** | **80,3** | **69,2** | **76,9** | **58,7** |

**Nhận xét của tác giả:**

- **Naive rất mạnh**, vượt cả K-Means và CTE, vì giảng viên thường dành thời gian gần bằng nhau cho các chủ đề: khoảng 20% số bài giảng có ranh giới GT nằm trong vòng 3 phút quanh ranh giới chia đều.
- **TextTiling kém nhất**: chỉ dùng văn bản và không chọn được số đoạn.
- Content-Aware Detector mạnh ở bài giảng slide, hoặc ở những khoá được ghép từ các video quay riêng (ánh sáng, góc máy thay đổi).
- **Embedding đã học hơn Vanilla TW-FINCH khoảng 5 điểm NMI**, nên học biểu diễn "hiểu bài giảng" là yếu tố then chốt. Phương pháp tốt nhất ở mọi số đoạn GT và ở cả bài giảng bảng đen lẫn không bảng đen.

## 6. Ablation — điều gì quan trọng?

| Thí nghiệm | Kết quả chính (NMI) | Ý nghĩa |
|---|---|---|
| **Loại feature hình** (Table 2) | 2D 76,6 · 3D 75,1 · **OCR 78,9** · 2D+OCR 79,5 · cả 3 **79,8** | **OCR là feature đơn mạnh nhất**; bỏ 3D chỉ mất 0,3 |
| **Dữ liệu pre-train** (Table 3) | HowTo100M 73,0 · HowTo100M→CwS 74,5 · chỉ CwS 78,5 · chỉ CwoS 77,7 · **CwoS→CwS 79,8** | Pre-train trên bài giảng tốt hơn video hướng dẫn; pre-train rồi fine-tune là tốt nhất |
| **Modality của embedding** (Table 4) | Visual 78,6 · Text 75,6 · **Visual+Text 79,8** | Cần cả hai |
| **Độ dài clip** (Table 5) | 4–8 s: 54,6 · **10–15 s: 79,8** · 20–25 s: 74,5 (BS@30: 26,6 · 58,7 · 36,8) | Clip quá ngắn thì ít thông tin; quá dài thì mất chi tiết do pooling và ranh giới kém chính xác |
| **Không biết số đoạn** (Supp. Table 7) | partition thứ 2 từ cuối 63,7 · thứ 3 từ cuối 72,1 · số GT 79,8 | Ước lượng số đoạn là điểm yếu của phương pháp |
| **Mô hình ngôn ngữ** (Supp. Table 8) | Word2Vec 78,9 · mpnet-v1 79,1 · mpnet-v2 79,8 | Ảnh hưởng nhỏ |
| **Chiều embedding** (Supp. Table 9) | 512: 79,3 · 1024: 79,3 · 2048: 79,8 · 4096: 79,8 | Gần như không ảnh hưởng |
| **Hàm loss** (Supp. Table 12) | NCE 70,6 · **max-margin 79,8** | Max-margin tốt hơn khi batch nhỏ |

**Hai bài học phụ từ phần Supp.:**

- **Phân đoạn mang tính chủ quan.** Hai người gán nhãn độc lập đạt NMI 98,0 và 76,1 so với GT trên cùng một bài. Nhiều cách chia đều hợp lệ, ví dụ gộp hay tách "lý thuyết + ví dụ".
- **Độ chính xác ranh giới bị giới hạn bởi kích thước clip.** Khi k ở BS@k xuống gần 15 s, clip 10–15 s bắt đầu làm giảm điểm.

## 7. Hạn chế

- Cần biết **số đoạn**. Cách tự ước lượng (partition thứ 3 từ cuối) giảm mạnh chất lượng.
- Hiệu quả của embedding dựa vào **pre-train trên dữ liệu lớn** (2.350 bài giảng). Fine-tune chỉ trên dữ liệu nhỏ thì kém hơn (Table 3).
- Dữ liệu là bài giảng **STEM tiếng Anh** của MIT. Các mô hình gốc (ResNet ImageNet, MPNet tiếng Anh, Google OCR) chưa phù hợp sẵn cho tiếng Việt.
- Ranh giới chỉ đặt được ở biên clip, nên độ phân giải thời gian khoảng 10–15 s.

---

## 8. Áp dụng vào đề tài (notebooks trong `ai-service/colab/AVLectureSeg/`)

**Thời điểm phù hợp để sinh câu hỏi** = `end_time` của mỗi đoạn (hộp kiến thức). **Nội dung để sinh câu hỏi** = `text_content` của đoạn đó. Đầu ra có cùng định dạng với ground truth `json/*_knowledge_boxes.json`.

| Thành phần bài báo | Cài đặt trong notebook | Lý do khác bài báo |
|---|---|---|
| Clip 10–15 s, không cắt phụ đề | `lecture_01` Bước 3: quy hoạch động chọn điểm cắt trong [10, 15] s, **ưu tiên cắt ở khoảng lặng** | *Mở rộng* (xem dưới) |
| 2D ResNet-152 + 3D ResNeXt-101 | CLIP ViT-B/32, 1 fps, max-pool, pad khung hình thành vuông | Nhẹ, chạy được trên T4; slide ít chuyển động (bỏ 3D chỉ mất 0,3 NMI theo Table 2) |
| Google Cloud Vision OCR | EasyOCR (vi + en), 1 frame / 10 s; lọc chữ cố định (logo, watermark) | Miễn phí, hỗ trợ tiếng Việt |
| MPNet `all-mpnet-base-v2` | `paraphrase-multilingual-MiniLM-L12-v2` (có thể đổi sang `paraphrase-multilingual-mpnet-base-v2`) | Tiếng Việt; Supp. Table 8 cho thấy ảnh hưởng nhỏ |
| Joint embedding (Eq. 1–3), batch 32, δ 0,1, Adam 1e-4, decay 0,9 | `lecture_02` Bước 4, giữ đúng siêu tham số; train trên **mọi bài giảng đã trích feature** | Bài báo pre-train trên 2.350 bài; một bài giảng thì dễ học thuộc, nên có thêm tuỳ chọn bỏ cặp quá gần nhau khỏi negative |
| TW-FINCH (Eq. 4–6), tăng α 0,1 | `lecture_02` Bước 5–6, τ là **timestamp thật** của clip | Đúng bài báo |
| Số đoạn = GT, hoặc partition thứ 3 từ cuối | `NUM_SEGMENTS`: số nguyên / `'paper'` / `'auto'` (= thời lượng / độ dài mong muốn của hộp, mặc định 90 s) | Lúc dùng thật thì không có GT. Với bài LS01 (~19 phút), `'paper'` cho K = 28 — quá nhiều, vì bài báo tính cho bài giảng ~55 phút |

**Phần mở rộng ngoài bài báo (nên trình bày riêng trong báo cáo):**

1. **Chia clip theo khoảng lặng** (`USE_PAUSE_AWARE_CLIPS`, mặc định bật).
   - Trên transcript Whisper của bài LS01, 11/12 ranh giới hộp kiến thức nằm ngay đầu một câu ngắn nhưng kéo dài bất thường: giáo viên ngừng nói khi chuyển slide, ví dụ "Đến với phần lời giải" kéo dài 4,4 s. Ranh giới còn lại có khoảng trống 6 s giữa hai câu.
   - Cắt clip tại các khoảng lặng đó (vẫn giữ clip 10–15 s, không cắt câu) làm sai lệch trung bình giữa ranh giới GT và ranh giới clip gần nhất giảm từ **4,9 s xuống 0,3 s**. Giới hạn trên của NMI do lưới clip tăng từ 91,9 lên 99,5.
2. **Gộp đoạn < 30 s** (`MIN_SEGMENT_DURATION`), vì hộp quá ngắn không đủ nội dung để sinh câu hỏi.
3. **Dời ranh giới tới khoảng lặng lớn hơn hẳn trong ±1 clip** (`SNAP_TO_PAUSE`, **mặc định tắt**). Bước này giúp khi ranh giới còn lệch một clip, nhưng làm hỏng ranh giới đã đúng nếu gần đó có khoảng lặng dài không phải chuyển chủ đề (ví dụ đoạn kết quảng cáo sách dài 27 s). Bước 9 của `lecture_02` in kết quả cả khi bật và tắt.

**Kiểm chứng nhanh trên transcript LS01.** Chỉ dùng feature transcript, tương ứng Table 1 hàng 8. *Chưa có hình ảnh và OCR, nên chỉ mang tính tham khảo.* Ba dòng đầu dùng cùng cách chia clip cũ, để tách riêng tác dụng của các sửa đổi trong TW-FINCH:

| Cấu hình (K = 13 đoạn như GT) | NMI | BS@10 | BS@30 |
|---|---|---|---|
| Naive (chia đều) | 79,5 | 33,3 | 50,0 |
| TW-FINCH bản cũ (τ = chỉ số clip, không tăng α) | 78,5 | 41,7 | 58,3 |
| TW-FINCH đã sửa (τ = timestamp, tăng α tới khi liên tục) | 83,1 | 58,3 | 75,0 |
| + clip theo khoảng lặng | 78,4 | 25,0 | 75,0 |
| + clip theo khoảng lặng + snap khoảng lặng | 80,7 | 50,0 | 66,7 |

**Cách đọc bảng:**

- Riêng việc cài đúng Eq. 5 và bước tăng α của bài báo đã cải thiện rõ, ổn định ở các K từ 11 đến 13.
- Clip theo khoảng lặng nâng *giới hạn trên* của độ chính xác ranh giới, nhưng **khi chỉ có transcript** thì NMI thực tế dao động ±3–5 điểm tuỳ K và lưới clip, chưa thấy lợi thế rõ.
- Lý do là nội dung transcript lặp lại nhiều giữa các phần ("diễn biến", "ý nghĩa", "bài học" được nhắc lại ở phần luyện tập), nên cần đặc trưng hình ảnh và OCR (chuyển slide) mới phân biệt được.
- Chạy Bước 9 của `lecture_02` để có số liệu thật trên video. Bước này so sánh Naive, Vanilla TW-FINCH và Joint embedding với GT, có và không snap.

**Kiểm thử toàn bộ pipeline** (video tổng hợp có slide đổi đúng tại các mốc GT, để kiểm tra code chứ không phải độ chính xác thật):

- 12/12 ranh giới nằm trong ±10 s; 11/12 trùng khít, ranh giới còn lại lệch 3,9 s do lưới clip.
- File đầu ra đọc được trực tiếp bằng `TextTiling/lecture_03_evaluate.ipynb`.

---

## 9. Tài liệu tham khảo chính

- D. Singh S, A. Gupta, C. V. Jawahar, M. Tapaswi. *Unsupervised Audio-Visual Lecture Segmentation.* WACV 2023. arXiv:2210.16644.
- S. Sarfraz et al. *Temporally-Weighted Hierarchical Clustering for Unsupervised Action Segmentation* (**TW-FINCH**). CVPR 2021.
- S. Sarfraz, V. Sharma, R. Stiefelhagen. *Efficient Parameter-free Clustering Using First Neighbor Relations* (**FINCH**). CVPR 2019.
- A. Miech et al. *HowTo100M: Learning a Text-Video Embedding by Watching Hundred Million Narrated Video Clips.* ICCV 2019 (kiến trúc gated embedding + max-margin loss).
- A. Miech, I. Laptev, J. Sivic. *Learning a Text-Video Embedding from Incomplete and Heterogeneous Data.* arXiv:1804.02516 (Context Gating).
- K. Song et al. *MPNet: Masked and Permuted Pre-training for Language Understanding.* NeurIPS 2020.
- P. J. Guo, K. Reinecke. *Demographic Differences in How Students Navigate Through MOOCs.* Learning @ Scale 2014.
