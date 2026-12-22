# DA-15 · Lớp chỉ có năm mẫu: tâm lớp co rút trên dữ liệu vị trí protein

Nhóm 09 · Lớp 15DHTH07 · Học máy · HK1 2026-2027 · Nhóm trưởng: Đỗ Minh Hoàng

Bài toán: phân lớp 10 vị trí cư trú của protein nấm men (bộ **Yeast**, UCI mã 110, 1.484 × 8,
lớp CYT 463 mẫu, lớp ERL 5 mẫu). Câu hỏi nghiên cứu: co rút tâm lớp (phép **CHỌN** đặc trưng)
bao nhiêu thì cứu được lớp hiếm mà lớp lớn chưa bị hại, và nó khác gì so với chiếu xuống ít
chiều hơn bằng LDA (phép **CHIẾU**)?

## Ba lệnh tái tạo TOÀN BỘ kết quả trong báo cáo

```
pip install -r requirements.txt
python experiments/chay.py --tat-ca
python analysis/ve_hinh.py
```

- Lệnh 2 tự tải `yeast.zip` từ UCI vào `data/raw/` (lần đầu cần mạng), chạy mọi thí nghiệm
  (≈ 6 phút trên máy 4 nhân), chỉ ghi SỐ ra `results/*.csv|npz|json` và lưu mô hình cho ứng dụng
  vào `app/models/`.
- Lệnh 3 đọc `results/` và sinh mọi hình vào `results/hinh/`, mọi bảng vào `results/bang/`.
- Kiểm thử (bắt buộc, chứng minh bản tự viết khớp scikit-learn và không rò rỉ):
  `python -m pytest tests -q` → 49 bài kiểm thử.
- Ứng dụng web 6 màn hình: xem [app/README_APP.md](app/README_APP.md)
  (`uvicorn app.main:app` rồi mở http://127.0.0.1:8000).

Báo cáo và biểu mẫu bản Word (có trang bìa, mục lục): `python bao_cao/tao_word.py` → `bao_cao/word/*.docx`
(nguồn nội dung là các tệp `.md` trong `bao_cao/`; sửa `.md` rồi chạy lại lệnh này).

Thử nhanh (5 phần × 2 lần thay vì × 10): `python experiments/chay.py --tat-ca --nhanh`.

## Cây thư mục

```
do_an_DA-15/
├── README.md                ba lệnh chạy lại toàn bộ
├── requirements.txt         ghim phiên bản
├── data/
│   ├── nap.py               tải + nạp yeast.data (khoảng trắng), kiểm kê trung thực
│   ├── tien_xu_ly.py        ChuanHoa tự viết, chia phân tầng 80/20 và k phần TỰ VIẾT
│   └── raw/                 dữ liệu gốc (KHÔNG đưa lên kho mã)
├── models/
│   ├── tam_co_rut.py        ★ Tâm lớp co rút (Tibshirani 2002) tự viết bằng NumPy
│   ├── lda.py               ★ LDA Fisher đa lớp tự viết (S_W, S_B, trị riêng tổng quát)
│   ├── pca.py               ★ PCA qua SVD tự viết
│   ├── giam_chieu.py        gom các phép giảm chiều + mô hình kết hợp chiếu-rồi-co-rút
│   ├── do_do.py             macro-F1, F1 từng lớp, ma trận nhầm lẫn, ARI, NMI tự viết
│   ├── kmeans.py            k-means++ / Lloyd tự viết (bài gom cụm đối chứng)
│   ├── logistic.py          hồi quy logistic đa lớp có trọng số lớp, gradient descent
│   ├── lay_mau_lai.py       lấy mẫu lại: tăng / giảm / sinh mẫu láng giềng
│   └── doi_chieu.py         bản scikit-learn CHỈ để kiểm chứng
├── experiments/
│   ├── cau_hinh.py          MỌI siêu tham số + hạt giống ở một chỗ
│   ├── danh_gia.py          CV phân tầng 5×10, CV lồng 4 phần để dò Δ và k
│   └── chay.py              chạy toàn bộ thí nghiệm, ghi số ra results/
├── analysis/
│   ├── kham_pha.py          7 biểu đồ khám phá
│   ├── ban_do.py            bản đồ nhiệt 10 lớp × 8 đặc trưng, bảng chéo gom cụm
│   ├── vi_du_tay.py         ví dụ tính tay 6 protein, 3 lớp, 2 đặc trưng
│   └── ve_hinh.py           sinh MỌI hình và bảng từ results/
├── tests/                   test_thuat_toan.py (khớp sklearn), test_ro_ri.py, test_app.py
├── results/                 số liệu .csv/.npz/.json, hinh/, bang/ (CÓ commit)
├── app/                     ứng dụng FastAPI + HTML/CSS/JS thuần, 6 màn hình
└── bao_cao/                 nguồn .md, tao_word.py, word/ (báo cáo, biên bản, kế hoạch… bản .docx)
```

## Các quyết định chốt TRƯỚC khi chạy mô hình đầu tiên (giai đoạn 0)

| Câu hỏi | Trả lời |
|---|---|
| Chia dữ liệu thế nào? | Kiểm định chéo phân tầng **5 phần × 10 lần** (hạt giống 20262027…20262036) = 50 lần đo mỗi cấu hình. Bộ chia phân tầng tự viết; kiểm tra tường minh mỗi phần kiểm tra có đúng 1 mẫu ERL. Ứng dụng web dùng thêm một lần chia 80/20 phân tầng (ERL 4/1). |
| Lớp ERL 5 mẫu? | **GIỮ** lớp ERL. Lý do: đó chính là đối tượng của câu hỏi nghiên cứu; bỏ đi thì không trả lời được câu (e). Đã chạy thêm phương án BỎ ERL (9 lớp) chỉ để đo ảnh hưởng, ghi rõ trong mọi bảng. |
| Độ đo chính? | **macro-F1** (mọi lớp cùng trọng số). Đoán luôn CYT đã được 31,2% độ chính xác nhưng macro-F1 chỉ 0,048. Kèm F1 từng lớp. |
| So sánh bằng gì? | **Wilcoxon ghép cặp** hai phía trên 50 lần đo, chênh lệch là thật khi p < 0,05. F1 của riêng ERL KHÔNG kiểm định (5 mẫu quá ít), chỉ báo cáo kèm độ lệch chuẩn. |
| Dò Δ và k ở đâu? | **CV lồng** 4 phần bên trong tập huấn luyện của từng fold ngoài (4 phần vì tập huấn luyện chỉ còn 4 mẫu ERL). Không bao giờ dò trên phần kiểm tra. |
| Tiên nghiệm lớp? | Tiên nghiệm **đều** (π_k = 1/K) vì độ đo chính coi mọi lớp như nhau; tiên nghiệm tỉ lệ chạy như đối chứng. |
| Hai cột cờ erl, pox? | Chuẩn hoá cả 8 cột như nhau (StandardScaler, khớp trên tập huấn luyện); phương án "chỉ trừ trung bình" chạy như phân tích độ nhạy. |

## Kết quả chính (giữ ERL, 50 lần đo, trung bình ± độ lệch chuẩn)

| Phương pháp | macro-F1 |
|---|---|
| Đoán luôn CYT | 0,048 ± 0,000 |
| Tâm lớp tự viết, Δ = 0 | 0,511 ± 0,042 |
| Tâm lớp co rút, Δ dò lồng | 0,508 ± 0,040 (p = 0,052 so với Δ = 0: không khác biệt thật) |
| LDA tự viết, k dò lồng | 0,510 ± 0,042 |
| PCA tự viết, k dò lồng | 0,508 ± 0,041 |
| LDA 8 chiều rồi co rút | 0,513 ± 0,043 |
| Hồi quy logistic (không can thiệp) | 0,542 ± 0,055 |

Trả lời câu hỏi nghiên cứu: co rút **không** nâng macro-F1 ở bất kỳ Δ nào (đường giảm đơn điệu,
mọi Δ > 0 kém Δ = 0 có ý nghĩa). Nó là phép **chọn đặc trưng gần như miễn phí**: tới Δ = 0,5 bỏ
được 25/80 ô lớp × đặc trưng mà chỉ mất 0,009 macro-F1. Lớp ERL (5 mẫu) được cứu bởi
**chọn**: một cột duy nhất `erl` (tín hiệu HDEL) sống tới Δ ≈ 12-14 và giữ F1 của ERL ở
0,62 ± 0,26 suốt đường quét; LDA cũng cứu ERL nhưng chỉ khi k ≥ 3 và trục mới không còn tên.
Lớp VAC thì không lối nào cứu được (F1 ≤ 0,07): nó không có đặc trưng riêng, mất hết đặc trưng ở
Δ ≈ 1,4 và bị nuốt vào cụm của ME1 khi gom cụm. Chi tiết: [bao_cao/BAO_CAO.md](bao_cao/BAO_CAO.md).

## Khai báo dùng công cụ AI

Xem Phụ lục A của báo cáo ([bao_cao/BAO_CAO.md](bao_cao/BAO_CAO.md)). Mọi thành viên phải đọc hiểu và giải thích
được từng dòng mã của phần mình phụ trách trước buổi bảo vệ.
