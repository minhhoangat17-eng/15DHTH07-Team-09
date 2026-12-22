# Ứng dụng minh hoạ DA-15: "Cái nút co rút"

Người dùng: người nghiên cứu sinh học muốn biết chỉ số nào quyết định vị trí của protein, và
người học muốn thấy tận mắt một lớp chỉ 5 mẫu thì mô hình xử lý ra sao. Sau khi dùng, họ quyết
định được: nên co rút tới đâu, lớp nào có thể tin kết quả, lớp nào (VAC) không mô hình nào cứu.

## Ba lệnh để chạy (từ thư mục `do_an_DA-15/`, KHÔNG cần Internet)

```
pip install -r requirements.txt
python experiments/chay.py --chi kiem_ke baseline quet_delta quet_chieu long_nhau ban_do gom_cum mo_rong mo_hinh_app
uvicorn app.main:app
```

Mở http://127.0.0.1:8000 . Kho mã đã commit sẵn `results/` và `app/models/`, nên nếu chỉ muốn
xem ứng dụng thì bỏ qua lệnh 2. Tài liệu API tự sinh: http://127.0.0.1:8000/docs (trang /docs
của FastAPI nạp giao diện Swagger từ CDN nên cần mạng; sáu màn hình chính thì không).

## Kiến trúc

- **Huấn luyện ngoại tuyến, ứng dụng chỉ suy luận**: `experiments/chay.py` lưu `bo_chuan.npz`,
  `tam_co_rut.npz`, `lda.npz`, `pca.npz`, `logistic.npz`, `nc_sklearn.joblib` vào `app/models/`.
- **Import từ mã gốc, không sao chép**: `app/trang_thai.py` import `ChuanHoa` từ `data/` và
  `TamLopCoRut`, `LDAFisher`, `PCA_SVD`, `HoiQuyLogisticDaLop` từ `models/`.
- Biểu đồ vẽ bằng **Canvas 2D tự viết** (`static/js/charts.js`, `canvas.js`), không CDN.
- Màn hình 3 chạy trong `threading.Thread`, giao diện hỏi `GET /api/train/status` mỗi 400 ms, có nút Dừng.
- Mọi lời gọi API có 3 trạng thái nhìn thấy được (đang tải / thành công / lỗi), không dùng `alert()`.
  Tắt máy chủ giữa chừng → dải đỏ "Mất kết nối" hiện trong ≤ 4 giây, tự tắt khi máy chủ chạy lại.

| # | Màn hình | API |
|---|---|---|
| 1 | Tổng quan & dữ liệu: kiểm kê động, phân bố lớp, sơ đồ quy trình, 10 mẫu thật | `GET /api/thong_ke`, `GET /api/mau` |
| 2 | Thử mô hình: mẫu kiểm tra hoặc tự nhập, so 6 mô hình cạnh nhau, xác suất, thời gian | `POST /api/du_doan` |
| 3 | Huấn luyện & đánh giá: form siêu tham số, thanh tiến độ, nút Dừng, nhật ký, ma trận nhầm lẫn bấm được, P/R/F1 | `POST /api/train`, `GET /api/train/status`, `POST /api/train/stop` |
| 4 | Giảm chiều (CLO1): LDA/PCA, thanh trượt k, phân tán 2D, tích luỹ có vạch k, đường hiệu năng theo k, bảng trọng số | `GET /api/pca?k=&phep=` |
| 5 | So sánh & kết quả: bảng sắp xếp được, cột có thanh sai số, đường có dải ± ĐLC, tải CSV, kiểm định | `GET /api/results`, `GET /api/results/csv/{ten}` |
| 6 | Cái nút co rút: bản đồ nhiệt 10×8 tắt dần theo Δ, 3 con số, đường macro-F1 + số ô sống chung trục với vạch dọc, chế độ LDA, bật/tắt ERL, bấm ô xem nghĩa đặc trưng, 2 ma trận nhầm lẫn | `GET /api/co_rut/*` |

## Ảnh chụp 6 màn hình

> VIỆC CÒN LẠI CỦA NHÓM: chụp 6 màn hình ở bề rộng 1920px và 768px, lưu vào `app/anh_chup/`
> rồi chèn vào đây: `![Màn hình 1](anh_chup/1_tong_quan.png)` …

## Tương phản màu (WCAG AA ≥ 4,5:1)

| Cặp màu | Tỉ lệ |
|---|---|
| chữ `#1c2430` trên nền `#f6f7f9` | 14,9 : 1 |
| chữ phụ `#4a5563` trên `#ffffff` | 7,6 : 1 |
| chữ trắng trên nút `#0b5394` | 7,4 : 1 |
| chữ `#a4161a` trên nền lỗi `#fde8e8` | 6,4 : 1 |
| chữ `#1b6e3a` trên nền `#e6f4ea` | 5,8 : 1 |

Nhóm cần tự kiểm lại bằng một công cụ contrast checker (vd. WebAIM) và ghi kết quả vào báo cáo.
Thông tin không chỉ truyền bằng màu: các đường khác nhau còn khác kiểu nét và hình điểm, ô
đúng/sai có chữ "✓ ĐÚNG / ✗ SAI", ô đặc trưng đã tắt hiện dấu "·".
