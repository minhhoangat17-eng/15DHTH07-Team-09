"""MỌI siêu tham số và đường dẫn của đồ án DA-15 nằm ở đây, không rải rác trong mã.

Quy ước (tài liệu 07b, Phần II):
- Mọi nguồn ngẫu nhiên lấy hạt giống từ HAT_GIONG, dùng bộ sinh riêng
  np.random.default_rng(HAT_GIONG + lan_chay), không dùng trạng thái toàn cục.
- Mọi con số báo cáo là trung bình ± độ lệch chuẩn trên 5 phần x 10 lần = 50 lần đo.
"""
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- đường dẫn
GOC = Path(__file__).resolve().parents[1]
THU_MUC_RAW = GOC / "data" / "raw"
THU_MUC_KET_QUA = GOC / "results"
THU_MUC_HINH = THU_MUC_KET_QUA / "hinh"
THU_MUC_MO_HINH_APP = GOC / "app" / "models"

# ---------------------------------------------------------------- ngẫu nhiên
HAT_GIONG = 20262027
SO_LAN_LAP = 10            # 10 lần lặp với 10 hạt giống HAT_GIONG + 0..9
SO_PHAN = 5                # kiểm định chéo phân tầng 5 phần -> 50 lần đo / cấu hình
SO_PHAN_TRONG = 4          # CV lồng bên trong: tập huấn luyện mỗi fold chỉ còn 4 mẫu ERL
TY_LE_KIEM_TRA = 0.2       # chỉ dùng cho mô hình cuối của ứng dụng web

# ---------------------------------------------------------------- phương án lớp ERL
# Đã chốt từ giai đoạn 0: GIỮ lớp ERL (5 mẫu). Phân tầng 5 phần đặt đúng 1 mẫu ERL vào
# mỗi phần, tập huấn luyện của mỗi fold có 4 mẫu ERL. Mọi bảng ghi "phương án: giữ ERL".
PHUONG_AN_ERL = "giu"

# ---------------------------------------------------------------- tiền xử lý
# Hai cột erl, pox gần như cờ nhị phân. Chuẩn hoá theo độ lệch chuẩn làm chúng phồng lên
# (mẫu ERL có erl = 1,0 nằm cách trung bình ~8,6 độ lệch chuẩn). Phương án đã chốt: chuẩn
# hoá CẢ 8 cột như nhau (StandardScaler, đúng lộ trình B3), vì độ phồng ấy chính là tín
# hiệu sinh học HDEL của lớp ERL. Phương án còn lại (chỉ trừ trung bình ở erl, pox) được
# chạy như PHÂN TÍCH ĐỘ NHẠY trong thí nghiệm `xu_ly_co`, không dùng để chọn mô hình.
COT_CO = ("erl", "pox")
CHUAN_HOA_COT_CO = True

# ---------------------------------------------------------------- tâm lớp co rút
BUOC_DELTA = 0.1
DELTA_TOI_DA = 12.5        # với Yeast mọi đặc trưng chết quanh Δ ≈ 12 (lớp ME3 chết cuối)
LUOI_DELTA = np.round(np.arange(0.0, DELTA_TOI_DA + 1e-9, BUOC_DELTA), 4)
# Tiên nghiệm lớp trong điểm số δ_k(x) = Σ (x_i - x̄'_ik)²/(s_i+s0)² - 2 log π_k.
# Chốt TRƯỚC khi chạy: dùng tiên nghiệm ĐỀU (π_k = 1/K, số hạng log thành hằng số) vì độ
# đo chính là macro-F1 - mọi lớp nặng như nhau. Tiên nghiệm theo tỉ lệ (π_k = n_k/n) tối
# ưu ĐỘ CHÍNH XÁC, đẩy mẫu về lớp đông; được chạy như phương án đối chứng `tien_nghiem`.
DUNG_TIEN_NGHIEM = False

# ---------------------------------------------------------------- giảm chiều
LUOI_K = list(range(1, 9))  # LDA và PCA: 1..8 chiều (trần LDA = min(C-1, p) = 8)

# ---------------------------------------------------------------- gom cụm
SO_CUM = 10
SO_LAN_KHOI_TAO = 10
SO_VONG_KMEANS = 300

# ---------------------------------------------------------------- hướng mở rộng (chiều sâu)
LR_TOC_DO_HOC = 0.5
LR_SO_VONG = 1500
LR_L2 = 1e-3
LANG_GIENG_K = 5

# ---------------------------------------------------------------- quy tắc kết luận (chốt trước)
NGUONG_P = 0.05            # Wilcoxon ghép cặp trên 50 lần đo, p < 0,05 mới coi là thật
# Δ "thực dụng": Δ lớn nhất mà macro-F1 trung bình giảm KHÔNG QUÁ mức này so với Δ = 0.
# Dùng để vẽ bản đồ nhiệt ở mức co rút đã bỏ được nhiều đặc trưng mà chất lượng gần như giữ.
MUC_GIAM_CHAP_NHAN = 0.01

LOP_HIEM = ("VAC", "POX", "ERL")
