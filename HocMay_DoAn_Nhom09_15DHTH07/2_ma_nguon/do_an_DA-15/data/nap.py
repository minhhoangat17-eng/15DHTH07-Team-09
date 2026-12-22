r"""B1. Nạp bộ Yeast (UCI, mã 110) và kiểm kê trung thực.

Chạy:  python data/nap.py     -> in bảng kiểm kê và ghi results/kiem_ke.json

- Tải yeast.zip một lần về data/raw/ (bộ nhớ đệm cục bộ), lần sau đọc từ đĩa.
- Các cột cách nhau bằng KHOẢNG TRẮNG, không phải dấu phẩy -> sep=r"\s+".
- Bỏ cột đầu (tên protein) vì đó là định danh, giữ lại mô hình sẽ học theo tên.
"""
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from experiments.cau_hinh import THU_MUC_KET_QUA, THU_MUC_RAW  # noqa: E402

URL = "https://archive.ics.uci.edu/static/public/110/yeast.zip"
TEN_COT = ["ten", "mcg", "gvh", "alm", "mit", "erl", "pox", "vac", "nuc", "lop"]
DAC_TRUNG = TEN_COT[1:-1]

# Ý nghĩa từng cột, dịch từ yeast.names và Horton & Nakai (ISMB 1996)
MO_TA_COT = {
    "mcg": "Phương pháp McGeoch nhận dạng chuỗi tín hiệu (signal sequence) ở đầu N",
    "gvh": "Phương pháp von Heijne nhận dạng chuỗi tín hiệu, kèm vị trí cắt",
    "alm": "Điểm của chương trình ALOM dự đoán đoạn xuyên màng (membrane spanning)",
    "mit": "Điểm phân biệt thành phần amino acid của 20 gốc đầu N: ty thể hay không",
    "erl": "Có chuỗi con HDEL ở đầu C (tín hiệu giữ lại trong lòng lưới nội chất) - nhị phân",
    "pox": "Tín hiệu đích peroxisome ở đầu C (PTS1)",
    "vac": "Điểm phân biệt thành phần amino acid: không bào/ngoại bào hay không",
    "nuc": "Điểm phân biệt tín hiệu định vị nhân (NLS): nhân hay không",
}
MO_TA_LOP = {
    "CYT": "Bào tương / khung xương tế bào",
    "NUC": "Nhân",
    "MIT": "Ty thể",
    "ME3": "Protein màng, không có tín hiệu đầu N",
    "ME2": "Protein màng, tín hiệu không bị cắt",
    "ME1": "Protein màng, tín hiệu bị cắt",
    "EXC": "Ngoại bào",
    "VAC": "Không bào",
    "POX": "Peroxisome",
    "ERL": "Lòng lưới nội chất",
}
# Thứ tự lớp cố định trong toàn đồ án: giảm dần theo cỡ lớp
THU_TU_LOP = ["CYT", "NUC", "MIT", "ME3", "ME2", "ME1", "EXC", "VAC", "POX", "ERL"]

# Kích thước ghi trong đề tài (tài liệu 07, trang DA-15) để đối chiếu
SO_LIEU_DE_TAI = {"so_dong": 1484, "so_dac_trung": 8,
                  "phan_bo": {"CYT": 463, "NUC": 429, "MIT": 244, "ME3": 163, "ME2": 51,
                              "ME1": 44, "EXC": 35, "VAC": 30, "POX": 20, "ERL": 5}}


def _doc_file_zip():
    THU_MUC_RAW.mkdir(parents=True, exist_ok=True)
    tep = THU_MUC_RAW / "yeast.zip"
    if not tep.exists():
        print(f"[nap] Tải {URL} ...")
        with urllib.request.urlopen(URL, timeout=60) as r:
            tep.write_bytes(r.read())
    with zipfile.ZipFile(tep) as z:
        return z.read("yeast.data").decode("utf-8")


def nap_bang():
    """Trả về DataFrame gốc đủ 10 cột (kể cả tên protein)."""
    van_ban = _doc_file_zip()
    return pd.read_csv(io.StringIO(van_ban), sep=r"\s+", header=None, names=TEN_COT)


def nap_du_lieu():
    """Trả về X (n x 8, float), y (n, chuỗi tên lớp), danh sách đặc trưng."""
    df = nap_bang()
    X = df[DAC_TRUNG].to_numpy(dtype=float)
    y = df["lop"].to_numpy(dtype=str)
    return X, y, list(DAC_TRUNG)


def kiem_ke(df=None):
    if df is None:
        df = nap_bang()
    dem = df["lop"].value_counts()
    phan_bo = {c: int(dem.get(c, 0)) for c in THU_TU_LOP}
    dac = df[DAC_TRUNG]
    trung_khong_ten = int(df.drop(columns=["ten"]).duplicated().sum())
    kq = {
        "so_dong": int(len(df)),
        "so_cot_goc": int(df.shape[1]),
        "so_dac_trung": len(DAC_TRUNG),
        "kieu_cot": {c: str(df[c].dtype) for c in df.columns},
        "o_khuyet": {c: int(df[c].isna().sum()) for c in df.columns},
        "dong_trung_hoan_toan": int(df.duplicated().sum()),
        "dong_trung_khi_bo_ten": trung_khong_ten,
        "phan_bo_lop": phan_bo,
        "ty_le_lon_nho": round(max(phan_bo.values()) / min(phan_bo.values()), 1),
        "so_gia_tri_khac_nhau": {c: int(dac[c].nunique()) for c in DAC_TRUNG},
        "gia_tri_erl": sorted(map(float, dac["erl"].unique())),
        "min": {c: float(dac[c].min()) for c in DAC_TRUNG},
        "max": {c: float(dac[c].max()) for c in DAC_TRUNG},
        "trung_binh": {c: round(float(dac[c].mean()), 4) for c in DAC_TRUNG},
        "do_lech_chuan": {c: round(float(dac[c].std()), 4) for c in DAC_TRUNG},
    }
    Z = (dac - dac.mean()) / dac.std()
    # số điều kiện của MA TRẬN DỮ LIỆU đã chuẩn hoá (tỉ số giá trị kỳ dị lớn nhất / nhỏ nhất)
    kq["so_dieu_kien_sau_chuan_hoa"] = round(float(np.linalg.cond(Z.values - Z.values.mean(0))), 2)
    sv = np.linalg.svd(Z.values - Z.values.mean(0), compute_uv=False) ** 2
    tl = np.cumsum(sv) / sv.sum()
    kq["pca_k_80"] = int(np.searchsorted(tl, 0.80) + 1)
    kq["pca_k_95"] = int(np.searchsorted(tl, 0.95) + 1)
    # đối chiếu với đề tài
    chenh = {c: phan_bo[c] - SO_LIEU_DE_TAI["phan_bo"][c] for c in THU_TU_LOP
             if phan_bo[c] != SO_LIEU_DE_TAI["phan_bo"][c]}
    kq["chenh_lech_voi_de_tai"] = chenh
    kq["ghi_chu"] = ("yeast.names ghi EXC = 37 nhưng file yeast.data thực tế có 35 mẫu EXC, "
                     "khớp đề tài; tổng vẫn 1484.")
    return kq


def in_kiem_ke(kq):
    print("=" * 64)
    print(" KIỂM KÊ BỘ YEAST (UCI 110)")
    print("=" * 64)
    print(f" Số dòng: {kq['so_dong']}  | số cột gốc: {kq['so_cot_goc']}"
          f"  | số đặc trưng dùng: {kq['so_dac_trung']}")
    print(f" Ô khuyết: {sum(kq['o_khuyet'].values())}  | dòng trùng hoàn toàn: "
          f"{kq['dong_trung_hoan_toan']}  | trùng khi bỏ tên: {kq['dong_trung_khi_bo_ten']}")
    print(f" Kiểu cột: {kq['kieu_cot']}")
    print(" Phân bố lớp:")
    for c, n in kq["phan_bo_lop"].items():
        print(f"   {c:4s} {n:4d}  {MO_TA_LOP[c]}")
    print(f" Lớp lớn nhất / nhỏ nhất = {kq['ty_le_lon_nho']} lần")
    print(f" erl nhận các giá trị: {kq['gia_tri_erl']}")
    print(f" Số điều kiện (ma trận dữ liệu đã chuẩn hoá): {kq['so_dieu_kien_sau_chuan_hoa']}")
    print(f" PCA: cần {kq['pca_k_80']} thành phần cho 80%, {kq['pca_k_95']} cho 95% phương sai")
    print(f" Chênh lệch với đề tài: {kq['chenh_lech_voi_de_tai'] or 'không có'}")
    print(f" Ghi chú: {kq['ghi_chu']}")


if __name__ == "__main__":
    kq = kiem_ke()
    in_kiem_ke(kq)
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    (THU_MUC_KET_QUA / "kiem_ke.json").write_text(
        json.dumps(kq, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã ghi {THU_MUC_KET_QUA / 'kiem_ke.json'}")
