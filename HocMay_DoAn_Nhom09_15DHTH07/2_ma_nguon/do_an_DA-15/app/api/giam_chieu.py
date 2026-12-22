"""Màn hình 4: phân tích giảm chiều (CLO1) - LDA và PCA tự viết, thanh trượt k."""
import numpy as np
from fastapi import APIRouter, Query

from app.trang_thai import bo, chieu_lda, chieu_pca, csv

router = APIRouter(prefix="/api", tags=["4. Giảm chiều"])


@router.get("/pca")
def phan_tich(k: int = Query(2, ge=1, le=8), phep: str = Query("lda", pattern="^(lda|pca)$")):
    """Phân tán 2D (2 trục đầu), bảng trọng số k trục, đường hiệu năng theo k."""
    b = bo()
    tr = b["tr"]
    Z = b["Z"][tr]
    y = b["y"][tr]
    if phep == "lda":
        P = chieu_lda(Z, 8)
        ty_le = b["lda"].ty_le_phan_biet_.tolist()
        W = b["lda"].vec_rieng_[:, :8]
        W = W / np.linalg.norm(W, axis=0)          # chuẩn hoá cột để đọc trọng số
        ten_truc = "LD"
    else:
        P = chieu_pca(Z, 8)
        ty_le = b["pca"].ty_le_phuong_sai_.tolist()
        W = b["pca"].components_[:8].T
        ten_truc = "PC"
    q = csv("quet_chieu.csv")
    d = q[q.phep_chieu == phep.upper()]
    dong = d[d.k == k].iloc[0]
    return {
        "phep": phep, "k": k, "ten_truc": ten_truc,
        "diem": {"x": P[:, 0].round(4).tolist(), "y": P[:, 1].round(4).tolist(),
                 "nhan": y.tolist()},
        "ty_le": ty_le, "tich_luy": np.cumsum(ty_le).tolist(),
        "trong_so": {"dac_trung": b["ten"], "truc": [f"{ten_truc}{i + 1}" for i in range(k)],
                     "gia_tri": W[:, :k].round(4).tolist()},
        "duong_k": {"k": d.k.tolist(), "tb": d.macro_f1_tb.tolist(), "dlc": d.macro_f1_dlc.tolist()},
        "tai_k": {"macro_f1": float(dong.macro_f1_tb), "dlc": float(dong.macro_f1_dlc),
                  "f1_ERL": float(dong.f1_ERL_tb), "f1_POX": float(dong.f1_POX_tb),
                  "f1_VAC": float(dong.f1_VAC_tb)},
        "tran_lda": "min(C - 1, p) = min(9, 8) = 8",
    }


@router.get("/phuong_sai")
def phuong_sai():
    b = bo()
    return {"pca": b["pca"].ty_le_phuong_sai_.tolist(), "lda": b["lda"].ty_le_phan_biet_.tolist()}
