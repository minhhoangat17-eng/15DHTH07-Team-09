"""Màn hình 1: tổng quan bài toán và dữ liệu."""
import numpy as np
from fastapi import APIRouter, Query

from app.trang_thai import MO_TA_COT, MO_TA_LOP, THU_TU_LOP, bo, json_kq

router = APIRouter(prefix="/api", tags=["1. Dữ liệu"])


@router.get("/thong_ke")
def thong_ke():
    """Bảng kiểm kê lấy động từ dữ liệu thật (không viết cứng trong HTML)."""
    b = bo()
    X, y = b["X"], b["y"]
    kk = json_kq("kiem_ke.json")
    return {
        "so_mau": int(X.shape[0]), "so_dac_trung": int(X.shape[1]),
        "so_lop": len(np.unique(y)), "o_khuyet": int(np.isnan(X).sum()),
        "dong_trung": kk.get("dong_trung_hoan_toan"),
        "so_dieu_kien": kk.get("so_dieu_kien_sau_chuan_hoa"),
        "pca_k_80": kk.get("pca_k_80"), "pca_k_95": kk.get("pca_k_95"),
        "phan_bo": [{"lop": c, "so_mau": int(np.sum(y == c)), "mo_ta": MO_TA_LOP[c],
                     "huan_luyen": int(np.sum(y[b["tr"]] == c)),
                     "kiem_tra": int(np.sum(y[b["te"]] == c))} for c in THU_TU_LOP],
        "dac_trung": [{"ten": t, "mo_ta": MO_TA_COT[t], "min": float(X[:, j].min()),
                       "max": float(X[:, j].max()), "tb": float(X[:, j].mean()),
                       "so_gia_tri": int(len(np.unique(X[:, j])))} for j, t in enumerate(b["ten"])],
        "phuong_an_erl": b["meta"]["phuong_an_erl"],
        "kiem_tra_phan_tang": kk.get("kiem_tra_phan_tang_5_phan"),
        "huan_luyen": len(b["tr"]), "kiem_tra": len(b["te"]),
    }


@router.get("/mau")
def mau(n: int = Query(10, ge=5, le=50), moi_lop: bool = True):
    """Mẫu dữ liệu THẬT từ tập huấn luyện (mặc định 1 mẫu mỗi lớp để thấy đủ 10 lớp)."""
    b = bo()
    tr, y = b["tr"], b["y"]
    rng = np.random.default_rng(0)
    if moi_lop:
        chon = [int(rng.choice(tr[y[tr] == c])) for c in THU_TU_LOP]
    else:
        chon = rng.choice(tr, size=n, replace=False).tolist()
    return {"cot": ["ten_protein"] + b["ten"] + ["lop"],
            "dong": [[str(b["ten_protein"][i])] + [float(v) for v in b["X"][i]] + [str(y[i])]
                     for i in chon]}
