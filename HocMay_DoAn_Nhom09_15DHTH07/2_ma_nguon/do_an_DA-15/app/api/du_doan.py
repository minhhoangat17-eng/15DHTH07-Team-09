"""Màn hình 2: thử mô hình trực tiếp trên một mẫu, so cạnh nhau nhiều mô hình."""
import time
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.trang_thai import bo, chieu_lda, chieu_pca

router = APIRouter(prefix="/api", tags=["2. Dự đoán"])

MO_HINH = {
    "da_so": "Baseline: đoán luôn lớp đông nhất (CYT)",
    "nsc": "Tâm lớp co rút TỰ VIẾT (Δ dò bằng CV trong tập huấn luyện)",
    "nc_sklearn": "scikit-learn NearestCentroid (cùng Δ)",
    "lda_nsc": "Sau giảm chiều: LDA tự viết k chiều + tâm lớp",
    "pca_nsc": "Sau giảm chiều: PCA tự viết 8 chiều + tâm lớp",
    "logistic": "Hồi quy logistic trọng số lớp TỰ VIẾT (hướng mở rộng)",
}


class YeuCau(BaseModel):
    chi_so: Optional[int] = Field(None, description="chỉ số mẫu trong tập KIỂM TRA (0..)")
    gia_tri: Optional[List[float]] = Field(None, description="8 giá trị mcg..nuc, thang gốc 0-1")
    mo_hinh: List[str] = Field(default_factory=lambda: list(MO_HINH))
    delta: Optional[float] = Field(None, ge=0, le=20)


@router.get("/mo_hinh")
def danh_sach_mo_hinh():
    b = bo()
    return {"mo_hinh": MO_HINH, "delta_chon": b["meta"]["delta_chon"],
            "k_lda": b["meta"]["k_lda_chon"]}


@router.get("/mau_kiem_tra")
def mau_kiem_tra():
    b = bo()
    te = b["te"]
    return {"mau": [{"chi_so": i, "ten": str(b["ten_protein"][j]), "lop": str(b["y"][j]),
                     "gia_tri": [float(v) for v in b["X"][j]]} for i, j in enumerate(te)],
            "dac_trung": b["ten"]}


def _xac_suat(mh, z, b, delta):
    lop = b["lop"]
    if mh == "da_so":
        p = np.zeros(len(lop)); p[lop.index(b["da_so"])] = 1.0
        return p
    if mh == "nsc":
        return b["nsc"].predict_proba(z, delta)[0]
    if mh == "nc_sklearn":
        p = np.zeros(len(lop)); p[lop.index(str(b["nc_sk"].predict(z)[0]))] = 1.0
        return p
    if mh in ("lda_nsc", "pca_nsc"):
        ten = mh[:3]
        k, m = b["chieu"][ten]
        zc = chieu_lda(z, k) if ten == "lda" else chieu_pca(z, k)
        return m.predict_proba(zc)[0]
    if mh == "logistic":
        return b["lr"].predict_proba(z)[0]
    raise HTTPException(400, f"Mô hình không hợp lệ: {mh}")


@router.post("/du_doan")
def du_doan(yc: YeuCau):
    b = bo()
    nhan_that = None
    if yc.chi_so is not None:
        if not 0 <= yc.chi_so < len(b["te"]):
            raise HTTPException(400, f"chi_so phải trong 0..{len(b['te']) - 1}")
        j = b["te"][yc.chi_so]
        x = b["X"][j]
        nhan_that = str(b["y"][j])
    elif yc.gia_tri is not None:
        if len(yc.gia_tri) != 8:
            raise HTTPException(400, "Cần đúng 8 giá trị: mcg gvh alm mit erl pox vac nuc")
        x = np.array(yc.gia_tri, dtype=float)
        if np.any(~np.isfinite(x)):
            raise HTTPException(400, "Giá trị không hợp lệ")
    else:
        raise HTTPException(400, "Cần chi_so hoặc gia_tri")
    delta = b["meta"]["delta_chon"] if yc.delta is None else yc.delta
    z = b["bc"].transform(x[None, :])
    kq = []
    for mh in yc.mo_hinh:
        t0 = time.perf_counter()
        p = _xac_suat(mh, z, b, delta)
        ms = (time.perf_counter() - t0) * 1000
        i = int(np.argmax(p))
        kq.append({"mo_hinh": mh, "ten": MO_HINH.get(mh, mh), "du_doan": b["lop"][i],
                   "do_tin_cay": float(p[i]), "xac_suat": dict(zip(b["lop"], map(float, p))),
                   "thoi_gian_ms": round(ms, 3),
                   "dung": None if nhan_that is None else b["lop"][i] == nhan_that})
    return {"nhan_that": nhan_that, "delta": delta, "ket_qua": kq,
            "gia_tri": [float(v) for v in x]}
