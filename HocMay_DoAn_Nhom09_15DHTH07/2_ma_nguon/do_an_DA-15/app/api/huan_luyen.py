"""Màn hình 3: huấn luyện + đánh giá cấu hình NHỎ trong luồng nền, hỏi trạng thái định kỳ."""
import threading
import time

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.trang_thai import bo
from experiments.danh_gia import cv_nho
from models.do_do import precision_recall_f1

router = APIRouter(prefix="/api/train", tags=["3. Huấn luyện"])

_KHOA = threading.Lock()
_TT = {"trang_thai": "nghi", "tien_do": 0, "tong": 0, "nhat_ky": [], "ket_qua": None,
       "loi": None, "bat_dau": None}
_DUNG = threading.Event()


class CauHinh(BaseModel):
    delta: float = Field(0.0, ge=0, le=15, description="ngưỡng co rút Δ")
    so_phan: int = Field(5, ge=2, le=5)
    so_lan: int = Field(3, ge=1, le=10)
    tien_nghiem_ty_le: bool = False
    chuan_hoa_co: bool = True
    so_mau: int = Field(1484, ge=200, le=5000, description="mẫu con tối đa 5.000 dòng")
    hat_giong: int = 20262027
    cham_ms: int = Field(150, ge=0, le=1000, description="nghỉ giữa các fold để thấy tiến độ")


def _ghi(msg):
    _TT["nhat_ky"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")


def _chay(ch: CauHinh):
    try:
        b = bo()
        X, y = b["X"], b["y"]
        if ch.so_mau < len(y):  # lấy mẫu con phân tầng, giữ đủ 5 mẫu ERL
            rng = np.random.default_rng(ch.hat_giong)
            chon = []
            for c in np.unique(y):
                idx = np.flatnonzero(y == c)
                n = max(min(len(idx), ch.so_phan), int(round(len(idx) * ch.so_mau / len(y))))
                chon.extend(rng.choice(idx, size=min(n, len(idx)), replace=False).tolist())
            chon = np.sort(chon)
            X, y = X[chon], y[chon]
        _ghi(f"Bắt đầu: {len(y)} mẫu, Δ = {ch.delta}, {ch.so_phan} phần x {ch.so_lan} lần")

        def bao(i, tong, lan, phan, macro, giay):
            _TT["tien_do"], _TT["tong"] = i, tong
            _ghi(f"lần {lan + 1} phần {phan + 1}: macro-F1 = {macro:.4f} ({giay * 1000:.1f} ms)")
            if ch.cham_ms:
                time.sleep(ch.cham_ms / 1000)

        _TT["tong"] = ch.so_phan * ch.so_lan
        lop, M, macro = cv_nho(X, y, b["ten"], ch.delta, ch.so_phan, ch.so_lan,
                               ch.tien_nghiem_ty_le, ch.chuan_hoa_co, ch.hat_giong,
                               dung_lai=_DUNG.is_set, bao_tien_do=bao)
        if _DUNG.is_set():
            _TT["trang_thai"] = "da_dung"
            _ghi("Đã dừng theo yêu cầu người dùng.")
        else:
            _TT["trang_thai"] = "xong"
            _ghi(f"Xong: macro-F1 = {macro.mean():.4f} ± {macro.std(ddof=1) if len(macro) > 1 else 0:.4f}")
        if len(macro):
            y_that = np.repeat(lop, M.sum(axis=1))
            y_doan = np.concatenate([np.repeat(lop, M[i]) for i in range(len(lop))])
            p, r, f1, sup = precision_recall_f1(y_that, y_doan, lop)
            _TT["ket_qua"] = {
                "lop": list(map(str, lop)), "nham_lan": M.tolist(),
                "macro_f1_tb": float(macro.mean()),
                "macro_f1_dlc": float(macro.std(ddof=1)) if len(macro) > 1 else 0.0,
                "so_lan_do": int(len(macro)), "macro_tung_fold": macro.tolist(),
                "theo_lop": [{"lop": str(c), "precision": float(a), "recall": float(bb),
                              "f1": float(cc), "so_mau": int(d)}
                             for c, a, bb, cc, d in zip(lop, p, r, f1, sup)]}
    except Exception as e:  # noqa: BLE001 - báo lỗi lên giao diện
        _TT["trang_thai"], _TT["loi"] = "loi", str(e)
        _ghi(f"LỖI: {e}")


@router.post("")
def bat_dau(ch: CauHinh):
    with _KHOA:
        if _TT["trang_thai"] == "dang_chay":
            raise HTTPException(409, "Đang có một lần huấn luyện chạy, hãy đợi hoặc bấm Dừng.")
        _DUNG.clear()
        _TT.update(trang_thai="dang_chay", tien_do=0, tong=ch.so_phan * ch.so_lan, nhat_ky=[],
                   ket_qua=None, loi=None, bat_dau=time.time())
        threading.Thread(target=_chay, args=(ch,), daemon=True).start()
    return {"ok": True}


@router.post("/stop")
def dung():
    _DUNG.set()
    return {"ok": True}


@router.get("/status")
def trang_thai(tu_dong: int = 0):
    """Trả trạng thái; `tu_dong` = số dòng nhật ký client đã có (chỉ gửi phần mới)."""
    da_chay = time.time() - _TT["bat_dau"] if _TT["bat_dau"] else 0
    return {"trang_thai": _TT["trang_thai"], "tien_do": _TT["tien_do"], "tong": _TT["tong"],
            "nhat_ky_moi": _TT["nhat_ky"][tu_dong:], "so_dong_nhat_ky": len(_TT["nhat_ky"]),
            "ket_qua": _TT["ket_qua"] if _TT["trang_thai"] != "dang_chay" else None,
            "loi": _TT["loi"], "giay": round(da_chay, 1)}
