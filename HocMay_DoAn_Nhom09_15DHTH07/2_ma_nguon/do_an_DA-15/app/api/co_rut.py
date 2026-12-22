"""Màn hình 6 (đặc thù DA-15): "Cái nút co rút" - bản đồ nhiệt 10 lớp x 8 đặc trưng tắt dần
theo một thanh trượt Δ duy nhất."""
import numpy as np
from fastapi import APIRouter, Query

from app.trang_thai import MO_TA_COT, MO_TA_LOP, THU_TU_LOP, bo, csv
from models.do_do import f1_theo_lop, ma_tran_nham_lan

router = APIRouter(prefix="/api/co_rut", tags=["6. Cái nút co rút"])


def _dong_gan(q, delta):
    return q.iloc[int(np.argmin(np.abs(q.delta.values - delta)))]


@router.get("/duong")
def duong():
    """Các đường theo Δ (đọc results/): macro-F1, số ô sống, F1 từng lớp, bản bỏ ERL."""
    q = csv("quet_delta.csv")
    q9 = csv("quet_delta_bo_erl.csv")
    lop = [c for c in THU_TU_LOP]
    # macro-F1 tính trên 9 lớp (bỏ ERL khỏi trung bình, mô hình vẫn huấn luyện có ERL)
    f1_9 = np.mean([q[f"f1_{c}_tb"].values for c in lop if c != "ERL"], axis=0)
    l = csv("quet_chieu.csv")
    return {"delta": q.delta.tolist(), "macro_tb": q.macro_f1_tb.tolist(),
            "macro_dlc": q.macro_f1_dlc.tolist(), "song": q.so_dac_trung_song_tb.tolist(),
            "f1_lop": {c: {"tb": q[f"f1_{c}_tb"].tolist(), "dlc": q[f"f1_{c}_dlc"].tolist()} for c in lop},
            "macro_bo_erl_khoi_tb": f1_9.tolist(),
            "bo_erl_huan_luyen": {"delta": q9.delta.tolist(), "tb": q9.macro_f1_tb.tolist(),
                                  "dlc": q9.macro_f1_dlc.tolist()},
            "p": q.p_so_voi_delta0.tolist(),
            "lda": {"k": l[l.phep_chieu == "LDA"].k.tolist(),
                    "tb": l[l.phep_chieu == "LDA"].macro_f1_tb.tolist(),
                    "dlc": l[l.phep_chieu == "LDA"].macro_f1_dlc.tolist(),
                    "f1_lop": {c: l[l.phep_chieu == "LDA"][f"f1_{c}_tb"].tolist() for c in lop}}}


@router.get("/ban_do")
def ban_do(delta: float = Query(0.0, ge=0, le=20)):
    """d'_ik của mô hình tự viết (khớp trên tập huấn luyện của app) ở Δ hiện tại."""
    b = bo()
    m = b["nsc"]
    thu_tu = [list(m.classes_).index(c) for c in THU_TU_LOP]
    D = m.d_co(delta)[thu_tu]
    q = csv("quet_delta.csv")
    r = _dong_gan(q, delta)
    f1_9 = np.mean([r[f"f1_{c}_tb"] for c in THU_TU_LOP if c != "ERL"])
    return {"delta": delta, "lop": THU_TU_LOP, "dac_trung": b["ten"],
            "d": D.round(4).tolist(), "d_goc": m.d_[thu_tu].round(4).tolist(),
            "so_o_song": int(np.count_nonzero(D)),
            "song_theo_lop": np.count_nonzero(D, axis=1).tolist(),
            "delta_tat_lop": m.delta_tat_lop()[thu_tu].round(3).tolist(),
            "cv": {"delta_gan_nhat": float(r.delta), "macro_f1": float(r.macro_f1_tb),
                   "macro_dlc": float(r.macro_f1_dlc), "f1_ERL": float(r.f1_ERL_tb),
                   "f1_ERL_dlc": float(r.f1_ERL_dlc), "macro_9_lop": float(f1_9),
                   "p_so_voi_delta0": float(r.p_so_voi_delta0)},
            "m_k": m.m_[thu_tu].round(4).tolist(), "n_k": m.n_k_[thu_tu].astype(int).tolist()}


@router.get("/nham_lan")
def nham_lan(delta: float = Query(0.0, ge=0, le=20)):
    """Hai ma trận nhầm lẫn 10 x 10 trên tập KIỂM TRA của app: Δ hiện tại và Δ = 0."""
    b = bo()
    te = b["te"]
    Z, y = b["Z"][te], b["y"][te]
    kq = {}
    for ten, d in (("hien_tai", delta), ("delta0", 0.0)):
        yd = b["nsc"].predict(Z, d)
        f = f1_theo_lop(y, yd, THU_TU_LOP)
        kq[ten] = {"delta": d, "ma_tran": ma_tran_nham_lan(y, yd, THU_TU_LOP).tolist(),
                   "macro_f1": float(f.mean()), "f1": f.round(4).tolist()}
    return {"lop": THU_TU_LOP, "so_mau_kiem_tra": int(len(te)), **kq}


@router.get("/mo_ta")
def mo_ta():
    return {"cot": MO_TA_COT, "lop": MO_TA_LOP}
