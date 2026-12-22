"""Nạp MỘT lần các mô hình đã huấn luyện ngoại tuyến (experiments/chay.py) và kết quả.

Ứng dụng chỉ SUY LUẬN. Bộ chuẩn hoá và mô hình được import từ data/ và models/ gốc,
không sao chép mã sang app/.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from data.nap import MO_TA_COT, MO_TA_LOP, THU_TU_LOP  # noqa: E402
from data.tien_xu_ly import ChuanHoa  # noqa: E402
from experiments.cau_hinh import THU_MUC_KET_QUA, THU_MUC_MO_HINH_APP  # noqa: E402
from models.lda import LDAFisher  # noqa: E402
from models.logistic import HoiQuyLogisticDaLop  # noqa: E402
from models.pca import PCA_SVD  # noqa: E402
from models.tam_co_rut import TamLopCoRut  # noqa: E402

MH = THU_MUC_MO_HINH_APP
KQ = THU_MUC_KET_QUA


class ChuaHuanLuyen(RuntimeError):
    pass


def _npz(ten):
    tep = MH / ten
    if not tep.exists():
        raise ChuaHuanLuyen(f"Thiếu {tep.name}. Hãy chạy: python experiments/chay.py --tat-ca")
    return np.load(tep, allow_pickle=True)


@lru_cache(maxsize=None)
def bo():
    """Trả về dict chứa mọi thứ ứng dụng cần (được cache sau lần đầu)."""
    meta = json.loads((MH / "meta.json").read_text("utf-8"))
    dl = _npz("du_lieu_app.npz")
    X, y = dl["X"], dl["y"].astype(str)
    ten = [str(t) for t in dl["dac_trung"]]
    bc_t = _npz("bo_chuan.npz")
    bc = ChuanHoa(ten)
    bc.mu_, bc.sigma_ = bc_t["mu"], bc_t["sigma"]
    nsc = TamLopCoRut.from_dict(_npz("tam_co_rut.npz"), dung_tien_nghiem=False)
    l = _npz("lda.npz")
    lda = LDAFisher(8)
    lda.tam_, lda.vec_rieng_, lda.tri_rieng_ = l["tam"], l["vec"], l["tri"]
    lda.ty_le_phan_biet_, lda.k_toi_da_ = l["ty_le"], 8
    p = _npz("pca.npz")
    pca = PCA_SVD(8)
    pca.tam_, pca.components_, pca.ty_le_phuong_sai_ = p["tam"], p["components"], p["ty_le"]
    lg = _npz("logistic.npz")
    lr = HoiQuyLogisticDaLop()
    lr.W_, lr.b_, lr.classes_ = lg["W"], lg["b"], lg["classes"].astype(str)
    tr, te = dl["tr"], dl["te"]
    Z = bc.transform(X)
    # tâm lớp trên không gian LDA k chiều và PCA (khớp trên tập huấn luyện, tính một lần)
    k_lda = int(l["k_chon"])
    chieu = {}
    for tenc, k in (("lda", k_lda), ("pca", 8)):
        if tenc == "lda":
            Zc = (Z[tr] - lda.tam_) @ lda.vec_rieng_[:, :k]
        else:
            Zc = (Z[tr] - pca.tam_) @ pca.components_[:k].T
        chieu[tenc] = (k, TamLopCoRut(0.0, False).fit(Zc, y[tr], lop=nsc.classes_))
    import joblib
    nc_sk = joblib.load(MH / "nc_sklearn.joblib")
    return {"meta": meta, "X": X, "y": y, "Z": Z, "ten": ten, "ten_protein": dl["ten_protein"],
            "tr": tr, "te": te, "bc": bc, "nsc": nsc, "lda": lda, "pca": pca, "lr": lr,
            "chieu": chieu, "nc_sk": nc_sk, "da_so": str(_npz("da_so.npz")["lop"]),
            "lop": list(nsc.classes_)}


def chieu_lda(Z, k):
    b = bo()
    return (Z - b["lda"].tam_) @ b["lda"].vec_rieng_[:, :k]


def chieu_pca(Z, k):
    b = bo()
    return (Z - b["pca"].tam_) @ b["pca"].components_[:k].T


@lru_cache(maxsize=None)
def csv(ten):
    tep = KQ / ten
    if not tep.exists():
        raise ChuaHuanLuyen(f"Thiếu results/{ten}. Hãy chạy: python experiments/chay.py --tat-ca")
    return pd.read_csv(tep)


@lru_cache(maxsize=None)
def json_kq(ten):
    tep = KQ / ten
    if not tep.exists():
        raise ChuaHuanLuyen(f"Thiếu results/{ten}.")
    return json.loads(tep.read_text("utf-8"))


__all__ = ["bo", "csv", "json_kq", "chieu_lda", "chieu_pca", "ChuaHuanLuyen", "MO_TA_COT",
           "MO_TA_LOP", "THU_TU_LOP", "KQ"]
