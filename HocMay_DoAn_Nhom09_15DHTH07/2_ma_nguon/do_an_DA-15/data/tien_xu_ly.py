"""B3. Tiền xử lý và chia dữ liệu KHÔNG rò rỉ.

Nguyên tắc: chia TRƯỚC, mọi phép biến đổi khớp SAU và CHỈ trên tập huấn luyện.
- `ChuanHoa`: bộ chuẩn hoá tự viết (trừ trung bình, chia độ lệch chuẩn). Hai cột cờ
  erl/pox được xử lý riêng theo cấu hình (mặc định chỉ trừ trung bình, không chia).
- `chia_phan_tang`: chia 80/20 phân tầng, tự viết, có kiểm tra tường minh lớp hiếm.
- `chia_k_phan_phan_tang`: kiểm định chéo phân tầng k phần, tự viết.
"""
import sys
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from experiments.cau_hinh import CHUAN_HOA_COT_CO, COT_CO, HAT_GIONG, TY_LE_KIEM_TRA  # noqa


class ChuanHoa:
    """z = (x - mu) / sigma, khớp trên tập huấn luyện.

    chuan_hoa_co=False: với các cột cờ (erl, pox) chỉ trừ trung bình, giữ thang gốc [0, 1]
    để cột erl (2 giá trị 0,5 và 1,0) không bị phồng lên ~8,6 độ lệch chuẩn.
    """

    def __init__(self, ten_cot=None, chuan_hoa_co=CHUAN_HOA_COT_CO, cot_co=COT_CO):
        self.ten_cot = list(ten_cot) if ten_cot is not None else None
        self.chuan_hoa_co = chuan_hoa_co
        self.cot_co = tuple(cot_co)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mu_ = X.mean(axis=0)
        sigma = X.std(axis=0, ddof=0)
        sigma[sigma == 0] = 1.0
        if not self.chuan_hoa_co and self.ten_cot is not None:
            for j, ten in enumerate(self.ten_cot):
                if ten in self.cot_co:
                    sigma[j] = 1.0
        self.sigma_ = sigma
        self.so_mau_khop_ = X.shape[0]
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mu_) / self.sigma_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return np.asarray(Z) * self.sigma_ + self.mu_

    def to_dict(self):
        return {"mu": self.mu_, "sigma": self.sigma_}


def kiem_tra_chia_duoc(y, so_phan):
    """Kiểm tra tường minh: mỗi lớp phải có >= so_phan mẫu để mỗi phần có >= 1 mẫu.

    Trả về dict {lop: so_mau} của các lớp KHÔNG đạt (rỗng nghĩa là chia được).
    """
    lop, dem = np.unique(y, return_counts=True)
    return {str(c): int(n) for c, n in zip(lop, dem) if n < so_phan}


def chia_k_phan_phan_tang(y, so_phan, hat_giong):
    """Chia chỉ số thành `so_phan` phần, mỗi lớp rải đều qua các phần.

    Cách làm: với từng lớp, xáo chỉ số bằng bộ sinh riêng rồi chia đều thành so_phan
    nhóm; nhóm thứ j của mọi lớp gộp lại thành phần thứ j. Thứ tự gán phần được xoay
    vòng theo lớp để kích thước các phần chênh nhau không quá 1.
    Trả về danh sách (chi_so_huan_luyen, chi_so_kiem_tra).
    """
    y = np.asarray(y)
    rng = np.random.default_rng(hat_giong)
    thieu = kiem_tra_chia_duoc(y, so_phan)
    if thieu:
        raise ValueError(f"Không chia phân tầng {so_phan} phần được, lớp quá ít mẫu: {thieu}")
    phan = [[] for _ in range(so_phan)]
    lech = 0
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        nhom = np.array_split(idx, so_phan)
        for j in range(so_phan):
            phan[(j + lech) % so_phan].extend(nhom[j].tolist())
        lech = (lech + len(idx)) % so_phan
    tat_ca = np.arange(len(y))
    ket_qua = []
    for j in range(so_phan):
        te = np.sort(np.array(phan[j], dtype=int))
        tr = np.setdiff1d(tat_ca, te)
        ket_qua.append((tr, te))
    return ket_qua


def lap_kiem_dinh_cheo(y, so_phan, so_lan, hat_giong_goc=HAT_GIONG):
    """Sinh (lan, phan, tr, te) cho kiểm định chéo phân tầng lặp lại.

    Lần lặp thứ `lan` dùng hạt giống hat_giong_goc + lan.
    """
    for lan in range(so_lan):
        for phan, (tr, te) in enumerate(chia_k_phan_phan_tang(y, so_phan, hat_giong_goc + lan)):
            yield lan, phan, tr, te


def chia_phan_tang(y, ty_le_kiem_tra=TY_LE_KIEM_TRA, hat_giong=HAT_GIONG):
    """Chia 80/20 phân tầng. Lớp ERL 5 mẫu -> 4 huấn luyện / 1 kiểm tra.

    Mỗi lớp cần >= 2 mẫu để có ít nhất 1 mẫu mỗi bên; kiểm tra tường minh.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(hat_giong)
    thieu = kiem_tra_chia_duoc(y, 2)
    if thieu:
        raise ValueError(f"Lớp có < 2 mẫu, không chia phân tầng được: {thieu}")
    te = []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        so_te = max(1, int(round(len(idx) * ty_le_kiem_tra)))
        so_te = min(so_te, len(idx) - 1)
        te.extend(idx[:so_te].tolist())
    te = np.sort(np.array(te, dtype=int))
    tr = np.setdiff1d(np.arange(len(y)), te)
    return tr, te


def chuan_bi(X, y, ten_cot, hat_giong=HAT_GIONG, chuan_hoa_co=CHUAN_HOA_COT_CO):
    """Chia 80/20 rồi khớp bộ chuẩn hoá CHỈ trên tập huấn luyện.

    Trả về X_tr, X_te, y_tr, y_te, bo_chuan (đã khớp), tr, te.
    """
    tr, te = chia_phan_tang(y, hat_giong=hat_giong)
    bo_chuan = ChuanHoa(ten_cot, chuan_hoa_co=chuan_hoa_co).fit(X[tr])
    return bo_chuan.transform(X[tr]), bo_chuan.transform(X[te]), y[tr], y[te], bo_chuan, tr, te


if __name__ == "__main__":
    from data.nap import nap_du_lieu

    X, y, ten = nap_du_lieu()
    X_tr, X_te, y_tr, y_te, bc, tr, te = chuan_bi(X, y, ten)
    print(f"Huấn luyện {len(tr)} / kiểm tra {len(te)}")
    for c in np.unique(y):
        print(f"  {c}: {np.sum(y_tr == c)} / {np.sum(y_te == c)}")
    for j, (a, b) in enumerate(chia_k_phan_phan_tang(y, 5, HAT_GIONG)):
        print(f"Phần {j}: kiểm tra {len(b)} mẫu, ERL trong phần kiểm tra = {np.sum(y[b] == 'ERL')}")
