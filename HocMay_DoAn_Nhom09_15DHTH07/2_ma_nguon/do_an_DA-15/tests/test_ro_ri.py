"""Chứng minh quy trình KHÔNG rò rỉ: chia trước, khớp sau, chỉ trên tập huấn luyện."""
import sys
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC))

from data.nap import nap_du_lieu  # noqa: E402
from data.tien_xu_ly import (ChuanHoa, chia_k_phan_phan_tang, chia_phan_tang, chuan_bi,  # noqa
                             kiem_tra_chia_duoc)
from experiments import danh_gia as DG  # noqa: E402
from models.lay_mau_lai import lay_mau_lai  # noqa: E402


def test_bo_chuan_hoa_chi_nhin_tap_huan_luyen():
    X, y, ten = nap_du_lieu()
    X_tr, X_te, y_tr, y_te, bc, tr, te = chuan_bi(X, y, ten)
    assert bc.so_mau_khop_ == len(tr)
    assert np.allclose(bc.mu_, X[tr].mean(0))
    assert not np.allclose(bc.mu_, X.mean(0))           # khác thống kê toàn bộ
    # làm hỏng hẳn tập kiểm tra cũng không đổi được bộ chuẩn hoá
    X2 = X.copy()
    X2[te] += 1000.0
    _, _, _, _, bc2, _, _ = chuan_bi(X2, y, ten)
    assert np.allclose(bc.mu_, bc2.mu_) and np.allclose(bc.sigma_, bc2.sigma_)
    # tập huấn luyện sau chuẩn hoá có trung bình 0
    assert np.allclose(X_tr.mean(0), 0, atol=1e-10)


def test_chia_80_20_phan_tang_khong_chong_lan():
    X, y, _ = nap_du_lieu()
    tr, te = chia_phan_tang(y)
    assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(y)
    assert np.sum(y[te] == "ERL") == 1 and np.sum(y[tr] == "ERL") == 4


def test_kiem_dinh_cheo_moi_phan_dung_mot_mau_erl():
    _, y, _ = nap_du_lieu()
    assert kiem_tra_chia_duoc(y, 5) == {}
    assert kiem_tra_chia_duoc(y, 6) == {"ERL": 5}
    for hg in range(10):
        phan = chia_k_phan_phan_tang(y, 5, 20262027 + hg)
        tat_ca_te = np.concatenate([te for _, te in phan])
        assert np.array_equal(np.sort(tat_ca_te), np.arange(len(y)))   # mỗi mẫu đúng 1 lần
        for tr, te in phan:
            assert len(np.intersect1d(tr, te)) == 0
            assert np.sum(y[te] == "ERL") == 1 and np.sum(y[tr] == "ERL") == 4


def test_cv_long_chi_nhan_tap_huan_luyen():
    """Hàm dò Δ chỉ nhận X_tr, y_tr: đổi tập kiểm tra ngoài không đổi được Δ đã chọn."""
    X, y, ten = nap_du_lieu()
    tr, te = chia_k_phan_phan_tang(y, 5, 1)[0]
    d1, _ = DG.chon_delta_long(X[tr], y[tr], ten, 7)
    X2 = X.copy()
    X2[te] = np.random.default_rng(0).normal(size=X2[te].shape) * 50
    d2, _ = DG.chon_delta_long(X2[tr], y[tr], ten, 7)
    assert d1 == d2


def test_lay_mau_lai_chi_cham_tap_huan_luyen():
    X, y, ten = nap_du_lieu()
    tr, te = chia_phan_tang(y)
    bc = ChuanHoa(ten).fit(X[tr])
    A, B = bc.transform(X[tr]), bc.transform(X[te])
    for che_do in ("tang", "giam", "lang_gieng"):
        Ar, yr = lay_mau_lai(A, y[tr], che_do, 0)
        # mọi mẫu trả về hoặc là mẫu huấn luyện gốc, hoặc nằm trong hộp bao của lớp đó
        # trong TẬP HUẤN LUYỆN; không mẫu kiểm tra nào lọt vào
        dong_tr = {r.tobytes() for r in A}
        dong_te = {r.tobytes() for r in B} - dong_tr
        assert not any(r.tobytes() in dong_te for r in Ar)
        for c in np.unique(y[tr]):
            Ac = A[y[tr] == c]
            Arc = Ar[yr == c]
            assert np.all(Arc >= Ac.min(0) - 1e-12) and np.all(Arc <= Ac.max(0) + 1e-12)
    # tập kiểm tra không bị đổi
    assert np.allclose(B, bc.transform(X[te]))


def test_lay_mau_lai_dung_cho_so_mau():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = np.array(["a"] * 70 + ["b"] * 26 + ["c"] * 4)
    for che_do, ky_vong in (("tang", 70), ("lang_gieng", 70)):
        _, yr = lay_mau_lai(X, y, che_do, 1)
        assert all(np.sum(yr == c) == ky_vong for c in "abc")
    _, yr = lay_mau_lai(X, y, "giam", 1)
    assert np.sum(yr == "a") == 26 and np.sum(yr == "c") == 4
