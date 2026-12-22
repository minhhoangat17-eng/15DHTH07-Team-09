"""BẮT BUỘC: chứng minh bản tự viết khớp scikit-learn trên cùng dữ liệu, cùng tham số.

Chạy:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC))

from data.nap import nap_du_lieu  # noqa: E402
from data.tien_xu_ly import chuan_bi  # noqa: E402
from models import doi_chieu as DC  # noqa: E402
from models.do_do import ari, f1_theo_lop, ma_tran_nham_lan, macro_f1, nmi  # noqa: E402
from models.kmeans import KMeansTuViet, khoi_tao_kmeanspp  # noqa: E402
from models.lda import LDAFisher  # noqa: E402
from models.logistic import HoiQuyLogisticDaLop  # noqa: E402
from models.pca import PCA_SVD  # noqa: E402
from models.tam_co_rut import TamLopCoRut  # noqa: E402


@pytest.fixture(scope="module")
def du_lieu():
    X, y, ten = nap_du_lieu()
    X_tr, X_te, y_tr, y_te, *_ = chuan_bi(X, y, ten)
    return X_tr, X_te, y_tr, y_te


def _ma_tran_chieu(W):
    """Ma trận chiếu trực giao lên không gian cột của W (bất biến với dấu/tỉ lệ/xoay)."""
    Q, _ = np.linalg.qr(W)
    return Q @ Q.T


# ------------------------------------------------------------------ tâm lớp co rút
@pytest.mark.parametrize("delta", [0.0, 0.3, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0])
def test_tam_co_rut_khop_sklearn(du_lieu, delta):
    X_tr, X_te, y_tr, _ = du_lieu
    ta = TamLopCoRut(delta, dung_tien_nghiem=False, chuan_hoa_khoang_cach=False).fit(X_tr, y_tr)
    ho = DC.nc_sklearn(delta).fit(X_tr, y_tr)
    # cùng tâm đã co
    assert np.allclose(ta.tam_co(), ho.centroids_, atol=1e-10)
    # yêu cầu đề tài: cùng nhãn trên >= 95% số mẫu (ở đây đạt 100%)
    trung = np.mean(ta.predict(X_te) == ho.predict(X_te))
    assert trung >= 0.95, trung
    assert np.mean(ta.predict(X_tr) == ho.predict(X_tr)) >= 0.95


def test_so_dac_trung_song_bang_80_khi_delta_0(du_lieu):
    X_tr, _, y_tr, _ = du_lieu
    m = TamLopCoRut(0.0).fit(X_tr, y_tr)
    assert m.so_dac_trung_song(0.0) == 80
    assert m.so_dac_trung_song(m.delta_tat_het() + 1e-9) == 0
    # số đặc trưng sống không tăng khi Δ tăng
    dem = [m.so_dac_trung_song(d) for d in np.linspace(0, 15, 151)]
    assert all(a >= b for a, b in zip(dem, dem[1:]))


def test_lop_hiem_co_he_so_m_lon_hon(du_lieu):
    X_tr, _, y_tr, _ = du_lieu
    m = TamLopCoRut().fit(X_tr, y_tr)
    m_lop = dict(zip(m.classes_, m.m_))
    assert m_lop["ERL"] > m_lop["POX"] > m_lop["VAC"] > m_lop["CYT"]


# ------------------------------------------------------------------ LDA
@pytest.mark.parametrize("k", [1, 2, 3, 5, 8])
def test_lda_cung_khong_gian_con_voi_sklearn(du_lieu, k):
    X_tr, _, y_tr, _ = du_lieu
    ta = LDAFisher(k).fit(X_tr, y_tr).W_
    ho = DC.lda_sklearn(k).fit(X_tr, y_tr).scalings_[:, :k]
    assert np.allclose(_ma_tran_chieu(ta), _ma_tran_chieu(ho), atol=1e-5)
    # từng trục: |cos| giữa trục của ta và của sklearn ~ 1
    a = ta / np.linalg.norm(ta, axis=0)
    b = ho / np.linalg.norm(ho, axis=0)
    assert np.allclose(np.abs(np.sum(a * b, axis=0)), 1.0, atol=1e-4)


@pytest.mark.parametrize("so_lop,p", [(10, 8), (3, 8), (10, 4), (2, 5)])
def test_lda_khong_vuot_tran_chieu(so_lop, p):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, p))
    y = np.arange(300) % so_lop
    m = LDAFisher(k=50).fit(X, y)
    assert m.k_ == min(so_lop - 1, p)
    assert m.transform(X).shape[1] <= min(so_lop - 1, p)


def test_lda_yeast_tran_la_8(du_lieu):
    X_tr, _, y_tr, _ = du_lieu
    assert LDAFisher().fit(X_tr, y_tr).k_toi_da_ == 8   # min(10 - 1, 8) = 8, không phải 9


# ------------------------------------------------------------------ PCA
def test_pca_khop_sklearn():
    X = np.random.default_rng(0).normal(size=(200, 10))
    ta = PCA_SVD(5).fit(X).transform(X)
    ho = DC.pca_sklearn(5).fit_transform(X)
    assert np.allclose(np.abs(ta), np.abs(ho), atol=1e-8)


def test_pca_khop_sklearn_tren_yeast(du_lieu):
    X_tr, X_te, *_ = du_lieu
    ta = PCA_SVD(8).fit(X_tr)
    ho = DC.pca_sklearn(8).fit(X_tr)
    assert np.allclose(ta.ty_le_phuong_sai_, ho.explained_variance_ratio_, atol=1e-10)
    assert np.allclose(np.abs(ta.transform(X_te)), np.abs(ho.transform(X_te)), atol=1e-8)


# ------------------------------------------------------------------ độ đo
def test_do_do_khop_sklearn(du_lieu):
    from sklearn.metrics import confusion_matrix, normalized_mutual_info_score
    X_tr, X_te, y_tr, y_te = du_lieu
    yd = TamLopCoRut(0.5).fit(X_tr, y_tr).predict(X_te)
    lop = np.unique(y_tr)
    assert np.allclose(f1_theo_lop(y_te, yd, lop), DC.f1_sklearn(y_te, yd, lop))
    assert np.isclose(macro_f1(y_te, yd, lop), DC.f1_sklearn(y_te, yd, lop).mean())
    assert np.array_equal(ma_tran_nham_lan(y_te, yd, lop), confusion_matrix(y_te, yd, labels=lop))
    assert np.isclose(ari(y_te, yd), DC.ari_sklearn(y_te, yd))
    assert np.isclose(nmi(y_te, yd), normalized_mutual_info_score(y_te, yd))


# ------------------------------------------------------------------ k-means
def test_kmeans_khop_sklearn_cung_tam_ban_dau(du_lieu):
    X_tr, *_ = du_lieu
    tam0 = khoi_tao_kmeanspp(X_tr, 10, np.random.default_rng(1))
    ta = KMeansTuViet(10, tam_ban_dau=tam0, dung_sai=0).fit(X_tr)
    ho = DC.kmeans_sklearn(10, tam0).fit(X_tr)
    assert ari(ta.labels_, ho.labels_) > 0.99
    assert np.isclose(ta.inertia_, ho.inertia_, rtol=1e-6)


# ------------------------------------------------------------------ hồi quy logistic có trọng số lớp
@pytest.mark.parametrize("can_bang", [False, True])
def test_logistic_khop_sklearn(du_lieu, can_bang):
    X_tr, X_te, y_tr, _ = du_lieu
    l2 = 1e-3
    ta = HoiQuyLogisticDaLop(0.5, 4000, l2, "can_bang" if can_bang else None, 1e-12).fit(X_tr, y_tr)
    ho = DC.logistic_sklearn(l2, len(y_tr), can_bang).fit(X_tr, y_tr)
    assert np.mean(ta.predict(X_te) == ho.predict(X_te)) >= 0.97
    # gradient descent hội tụ chậm hơn lbfgs nên so xác suất với dung sai vừa phải
    chenh = np.abs(ta.predict_proba(X_te) - ho.predict_proba(X_te))
    assert chenh.mean() < 0.01 and chenh.max() < 0.1
