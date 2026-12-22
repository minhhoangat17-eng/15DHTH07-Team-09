"""Quy trình đánh giá dùng chung: kiểm định chéo phân tầng 5 phần x 10 lần, CV lồng để
dò Δ và số chiều k CHỈ bên trong tập huấn luyện của từng fold.

Mọi hàm ở đây nhận X GỐC (chưa chuẩn hoá) và tự khớp bộ chuẩn hoá trên phần huấn luyện
của từng fold -> không thể rò rỉ thống kê của tập kiểm tra.
"""
import sys
import time
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from data.tien_xu_ly import ChuanHoa, chia_k_phan_phan_tang, lap_kiem_dinh_cheo  # noqa
from experiments import cau_hinh as CH  # noqa
from models.do_do import do_chinh_xac, f1_theo_lop, ma_tran_nham_lan  # noqa
from models.giam_chieu import ChieuRoiCoRut, tao_bo_chieu  # noqa
from models.lay_mau_lai import lay_mau_lai  # noqa
from models.logistic import HoiQuyLogisticDaLop  # noqa
from models.tam_co_rut import TamLopCoRut  # noqa


def danh_sach_fold(y, so_phan=CH.SO_PHAN, so_lan=CH.SO_LAN_LAP):
    return list(lap_kiem_dinh_cheo(y, so_phan, so_lan, CH.HAT_GIONG))


def _chuan_hoa(X, ten, tr, te, chuan_hoa_co=CH.CHUAN_HOA_COT_CO):
    bc = ChuanHoa(ten, chuan_hoa_co=chuan_hoa_co).fit(X[tr])
    return bc.transform(X[tr]), bc.transform(X[te])


def _nsc(delta=0.0, tien_nghiem=CH.DUNG_TIEN_NGHIEM):
    return TamLopCoRut(delta, dung_tien_nghiem=tien_nghiem, chuan_hoa_khoang_cach=True)


# ============================================================ dò siêu tham số LỒNG NHAU
def chon_delta_long(X_tr, y_tr, ten, hat_giong, luoi=CH.LUOI_DELTA, lop=None,
                    tien_nghiem=CH.DUNG_TIEN_NGHIEM, chieu=None):
    """Chọn Δ bằng CV phân tầng 4 phần CHỈ trên tập huấn luyện của fold ngoài.

    X_tr là dữ liệu GỐC của fold ngoài; mỗi fold trong tự chuẩn hoá lại.
    chieu = (ten_chieu, k) để dò Δ cho mô hình kết hợp chiếu-rồi-co-rút.
    Trả về (delta_tot, duong_macro_trung_binh).
    """
    lop = np.unique(y_tr) if lop is None else lop
    tong = np.zeros(len(luoi))
    for tr, te in chia_k_phan_phan_tang(y_tr, CH.SO_PHAN_TRONG, hat_giong):
        A, B = _chuan_hoa(X_tr, ten, tr, te)
        if chieu is None:
            m = _nsc(0.0, tien_nghiem).fit(A, y_tr[tr])
            du_doan = lambda d: m.predict(B, d)  # noqa: E731
        else:
            m = ChieuRoiCoRut(chieu[0], chieu[1], 0.0, tien_nghiem).fit(A, y_tr[tr])
            du_doan = lambda d: m.predict(B, d)  # noqa: E731
        for j, d in enumerate(luoi):
            tong[j] += np.mean(f1_theo_lop(y_tr[te], du_doan(d), lop))
    duong = tong / CH.SO_PHAN_TRONG
    return float(luoi[int(np.argmax(duong))]), duong


def chon_k_long(X_tr, y_tr, ten, hat_giong, ten_chieu, luoi_k=CH.LUOI_K, lop=None):
    lop = np.unique(y_tr) if lop is None else lop
    tong = np.zeros(len(luoi_k))
    for tr, te in chia_k_phan_phan_tang(y_tr, CH.SO_PHAN_TRONG, hat_giong):
        A, B = _chuan_hoa(X_tr, ten, tr, te)
        for j, k in enumerate(luoi_k):
            m = ChieuRoiCoRut(ten_chieu, k, 0.0).fit(A, y_tr[tr])
            tong[j] += np.mean(f1_theo_lop(y_tr[te], m.predict(B), lop))
    duong = tong / CH.SO_PHAN_TRONG
    return int(luoi_k[int(np.argmax(duong))]), duong


# ============================================================ vòng quét Δ
def quet_delta(X, y, ten, folds, luoi=CH.LUOI_DELTA, tien_nghiem=CH.DUNG_TIEN_NGHIEM,
               chuan_hoa_co=CH.CHUAN_HOA_COT_CO, bao_tien_do=None):
    lop = np.unique(y)
    F, D, C = len(folds), len(luoi), len(lop)
    macro = np.zeros((F, D)); acc = np.zeros((F, D)); f1 = np.zeros((F, D, C))
    song = np.zeros((F, D), dtype=int); song_lop = np.zeros((F, D, C), dtype=int)
    for i, (lan, phan, tr, te) in enumerate(folds):
        A, B = _chuan_hoa(X, ten, tr, te, chuan_hoa_co)
        m = _nsc(0.0, tien_nghiem).fit(A, y[tr], lop=lop)
        for j, d in enumerate(luoi):
            yd = m.predict(B, d)
            f = f1_theo_lop(y[te], yd, lop)
            f1[i, j] = f; macro[i, j] = f.mean(); acc[i, j] = do_chinh_xac(y[te], yd)
            song[i, j] = m.so_dac_trung_song(d); song_lop[i, j] = m.song_theo_lop(d)
        if bao_tien_do:
            bao_tien_do(i + 1, F)
    return dict(delta=np.asarray(luoi), macro=macro, acc=acc, f1=f1, song=song,
                song_lop=song_lop, lop=lop)


# ============================================================ vòng quét số chiều
def quet_chieu(X, y, ten, folds, ten_chieu, luoi_k=CH.LUOI_K):
    lop = np.unique(y)
    F, K, C = len(folds), len(luoi_k), len(lop)
    macro = np.zeros((F, K)); f1 = np.zeros((F, K, C)); acc = np.zeros((F, K))
    for i, (lan, phan, tr, te) in enumerate(folds):
        A, B = _chuan_hoa(X, ten, tr, te)
        for j, k in enumerate(luoi_k):
            yd = ChieuRoiCoRut(ten_chieu, k, 0.0).fit(A, y[tr], lop=lop).predict(B)
            f = f1_theo_lop(y[te], yd, lop)
            f1[i, j] = f; macro[i, j] = f.mean(); acc[i, j] = do_chinh_xac(y[te], yd)
    return dict(k=np.asarray(luoi_k), macro=macro, f1=f1, acc=acc, lop=lop)


# ============================================================ CV lồng: ước lượng trung thực
def danh_gia_long_nhau(X, y, ten, folds, bao_tien_do=None):
    """Với mỗi fold ngoài: dò Δ (NSC), k (LDA), k (PCA), Δ (LDA 8 chiều + co rút) bên trong
    tập huấn luyện, rồi đo MỘT lần trên phần kiểm tra ngoài."""
    lop = np.unique(y)
    hang = []
    for i, (lan, phan, tr, te) in enumerate(folds):
        hg = CH.HAT_GIONG + 1000 + i
        A, B = _chuan_hoa(X, ten, tr, te)
        bg = {"lan": lan, "phan": phan}
        d_tot, _ = chon_delta_long(X[tr], y[tr], ten, hg, lop=lop)
        yd = _nsc(d_tot).fit(A, y[tr], lop=lop).predict(B)
        bg.update(_ghi("nsc_long", y[te], yd, lop, tham_so=d_tot))
        for tc in ("lda", "pca"):
            k_tot, _ = chon_k_long(X[tr], y[tr], ten, hg, tc, lop=lop)
            yd = ChieuRoiCoRut(tc, k_tot, 0.0).fit(A, y[tr], lop=lop).predict(B)
            bg.update(_ghi(f"{tc}_long", y[te], yd, lop, tham_so=k_tot))
        d_kh, _ = chon_delta_long(X[tr], y[tr], ten, hg, lop=lop, chieu=("lda", 8))
        yd = ChieuRoiCoRut("lda", 8, d_kh).fit(A, y[tr], lop=lop).predict(B)
        bg.update(_ghi("lda_co_rut_long", y[te], yd, lop, tham_so=d_kh))
        hang.append(bg)
        if bao_tien_do:
            bao_tien_do(i + 1, len(folds))
    return hang


def _ghi(ten_pp, y_that, y_doan, lop, tham_so=None):
    f = f1_theo_lop(y_that, y_doan, lop)
    kq = {f"{ten_pp}__macro_f1": f.mean(), f"{ten_pp}__acc": do_chinh_xac(y_that, y_doan)}
    for c, v in zip(lop, f):
        kq[f"{ten_pp}__f1_{c}"] = v
    if tham_so is not None:
        kq[f"{ten_pp}__tham_so"] = tham_so
    return kq


# ============================================================ baseline
def danh_gia_baseline(X, y, ten, folds):
    from models.doi_chieu import lda_sklearn, nc_sklearn  # chỉ để đối chiếu
    lop = np.unique(y)
    hang = []
    for i, (lan, phan, tr, te) in enumerate(folds):
        A, B = _chuan_hoa(X, ten, tr, te)
        bg = {"lan": lan, "phan": phan}
        nhan, dem = np.unique(y[tr], return_counts=True)
        da_so = nhan[np.argmax(dem)]
        bg.update(_ghi("da_so", y[te], np.full(len(te), da_so), lop))
        bg.update(_ghi("nsc_delta0", y[te], _nsc(0.0).fit(A, y[tr]).predict(B), lop))
        bg.update(_ghi("nsc_delta0_tien_nghiem_ty_le", y[te],
                       _nsc(0.0, True).fit(A, y[tr]).predict(B), lop))
        bg.update(_ghi("sk_nearest_centroid", y[te], nc_sklearn(0).fit(A, y[tr]).predict(B), lop))
        sk = lda_sklearn(None).fit(A, y[tr])
        bg.update(_ghi("sk_lda_phan_lop", y[te], sk.predict(B), lop))
        hang.append(bg)
    return hang


# ============================================================ hướng mở rộng: lớp hiếm
def danh_gia_mo_rong(X, y, ten, folds, bao_tien_do=None):
    """Không can thiệp / co rút / lấy mẫu lại (3 chế độ) / trọng số lớp, cùng fold."""
    lop = np.unique(y)
    hang = []
    for i, (lan, phan, tr, te) in enumerate(folds):
        A, B = _chuan_hoa(X, ten, tr, te)
        hg = CH.HAT_GIONG + 2000 + i
        bg = {"lan": lan, "phan": phan}
        lr = dict(toc_do_hoc=CH.LR_TOC_DO_HOC, so_vong=CH.LR_SO_VONG, l2=CH.LR_L2)
        bg.update(_ghi("khong_can_thiep", y[te],
                       HoiQuyLogisticDaLop(**lr).fit(A, y[tr], lop=lop).predict(B), lop))
        d_tot, _ = chon_delta_long(X[tr], y[tr], ten, hg, lop=lop)
        bg.update(_ghi("co_rut", y[te], _nsc(d_tot).fit(A, y[tr], lop=lop).predict(B), lop,
                       tham_so=d_tot))
        for che_do in ("tang", "giam", "lang_gieng"):
            # lấy mẫu lại CHỈ trên phần huấn luyện đã chuẩn hoá của fold này
            Ar, yr = lay_mau_lai(A, y[tr], che_do, hg, CH.LANG_GIENG_K)
            bg.update(_ghi(f"lay_mau_{che_do}", y[te],
                           HoiQuyLogisticDaLop(**lr).fit(Ar, yr, lop=lop).predict(B), lop))
        bg.update(_ghi("trong_so_lop", y[te], HoiQuyLogisticDaLop(
            trong_so_lop="can_bang", **lr).fit(A, y[tr], lop=lop).predict(B), lop))
        hang.append(bg)
        if bao_tien_do:
            bao_tien_do(i + 1, len(folds))
    return hang


def thi_nghiem_ro_ri_lay_mau(X, y, ten, folds_dung):
    """Cố tình lấy mẫu lại SAI chỗ (trước khi chia) để đo mức tăng ảo.

    Sai: chuẩn hoá + sinh mẫu láng giềng trên TOÀN bộ dữ liệu, rồi mới chia 5 phần x 10.
    Đúng: như danh_gia_mo_rong (lấy mẫu trong từng fold). Cùng mô hình LR không trọng số.
    """
    lop = np.unique(y)
    lr = dict(toc_do_hoc=CH.LR_TOC_DO_HOC, so_vong=CH.LR_SO_VONG, l2=CH.LR_L2)
    sai, dung = [], []
    Z = ChuanHoa(ten).fit_transform(X)
    Xr, yr = lay_mau_lai(Z, y, "lang_gieng", CH.HAT_GIONG, CH.LANG_GIENG_K)
    for lan, phan, tr, te in lap_kiem_dinh_cheo(yr, CH.SO_PHAN, CH.SO_LAN_LAP, CH.HAT_GIONG):
        m = HoiQuyLogisticDaLop(**lr).fit(Xr[tr], yr[tr], lop=lop)
        sai.append(np.mean(f1_theo_lop(yr[te], m.predict(Xr[te]), lop)))
    for i, (lan, phan, tr, te) in enumerate(folds_dung):
        A, B = _chuan_hoa(X, ten, tr, te)
        Ar, ytr = lay_mau_lai(A, y[tr], "lang_gieng", CH.HAT_GIONG + i, CH.LANG_GIENG_K)
        m = HoiQuyLogisticDaLop(**lr).fit(Ar, ytr, lop=lop)
        dung.append(np.mean(f1_theo_lop(y[te], m.predict(B), lop)))
    return np.array(sai), np.array(dung)


# ============================================================ một lần CV nhỏ cho màn hình 3
def cv_nho(X, y, ten, delta, so_phan, so_lan, tien_nghiem, chuan_hoa_co, hat_giong,
           dung_lai=None, bao_tien_do=None):
    """Huấn luyện + đánh giá NSC ở một Δ, dùng cho ứng dụng (chạy nền, < 30 giây)."""
    lop = np.unique(y)
    M = np.zeros((len(lop), len(lop)), dtype=int)
    macro = []
    tong = so_phan * so_lan
    i = 0
    for lan, phan, tr, te in lap_kiem_dinh_cheo(y, so_phan, so_lan, hat_giong):
        if dung_lai is not None and dung_lai():
            break
        t0 = time.perf_counter()
        A, B = _chuan_hoa(X, ten, tr, te, chuan_hoa_co)
        yd = _nsc(delta, tien_nghiem).fit(A, y[tr], lop=lop).predict(B)
        M += ma_tran_nham_lan(y[te], yd, lop)
        macro.append(float(np.mean(f1_theo_lop(y[te], yd, lop))))
        i += 1
        if bao_tien_do:
            bao_tien_do(i, tong, lan, phan, macro[-1], time.perf_counter() - t0)
    return lop, M, np.array(macro)
