"""Độ đo tự viết cho bài nhiều lớp mất cân bằng và cho gom cụm.

- ma_tran_nham_lan (C x C, hàng = thật, cột = dự đoán)
- f1_theo_lop, macro_f1 (trung bình KHÔNG trọng số của F1 từng lớp)
- do_chinh_xac (chỉ để đối chiếu, KHÔNG phải độ đo chính)
- ari (Adjusted Rand Index), nmi
"""
import numpy as np


def ma_tran_nham_lan(y_that, y_doan, lop):
    lop = list(lop)
    vi_tri = {c: i for i, c in enumerate(lop)}
    M = np.zeros((len(lop), len(lop)), dtype=int)
    for a, b in zip(y_that, y_doan):
        M[vi_tri[a], vi_tri[b]] += 1
    return M


def precision_recall_f1(y_that, y_doan, lop):
    """Trả về (precision, recall, f1, support) theo lớp; 0/0 quy ước = 0 như sklearn."""
    M = ma_tran_nham_lan(y_that, y_doan, lop)
    tp = np.diag(M).astype(float)
    du_doan = M.sum(axis=0).astype(float)
    that = M.sum(axis=1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(du_doan > 0, tp / du_doan, 0.0)
        r = np.where(that > 0, tp / that, 0.0)
        f1 = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return p, r, f1, that.astype(int)


def f1_theo_lop(y_that, y_doan, lop):
    return precision_recall_f1(y_that, y_doan, lop)[2]


def macro_f1(y_that, y_doan, lop):
    return float(np.mean(f1_theo_lop(y_that, y_doan, lop)))


def do_chinh_xac(y_that, y_doan):
    return float(np.mean(np.asarray(y_that) == np.asarray(y_doan)))


def _to_hop_2(x):
    x = np.asarray(x, dtype=float)
    return x * (x - 1) / 2.0


def ari(nhan_a, nhan_b):
    """Adjusted Rand Index (Hubert & Arabie 1985) từ bảng chéo."""
    _, a = np.unique(nhan_a, return_inverse=True)
    _, b = np.unique(nhan_b, return_inverse=True)
    bang = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(bang, (a, b), 1)
    tong_ij = _to_hop_2(bang).sum()
    tong_a = _to_hop_2(bang.sum(axis=1)).sum()
    tong_b = _to_hop_2(bang.sum(axis=0)).sum()
    n2 = _to_hop_2(len(a))
    ky_vong = tong_a * tong_b / n2
    toi_da = 0.5 * (tong_a + tong_b)
    if toi_da == ky_vong:
        return 1.0
    return float((tong_ij - ky_vong) / (toi_da - ky_vong))


def nmi(nhan_a, nhan_b):
    """Normalized Mutual Information, chuẩn hoá bằng trung bình cộng hai entropy."""
    _, a = np.unique(nhan_a, return_inverse=True)
    _, b = np.unique(nhan_b, return_inverse=True)
    n = len(a)
    bang = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(bang, (a, b), 1)
    pij = bang / n
    pi = pij.sum(axis=1, keepdims=True)
    pj = pij.sum(axis=0, keepdims=True)
    nz = pij > 0
    mi = float((pij[nz] * np.log(pij[nz] / (pi @ pj)[nz])).sum())
    ha = -float((pi[pi > 0] * np.log(pi[pi > 0])).sum())
    hb = -float((pj[pj > 0] * np.log(pj[pj > 0])).sum())
    if ha + hb == 0:
        return 1.0
    return 2.0 * mi / (ha + hb)


def bang_cheo(nhan_hang, nhan_cot, hang=None, cot=None):
    hang = list(np.unique(nhan_hang)) if hang is None else list(hang)
    cot = list(np.unique(nhan_cot)) if cot is None else list(cot)
    vh = {c: i for i, c in enumerate(hang)}
    vc = {c: i for i, c in enumerate(cot)}
    B = np.zeros((len(hang), len(cot)), dtype=int)
    for a, b in zip(nhan_hang, nhan_cot):
        B[vh[a], vc[b]] += 1
    return B, hang, cot
