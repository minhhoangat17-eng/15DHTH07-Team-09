"""Chạy TOÀN BỘ thí nghiệm của DA-15 và CHỈ ghi số ra results/ (không vẽ hình).

    python experiments/chay.py --tat-ca          # mọi thí nghiệm + mô hình cho ứng dụng
    python experiments/chay.py --chi baseline quet_delta
    python experiments/chay.py --tat-ca --nhanh  # 5 phần x 2 lần, để thử nhanh

Phương án lớp ERL: GIỮ (5 mẫu, mỗi fold kiểm tra có đúng 1 mẫu ERL).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from data.nap import MO_TA_COT, MO_TA_LOP, THU_TU_LOP, kiem_ke, nap_du_lieu  # noqa
from data.tien_xu_ly import ChuanHoa, chia_phan_tang, kiem_tra_chia_duoc  # noqa
from experiments import cau_hinh as CH  # noqa
from experiments import danh_gia as DG  # noqa
from models.do_do import ari, bang_cheo, nmi  # noqa
from models.kmeans import KMeansTuViet  # noqa
from models.lda import LDAFisher  # noqa
from models.logistic import HoiQuyLogisticDaLop  # noqa
from models.pca import PCA_SVD  # noqa
from models.tam_co_rut import TamLopCoRut  # noqa

KQ = CH.THU_MUC_KET_QUA


def _in(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _tien_do(ten):
    def f(i, n):
        if i == n or i % 10 == 0:
            _in(f"  {ten}: {i}/{n} fold")
    return f


def _wilcoxon(a, b):
    """Wilcoxon ghép cặp hai phía. Trả về p (1.0 nếu mọi chênh lệch bằng 0)."""
    import warnings
    from scipy.stats import wilcoxon
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)


def _tom_tat(df, cot):
    return f"{df[cot].mean():.4f} ± {df[cot].std(ddof=1):.4f}"


# ======================================================================= các thí nghiệm
def tn_kiem_ke(ctx):
    kq = kiem_ke()
    lop, dem = np.unique(ctx["y"], return_counts=True)
    kq["kiem_tra_phan_tang_5_phan"] = {
        "lop_khong_du_mau": kiem_tra_chia_duoc(ctx["y"], CH.SO_PHAN),
        "erl_moi_phan_kiem_tra": [int(np.sum(ctx["y"][te] == "ERL"))
                                  for (_, _, _, te) in ctx["folds"][:CH.SO_PHAN]],
        "erl_moi_tap_huan_luyen": [int(np.sum(ctx["y"][tr] == "ERL"))
                                   for (_, _, tr, _) in ctx["folds"][:CH.SO_PHAN]],
    }
    kq["phuong_an_erl"] = CH.PHUONG_AN_ERL
    kq["mo_ta_cot"] = MO_TA_COT
    kq["mo_ta_lop"] = MO_TA_LOP
    (KQ / "kiem_ke.json").write_text(json.dumps(kq, ensure_ascii=False, indent=2), "utf-8")
    _in(f"Kiểm kê: {kq['so_dong']} x {kq['so_dac_trung']}, ERL mỗi phần kiểm tra = "
        f"{kq['kiem_tra_phan_tang_5_phan']['erl_moi_phan_kiem_tra']}")


def tn_baseline(ctx):
    df = pd.DataFrame(DG.danh_gia_baseline(ctx["X"], ctx["y"], ctx["ten"], ctx["folds"]))
    df.to_csv(KQ / "baseline.csv", index=False)
    for pp in ("da_so", "nsc_delta0", "nsc_delta0_tien_nghiem_ty_le", "sk_nearest_centroid",
               "sk_lda_phan_lop"):
        _in(f"  {pp:32s} macro-F1 {_tom_tat(df, pp + '__macro_f1')}  acc "
            f"{_tom_tat(df, pp + '__acc')}")


def _luu_quet_delta(kq, ten_tep, nhan):
    np.savez(KQ / f"{ten_tep}.npz", **{k: v for k, v in kq.items()})
    tb = pd.DataFrame({
        "delta": kq["delta"],
        "macro_f1_tb": kq["macro"].mean(0), "macro_f1_dlc": kq["macro"].std(0, ddof=1),
        "acc_tb": kq["acc"].mean(0),
        "so_dac_trung_song_tb": kq["song"].mean(0), "so_dac_trung_song_dlc": kq["song"].std(0),
    })
    for j, c in enumerate(kq["lop"]):
        tb[f"f1_{c}_tb"] = kq["f1"][:, :, j].mean(0)
        tb[f"f1_{c}_dlc"] = kq["f1"][:, :, j].std(0, ddof=1)
    # p-value Wilcoxon của từng Δ so với Δ = 0
    tb["p_so_voi_delta0"] = [_wilcoxon(kq["macro"][:, j], kq["macro"][:, 0])
                             for j in range(len(kq["delta"]))]
    tb["phuong_an"] = nhan
    tb.to_csv(KQ / f"{ten_tep}.csv", index=False)
    j = int(np.argmax(tb["macro_f1_tb"]))
    _in(f"  [{nhan}] Δ tốt nhất trên đường TB = {tb.delta[j]:.1f}: macro-F1 "
        f"{tb.macro_f1_tb[j]:.4f} ± {tb.macro_f1_dlc[j]:.4f}, sống {tb.so_dac_trung_song_tb[j]:.1f}"
        f" | Δ=0: {tb.macro_f1_tb[0]:.4f}")
    return tb


def tn_quet_delta(ctx):
    X, y, ten, folds = ctx["X"], ctx["y"], ctx["ten"], ctx["folds"]
    _luu_quet_delta(DG.quet_delta(X, y, ten, folds, bao_tien_do=_tien_do("Δ")),
                    "quet_delta", "giữ ERL, tiên nghiệm đều, chuẩn hoá 8 cột")
    # phương án đối chứng 1: tiên nghiệm theo tỉ lệ lớp
    _luu_quet_delta(DG.quet_delta(X, y, ten, folds, tien_nghiem=True),
                    "quet_delta_tien_nghiem", "giữ ERL, tiên nghiệm tỉ lệ n_k/n")
    # phương án đối chứng 2: không chia độ lệch chuẩn ở hai cột cờ erl, pox
    _luu_quet_delta(DG.quet_delta(X, y, ten, folds, chuan_hoa_co=False),
                    "quet_delta_khong_chuan_hoa_co", "giữ ERL, erl/pox chỉ trừ trung bình")
    # phương án đối chứng 3: BỎ lớp ERL (9 lớp) để đo ERL ảnh hưởng bao nhiêu
    giu = y != "ERL"
    folds9 = DG.danh_sach_fold(y[giu], CH.SO_PHAN, ctx["so_lan"])
    _luu_quet_delta(DG.quet_delta(X[giu], y[giu], ten, folds9), "quet_delta_bo_erl",
                    "BỎ ERL (9 lớp)")


def tn_quet_chieu(ctx):
    X, y, ten, folds = ctx["X"], ctx["y"], ctx["ten"], ctx["folds"]
    bang = []
    for tc in ("lda", "pca"):
        kq = DG.quet_chieu(X, y, ten, folds, tc)
        np.savez(KQ / f"quet_{tc}.npz", **kq)
        for j, k in enumerate(kq["k"]):
            h = {"phep_chieu": tc.upper(), "k": int(k),
                 "macro_f1_tb": kq["macro"][:, j].mean(), "macro_f1_dlc": kq["macro"][:, j].std(ddof=1),
                 "acc_tb": kq["acc"][:, j].mean()}
            for c_i, c in enumerate(kq["lop"]):
                h[f"f1_{c}_tb"] = kq["f1"][:, j, c_i].mean()
                h[f"f1_{c}_dlc"] = kq["f1"][:, j, c_i].std(ddof=1)
            bang.append(h)
        tot = int(np.argmax(kq["macro"].mean(0)))
        _in(f"  {tc.upper()}: k tốt nhất {kq['k'][tot]} macro-F1 "
            f"{kq['macro'][:, tot].mean():.4f} ± {kq['macro'][:, tot].std(ddof=1):.4f}")
    pd.DataFrame(bang).to_csv(KQ / "quet_chieu.csv", index=False)


def tn_long_nhau(ctx):
    df = pd.DataFrame(DG.danh_gia_long_nhau(ctx["X"], ctx["y"], ctx["ten"], ctx["folds"],
                                            bao_tien_do=_tien_do("CV lồng")))
    df.to_csv(KQ / "long_nhau.csv", index=False)
    bl = pd.read_csv(KQ / "baseline.csv")
    kd = {"quy_tac": "Wilcoxon ghép cặp hai phía trên 50 lần đo, thật khi p < 0,05",
          "phuong_an_erl": CH.PHUONG_AN_ERL, "so_lan_do": len(df)}
    moc = bl["nsc_delta0__macro_f1"].values
    for pp in ("nsc_long", "lda_long", "pca_long", "lda_co_rut_long"):
        v = df[pp + "__macro_f1"].values
        kd[pp] = {"macro_f1": f"{v.mean():.4f} ± {v.std(ddof=1):.4f}",
                  "tham_so_chon": df[pp + "__tham_so"].value_counts().sort_index().to_dict(),
                  "p_so_voi_nsc_delta0": _wilcoxon(v, moc),
                  "chenh_lech_tb_voi_delta0": float((v - moc).mean())}
        _in(f"  {pp:16s} {kd[pp]['macro_f1']}  p(vs Δ=0) = {kd[pp]['p_so_voi_nsc_delta0']:.4g}")
    kd["lda_long_vs_nsc_long_p"] = _wilcoxon(df["lda_long__macro_f1"], df["nsc_long__macro_f1"])
    kd["lda_long_vs_pca_long_p"] = _wilcoxon(df["lda_long__macro_f1"], df["pca_long__macro_f1"])
    qd = pd.read_csv(KQ / "quet_delta.csv")
    j = int(np.argmax(qd.macro_f1_tb))
    kd["delta_tot_tren_duong_trung_binh"] = float(qd.delta[j])
    kd["p_delta_tot_duong_vs_delta0"] = float(qd.p_so_voi_delta0[j])
    (KQ / "kiem_dinh.json").write_text(json.dumps(kd, ensure_ascii=False, indent=2,
                                                  default=float), "utf-8")


def tn_ban_do(ctx):
    """Bản đồ nhiệt 10 lớp x 8 đặc trưng ở Δ tốt nhất (khớp trên toàn bộ dữ liệu, mô tả)."""
    X, y, ten = ctx["X"], ctx["y"], ctx["ten"]
    qd = pd.read_csv(KQ / "quet_delta.csv")
    d_tot = float(qd.delta[int(np.argmax(qd.macro_f1_tb))])
    # Δ "thực dụng": Δ lớn nhất mà macro-F1 TB giảm không quá MUC_GIAM_CHAP_NHAN so với Δ=0
    # (đường giảm đơn điệu nên lấy điểm cuối của đoạn đầu còn thoả điều kiện)
    dat = (qd.macro_f1_tb.values[0] - qd.macro_f1_tb.values) <= CH.MUC_GIAM_CHAP_NHAN
    d_gon = float(qd.delta.values[np.argmin(dat)] - CH.BUOC_DELTA) if not dat.all() else \
        float(qd.delta.values[-1])
    Z = ChuanHoa(ten).fit_transform(X)
    m = TamLopCoRut(0.0, CH.DUNG_TIEN_NGHIEM).fit(Z, y, lop=np.array(THU_TU_LOP))
    np.savez(KQ / "ban_do.npz", lop=np.array(THU_TU_LOP), dac_trung=np.array(ten),
             d=m.d_, d_co_tot=m.d_co(d_tot), d_co_gon=m.d_co(d_gon), delta_tot=d_tot,
             delta_gon=d_gon, delta_tat_lop=m.delta_tat_lop(), m=m.m_, n_k=m.n_k_,
             s=m.s_, s0=m.s0_)
    tat = pd.DataFrame({"lop": THU_TU_LOP, "n_k": m.n_k_.astype(int), "m_k": m.m_,
                        "delta_mat_het_dac_trung": m.delta_tat_lop(),
                        "song_o_delta_tot": m.song_theo_lop(d_tot),
                        "song_o_delta_gon": m.song_theo_lop(d_gon)})
    tat.to_csv(KQ / "delta_tat_lop.csv", index=False)
    _in(f"  Δ tốt nhất {d_tot}, Δ thực dụng (giảm <= {CH.MUC_GIAM_CHAP_NHAN}) = {d_gon:.1f}, "
        f"còn {m.so_dac_trung_song(d_gon)} ô sống")
    _in("  Δ làm từng lớp mất hết đặc trưng: " + ", ".join(
        f"{c}={v:.2f}" for c, v in zip(THU_TU_LOP, m.delta_tat_lop())))


def tn_gom_cum(ctx):
    X, y, ten = ctx["X"], ctx["y"], ctx["ten"]
    Z = ChuanHoa(ten).fit_transform(X)
    khong_gian = {"goc_8_chieu": Z, "pca_6_chieu": PCA_SVD(6).fit_transform(Z)}
    hang, tot_nhat = [], {}
    for ten_kg, M in khong_gian.items():
        for lan in range(CH.SO_LAN_LAP):
            km = KMeansTuViet(CH.SO_CUM, CH.SO_LAN_KHOI_TAO, CH.SO_VONG_KMEANS,
                              hat_giong=CH.HAT_GIONG + lan).fit(M)
            hang.append({"khong_gian": ten_kg, "lan": lan, "ari": ari(y, km.labels_),
                         "nmi": nmi(y, km.labels_), "quan_tinh": km.inertia_})
            if ten_kg not in tot_nhat or km.inertia_ < tot_nhat[ten_kg].inertia_:
                tot_nhat[ten_kg] = km
    df = pd.DataFrame(hang)
    df.to_csv(KQ / "gom_cum.csv", index=False)
    km = tot_nhat["goc_8_chieu"]
    B, hang_l, cot = bang_cheo(y, km.labels_, hang=THU_TU_LOP, cot=list(range(CH.SO_CUM)))
    so_phan = []
    for i, c in enumerate(hang_l):
        j = int(np.argmax(B[i]))
        so_phan.append({"lop": c, "n": int(B[i].sum()), "cum_chua_nhieu_nhat": j,
                        "ty_le_lop_vao_cum": B[i, j] / B[i].sum(),
                        "lop_chiem_bao_nhieu_cum": B[i, j] / B[:, j].sum(),
                        "lop_dong_nhat_cua_cum": hang_l[int(np.argmax(B[:, j]))]})
    sp = pd.DataFrame(so_phan)
    sp["bi_nuot"] = sp["lop_dong_nhat_cua_cum"] != sp["lop"]
    sp.to_csv(KQ / "gom_cum_so_phan_lop.csv", index=False)
    np.savez(KQ / "gom_cum_bang_cheo.npz", bang=B, lop=np.array(hang_l), cum=np.array(cot))
    for kg in khong_gian:
        d = df[df.khong_gian == kg]
        _in(f"  k-means {kg}: ARI {d.ari.mean():.4f} ± {d.ari.std(ddof=1):.4f}, "
            f"NMI {d.nmi.mean():.4f}")
    _in("  Lớp hiếm bị nuốt: " + ", ".join(sp[sp.bi_nuot & sp.lop.isin(CH.LOP_HIEM)].lop))


def tn_mo_rong(ctx):
    X, y, ten, folds = ctx["X"], ctx["y"], ctx["ten"], ctx["folds"]
    df = pd.DataFrame(DG.danh_gia_mo_rong(X, y, ten, folds, bao_tien_do=_tien_do("mở rộng")))
    df.to_csv(KQ / "mo_rong.csv", index=False)
    kq = {}
    goc = df["khong_can_thiep__macro_f1"].values
    for pp in ("khong_can_thiep", "co_rut", "lay_mau_tang", "lay_mau_giam", "lay_mau_lang_gieng",
               "trong_so_lop"):
        v = df[pp + "__macro_f1"].values
        kq[pp] = {"macro_f1": f"{v.mean():.4f} ± {v.std(ddof=1):.4f}",
                  "p_so_voi_khong_can_thiep": _wilcoxon(v, goc) if pp != "khong_can_thiep" else None}
        _in(f"  {pp:20s} {kq[pp]['macro_f1']}  p={kq[pp]['p_so_voi_khong_can_thiep']}")
    sai, dung = DG.thi_nghiem_ro_ri_lay_mau(X, y, ten, folds)
    kq["ro_ri_lay_mau_truoc_khi_chia"] = {
        "sai_macro_f1": f"{sai.mean():.4f} ± {sai.std(ddof=1):.4f}",
        "dung_macro_f1": f"{dung.mean():.4f} ± {dung.std(ddof=1):.4f}",
        "muc_tang_ao": float(sai.mean() - dung.mean())}
    _in(f"  Rò rỉ lấy mẫu trước khi chia: sai {sai.mean():.4f} vs đúng {dung.mean():.4f}"
        f" -> tăng ảo {sai.mean() - dung.mean():+.4f}")
    np.savez(KQ / "ro_ri_lay_mau.npz", sai=sai, dung=dung)
    (KQ / "mo_rong.json").write_text(json.dumps(kq, ensure_ascii=False, indent=2), "utf-8")


def tn_mo_hinh_app(ctx):
    """Huấn luyện NGOẠI TUYẾN các mô hình cho ứng dụng web (chia 80/20 phân tầng)."""
    from models.doi_chieu import nc_sklearn  # mô hình đối chiếu cho hộp chọn của màn hình 2
    import joblib
    X, y, ten = ctx["X"], ctx["y"], ctx["ten"]
    thu_muc = CH.THU_MUC_MO_HINH_APP
    thu_muc.mkdir(parents=True, exist_ok=True)
    tr, te = chia_phan_tang(y)
    bc = ChuanHoa(ten).fit(X[tr])
    A, B = bc.transform(X[tr]), bc.transform(X[te])
    lop = np.unique(y)
    kd = json.loads((KQ / "kiem_dinh.json").read_text("utf-8")) if (KQ / "kiem_dinh.json").exists() else {}
    d_chon, _ = DG.chon_delta_long(X[tr], y[tr], ten, CH.HAT_GIONG, lop=lop)
    k_chon, _ = DG.chon_k_long(X[tr], y[tr], ten, CH.HAT_GIONG, "lda", lop=lop)
    nsc = TamLopCoRut(d_chon, CH.DUNG_TIEN_NGHIEM).fit(A, y[tr], lop=lop)
    lda = LDAFisher(8).fit(A, y[tr])
    pca = PCA_SVD(8).fit(A)
    lr = HoiQuyLogisticDaLop(CH.LR_TOC_DO_HOC, CH.LR_SO_VONG, CH.LR_L2, "can_bang").fit(A, y[tr], lop=lop)
    np.savez(thu_muc / "bo_chuan.npz", mu=bc.mu_, sigma=bc.sigma_, dac_trung=np.array(ten))
    np.savez(thu_muc / "tam_co_rut.npz", **nsc.to_dict())
    np.savez(thu_muc / "lda.npz", tam=lda.tam_, vec=lda.vec_rieng_, tri=lda.tri_rieng_,
             k_chon=k_chon, ty_le=lda.ty_le_phan_biet_)
    np.savez(thu_muc / "pca.npz", tam=pca.tam_, components=pca.components_,
             ty_le=pca.ty_le_phuong_sai_, gia_tri_ky_di=pca.gia_tri_ky_di_)
    np.savez(thu_muc / "logistic.npz", W=lr.W_, b=lr.b_, classes=lr.classes_)
    nhan, dem = np.unique(y[tr], return_counts=True)
    np.savez(thu_muc / "da_so.npz", lop=nhan[np.argmax(dem)])
    joblib.dump(nc_sklearn(d_chon).fit(A, y[tr]), thu_muc / "nc_sklearn.joblib")
    np.savez(thu_muc / "du_lieu_app.npz", X=X, y=y, ten_protein=ctx["ten_protein"],
             tr=tr, te=te, dac_trung=np.array(ten))
    meta = {"delta_chon": d_chon, "k_lda_chon": k_chon, "phuong_an_erl": CH.PHUONG_AN_ERL,
            "tien_nghiem": "ty_le" if CH.DUNG_TIEN_NGHIEM else "deu",
            "chuan_hoa_co": CH.CHUAN_HOA_COT_CO, "so_huan_luyen": int(len(tr)),
            "so_kiem_tra": int(len(te)), "hat_giong": CH.HAT_GIONG,
            "delta_tot_cv": kd.get("delta_tot_tren_duong_trung_binh")}
    (thu_muc / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
    _in(f"  Mô hình app: Δ chọn (CV trong tập huấn luyện) = {d_chon}, k LDA = {k_chon}")


THI_NGHIEM = {
    "kiem_ke": tn_kiem_ke, "baseline": tn_baseline, "quet_delta": tn_quet_delta,
    "quet_chieu": tn_quet_chieu, "long_nhau": tn_long_nhau, "ban_do": tn_ban_do,
    "gom_cum": tn_gom_cum, "mo_rong": tn_mo_rong, "mo_hinh_app": tn_mo_hinh_app,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tat-ca", action="store_true", help="chạy mọi thí nghiệm")
    ap.add_argument("--chi", nargs="+", choices=list(THI_NGHIEM), help="chỉ chạy các bước này")
    ap.add_argument("--nhanh", action="store_true", help="5 phần x 2 lần (thử nhanh)")
    a = ap.parse_args(argv)
    if not a.tat_ca and not a.chi:
        ap.print_help()
        return
    KQ.mkdir(parents=True, exist_ok=True)
    from data.nap import nap_bang
    df = nap_bang()
    X, y, ten = nap_du_lieu()
    so_lan = 2 if a.nhanh else CH.SO_LAN_LAP
    ctx = {"X": X, "y": y, "ten": ten, "so_lan": so_lan, "ten_protein": df["ten"].to_numpy(str),
           "folds": DG.danh_sach_fold(y, CH.SO_PHAN, so_lan)}
    _in(f"Dữ liệu {X.shape}, {len(ctx['folds'])} lần đo / cấu hình, phương án ERL: {CH.PHUONG_AN_ERL}")
    buoc = list(THI_NGHIEM) if a.tat_ca else a.chi
    t0 = time.time()
    for b in buoc:
        _in(f"== {b}")
        THI_NGHIEM[b](ctx)
    _in(f"Xong sau {time.time() - t0:.1f} giây. Kết quả trong {KQ}")


if __name__ == "__main__":
    main()
