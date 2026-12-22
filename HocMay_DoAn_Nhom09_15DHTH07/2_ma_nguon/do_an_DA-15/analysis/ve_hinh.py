"""B8. Sinh MỌI hình và bảng của báo cáo TỪ results/ (không chạy lại thí nghiệm).

    python analysis/ve_hinh.py     -> results/hinh/*.png và results/bang/*.md
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from analysis import ban_do, kham_pha  # noqa: E402
from data.nap import THU_TU_LOP  # noqa: E402
from experiments.cau_hinh import LOP_HIEM, THU_MUC_HINH, THU_MUC_KET_QUA as KQ  # noqa: E402

BANG = KQ / "bang"
MAU_HIEM = {"VAC": "#1b9e77", "POX": "#d95f02", "ERL": "#7570b3"}
KIEU_HIEM = {"VAC": "-", "POX": "--", "ERL": ":"}


def _luu(fig, ten):
    fig.tight_layout()
    fig.savefig(THU_MUC_HINH / ten, dpi=130)
    plt.close(fig)
    print(f"[ve_hinh] {ten}")


def _dai(ax, x, tb, dlc, **kw):
    ax.plot(x, tb, **kw)
    ax.fill_between(x, tb - dlc, tb + dlc, alpha=0.2, color=kw.get("color"))


def _md(df, ten, tieu_de, ghi_chu=""):
    BANG.mkdir(parents=True, exist_ok=True)
    cot = list(df.columns)
    dong = [f"### {tieu_de}", "", "| " + " | ".join(cot) + " |", "|" + "---|" * len(cot)]
    for _, r in df.iterrows():
        dong.append("| " + " | ".join(str(r[c]) for c in cot) + " |")
    if ghi_chu:
        dong += ["", ghi_chu]
    (BANG / ten).write_text("\n".join(dong) + "\n", "utf-8")
    print(f"[ve_hinh] bang/{ten}")


def _pm(tb, dlc, so=3):
    return f"{tb:.{so}f} ± {dlc:.{so}f}"


def hinh_delta():
    q = pd.read_csv(KQ / "quet_delta.csv")
    fig, ax = plt.subplots(figsize=(10, 5))
    _dai(ax, q.delta, q.macro_f1_tb, q.macro_f1_dlc, color="#08519c", lw=2,
         label="macro-F1 (TB ± ĐLC, 50 lần đo)")
    ax.plot(q.delta, q.acc_tb, color="#6baed6", ls="--", label="độ chính xác (chỉ tham khảo)")
    ax.set_xlabel("Ngưỡng co rút Δ (đơn vị độ lệch chuẩn đã chia m_k)")
    ax.set_ylabel("macro-F1 / độ chính xác (0-1)")
    ax2 = ax.twinx()
    ax2.plot(q.delta, q.so_dac_trung_song_tb, color="#a50f15", lw=2, label="số ô (lớp, đặc trưng) còn sống")
    ax2.set_ylabel("Số cặp lớp x đặc trưng còn sống (0-80)", color="#a50f15")
    ax2.set_ylim(0, 85)
    j = int(np.argmax(q.macro_f1_tb))
    ax.axvline(q.delta[j], color="gray", ls=":")
    l1, n1 = ax.get_legend_handles_labels(); l2, n2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, n1 + n2, loc="upper right", fontsize=9)
    ax.set_title(f"(a) macro-F1 và số đặc trưng còn sống theo Δ - giữ ERL, Δ tốt nhất = {q.delta[j]:.1f}")
    _luu(fig, "10_macro_f1_va_dac_trung_song_theo_delta.png")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    for c in LOP_HIEM:
        _dai(ax, q.delta, q[f"f1_{c}_tb"], q[f"f1_{c}_dlc"], color=MAU_HIEM[c], ls=KIEU_HIEM[c],
             lw=2, label=f"F1 lớp {c}")
    ax.set_xlabel("Ngưỡng co rút Δ"); ax.set_ylabel("F1 của lớp (0-1)")
    ax.set_xlim(0, 6)
    ax.set_title("F1 của ba lớp hiếm nhất theo Δ (TB ± ĐLC; ERL chỉ có 1 mẫu kiểm tra mỗi fold)")
    ax.legend()
    _luu(fig, "11_f1_lop_hiem_theo_delta.png")

    # so sánh các phương án tiền xử lý / tiên nghiệm / ERL
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for tep, nhan, mau in (("quet_delta", "chính: giữ ERL, tiên nghiệm đều", "#08519c"),
                           ("quet_delta_tien_nghiem", "tiên nghiệm tỉ lệ n_k/n", "#cb181d"),
                           ("quet_delta_khong_chuan_hoa_co", "erl/pox không chia ĐLC", "#238b45"),
                           ("quet_delta_bo_erl", "BỎ lớp ERL (9 lớp)", "#6a51a3")):
        d = pd.read_csv(KQ / f"{tep}.csv")
        _dai(ax, d.delta, d.macro_f1_tb, d.macro_f1_dlc, color=mau, lw=1.8, label=nhan)
    ax.set_xlabel("Ngưỡng co rút Δ"); ax.set_ylabel("macro-F1 (0-1)")
    ax.set_xlim(0, 8)
    ax.set_title("Độ nhạy: các phương án đã cân nhắc, cùng 5 phần x 10 lần")
    ax.legend(fontsize=9)
    _luu(fig, "12_do_nhay_phuong_an.png")


def hinh_chieu():
    q = pd.read_csv(KQ / "quet_chieu.csv")
    bl = pd.read_csv(KQ / "baseline.csv")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for tc, mau, dau in (("LDA", "#d95f02", "o"), ("PCA", "#1b9e77", "s")):
        d = q[q.phep_chieu == tc]
        _dai(ax, d.k.values, d.macro_f1_tb.values, d.macro_f1_dlc.values, color=mau, marker=dau,
             lw=2, label=f"{tc} k chiều + tâm lớp gần nhất")
    v = bl["nsc_delta0__macro_f1"]
    ax.axhline(v.mean(), color="#08519c", ls="--", label="tâm lớp trên 8 cột gốc (Δ = 0)")
    ax.axhline(bl["da_so__macro_f1"].mean(), color="gray", ls=":", label="đoán toàn CYT")
    ax.set_xlabel("Số chiều sau khi chiếu k (1-8)"); ax.set_ylabel("macro-F1 (0-1)")
    ax.set_title("(b) macro-F1 theo số chiều LDA và PCA (TB ± ĐLC, 50 lần đo)")
    ax.legend(fontsize=9)
    _luu(fig, "13_macro_f1_theo_so_chieu_lda_pca.png")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    d = q[q.phep_chieu == "LDA"]
    for c in LOP_HIEM:
        _dai(ax, d.k.values, d[f"f1_{c}_tb"].values, d[f"f1_{c}_dlc"].values, color=MAU_HIEM[c],
             ls=KIEU_HIEM[c], marker="o", lw=2, label=f"F1 lớp {c}")
    ax.set_xlabel("Số chiều LDA k"); ax.set_ylabel("F1 của lớp (0-1)")
    ax.set_title("F1 của ba lớp hiếm theo số chiều LDA")
    ax.legend()
    _luu(fig, "14_f1_lop_hiem_theo_so_chieu_lda.png")


def hinh_long_nhau():
    ln = pd.read_csv(KQ / "long_nhau.csv")
    bl = pd.read_csv(KQ / "baseline.csv")
    nhom = [("Đoán CYT", bl["da_so__macro_f1"]), ("NSC Δ=0", bl["nsc_delta0__macro_f1"]),
            ("NSC Δ dò lồng", ln["nsc_long__macro_f1"]), ("LDA k dò lồng", ln["lda_long__macro_f1"]),
            ("PCA k dò lồng", ln["pca_long__macro_f1"]),
            ("LDA 8 + co rút", ln["lda_co_rut_long__macro_f1"]),
            ("sklearn NC", bl["sk_nearest_centroid__macro_f1"]),
            ("sklearn LDA", bl["sk_lda_phan_lop__macro_f1"])]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    tb = [v.mean() for _, v in nhom]
    dl = [v.std(ddof=1) for _, v in nhom]
    ax.bar(range(len(nhom)), tb, yerr=dl, capsize=5, color="#9ecae1", edgecolor="black")
    for i, (t, d) in enumerate(zip(tb, dl)):
        ax.text(i, t + d + 0.01, f"{t:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(nhom))); ax.set_xticklabels([n for n, _ in nhom], rotation=15)
    ax.set_ylabel("macro-F1 (0-1), TB ± ĐLC"); ax.set_xlabel("Phương pháp")
    ax.set_title("Ước lượng trung thực bằng CV lồng: siêu tham số dò bên trong tập huấn luyện")
    _luu(fig, "15_so_sanh_cv_long.png")


def hinh_mo_rong():
    df = pd.read_csv(KQ / "mo_rong.csv")
    pp = [("khong_can_thiep", "Không can thiệp\n(LR)"), ("co_rut", "Co rút\n(NSC Δ lồng)"),
          ("lay_mau_tang", "Lấy mẫu\ntăng"), ("lay_mau_giam", "Lấy mẫu\ngiảm"),
          ("lay_mau_lang_gieng", "Lấy mẫu\nláng giềng"), ("trong_so_lop", "Trọng số lớp\n(LR)")]
    M = np.array([[df[f"{p}__f1_{c}"].mean() for p, _ in pp] for c in THU_TU_LOP])
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(M, cmap="YlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 0.7 else "black")
    ax.set_xticks(range(len(pp))); ax.set_xticklabels([n for _, n in pp], fontsize=9)
    ax.set_yticks(range(10)); ax.set_yticklabels(THU_TU_LOP)
    ax.set_xlabel("Cách đối xử với lớp hiếm"); ax.set_ylabel("Lớp")
    fig.colorbar(im, label="F1 trung bình 50 lần đo (0-1)")
    ax.set_title("Hướng mở rộng: mỗi lối cứu được lớp nào?")
    _luu(fig, "16_mo_rong_f1_lop_x_phuong_phap.png")

    r = np.load(KQ / "ro_ri_lay_mau.npz")
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.bar(["Lấy mẫu TRƯỚC khi chia\n(sai, rò rỉ)", "Lấy mẫu TRONG từng fold\n(đúng)"],
           [r["sai"].mean(), r["dung"].mean()], yerr=[r["sai"].std(ddof=1), r["dung"].std(ddof=1)],
           capsize=6, color=["#fb6a4a", "#74c476"], edgecolor="black")
    ax.set_ylabel("macro-F1 (0-1), TB ± ĐLC")
    ax.set_title(f"Mức tăng ẢO do rò rỉ: {r['sai'].mean() - r['dung'].mean():+.3f} macro-F1")
    _luu(fig, "17_ro_ri_lay_mau_lai.png")


def cac_bang():
    q = pd.read_csv(KQ / "quet_delta.csv")
    chon = [0.0, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 12.5]
    chon.append(float(q.delta[int(np.argmax(q.macro_f1_tb))]))
    d = q[q.delta.round(4).isin(sorted(set(np.round(chon, 4))))]
    _md(pd.DataFrame({
        "Δ": d.delta.map(lambda v: f"{v:.1f}"),
        "macro-F1": [_pm(a, b) for a, b in zip(d.macro_f1_tb, d.macro_f1_dlc)],
        "p (so với Δ=0)": d.p_so_voi_delta0.map(lambda v: f"{v:.3g}"),
        "số ô sống": d.so_dac_trung_song_tb.map(lambda v: f"{v:.1f}"),
        "F1 VAC": [_pm(a, b, 2) for a, b in zip(d.f1_VAC_tb, d.f1_VAC_dlc)],
        "F1 POX": [_pm(a, b, 2) for a, b in zip(d.f1_POX_tb, d.f1_POX_dlc)],
        "F1 ERL": [_pm(a, b, 2) for a, b in zip(d.f1_ERL_tb, d.f1_ERL_dlc)],
    }), "bang_1_quet_delta.md", "Bảng 1. Quét Δ (phương án: giữ ERL, tiên nghiệm đều; 5 phần x 10 lần)")

    c = pd.read_csv(KQ / "quet_chieu.csv")
    _md(pd.DataFrame({
        "phép chiếu": c.phep_chieu, "k": c.k,
        "macro-F1": [_pm(a, b) for a, b in zip(c.macro_f1_tb, c.macro_f1_dlc)],
        "F1 VAC": [_pm(a, b, 2) for a, b in zip(c.f1_VAC_tb, c.f1_VAC_dlc)],
        "F1 POX": [_pm(a, b, 2) for a, b in zip(c.f1_POX_tb, c.f1_POX_dlc)],
        "F1 ERL": [_pm(a, b, 2) for a, b in zip(c.f1_ERL_tb, c.f1_ERL_dlc)],
    }), "bang_2_quet_so_chieu.md", "Bảng 2. Quét số chiều LDA và PCA (giữ ERL; 5 phần x 10 lần)")

    bl = pd.read_csv(KQ / "baseline.csv")
    ln = pd.read_csv(KQ / "long_nhau.csv")
    kd = json.loads((KQ / "kiem_dinh.json").read_text("utf-8"))
    hang = []
    for ten, df, k in (("Đoán luôn CYT", bl, "da_so"), ("NSC tự viết, Δ = 0", bl, "nsc_delta0"),
                       ("NSC Δ=0, tiên nghiệm tỉ lệ", bl, "nsc_delta0_tien_nghiem_ty_le"),
                       ("sklearn NearestCentroid", bl, "sk_nearest_centroid"),
                       ("sklearn LDA (bộ phân lớp)", bl, "sk_lda_phan_lop"),
                       ("NSC, Δ dò lồng", ln, "nsc_long"), ("LDA k dò lồng + tâm lớp", ln, "lda_long"),
                       ("PCA k dò lồng + tâm lớp", ln, "pca_long"),
                       ("LDA 8 chiều rồi co rút (Δ lồng)", ln, "lda_co_rut_long")):
        p = kd.get(k, {}).get("p_so_voi_nsc_delta0", "")
        hang.append({"phương pháp": ten,
                     "macro-F1": _pm(df[k + "__macro_f1"].mean(), df[k + "__macro_f1"].std(ddof=1)),
                     "độ chính xác": _pm(df[k + "__acc"].mean(), df[k + "__acc"].std(ddof=1)),
                     "F1 ERL": _pm(df[k + "__f1_ERL"].mean(), df[k + "__f1_ERL"].std(ddof=1), 2),
                     "p (so với NSC Δ=0)": f"{p:.3g}" if p != "" else "-"})
    _md(pd.DataFrame(hang), "bang_3_so_sanh.md", "Bảng 3. Baseline và ước lượng CV lồng (giữ ERL)")

    df = pd.read_csv(KQ / "mo_rong.csv")
    mr = json.loads((KQ / "mo_rong.json").read_text("utf-8"))
    pp = ["khong_can_thiep", "co_rut", "lay_mau_tang", "lay_mau_giam", "lay_mau_lang_gieng", "trong_so_lop"]
    tb = pd.DataFrame({"lớp": THU_TU_LOP})
    for p in pp:
        tb[p] = [_pm(df[f"{p}__f1_{c}"].mean(), df[f"{p}__f1_{c}"].std(ddof=1), 2) for c in THU_TU_LOP]
    tong = {"lớp": "**macro-F1**"}
    for p in pp:
        pv = mr[p]['p_so_voi_khong_can_thiep']
        tong[p] = f"**{mr[p]['macro_f1']}** (p={f'{pv:.2g}' if pv is not None else '-'})"
    tb = pd.concat([tb, pd.DataFrame([tong])], ignore_index=True)
    _md(tb, "bang_4_mo_rong.md", "Bảng 4. F1 từng lớp x phương pháp (hướng chiều sâu, giữ ERL)",
        f"Rò rỉ lấy mẫu trước khi chia: {mr['ro_ri_lay_mau_truoc_khi_chia']}")


def main():
    THU_MUC_HINH.mkdir(parents=True, exist_ok=True)
    kham_pha.main()
    hinh_delta()
    hinh_chieu()
    hinh_long_nhau()
    hinh_mo_rong()
    ban_do.main()
    cac_bang()
    print(f"Xong: hình trong {THU_MUC_HINH}, bảng trong {BANG}")


if __name__ == "__main__":
    main()
