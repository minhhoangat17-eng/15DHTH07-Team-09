"""B7. Bản đồ nhiệt 10 lớp x 8 đặc trưng còn sống + phần gom cụm. Đọc từ results/."""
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

from experiments.cau_hinh import THU_MUC_HINH, THU_MUC_KET_QUA as KQ  # noqa: E402


def _ve_ban_do(ax, M, lop, dt, tieu_de, gioi_han):
    im = ax.imshow(M, cmap="RdBu_r", vmin=-gioi_han, vmax=gioi_han, aspect="auto")
    ax.set_xticks(range(len(dt))); ax.set_xticklabels(dt)
    ax.set_yticks(range(len(lop))); ax.set_yticklabels(lop)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, "·" if v == 0 else f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > gioi_han * 0.6 else "black")
    ax.set_xlabel("Đặc trưng (cột của yeast.data)")
    ax.set_ylabel("Lớp (xếp theo cỡ giảm dần)")
    ax.set_title(tieu_de)
    return im


def main():
    THU_MUC_HINH.mkdir(parents=True, exist_ok=True)
    b = np.load(KQ / "ban_do.npz", allow_pickle=True)
    lop, dt = list(b["lop"]), list(b["dac_trung"])
    gh = float(np.percentile(np.abs(b["d"]), 95))
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))
    _ve_ban_do(axes[0], b["d"], lop, dt, "Δ = 0: độ lệch chuẩn hoá d_ik (80 ô sống)", gh)
    _ve_ban_do(axes[1], b["d_co_tot"], lop, dt,
               f"Δ tốt nhất theo macro-F1 = {float(b['delta_tot']):.1f} "
               f"({np.count_nonzero(b['d_co_tot'])} ô sống)", gh)
    im = _ve_ban_do(axes[2], b["d_co_gon"], lop, dt,
                    f"Δ thực dụng (giảm ≤ 0,01) = {float(b['delta_gon']):.1f} "
                    f"({np.count_nonzero(b['d_co_gon'])} ô sống)", gh)
    fig.colorbar(im, ax=axes, label="d'_ik (số độ lệch chuẩn đã co, không đơn vị)", shrink=0.8)
    fig.savefig(THU_MUC_HINH / "20_ban_do_dac_trung_song.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("[ban_do] 20_ban_do_dac_trung_song.png")

    # Δ làm từng lớp mất hết đặc trưng
    t = pd.read_csv(KQ / "delta_tat_lop.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(t.lop, t.delta_mat_het_dac_trung, color="slategray", edgecolor="black")
    for i, (v, n) in enumerate(zip(t.delta_mat_het_dac_trung, t.n_k)):
        ax.text(i, v + 0.2, f"{v:.1f}\n(n={n})", ha="center", fontsize=8)
    ax.set_xlabel("Lớp"); ax.set_ylabel("Δ làm lớp mất hết đặc trưng (không đơn vị)")
    ax.set_title("Lớp nào bị tắt trước khi tăng Δ? (= max_i |d_ik|)")
    fig.tight_layout(); fig.savefig(THU_MUC_HINH / "21_delta_tat_tung_lop.png", dpi=130); plt.close(fig)
    print("[ban_do] 21_delta_tat_tung_lop.png")

    # Bảng chéo cụm x lớp
    g = np.load(KQ / "gom_cum_bang_cheo.npz", allow_pickle=True)
    B, lop_g = g["bang"], list(g["lop"])
    Bn = B / B.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    im = ax.imshow(Bn, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    for i in range(B.shape[0]):
        for j in range(B.shape[1]):
            if B[i, j]:
                ax.text(j, i, str(B[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if Bn[i, j] > 0.6 else "black")
    ax.set_xticks(range(B.shape[1])); ax.set_xlabel("Cụm k-means (k = 10, không dùng nhãn)")
    ax.set_yticks(range(len(lop_g))); ax.set_yticklabels(lop_g); ax.set_ylabel("Lớp thật")
    fig.colorbar(im, label="Tỉ lệ mẫu của lớp rơi vào cụm (0-1)")
    df = pd.read_csv(KQ / "gom_cum.csv")
    d = df[df.khong_gian == "goc_8_chieu"]
    ax.set_title(f"Bảng chéo lớp x cụm, ARI = {d.ari.mean():.3f} ± {d.ari.std(ddof=1):.3f}")
    fig.tight_layout(); fig.savefig(THU_MUC_HINH / "22_gom_cum_bang_cheo.png", dpi=130); plt.close(fig)
    print("[ban_do] 22_gom_cum_bang_cheo.png")


if __name__ == "__main__":
    main()
