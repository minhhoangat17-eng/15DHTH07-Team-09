"""B2. Khám phá dữ liệu: 7 biểu đồ khác loại, lưu vào results/hinh/.

Mỗi hình có nhãn hai trục kèm đơn vị và một câu nhận xét in ra màn hình (dùng cho báo cáo).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from data.nap import THU_TU_LOP, nap_du_lieu  # noqa: E402
from data.tien_xu_ly import ChuanHoa  # noqa: E402
from experiments.cau_hinh import THU_MUC_HINH  # noqa: E402
from models.lda import LDAFisher  # noqa: E402
from models.pca import PCA_SVD  # noqa: E402

MAU = plt.get_cmap("tab10")
DANH_DAU = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]


def _luu(fig, ten, nhan_xet):
    THU_MUC_HINH.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(THU_MUC_HINH / ten, dpi=130)
    plt.close(fig)
    print(f"[kham_pha] {ten}: {nhan_xet}")


def main():
    X, y, ten = nap_du_lieu()
    lop = THU_TU_LOP
    dem = np.array([np.sum(y == c) for c in lop])

    # 1. Số mẫu theo lớp, trục tung lô-ga-rít
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(lop, dem, color=[MAU(i) for i in range(10)], edgecolor="black")
    ax.set_yscale("log")
    for i, n in enumerate(dem):
        ax.text(i, n * 1.08, str(n), ha="center", fontsize=9)
    ax.set_xlabel("Vị trí cư trú của protein (lớp)")
    ax.set_ylabel("Số mẫu (protein), thang log")
    ax.set_title("Phân bố 10 lớp của bộ Yeast: lớp lớn nhất gấp 92,6 lần lớp nhỏ nhất")
    _luu(fig, "01_so_mau_theo_lop.png",
         "6 lớp nhỏ (ME2..ERL) cộng lại chỉ 185 mẫu = 12,5%; đoán toàn CYT đã đạt 31,2% độ chính xác.")

    # 2. Hộp của 8 đặc trưng theo lớp
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharey=False)
    for j, ax in enumerate(axes.ravel()):
        ax.boxplot([X[y == c, j] for c in lop], labels=lop, showfliers=False)
        ax.set_title(ten[j])
        ax.set_ylabel("Điểm (không thứ nguyên, 0-1)")
        ax.tick_params(axis="x", labelrotation=90, labelsize=8)
    fig.suptitle("Phân bố 8 đặc trưng theo lớp (đã bỏ điểm ngoại lai để dễ nhìn)")
    _luu(fig, "02_hop_dac_trung_theo_lop.png",
         "alm tách rõ nhóm màng ME1-ME3 (thấp) khỏi phần còn lại; mit cao ở MIT; gvh/mcg cao ở "
         "ME1, EXC - đúng vai trò chuỗi tín hiệu.")

    # 3. Tương quan 8 x 8
    R = np.corrcoef(X.T)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(8)); ax.set_xticklabels(ten); ax.set_yticks(range(8)); ax.set_yticklabels(ten)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(R[i, j]) > 0.5 else "black")
    fig.colorbar(im, label="Hệ số tương quan Pearson (không đơn vị)")
    ax.set_title("Tương quan giữa 8 đặc trưng")
    _luu(fig, "03_tuong_quan.png",
         f"Cặp mạnh nhất mcg-gvh = {R[0, 1]:.2f}; còn lại |r| < 0,3 nên gần như không có cộng tuyến "
         "(số điều kiện 2,1) - PCA không có gì nhiều để gỡ.")

    # 4. Hai cột cờ erl, pox
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, cot in zip(axes, ("erl", "pox")):
        j = ten.index(cot)
        gia_tri = np.unique(X[:, j])
        day = np.zeros(len(lop))
        for g_i, g in enumerate(gia_tri[:6]):
            h = np.array([np.sum((y == c) & (X[:, j] == g)) for c in lop])
            ax.bar(lop, h, bottom=day, label=f"{cot} = {g:.2f}", color=MAU(g_i), edgecolor="black")
            day += h
        con_lai = np.array([np.sum((y == c) & ~np.isin(X[:, j], gia_tri[:6])) for c in lop])
        if con_lai.sum():
            ax.bar(lop, con_lai, bottom=day, label="giá trị khác", color="lightgray")
        ax.set_yscale("log"); ax.set_ylim(0.8, 600)
        ax.set_xlabel("Lớp"); ax.set_ylabel("Số mẫu, thang log")
        ax.set_title(f"Cột {cot}: {len(gia_tri)} giá trị khác nhau")
        ax.legend(fontsize=8)
    co_erl = X[:, ten.index("erl")] == 1.0
    co_pox = X[:, ten.index("pox")] > 0
    _luu(fig, "04_hai_cot_co_erl_pox.png",
         f"erl = 1,0 ở {co_erl.sum()} mẫu, trong đó có ĐỦ {np.sum(co_erl & (y == 'ERL'))}/5 mẫu ERL "
         f"(HDEL) và {np.sum(co_erl & (y != 'ERL'))} mẫu lớp khác; pox > 0 ở {co_pox.sum()} mẫu, "
         f"{np.sum(co_pox & (y == 'POX'))} là POX ({np.sum(co_pox & (y == 'POX')) / 20:.0%} số POX). "
         "Cờ là tín hiệu mạnh nhưng không tuyệt đối.")

    Z = ChuanHoa(ten).fit_transform(X)

    # 5. LDA 2 chiều đầu (khám phá, khớp trên toàn bộ - chỉ để nhìn)
    lda = LDAFisher(2).fit(Z, y)
    P = lda.transform(Z)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for i, c in enumerate(lop):
        ax.scatter(P[y == c, 0], P[y == c, 1], s=14 if c not in ("ERL", "POX", "VAC") else 46,
                   marker=DANH_DAU[i], color=MAU(i), label=f"{c} ({dem[i]})", alpha=0.75,
                   edgecolors="black" if c in ("ERL", "POX", "VAC") else "none")
    ax.set_xlabel(f"Trục LDA 1 ({lda.ty_le_phan_biet_[0]:.0%} tỉ lệ phân biệt), đơn vị chuẩn hoá")
    ax.set_ylabel(f"Trục LDA 2 ({lda.ty_le_phan_biet_[1]:.0%}), đơn vị chuẩn hoá")
    ax.set_title("Chiếu LDA xuống 2 chiều đầu, tô theo lớp")
    ax.legend(fontsize=8, ncol=2)
    _luu(fig, "05_lda_2d.png",
         "Trục 1 do erl chi phối nên 5 mẫu ERL bay hẳn ra ngoài; các lớp lớn CYT/NUC chồng lên nhau "
         "dày đặc ở giữa - phần khó của bài toán là CYT vs NUC, không phải lớp hiếm.")

    # 6. Phương sai tích luỹ của PCA
    pca = PCA_SVD().fit(Z)
    tl = np.cumsum(pca.ty_le_phuong_sai_)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(range(1, 9), pca.ty_le_phuong_sai_ * 100, color="steelblue", label="Từng thành phần")
    ax.plot(range(1, 9), tl * 100, "o-", color="darkred", label="Tích luỹ")
    for muc in (80, 95):
        ax.axhline(muc, ls="--", color="gray", lw=1)
    ax.set_xlabel("Số thành phần chính k"); ax.set_ylabel("Phương sai giải thích (%)")
    ax.set_title("PCA trên 8 cột đã chuẩn hoá")
    ax.legend()
    _luu(fig, "06_pca_phuong_sai.png",
         f"Cần {int(np.searchsorted(tl, .8) + 1)} thành phần cho 80% và "
         f"{int(np.searchsorted(tl, .95) + 1)} cho 95%: phương sai trải gần đều trên cả 8 chiều.")

    # 7. PCA 2 chiều đầu
    Q = pca.transform(Z)[:, :2]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for i, c in enumerate(lop):
        ax.scatter(Q[y == c, 0], Q[y == c, 1], s=14 if c not in ("ERL", "POX", "VAC") else 46,
                   marker=DANH_DAU[i], color=MAU(i), label=c, alpha=0.75,
                   edgecolors="black" if c in ("ERL", "POX", "VAC") else "none")
    ax.set_xlabel(f"PC1 ({pca.ty_le_phuong_sai_[0]:.0%} phương sai), đơn vị chuẩn hoá")
    ax.set_ylabel(f"PC2 ({pca.ty_le_phuong_sai_[1]:.0%} phương sai), đơn vị chuẩn hoá")
    ax.set_title("Chiếu PCA xuống 2 chiều đầu (không nhìn nhãn)")
    ax.legend(fontsize=8, ncol=2)
    _luu(fig, "07_pca_2d.png",
         "Không nhìn nhãn nên PCA trộn các lớp; so với hình 05, LDA tách lớp rõ hơn hẳn ở cùng 2 chiều.")


if __name__ == "__main__":
    main()
