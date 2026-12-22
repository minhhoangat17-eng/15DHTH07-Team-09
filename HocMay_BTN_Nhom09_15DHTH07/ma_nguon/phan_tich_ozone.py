# -*- coding: utf-8 -*-
"""
Bài tập nhóm Học máy - Nhóm 09 - Lớp 15DHTH07 - HK1 2026-2027
Đề tài N09: Dự báo ngày vượt ngưỡng ozone 8 giờ ở Houston (ozone-level-8hr)

Chạy:  python phan_tich_ozone.py
Kết quả (hình, bảng, json) ghi vào thư mục ket_qua/ cạnh file này.
"""
import json
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import fetch_openml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             confusion_matrix, davies_bouldin_score,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             silhouette_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, validation_curve)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

GOC = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(GOC, "ket_qua")
HINH = os.path.join(OUT, "hinh")
BANG = os.path.join(OUT, "bang")
for p in (OUT, HINH, BANG):
    os.makedirs(p, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "font.size": 10})
MAU = {0: "#4C72B0", 1: "#DD5144"}
TEN_LOP = {0: "Bình thường", 1: "Vượt ngưỡng"}
KQ = {}  # mọi con số để đưa vào báo cáo


def luu_hinh(ten):
    plt.tight_layout()
    plt.savefig(os.path.join(HINH, ten), bbox_inches="tight")
    plt.close()


def ms(a):
    """trả về (trung bình, độ lệch chuẩn) dạng float."""
    return float(np.mean(a)), float(np.std(a))


# =====================================================================
# A. THU THẬP VÀ TRỰC QUAN HOÁ
# =====================================================================
print("== A. Tải dữ liệu")
d = fetch_openml("ozone-level-8hr", version=1, as_frame=True, parser="auto")
X, y_raw = d.data.copy(), d.target
print(X.shape, y_raw.value_counts().to_dict())
KQ["kich_thuoc"] = list(X.shape)
KQ["kich_thuoc_de"] = [2534, 72]

# Bản OpenML đặt tên cột V1..V72. Theo mô tả UCI (eighthr.names), thứ tự cột là:
TEN_COT = ([f"WSR{h}" for h in range(24)] + ["WSR_PK", "WSR_AV"] +
           [f"T{h}" for h in range(24)] + ["T_PK", "T_AV"] +
           ["T85", "RH85", "U85", "V85", "HT85",
            "T70", "RH70", "U70", "V70", "HT70",
            "T50", "RH50", "U50", "V50", "HT50",
            "KI", "TT", "SLP", "SLP_", "Precp"])
assert len(TEN_COT) == X.shape[1]
X.columns = TEN_COT
# Kiểm tra nhanh việc gán tên: T_PK phải >= mọi T giờ, WSR_PK >= 0
assert (X["T_PK"] + 1e-9 >= X[[f"T{h}" for h in range(24)]].max(axis=1) - 0.05).mean() > 0.99

# Nhãn gốc: "1" = ngày bình thường, "2" = ngày vượt ngưỡng ozone 8h
y = (y_raw.astype(str) == "2").astype(int).values
KQ["so_lop"] = {"binh_thuong": int((y == 0).sum()), "vuot_nguong": int((y == 1).sum())}
KQ["ti_le_vuot"] = float(y.mean())
KQ["khuyet"] = int(X.isna().sum().sum())

# Bảng kiểm kê
kk = pd.DataFrame({
    "kieu": X.dtypes.astype(str),
    "so_gia_tri_khac": X.nunique(),
    "o_khuyet": X.isna().sum(),
})
kk = kk.join(X.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(2))
kk.index.name = "cot"
kk.to_csv(os.path.join(BANG, "bang_kiem_ke.csv"), encoding="utf-8-sig")

# Hình 1: tỉ lệ lớp (cột)
cnt = pd.Series(y).value_counts().sort_index()
plt.figure(figsize=(5, 3.6))
b = plt.bar([TEN_LOP[i] for i in cnt.index], cnt.values, color=[MAU[0], MAU[1]])
for r, v in zip(b, cnt.values):
    plt.text(r.get_x() + r.get_width() / 2, v + 20, f"{v} ({v / len(y):.1%})", ha="center")
plt.ylabel("Số ngày (ngày)")
plt.xlabel("Lớp")
plt.title("Phân bố hai lớp")
luu_hinh("h01_ti_le_lop.png")

# Chọn 2 đặc trưng phân biệt lớp tốt nhất: xếp theo AUC đơn biến (|AUC-0.5|),
# sau đó lấy cặp có hạng cao nhất mà tương quan |r| < 0.8 để không lặp thông tin.
auc1 = {c: roc_auc_score(y, X[c]) for c in X.columns}
xep = pd.Series({c: abs(v - 0.5) + 0.5 for c, v in auc1.items()}).sort_values(ascending=False)
mi = pd.Series(mutual_info_classif(X, y, random_state=SEED), index=X.columns)
corr = X.corr()
f1n = xep.index[0]
f2n = next(c for c in xep.index[1:] if abs(corr.loc[f1n, c]) < 0.8)
KQ["top_auc"] = [(c, round(float(xep[c]), 3)) for c in xep.index[:10]]
KQ["top_mi"] = [(c, round(float(v), 3)) for c, v in mi.sort_values(ascending=False)[:10].items()]
KQ["cap_dac_trung"] = [f1n, f2n, round(float(xep[f1n]), 3), round(float(xep[f2n]), 3),
                       round(float(corr.loc[f1n, f2n]), 3)]
pd.DataFrame({"AUC_don_bien": xep.round(3), "thong_tin_tuong_ho": mi.round(3)}) \
    .sort_values("AUC_don_bien", ascending=False) \
    .to_csv(os.path.join(BANG, "xep_hang_dac_trung.csv"), encoding="utf-8-sig")

# Hình 2: histogram nhiệt độ cao nhất theo lớp
plt.figure(figsize=(6, 3.8))
for k in (0, 1):
    plt.hist(X.loc[y == k, "T_PK"], bins=30, alpha=0.6, density=True,
             color=MAU[k], label=TEN_LOP[k])
plt.xlabel("Nhiệt độ cao nhất trong ngày T_PK (°C)")
plt.ylabel("Mật độ (1/°C)")
plt.legend()
plt.title("Phân bố T_PK theo lớp")
luu_hinh("h02_hist_tpk.png")

# Hình 3: boxplot tốc độ gió trung bình theo lớp
plt.figure(figsize=(5, 3.8))
plt.boxplot([X.loc[y == 0, "WSR_AV"], X.loc[y == 1, "WSR_AV"]],
            labels=[TEN_LOP[0], TEN_LOP[1]], patch_artist=True,
            boxprops=dict(facecolor="#dfe7f2"))
plt.ylabel("Tốc độ gió trung bình WSR_AV (m/s)")
plt.xlabel("Lớp")
plt.title("Tốc độ gió trung bình theo lớp")
luu_hinh("h03_box_wsr.png")

# Hình 4: đường nhiệt độ trung bình theo giờ trong ngày
gio = np.arange(24)
plt.figure(figsize=(6.5, 3.8))
for k in (0, 1):
    plt.plot(gio, X.loc[y == k, [f"T{h}" for h in gio]].mean(), marker="o", ms=3,
             color=MAU[k], label=f"{TEN_LOP[k]} - nhiệt độ")
plt.xlabel("Giờ trong ngày (giờ)")
plt.ylabel("Nhiệt độ trung bình (°C)")
plt.xticks(range(0, 24, 2))
plt.legend()
plt.title("Chu kỳ nhiệt độ ngày theo lớp")
luu_hinh("h04_line_nhiet_do_gio.png")

# Hình 5: violin độ ẩm tương đối 850 hPa
plt.figure(figsize=(5, 3.8))
vp = plt.violinplot([X.loc[y == 0, "RH85"], X.loc[y == 1, "RH85"]], showmedians=True)
for i, body in enumerate(vp["bodies"]):
    body.set_facecolor(MAU[i])
plt.xticks([1, 2], [TEN_LOP[0], TEN_LOP[1]])
plt.ylabel("Độ ẩm tương đối RH85 (tỉ lệ 0-1)")
plt.xlabel("Lớp")
plt.title("Độ ẩm ở mực 850 hPa theo lớp")
luu_hinh("h05_violin_rh85.png")

# Hình 6: cột ngang xếp hạng đặc trưng theo AUC đơn biến
top = xep.iloc[:15][::-1]
plt.figure(figsize=(6, 4.5))
plt.barh(top.index, top.values, color="#55A868")
plt.axvline(0.5, ls="--", c="gray")
plt.xlabel("AUC đơn biến (không đơn vị, 0,5 = ngẫu nhiên)")
plt.ylabel("Đặc trưng")
plt.xlim(0.45, max(top.values) + 0.03)
plt.title("15 đặc trưng tách lớp tốt nhất khi dùng riêng lẻ")
luu_hinh("h06_xep_hang_auc.png")

# Hình 7 : phân tán 2D hai đặc trưng tốt nhất
plt.figure(figsize=(6.2, 4.6))
for k in (0, 1):
    m = y == k
    plt.scatter(X.loc[m, f1n], X.loc[m, f2n], s=10 if k == 0 else 22,
                alpha=0.35 if k == 0 else 0.9, c=MAU[k], label=TEN_LOP[k],
                edgecolors="none" if k == 0 else "k", linewidths=0.3)
DON_VI = {"T": "°C", "WSR": "m/s", "RH": "tỉ lệ 0-1", "HT": "m", "U": "m/s", "V": "m/s",
          "KI": "°C", "TT": "°C", "SLP": "0,1 hPa", "Precp": "đơn vị gốc"}


def don_vi(c):
    for k in sorted(DON_VI, key=len, reverse=True):
        if c.startswith(k):
            return DON_VI[k]
    return ""


plt.xlabel(f"{f1n} ({don_vi(f1n)})")
plt.ylabel(f"{f2n} ({don_vi(f2n)})")
plt.legend()
plt.title(f"Phân tán {f1n} - {f2n} tô theo lớp")
luu_hinh("h07_scatter_2d.png")

# Hình 8: lượng mưa (thang log)
plt.figure(figsize=(6, 3.6))
bins = np.logspace(-2, np.log10(25), 25)
for k in (0, 1):
    v = X.loc[y == k, "Precp"]
    plt.hist(v[v > 0], bins=bins, alpha=0.6, color=MAU[k], density=True, label=TEN_LOP[k])
plt.xscale("log")
plt.xlabel("Lượng mưa Precp > 0 (đơn vị gốc của trạm, thang log)")
plt.ylabel("Mật độ")
plt.legend()
plt.title("Lượng mưa trong những ngày có mưa")
luu_hinh("h08_hist_mua.png")
KQ["ti_le_ngay_mua"] = {TEN_LOP[k]: float((X.loc[y == k, "Precp"] > 0).mean()) for k in (0, 1)}

# Thống kê so sánh hai lớp cho vài cột tiêu biểu (dùng trong nhận xét)
cot_tieu_bieu = ["T_PK", "T_AV", "WSR_AV", "WSR_PK", "RH85", "RH50", "T85", "KI", "TT", "SLP", "Precp", f1n, f2n]
KQ["so_sanh_lop"] = {c: [round(float(X.loc[y == 0, c].mean()), 2), round(float(X.loc[y == 1, c].mean()), 2)]
                     for c in dict.fromkeys(cot_tieu_bieu)}

# =====================================================================
# B. TIỀN XỬ LÝ, TƯƠNG QUAN, CHỌN THUẬT TOÁN
# =====================================================================
print("== B. Tiền xử lý")
# Ngoại lai: đếm theo |z| > 3 và theo IQR
z = (X - X.mean()) / X.std()
ngoai_lai_z = (z.abs() > 3)
q1, q3 = X.quantile(0.25), X.quantile(0.75)
iqr = q3 - q1
ngoai_lai_iqr = (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)
KQ["ngoai_lai"] = {
    "o_z3": int(ngoai_lai_z.values.sum()),
    "ban_ghi_z3": int(ngoai_lai_z.any(axis=1).sum()),
    "ban_ghi_z3_vuot": int(ngoai_lai_z.any(axis=1)[y == 1].sum()),
    "ban_ghi_iqr": int(ngoai_lai_iqr.any(axis=1).sum()),
    "cot_nhieu_nhat": ngoai_lai_z.sum().sort_values(ascending=False).head(5).astype(int).to_dict(),
}
# Quyết định: GIỮ ngoại lai (đó là ngày thời tiết cực đoan có thật, và chiếm tỉ lệ đáng kể
# ở lớp hiếm). Thay vào đó mô hình nhạy với thang đo dùng StandardScaler trong pipeline.
# Lượng mưa lệch rất mạnh -> thử log1p, được ghi vào báo cáo.
X_xl = X.copy()
X_xl["Precp"] = np.log1p(X_xl["Precp"])

# Ma trận tương quan
corr = X_xl.corr()
plt.figure(figsize=(8, 7))
plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
plt.colorbar(label="Hệ số tương quan Pearson r")
tick = list(range(0, 72, 6))
plt.xticks(tick, [X.columns[i] for i in tick], rotation=90, fontsize=8)
plt.yticks(tick, [X.columns[i] for i in tick], fontsize=8)
plt.xlabel("Đặc trưng")
plt.ylabel("Đặc trưng")
plt.title("Ma trận tương quan 72 đặc trưng")
luu_hinh("h09_tuong_quan.png")

cap = []
cols = corr.columns
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        if abs(corr.iat[i, j]) > 0.9:
            cap.append((cols[i], cols[j], round(float(corr.iat[i, j]), 3)))
pd.DataFrame(cap, columns=["cot_1", "cot_2", "r"]).sort_values("r", ascending=False) \
    .to_csv(os.path.join(BANG, "cap_tuong_quan_tren_0_9.csv"), index=False, encoding="utf-8-sig")
nhom_cap = {"T-T": 0, "WSR-WSR": 0, "khac": 0}
for a, b_, r in cap:
    if a.startswith("T") and b_.startswith("T") and not a.startswith("TT") and not b_.startswith("TT"):
        nhom_cap["T-T"] += 1
    elif a.startswith("WSR") and b_.startswith("WSR"):
        nhom_cap["WSR-WSR"] += 1
    else:
        nhom_cap["khac"] += 1
KQ["tuong_quan_09"] = {"so_cap": len(cap), "nhom": nhom_cap,
                        "cap_khac": [c for c in cap if not ((c[0][0] == "T" and c[1][0] == "T") or
                                                            (c[0].startswith("WSR") and c[1].startswith("WSR")))][:15],
                        "vi_du": sorted(cap, key=lambda t: -abs(t[2]))[:8]}

# ---------------- Phân lớp: kiểm định chéo phân tầng 5 phần ----------------
print("== B. Phân lớp")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
mo_hinh = {
    "Dummy (đoán toàn lớp đa số)": DummyClassifier(strategy="most_frequent"),
    "Hồi quy logistic (tuyến tính)": make_pipeline(
        StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000, random_state=SEED)),
    "k láng giềng gần (k=15)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
    "Naive Bayes Gauss (xác suất)": make_pipeline(StandardScaler(), GaussianNB()),
    "Cây quyết định (depth=4)": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=SEED),
    "Rừng ngẫu nhiên (300 cây)": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
}
scoring = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy",
           "precision": "precision", "recall": "recall", "f1": "f1",
           "roc_auc": "roc_auc", "pr_auc": "average_precision"}
bang_pl = []
cv_raw = {}
for ten, mh in mo_hinh.items():
    r = cross_validate(mh, X_xl, y, cv=cv, scoring=scoring, return_train_score=False, n_jobs=1)
    hang = {"mo_hinh": ten}
    for k in scoring:
        mu, sd = ms(r["test_" + k])
        hang[k] = mu
        hang[k + "_sd"] = sd
    hang["fit_time"], hang["fit_time_sd"] = ms(r["fit_time"])
    bang_pl.append(hang)
    cv_raw[ten] = {k: r["test_" + k].tolist() for k in scoring}
    print(f"  {ten:35s} acc={hang['accuracy']:.3f}±{hang['accuracy_sd']:.3f} "
          f"F1={hang['f1']:.3f}±{hang['f1_sd']:.3f} PR-AUC={hang['pr_auc']:.3f} t={hang['fit_time']:.3f}s")
bang_pl = pd.DataFrame(bang_pl)
bang_pl.round(4).to_csv(os.path.join(BANG, "phan_lop_cv5.csv"), index=False, encoding="utf-8-sig")
KQ["phan_lop"] = bang_pl.round(4).to_dict(orient="records")

# Hình 10: so sánh PR-AUC, F1, độ chính xác (mean ± std)
ten_ngan = ["Dummy", "Logistic", "kNN", "NaiveBayes", "Cây QĐ", "RừngNN"]
xx = np.arange(len(bang_pl))
w = 0.27
plt.figure(figsize=(8, 4))
for i, (k, lab) in enumerate([("accuracy", "Độ chính xác"), ("f1", "F1 lớp vượt ngưỡng"), ("pr_auc", "PR-AUC")]):
    plt.bar(xx + (i - 1) * w, bang_pl[k], w, yerr=bang_pl[k + "_sd"], capsize=3, label=lab)
plt.xticks(xx, ten_ngan)
plt.ylabel("Điểm trung bình 5 phần (0-1)")
plt.xlabel("Mô hình")
plt.ylim(0, 1.05)
plt.legend(loc="upper center", ncol=3, fontsize=8)
plt.title("So sánh mô hình phân lớp (thanh lỗi = độ lệch chuẩn)")
luu_hinh("h10_so_sanh_phan_lop.png")

# Hình 11: đường cong kiểm chứng cho max_depth của cây quyết định
depths = np.arange(1, 21)
tr, va = validation_curve(
    DecisionTreeClassifier(class_weight="balanced", random_state=SEED), X_xl, y,
    param_name="max_depth", param_range=depths, cv=cv, scoring="roc_auc", n_jobs=-1)
plt.figure(figsize=(6.5, 4))
plt.plot(depths, tr.mean(1), "o-", label="Huấn luyện")
plt.fill_between(depths, tr.mean(1) - tr.std(1), tr.mean(1) + tr.std(1), alpha=0.2)
plt.plot(depths, va.mean(1), "s-", label="Kiểm chứng")
plt.fill_between(depths, va.mean(1) - va.std(1), va.mean(1) + va.std(1), alpha=0.2)
best_d = int(depths[va.mean(1).argmax()])
plt.axvline(best_d, ls="--", c="gray")
plt.axvspan(0.5, max(best_d - 0.5, 1), color="#f5d76e", alpha=0.15)
plt.axvspan(best_d + 0.5, 20.5, color="#e8a0a0", alpha=0.15)
plt.text(1, 0.62, "dưới khớp", fontsize=8)
plt.text(best_d + 3, 0.62, "quá khớp", fontsize=8)
plt.xlabel("Độ sâu tối đa của cây max_depth (mức)")
plt.ylabel("ROC-AUC (0-1)")
plt.xticks(depths)
plt.ylim(0.6, 1.02)
plt.legend()
plt.title("Đường cong kiểm chứng: cây quyết định")
luu_hinh("h11_validation_curve.png")
KQ["vc"] = {"best_depth": best_d, "best_val": float(va.mean(1).max()),
            "best_val_sd": float(va.std(1)[va.mean(1).argmax()]),
            "train": tr.mean(1).round(3).tolist(), "val": va.mean(1).round(3).tolist(),
            "val_sd": va.std(1).round(3).tolist()}

# Đường cong kiểm chứng phụ: C của logistic
Cs = np.logspace(-4, 2, 13)
tr2, va2 = validation_curve(
    make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)),
    X_xl, y, param_name="logisticregression__C", param_range=Cs, cv=cv, scoring="average_precision", n_jobs=-1)
plt.figure(figsize=(6.5, 4))
plt.semilogx(Cs, tr2.mean(1), "o-", label="Huấn luyện")
plt.fill_between(Cs, tr2.mean(1) - tr2.std(1), tr2.mean(1) + tr2.std(1), alpha=0.2)
plt.semilogx(Cs, va2.mean(1), "s-", label="Kiểm chứng")
plt.fill_between(Cs, va2.mean(1) - va2.std(1), va2.mean(1) + va2.std(1), alpha=0.2)
plt.xlabel("Hệ số C của hồi quy logistic (C nhỏ = điều chuẩn mạnh, thang log)")
plt.ylabel("PR-AUC (0-1)")
plt.legend()
plt.title("Đường cong kiểm chứng: hệ số điều chuẩn logistic")
luu_hinh("h12_validation_curve_C.png")
KQ["vc_C"] = {"C": Cs.tolist(), "train": tr2.mean(1).round(3).tolist(), "val": va2.mean(1).round(3).tolist(),
              "best_C": float(Cs[va2.mean(1).argmax()])}

# ---------------- Câu hỏi nghiên cứu riêng: độ đo và ngưỡng ----------------
print("== B. Câu hỏi riêng: chọn ngưỡng")
# Xác suất ngoài phần (out-of-fold) của 2 mô hình tốt nhất
oof = {}
for ten in ["Hồi quy logistic (tuyến tính)", "Rừng ngẫu nhiên (300 cây)"]:
    oof[ten] = cross_val_predict(mo_hinh[ten], X_xl, y, cv=cv, method="predict_proba")[:, 1]

# Chọn mô hình có PR-AUC trung bình cao hơn
mh_tot = max(oof, key=lambda t: bang_pl.set_index("mo_hinh").loc[t, "pr_auc"])
p = oof[mh_tot]
pr, rc, th = precision_recall_curve(y, p)

plt.figure(figsize=(6, 4.2))
for ten, pp in oof.items():
    a, bb, _ = precision_recall_curve(y, pp)
    plt.plot(bb, a, label=f"{ten.split(' (')[0]} (AP={average_precision_score(y, pp):.3f})")
plt.axhline(y.mean(), ls="--", c="gray", label=f"Ngẫu nhiên (={y.mean():.3f})")
plt.xlabel("Recall - tỉ lệ ngày vượt ngưỡng bắt được (0-1)")
plt.ylabel("Precision - tỉ lệ cảnh báo đúng (0-1)")
plt.legend(fontsize=8)
plt.title("Đường cong Precision-Recall (dự đoán ngoài phần)")
luu_hinh("h13_pr_curve.png")

# Precision, recall, F1 theo ngưỡng
ths = np.linspace(0.02, 0.95, 94)
dong = []
for t in ths:
    pred = (p >= t).astype(int)
    dong.append([t, precision_score(y, pred, zero_division=0), recall_score(y, pred),
                 f1_score(y, pred), (pred == 1).mean()])
dong = np.array(dong)
plt.figure(figsize=(6.5, 4))
plt.plot(dong[:, 0], dong[:, 1], label="Precision")
plt.plot(dong[:, 0], dong[:, 2], label="Recall")
plt.plot(dong[:, 0], dong[:, 3], label="F1")
plt.plot(dong[:, 0], dong[:, 4], ":", label="Tỉ lệ ngày bị cảnh báo")
plt.xlabel("Ngưỡng xác suất để báo 'vượt ngưỡng' (0-1)")
plt.ylabel("Giá trị độ đo (0-1)")
plt.legend(fontsize=8)
plt.title(f"Ảnh hưởng của ngưỡng - {mh_tot.split(' (')[0]}")
luu_hinh("h14_nguong.png")


def danh_gia_nguong(t, ten):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    # độ lệch chuẩn qua 5 phần với cùng ngưỡng
    f1s, rcs, pcs = [], [], []
    for _, te in cv.split(X_xl, y):
        f1s.append(f1_score(y[te], pred[te]))
        rcs.append(recall_score(y[te], pred[te]))
        pcs.append(precision_score(y[te], pred[te], zero_division=0))
    return {"ten": ten, "nguong": round(float(t), 3), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
            "precision": ms(pcs), "recall": ms(rcs), "f1": ms(f1s),
            "accuracy": float((tp + tn) / len(y)), "so_canh_bao": int(tp + fp)}


f1_all = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
t_f1 = float(th[f1_all.argmax()])
idx_r80 = np.where(rc[:-1] >= 0.80)[0]
t_r80 = float(th[idx_r80[-1]])  # ngưỡng lớn nhất còn giữ recall >= 0.8
# Chi phí: bỏ sót 1 ngày ô nhiễm (FN) đắt gấp 5 lần 1 cảnh báo nhầm (FP) - giả định của nhóm
CHI_PHI_FN, CHI_PHI_FP = 5, 1
cost = [(CHI_PHI_FN * ((p < t) & (y == 1)).sum() + CHI_PHI_FP * ((p >= t) & (y == 0)).sum(), t) for t in ths]
t_cost = float(min(cost)[1])
KQ["nguong"] = {
    "mo_hinh": mh_tot,
    "ap": float(average_precision_score(y, p)),
    "auc": float(roc_auc_score(y, p)),
    "ap_cac_mo_hinh": {k: float(average_precision_score(y, v)) for k, v in oof.items()},
    "bang": [danh_gia_nguong(0.5, "Mặc định 0,5"),
             danh_gia_nguong(t_f1, "Tối đa F1"),
             danh_gia_nguong(t_r80, "Recall ≥ 0,80"),
             danh_gia_nguong(t_cost, "Tối thiểu chi phí (FN=5·FP)")],
    "chi_phi": [CHI_PHI_FN, CHI_PHI_FP],
}
for h in KQ["nguong"]["bang"]:
    print("  ", h["ten"], h["nguong"], "TP", h["TP"], "FP", h["FP"], "FN", h["FN"], "F1 %.3f" % h["f1"][0])

# Hình 15: ma trận nhầm lẫn tại ngưỡng mặc định và ngưỡng tối đa F1
fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
for ax, h in zip(axs, [KQ["nguong"]["bang"][0], KQ["nguong"]["bang"][1]]):
    m = np.array([[h["TN"], h["FP"]], [h["FN"], h["TP"]]])
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, m[i, j], ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Dự đoán: BT", "Dự đoán: VN"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Thật: BT", "Thật: VN"])
    ax.set_xlabel("Nhãn dự đoán (số ngày)"); ax.set_ylabel("Nhãn thật (số ngày)")
    ax.set_title(f"{h['ten']} (t={h['nguong']:.2f})")
luu_hinh("h15_ma_tran_nham_lan.png")

# Độ quan trọng đặc trưng của rừng ngẫu nhiên (để bàn luận)
rf = mo_hinh["Rừng ngẫu nhiên (300 cây)"].fit(X_xl, y)
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
KQ["rf_imp"] = [(c, round(float(v), 4)) for c, v in imp.head(10).items()]

# ---------------- Gom cụm ----------------
print("== B. Gom cụm")
Xs = StandardScaler().fit_transform(X_xl)
ks = list(range(2, 9))
gc = {"KMeans": {"sil": [], "db": [], "inertia": []}, "Ward": {"sil": [], "db": []}}
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
    gc["KMeans"]["sil"].append(float(silhouette_score(Xs, km.labels_)))
    gc["KMeans"]["db"].append(float(davies_bouldin_score(Xs, km.labels_)))
    gc["KMeans"]["inertia"].append(float(km.inertia_))
    wd = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Xs)
    gc["Ward"]["sil"].append(float(silhouette_score(Xs, wd.labels_)))
    gc["Ward"]["db"].append(float(davies_bouldin_score(Xs, wd.labels_)))

fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
axs[0].plot(ks, gc["KMeans"]["inertia"], "o-")
axs[0].set_xlabel("Số cụm k"); axs[0].set_ylabel("Tổng bình phương trong cụm (đơn vị chuẩn hoá²)")
axs[0].set_title("Phương pháp khuỷu tay (k-means)")
for ten in ("KMeans", "Ward"):
    axs[1].plot(ks, gc[ten]["sil"], "o-", label=ten)
    axs[2].plot(ks, gc[ten]["db"], "o-", label=ten)
axs[1].set_xlabel("Số cụm k"); axs[1].set_ylabel("Hệ số bóng (-1 đến 1, cao tốt)"); axs[1].legend()
axs[1].set_title("Hệ số bóng")
axs[2].set_xlabel("Số cụm k"); axs[2].set_ylabel("Davies-Bouldin (≥0, thấp tốt)"); axs[2].legend()
axs[2].set_title("Chỉ số Davies-Bouldin")
luu_hinh("h16_chon_so_cum.png")
KQ["gom_cum_k"] = {"k": ks, **{f"{a}_{b}": gc[a][b] for a in gc for b in gc[a]}}

# Kiểm định chéo 5 phần cho gom cụm: trên mỗi phần huấn luyện (80%) chạy gom cụm,
# đo hệ số bóng, DB, ARI với nhãn thật và độ "tinh khiết" của cụm hiếm nhất.
from sklearn.preprocessing import StandardScaler as _SS


def danh_gia_cum(ten, tao, k_list=(2, 3)):
    kq = []
    for k in k_list:
        sil, db, ari, tg, ti_le_max, recall_max = [], [], [], [], [], []
        for tr_idx, _ in cv.split(X_xl, y):
            Xt = _SS().fit_transform(X_xl.iloc[tr_idx])
            yt = y[tr_idx]
            t0 = time.perf_counter()
            lab = tao(k).fit_predict(Xt)
            tg.append(time.perf_counter() - t0)
            sil.append(silhouette_score(Xt, lab))
            db.append(davies_bouldin_score(Xt, lab))
            ari.append(adjusted_rand_score(yt, lab))
            # cụm có tỉ lệ ngày vượt ngưỡng cao nhất
            rates = pd.Series(yt).groupby(lab).mean()
            c = rates.idxmax()
            ti_le_max.append(rates.max())
            recall_max.append(((lab == c) & (yt == 1)).sum() / yt.sum())
        kq.append({"thuat_toan": ten, "k": k, "sil": ms(sil), "db": ms(db), "ari": ms(ari),
                   "ti_le_vuot_cum_max": ms(ti_le_max), "recall_cum_max": ms(recall_max), "thoi_gian": ms(tg)})
    return kq


bang_gc = (danh_gia_cum("k-means", lambda k: KMeans(n_clusters=k, n_init=10, random_state=SEED)) +
           danh_gia_cum("Phân cấp Ward", lambda k: AgglomerativeClustering(n_clusters=k, linkage="ward")))
KQ["gom_cum_cv"] = bang_gc
for r in bang_gc:
    print(f"  {r['thuat_toan']:14s} k={r['k']} sil={r['sil'][0]:.3f}±{r['sil'][1]:.3f} "
          f"ARI={r['ari'][0]:.3f} tỉ lệ VN cụm max={r['ti_le_vuot_cum_max'][0]:.3f} t={r['thoi_gian'][0]:.2f}s")

# Gom cụm trên toàn bộ dữ liệu với k=2 và k=4 để xem thành phần các cụm
thanh_phan = {}
for ten, tao in [("k-means", lambda k: KMeans(n_clusters=k, n_init=10, random_state=SEED)),
                 ("Phân cấp Ward", lambda k: AgglomerativeClustering(n_clusters=k, linkage="ward"))]:
    for k in (2, 4):
        lab = tao(k).fit_predict(Xs)
        tb = pd.crosstab(lab, y)
        thanh_phan[f"{ten} k={k}"] = [{"cum": int(i), "BT": int(tb.loc[i, 0]), "VN": int(tb.loc[i, 1]) if 1 in tb.columns else 0,
                                       "T_PK_tb": round(float(X.loc[lab == i, "T_PK"].mean()), 1)}
                                      for i in tb.index]
KQ["thanh_phan_cum"] = thanh_phan

# Hình 17: tỉ lệ ngày vượt ngưỡng trong từng cụm (k-means k=4)
lab4 = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit_predict(Xs)
tl = pd.Series(y).groupby(lab4).mean()
sz = pd.Series(lab4).value_counts().sort_index()
plt.figure(figsize=(6, 3.8))
plt.bar([f"Cụm {i}\n(n={sz[i]})" for i in tl.index], tl.values * 100, color="#8172B2")
plt.axhline(y.mean() * 100, ls="--", c="r", label=f"Tỉ lệ chung {y.mean():.1%}")
plt.ylabel("Tỉ lệ ngày vượt ngưỡng trong cụm (%)")
plt.xlabel("Cụm k-means (k=4)")
plt.legend()
plt.title("Ngày vượt ngưỡng phân bố vào các cụm")
luu_hinh("h17_ti_le_trong_cum.png")

# Hình 18: cụm k-means k=2 trên mặt phẳng 2 đặc trưng đã chọn, đánh dấu ngày vượt ngưỡng
lab2 = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit_predict(Xs)
plt.figure(figsize=(6.2, 4.6))
for c, mau in zip((0, 1), ("#64B5CD", "#CCB974")):
    m = lab2 == c
    plt.scatter(X.loc[m, f1n], X.loc[m, f2n], s=8, alpha=0.4, c=mau, label=f"Cụm {c}")
m = y == 1
plt.scatter(X.loc[m, f1n], X.loc[m, f2n], s=18, facecolors="none", edgecolors="r", label="Ngày vượt ngưỡng thật")
plt.xlabel(f"{f1n} ({don_vi(f1n)})"); plt.ylabel(f"{f2n} ({don_vi(f2n)})")
plt.legend(fontsize=8)
plt.title("Cụm k-means (k=2) so với nhãn thật")
luu_hinh("h18_cum_tren_2d.png")

with open(os.path.join(OUT, "ket_qua.json"), "w", encoding="utf-8") as f:
    json.dump(KQ, f, ensure_ascii=False, indent=1, default=float)
print("Xong. Kết quả trong", OUT)
