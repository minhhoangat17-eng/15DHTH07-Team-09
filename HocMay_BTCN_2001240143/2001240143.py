# -*- coding: utf-8 -*-

import os
import time
import random
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (train_test_split, StratifiedKFold, KFold,
                                     cross_validate, validation_curve)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, f1_score, balanced_accuracy_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 0. Hat giong ngau nhien (dat o dau file de chay lai ra cung ket qua)
# ------------------------------------------------------------------
SEED = 143                      # 4 chu so cuoi MSSV 2001240143
random.seed(SEED)
np.random.seed(SEED)

MSSV = "2001240143"
CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"BTCN_{MSSV}.csv")
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

TARGET_REG = "end"
TARGET_CLF = "nhan"

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "font.size": 10})


def title(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close()


# ==================================================================
# PHAN A. CHUAN BI DU LIEU VA KHAM PHA
# ==================================================================
title("A1. Doc du lieu")
raw = pd.read_csv(CSV)
print(f"So hang: {raw.shape[0]}, so cot: {raw.shape[1]}")
print("Kieu tung cot:")
print(raw.dtypes.to_string())

title("A2. Bang kiem ke chat luong (du lieu goc)")
inv = pd.DataFrame({
    "kieu": raw.dtypes.astype(str),
    "so_o_khuyet": raw.isna().sum(),
    "ti_le_khuyet_%": (raw.isna().mean() * 100).round(2),
    "so_gia_tri_khac_nhau": raw.nunique(),
    "nho_nhat": raw.min(),
    "lon_nhat": raw.max(),
    "trung_binh": raw.mean().round(4),
    "trung_vi": raw.median(),
    "do_lech_chuan": raw.std().round(4),
})
inv.index.name = "cot"
print(inv.to_string())
inv.to_csv(os.path.join(RES, "A_kiem_ke.csv"), encoding="utf-8-sig")
n_dup = int(raw.duplicated().sum())
print(f"\nTong so ban ghi trung lap hoan toan: {n_dup}")

title("A3. Phat hien ngoai lai: quy tac 1,5xIQR va diem z (|z| > 3)")
num_cols = ["id", "start", "end", "size"]          # event, nhan la nhi phan -> khong xet
rows = []
for c in num_cols:
    s = raw[c].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    m_iqr = (s < lo) | (s > hi)
    z = (s - s.mean()) / s.std()
    m_z = z.abs() > 3
    rows.append({"cot": c, "Q1": q1, "Q3": q3, "can_duoi_IQR": lo, "can_tren_IQR": hi,
                 "ngoai_lai_IQR": int(m_iqr.sum()), "ngoai_lai_z": int(m_z.sum()),
                 "ca_hai": int((m_iqr & m_z).sum()),
                 "chi_IQR": int((m_iqr & ~m_z).sum()), "chi_z": int((~m_iqr & m_z).sum())})
out = pd.DataFrame(rows).set_index("cot")
print(out.to_string())
out.to_csv(os.path.join(RES, "A_ngoai_lai.csv"), encoding="utf-8-sig")

# Kiem tra rang buoc logic cua mien du lieu
n_start_gt_end = int((raw["start"] > raw["end"]).sum())
n_id_bad = int(((raw["id"] % 1 != 0)).sum())
print(f"\nSo dong vi pham rang buoc start > end: {n_start_gt_end}")
print(f"So dong co id khong phai so nguyen (id bi hong): {n_id_bad}")

title("A4. Xu ly du lieu")
df = raw.copy()
n0 = len(df)
df = df.drop_duplicates()
n1 = len(df)
bad = (df["start"] > df["end"]) | (df["id"] % 1 != 0)
df = df[~bad].reset_index(drop=True)
n2 = len(df)
print(f"Ban dau: {n0} hang")
print(f"Sau khi xoa {n0 - n1} ban ghi trung lap: {n1} hang")
print(f"Sau khi xoa {n1 - n2} dong sai logic (start > end hoac id hong): {n2} hang")
print("O khuyet con lai (se DIEN trong pipeline, khop chi tren tap huan luyen):")
print(df.isna().sum().to_string())
print("-> start, size: dien bang trung vi (phan phoi lech phai manh);"
      " event: dien bang mode (bien nhi phan).")
print(f"SO HANG CON LAI SAU XU LY: {n2}")
with open(os.path.join(RES, "A_so_hang.txt"), "w", encoding="utf-8") as f:
    f.write(f"ban_dau={n0}\ntrung_lap={n0-n1}\nsai_logic={n1-n2}\ncon_lai={n2}\n")

title("A5. Tuong quan giua cac dac trung (Pearson, du lieu da xu ly)")
corr = df.corr()
print(corr.round(3).to_string())
corr.to_csv(os.path.join(RES, "A_tuong_quan.csv"), encoding="utf-8-sig")
pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
pairs = pairs.reindex(pairs.abs().sort_values(ascending=False).index)
print("\nCac cap tuong quan manh nhat:")
print(pairs.head(5).round(3).to_string())

# ------------------------- Bieu do (>= 4 loai) -------------------------
# H1. Histogram bien muc tieu hoi quy `end`
plt.figure(figsize=(6.4, 3.8))
plt.hist(df["end"], bins=40, color="#4C72B0", edgecolor="white")
plt.xlabel("end (thoi diem ket thuc, don vi thoi gian goc cua bo du lieu)")
plt.ylabel("So ban ghi (ban ghi)")
plt.title("H1. Phan phoi cua bien muc tieu hoi quy `end`")
savefig("H1_hist_end.png")

# H2. Boxplot (thang log) cua start va size
plt.figure(figsize=(6.4, 3.8))
data_box = [np.log10(df["start"].dropna() + 1), np.log10(df["size"].dropna() + 1),
            np.log10(df["end"] + 1)]
plt.boxplot(data_box, labels=["start", "size", "end"], vert=True, showfliers=True)
plt.ylabel("log10(gia tri + 1) (khong don vi)")
plt.xlabel("Cot dac trung")
plt.title("H2. Boxplot thang log cua start, size, end")
savefig("H2_box_log.png")

# H3. Heatmap tuong quan
plt.figure(figsize=(5.6, 4.6))
im = plt.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(im, label="He so tuong quan Pearson r (khong don vi)")
plt.xticks(range(len(corr)), corr.columns, rotation=45)
plt.yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        plt.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.xlabel("Cot")
plt.ylabel("Cot")
plt.title("H3. Ma tran tuong quan Pearson")
savefig("H3_heatmap_corr.png")

# H4. Scatter start vs end, to mau theo nhan
plt.figure(figsize=(6.4, 4.2))
for lab, col in [(0, "#DD8452"), (1, "#4C72B0")]:
    d = df[df[TARGET_CLF] == lab]
    plt.scatter(d["start"], d["end"], s=6, alpha=0.5, c=col, label=f"nhan = {lab}")
plt.plot([0, df["end"].max()], [0, df["end"].max()], "k--", lw=1, label="start = end")
plt.xlabel("start (thoi diem bat dau, don vi thoi gian goc)")
plt.ylabel("end (thoi diem ket thuc, don vi thoi gian goc)")
plt.title("H4. Quan he start - end theo nhan")
plt.legend(markerscale=3)
savefig("H4_scatter_start_end.png")

# H5. Bieu do cot ti le lop
vc = df[TARGET_CLF].value_counts().sort_index()
plt.figure(figsize=(5.0, 3.6))
bars = plt.bar([f"nhan = {i}" for i in vc.index], vc.values, color=["#DD8452", "#4C72B0"])
for b, v in zip(bars, vc.values):
    plt.text(b.get_x() + b.get_width() / 2, v + 20, f"{v} ({v / vc.sum():.1%})", ha="center")
plt.ylabel("So ban ghi (ban ghi)")
plt.xlabel("Lop")
plt.title("H5. Ti le cac lop cua `nhan`")
savefig("H5_bar_class.png")

# H6. Bieu do cot so o khuyet (du lieu goc)
plt.figure(figsize=(5.6, 3.6))
miss = raw.isna().sum()
plt.bar(miss.index, miss.values, color="#55A868")
for i, v in enumerate(miss.values):
    plt.text(i, v + 3, str(v), ha="center")
plt.ylabel("So o khuyet (o)")
plt.xlabel("Cot")
plt.title("H6. So o khuyet theo cot (du lieu goc)")
savefig("H6_missing.png")

# ==================================================================
# PHAN B. HOI QUY - muc tieu `end`
# ==================================================================
title("B. HOI QUY - bien muc tieu `end`")
feat_reg = [c for c in df.columns if c not in (TARGET_REG, TARGET_CLF)]
print("Bien doc lap:", feat_reg)
Xr, yr = df[feat_reg], df[TARGET_REG]
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.2, random_state=SEED)
print(f"Train: {len(Xr_tr)}  Test: {len(Xr_te)}")


def make_pre(cols):
    """Dien khuyet + chuan hoa; ca hai chi duoc fit tren tap huan luyen (trong pipeline)."""
    med = [c for c in cols if c != "event"]
    tr = [("med", SimpleImputer(strategy="median"), med)]
    if "event" in cols:
        tr.append(("mode", SimpleImputer(strategy="most_frequent"), ["event"]))
    return Pipeline([("impute", ColumnTransformer(tr)), ("scale", StandardScaler())])


reg_models = {"LinearRegression": LinearRegression()}
for a in [0.1, 1, 10, 100, 1000]:
    reg_models[f"Ridge(alpha={a:g})"] = Ridge(alpha=a)
for a in [10, 100, 1000, 10000, 50000]:
    reg_models[f"Lasso(alpha={a:g})"] = Lasso(alpha=a, max_iter=50000)

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
reg_rows, reg_pred = [], {}
for name, est in reg_models.items():
    pipe = Pipeline([("pre", make_pre(feat_reg)), ("model", est)])
    t0 = time.perf_counter()
    pipe.fit(Xr_tr, yr_tr)
    t_fit = time.perf_counter() - t0
    p = pipe.predict(Xr_te)
    reg_pred[name] = p
    cv = cross_validate(Pipeline([("pre", make_pre(feat_reg)), ("model", est)]),
                        Xr_tr, yr_tr, cv=kf, scoring="r2")
    mse = mean_squared_error(yr_te, p)
    coef = pipe.named_steps["model"].coef_
    reg_rows.append({"mo_hinh": name, "MSE": mse, "RMSE": np.sqrt(mse),
                     "MAE": mean_absolute_error(yr_te, p), "R2_test": r2_score(yr_te, p),
                     "R2_CV_mean": cv["test_score"].mean(), "R2_CV_std": cv["test_score"].std(),
                     "thoi_gian_huan_luyen_s": t_fit,
                     **{f"coef_{c}": v for c, v in zip(feat_reg, coef)}})
reg_tab = pd.DataFrame(reg_rows).set_index("mo_hinh")
print(reg_tab.round(4).to_string())
reg_tab.to_csv(os.path.join(RES, "B_hoi_quy.csv"), encoding="utf-8-sig")

best_reg = reg_tab["R2_test"].idxmax()
print(f"\nMo hinh hoi quy co R2 test cao nhat: {best_reg}")

# Hinh: du doan vs that, phan du (cho LinearRegression)
p_ols = reg_pred["LinearRegression"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].scatter(yr_te, p_ols, s=8, alpha=0.5)
lim = [min(yr_te.min(), p_ols.min()), max(yr_te.max(), p_ols.max())]
ax[0].plot(lim, lim, "r--", lw=1, label="y du doan = y that")
ax[0].set_xlabel("Gia tri that cua end (don vi thoi gian goc)")
ax[0].set_ylabel("Gia tri du doan cua end (don vi thoi gian goc)")
ax[0].set_title("H7a. Du doan theo gia tri that (LinearRegression)")
ax[0].legend()
res_ = yr_te - p_ols
ax[1].scatter(p_ols, res_, s=8, alpha=0.5, c="#55A868")
ax[1].axhline(0, color="r", ls="--", lw=1)
ax[1].set_xlabel("Gia tri du doan cua end (don vi thoi gian goc)")
ax[1].set_ylabel("Phan du = that - du doan (don vi thoi gian goc)")
ax[1].set_title("H7b. Bieu do phan du (LinearRegression)")
savefig("H7_reg_pred_resid.png")

# Hinh: he so theo alpha (Ridge & Lasso) de giai thich dieu chuan
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for kind, a_ in [("Ridge", ax[0]), ("Lasso", ax[1])]:
    sub = reg_tab[reg_tab.index.str.startswith(kind)]
    alphas = [float(i.split("=")[1].rstrip(")")) for i in sub.index]
    for c in feat_reg:
        a_.plot(alphas, sub[f"coef_{c}"], "o-", label=c)
    a_.set_xscale("log")
    a_.set_xlabel("alpha (thang log, khong don vi)")
    a_.set_ylabel("He so chuan hoa (don vi end / 1 do lech chuan)")
    a_.set_title(f"H8. He so {kind} theo alpha")
    a_.legend(fontsize=8)
savefig("H8_coef_path.png")

# ==================================================================
# PHAN C. PHAN LOP - muc tieu `nhan`
# ==================================================================
title("C. PHAN LOP - bien muc tieu `nhan`")
feat_clf = [c for c in df.columns if c != TARGET_CLF]
Xc, yc = df[feat_clf], df[TARGET_CLF]
ratio = yc.value_counts(normalize=True).sort_index()
print("Ti le lop:", {int(k): f"{v:.2%}" for k, v in ratio.items()},
      " so luong:", yc.value_counts().sort_index().to_dict())
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.2, random_state=SEED,
                                              stratify=yc)
print(f"Train: {len(Xc_tr)}  Test: {len(Xc_te)}")

clf_models = {
    "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced",
                                             random_state=SEED),
    "KNN(k=15)": KNeighborsClassifier(n_neighbors=15),
    "DecisionTree(max_depth=5)": DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                        random_state=SEED),
    "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                           class_weight="balanced", random_state=SEED,
                                           n_jobs=1),
}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {"f1_macro": "f1_macro", "accuracy": "accuracy",
           "balanced_accuracy": "balanced_accuracy", "roc_auc": "roc_auc"}
clf_rows, cms = [], {}
for name, est in clf_models.items():
    pipe = Pipeline([("pre", make_pre(feat_clf)), ("model", est)])
    cv = cross_validate(pipe, Xc_tr, yc_tr, cv=skf, scoring=scoring)
    t0 = time.perf_counter()
    pipe.fit(Xc_tr, yc_tr)
    t_fit = time.perf_counter() - t0
    p = pipe.predict(Xc_te)
    proba = pipe.predict_proba(Xc_te)[:, 1]
    cms[name] = confusion_matrix(yc_te, p)
    clf_rows.append({"mo_hinh": name,
                     "F1_macro_CV_mean": cv["test_f1_macro"].mean(),
                     "F1_macro_CV_std": cv["test_f1_macro"].std(),
                     "Acc_CV_mean": cv["test_accuracy"].mean(),
                     "Acc_CV_std": cv["test_accuracy"].std(),
                     "BalAcc_CV_mean": cv["test_balanced_accuracy"].mean(),
                     "AUC_CV_mean": cv["test_roc_auc"].mean(),
                     "AUC_CV_std": cv["test_roc_auc"].std(),
                     "F1_macro_test": f1_score(yc_te, p, average="macro"),
                     "Acc_test": accuracy_score(yc_te, p),
                     "BalAcc_test": balanced_accuracy_score(yc_te, p),
                     "AUC_test": roc_auc_score(yc_te, proba),
                     "thoi_gian_huan_luyen_s": t_fit})
    print(f"\n{name}  - ma tran nham lan (hang = that 0/1, cot = du doan 0/1):\n{cms[name]}")
clf_tab = pd.DataFrame(clf_rows).set_index("mo_hinh")
print()
print(clf_tab.round(4).to_string())
clf_tab.to_csv(os.path.join(RES, "C_phan_lop.csv"), encoding="utf-8-sig")

fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for a_, (name, cm) in zip(axes, cms.items()):
    ConfusionMatrixDisplay(cm, display_labels=[0, 1]).plot(ax=a_, colorbar=False,
                                                           values_format="d", cmap="Blues")
    a_.set_title(name, fontsize=9)
    a_.set_xlabel("Lop du doan (nhan)")
    a_.set_ylabel("Lop that (nhan)")
plt.suptitle("H9. Ma tran nham lan tren tap kiem tra (don vi: so ban ghi)")
savefig("H9_confusion.png")

# ==================================================================
# PHAN D. DUONG CONG KIEM CHUNG + BANG TONG HOP
# ==================================================================
title("D1. Duong cong kiem chung - KNN, sieu tham so n_neighbors (k)")
ks = np.array([1, 3, 5, 9, 15, 25, 41, 71, 121, 201, 351, 601, 1001])
tr_s, va_s = validation_curve(
    Pipeline([("pre", make_pre(feat_clf)), ("model", KNeighborsClassifier())]),
    Xc_tr, yc_tr, param_name="model__n_neighbors", param_range=ks,
    cv=skf, scoring="f1_macro")
vc_tab = pd.DataFrame({"k": ks,
                       "train_mean": tr_s.mean(1), "train_std": tr_s.std(1),
                       "cv_mean": va_s.mean(1), "cv_std": va_s.std(1)})
vc_tab["khoang_cach"] = vc_tab["train_mean"] - vc_tab["cv_mean"]
print(vc_tab.round(4).to_string(index=False))
vc_tab.to_csv(os.path.join(RES, "D_validation_curve.csv"), index=False, encoding="utf-8-sig")
best_k = int(vc_tab.loc[vc_tab["cv_mean"].idxmax(), "k"])
print(f"k cho F1-macro CV cao nhat: {best_k}")

plt.figure(figsize=(7.8, 4.4))
plt.plot(ks, tr_s.mean(1), "o-", label="Diem tren tap huan luyen")
plt.fill_between(ks, tr_s.mean(1) - tr_s.std(1), tr_s.mean(1) + tr_s.std(1), alpha=0.2)
plt.plot(ks, va_s.mean(1), "s-", label="Diem kiem dinh cheo 5 phan")
plt.fill_between(ks, va_s.mean(1) - va_s.std(1), va_s.mean(1) + va_s.std(1), alpha=0.2)
plt.xscale("log")
plt.axvspan(0.8, 4, color="red", alpha=0.08, label="Vung qua khop (k nho)")
plt.axvspan(150, 1200, color="orange", alpha=0.15, label="Vung duoi khop (k lon)")
plt.axvline(best_k, color="green", ls="--", label=f"Chon k = {best_k}")
plt.xticks(ks, [str(k) for k in ks], fontsize=8)
plt.xlabel("So lang gieng k (thang log, so diem)")
plt.ylabel("F1-macro (0-1, khong don vi)")
plt.title("H10. Duong cong kiem chung - KNN theo k")
plt.legend(fontsize=8, loc="lower left")
savefig("H10_validation_curve.png")

# Mo hinh KNN voi k da chon -> dua vao bang tong hop
pipe_best = Pipeline([("pre", make_pre(feat_clf)),
                      ("model", KNeighborsClassifier(n_neighbors=best_k))])
cv = cross_validate(pipe_best, Xc_tr, yc_tr, cv=skf, scoring="f1_macro")
t0 = time.perf_counter(); pipe_best.fit(Xc_tr, yc_tr); t_fit = time.perf_counter() - t0
p = pipe_best.predict(Xc_te)
print(f"\nKNN(k={best_k}): F1 CV = {cv['test_score'].mean():.4f} "
      f"+/- {cv['test_score'].std():.4f}, F1 test = {f1_score(yc_te, p, average='macro'):.4f}")
print(confusion_matrix(yc_te, p))
extra = {"mo_hinh": f"KNN(k={best_k}) - chon tu H10", "F1_macro_CV_mean": cv["test_score"].mean(),
         "F1_macro_CV_std": cv["test_score"].std(),
         "F1_macro_test": f1_score(yc_te, p, average="macro"), "thoi_gian_huan_luyen_s": t_fit}

# Ghi chu: quy tac 1 nut (start == 0 -> nhan = 0)
print("\nBang cheo start==0 voi nhan (du lieu da xu ly):")
print(pd.crosstab(df["start"] == 0, df[TARGET_CLF]))

title("D2. Bang tong hop moi mo hinh (B + C)")
summ = []
for name, r in reg_tab.iterrows():
    summ.append({"phan": "B-Hoi quy", "mo_hinh": name, "do_do_chinh": "R2",
                 "gia_tri_test": r["R2_test"], "CV_mean": r["R2_CV_mean"], "CV_std": r["R2_CV_std"],
                 "thoi_gian_huan_luyen_s": r["thoi_gian_huan_luyen_s"]})
for name, r in clf_tab.iterrows():
    summ.append({"phan": "C-Phan lop", "mo_hinh": name, "do_do_chinh": "F1-macro",
                 "gia_tri_test": r["F1_macro_test"], "CV_mean": r["F1_macro_CV_mean"],
                 "CV_std": r["F1_macro_CV_std"], "thoi_gian_huan_luyen_s": r["thoi_gian_huan_luyen_s"]})
summ.append({"phan": "C-Phan lop", "mo_hinh": extra["mo_hinh"], "do_do_chinh": "F1-macro",
             "gia_tri_test": extra["F1_macro_test"], "CV_mean": extra["F1_macro_CV_mean"],
             "CV_std": extra["F1_macro_CV_std"], "thoi_gian_huan_luyen_s": extra["thoi_gian_huan_luyen_s"]})
summ = pd.DataFrame(summ)
print(summ.round(4).to_string(index=False))
summ.to_csv(os.path.join(RES, "D_tong_hop.csv"), index=False, encoding="utf-8-sig")

print("\nHoan tat. Hinh trong figures/, bang trong results/.")
