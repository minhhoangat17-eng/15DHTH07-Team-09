"""Học máy 15DHTH07 | Phan Trà My | 2045231086 | D68
Đặt file này cạnh BTCN_2045231086.csv và chạy: python 2045231086.py
Thư viện đã thử: numpy 2.1.3, pandas 2.2.3, matplotlib 3.10.0, scikit-learn 1.6.1.
Kết quả được ghi vào thư mục ket_qua cạnh mã nguồn, không sửa CSV gốc.
"""
import sys
from pathlib import Path
from time import perf_counter
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Lưu hình được cả khi không có giao diện đồ họa.
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_validate
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, f1_score, confusion_matrix, classification_report)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
SEED = 1086
random.seed(SEED)
np.random.seed(SEED)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ket_qua"
OUT.mkdir(exist_ok=True)
NAVY, TEAL, ORANGE = "#17385a", "#087873", "#bc501f"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#90a2ae", "text.color": NAVY, "axes.labelcolor": NAVY,
                     "xtick.color": NAVY, "ytick.color": NAVY, "axes.axisbelow": True})

def table(frame, name):
    frame.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")
    print("\n" + name)
    print(frame.round(5).to_string(index=False))

def save(fig, name):
    fig.tight_layout(pad=0.7)
    fig.savefig(OUT / (name + ".png"), dpi=220, facecolor="white")
    plt.close(fig)

# A. Kiểm kê trước khi thực hiện bất kỳ thay đổi nào.
raw = pd.read_csv(ROOT / "BTCN_2045231086.csv")
print("Kích thước gốc:", raw.shape, "| Trùng hoàn toàn:", raw.duplicated().sum())
num = raw.select_dtypes(include="number")
audit = pd.DataFrame({"cot": raw.columns, "kieu": raw.dtypes.astype(str),
                      "thieu": raw.isna().sum(), "pct": 100*raw.isna().mean(),
                      "khac": raw.nunique(), "min": num.min(), "max": num.max(),
                      "mean": num.mean(), "median": num.median(), "sd": num.std(ddof=1)},
                     index=raw.columns)
table(audit, "A_kiem_ke")
q1, q3 = num.quantile(0.25), num.quantile(0.75)
margin = 1.5 * (q3 - q1)
iqr = (num < q1 - margin) | (num > q3 + margin)
# Cột hằng không có ngoại lai theo z. NaN không bị đếm là ngoại lai.
z = (num - num.mean()) / num.std(ddof=0).replace(0, np.nan)
zflag = z.abs() > 3
table(pd.DataFrame({"cot":num.columns, "IQR":iqr.sum(), "Z":zflag.sum(),
                    "chung":(iqr & zflag).sum(), "khac":(iqr ^ zflag).sum()}), "A_ngoai_lai")
print("Số hàng bị đánh dấu theo IQR / z:", iqr.any(axis=1).sum(), zflag.any(axis=1).sum())

data = raw.drop_duplicates().reset_index(drop=True)
assert data.instance_id.is_unique and not data[["runtime","nhan"]].isna().any().any()
features = list(data.loc[:, "stacks":"pct.bottom.pct.on.top"].columns)
ratio = data.tiers / data.stacks
bad_r = (data["stack.tier.ratio"] - ratio).abs() > 1e-5
empty = data["empty.stack.pct"]
bad_e = empty.notna() & ~empty.between(0, 1)
table(data.loc[bad_r | bad_e, ["instance_id", "tiers", "stacks", "stack.tier.ratio",
                                "empty.stack.pct"]], "A_can_kiem_tra")
# Quy tắc từng dòng, không học từ tập kiểm tra hoặc dùng nhãn.
data.loc[bad_r, "stack.tier.ratio"] = ratio[bad_r]
data.loc[bad_e, "empty.stack.pct"] = np.nan
print("Sau xử lý:", data.shape, "| Số hàng còn cần điền đặc trưng:",
      data[features].isna().any(axis=1).sum())
print(data.isna().sum().to_string())
print(data.runtime.describe(), "Số giá trị bằng 0:", data.runtime.eq(0).sum())
corr = data[features].corr()
corr.to_csv(OUT / "A_pearson.csv", encoding="utf-8-sig")
pairs = [(a, b, corr.loc[a, b], data[[a,b]].dropna().shape[0])
         for i,a in enumerate(features) for b in features[:i]]
pairs = sorted(pairs, key=lambda x: abs(x[2]), reverse=True)
table(pd.DataFrame(pairs[:8], columns=["cot_1","cot_2","r","n"]), "A_lien_he")
labels = sorted(data.nhan.unique())
codes = ["A1", "A2", "I1", "I2"]
counts = data.nhan.value_counts().reindex(labels)
table(pd.DataFrame({"ma":codes, "nhan":labels, "goc":raw.nhan.value_counts().reindex(labels),
                    "pct_goc":100*raw.nhan.value_counts().reindex(labels)/len(raw),
                    "sau":counts, "pct_sau":100*counts/len(data)}), "A_ty_le")

fig, ax = plt.subplots(figsize=(4.2, 2.95))
bars = ax.bar(codes, counts, color=[NAVY,NAVY,TEAL,TEAL], width=.64)
ax.bar_label(bars, padding=3)
ax.set(xlabel="Thuật toán (mã lớp)", ylabel="Số thế xếp (mẫu)", ylim=(0,205))
ax.grid(axis="y", alpha=.2)
save(fig, "A1_lop")
fig, ax = plt.subplots(figsize=(4.2,2.95))
ax.hist(data.runtime, bins=np.arange(0,3601,200), color=TEAL, edgecolor="white")
ax.set(xlabel="Runtime (đơn vị thời gian gốc)", ylabel="Tần số (mẫu)",
       xticks=np.arange(0,3601,900), xlim=(0,3600))
ax.grid(axis="y", alpha=.2)
print("Số mẫu runtime dưới 200:", (data.runtime < 200).sum())
save(fig, "A2_hist")
fig, ax = plt.subplots(figsize=(4.2,2.95))
ax.boxplot([data.loc[data.nhan==k, "stacks"] for k in labels],
           patch_artist=True, boxprops={"facecolor":"#c6e6e4"},
           medianprops={"color":ORANGE,"linewidth":2})
ax.set_xticks(range(1,5), codes)
ax.set(xlabel="Thuật toán (mã lớp)", ylabel="Số chồng (chồng)", yticks=[4,8,12,16,20])
ax.grid(axis="y",alpha=.2)
print("Trung vị số chồng:", data.groupby("nhan").stacks.median())
save(fig, "A3_hop")
fig, ax = plt.subplots(figsize=(4.2,2.95))
ax.scatter(data["top.good.max"], data["top.good.mean"], s=15, alpha=.45,
           color=TEAL, edgecolors="none")
ax.set(xlabel="top.good.max (giá trị gốc)", ylabel="top.good.mean (giá trị gốc)")
ax.grid(alpha=.2)
save(fig, "A4_phan_tan")

# B. Đầu vào là toàn bộ 22 cột ngoài runtime và nhan.
# Giá trị phân loại hiếm được gộp. Mỗi ID chỉ có một dòng, sau gộp là hằng.
# runstatus sau điền chỉ có 'ok'. VarianceThreshold bỏ các cột hằng trong từng fold.
Xb = data.drop(columns=["runtime","nhan"])
xb, xb_test, yb, yb_test = train_test_split(Xb, data.runtime, test_size=.2, random_state=SEED)
cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(min_frequency=2, handle_unknown="ignore", sparse_output=False))
prepare = ColumnTransformer([("so", SimpleImputer(strategy="median"), features+["repetition"]),
                             ("chu", cat, ["instance_id","runstatus"])])
fold_b = KFold(5, shuffle=True, random_state=SEED)
regs = {"OLS": LinearRegression()}
for a in [0.1, 1, 10, 100]:
    regs[f"Ridge {a}"] = Ridge(alpha=a)
    regs[f"Lasso {a}"] = Lasso(alpha=a, max_iter=100000, tol=1e-6)
results_b, preds = [], {}
for name, reg in regs.items():
    pipe = make_pipeline(prepare, VarianceThreshold(), StandardScaler(), reg)
    cv = cross_validate(pipe, xb, yb, cv=fold_b, scoring="neg_mean_squared_error",
                        error_score="raise")
    rmse_cv = np.sqrt(-cv["test_score"])
    t0 = perf_counter()
    pipe.fit(xb,yb)
    elapsed = 1000 * (perf_counter()-t0)
    pred = pipe.predict(xb_test)
    preds[name] = pred
    mse = mean_squared_error(yb_test,pred)
    results_b.append([name,mse,np.sqrt(mse),mean_absolute_error(yb_test,pred),
                      r2_score(yb_test,pred),rmse_cv.mean(),rmse_cv.std(ddof=1),elapsed])
res_b = pd.DataFrame(results_b,columns=["model","MSE","RMSE","MAE","R2","CV","SD","ms"])
table(res_b, "B_hoi_quy")
best_b = res_b.loc[res_b.CV.idxmin(), "model"]
print("Chọn theo RMSE CV:", best_b, "| Số biến sau lọc:", pipe[-1].n_features_in_)
pred = preds[best_b]
residual = yb_test.to_numpy() - pred
table_b = pd.DataFrame({"id":data.loc[yb_test.index,"instance_id"],"thuc":yb_test,
                        "phan_du":residual,**preds})
table_b.to_csv(OUT/"B_du_doan.csv",index=False,encoding="utf-8-sig")
print("Dự đoán âm:", (pred<0).sum(), "| Phần dư lớn nhất:", residual.max())
large = yb_test.to_numpy() >= 1000
print("Test có runtime >= 1000:", large.sum(), "| Tỷ trọng tổng bình phương sai số:",
      np.sum(residual[large]**2)/np.sum(residual**2))
print("RMSE nếu dự đoán trung bình train:",np.sqrt(mean_squared_error(yb_test,np.full(len(yb_test),yb.mean()))))
fig, axes = plt.subplots(1,2,figsize=(8.1,3.65))
lo,hi = min(pred.min(),yb_test.min())-50, max(pred.max(),yb_test.max())+50
axes[0].plot([lo,hi],[lo,hi],"--",color=ORANGE,lw=1.3,label="Dự đoán đúng")
axes[0].scatter(yb_test,pred,color=TEAL,alpha=.68,s=21)
axes[0].set(xlabel="Thực tế (đv. thời gian)",ylabel="Dự đoán (đv. thời gian)",
            xlim=(lo,hi),ylim=(lo,hi))
axes[0].legend(frameon=False,fontsize=9)
axes[1].axhline(0,ls="--",color=ORANGE,lw=1.3)
axes[1].scatter(pred,residual,color=NAVY,alpha=.65,s=21)
axes[1].set(xlabel="Dự đoán (đv. thời gian)",ylabel="Phần dư (đv. thời gian)")
for ax in axes:
    ax.grid(alpha=.2)
save(fig,"B_chan_doan")

# C và D. Chỉ dùng thông tin về thế xếp có trước khi chạy thuật toán.
xc, xc_test, yc, yc_test = train_test_split(data[features],data.nhan,test_size=.2,
                                            stratify=data.nhan,random_state=SEED)
fold_c = StratifiedKFold(5, shuffle=True, random_state=SEED)
print("Kích thước train/test B và C:", len(xb), len(xb_test),len(xc),len(xc_test))
print("Số mẫu theo lớp trong test C:", yc_test.value_counts().reindex(labels))
depths = [1,2,3,4,5,6,8,10,12,16,20]
clfs = {"Logistic":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),
                                 LogisticRegression(class_weight="balanced",max_iter=3000,
                                                    random_state=SEED))}
for d in depths:
    forest = RandomForestClassifier(n_estimators=150, max_depth=d, class_weight="balanced",
                                    random_state=SEED,n_jobs=1)
    clfs[f"RF {d}"] = make_pipeline(SimpleImputer(strategy="median"), forest)

results_c = []
for name,model in clfs.items():
    scores = cross_validate(model,xc,yc,cv=fold_c,scoring=["f1_macro","accuracy"],
                            return_train_score=True,error_score="raise")
    f, acc = scores["test_f1_macro"], scores["test_accuracy"]
    results_c.append([name,scores["train_f1_macro"].mean(),f.mean(),f.std(ddof=1),
                      acc.mean(),acc.std(ddof=1),1000*scores["fit_time"].mean()])
res_c = pd.DataFrame(results_c,columns=["model","train","CV","SD","acc_cv","acc_sd","fold_ms"])
table(res_c,"D_duong_cong")
curve = res_c.iloc[1:]
best_rf = curve.loc[curve.CV.idxmax(),"model"]
best_c = res_c.loc[res_c.CV.idxmax(),"model"]
depth = int(best_rf.split()[1])
print("Chọn theo F1-macro CV:", best_c, "| Độ sâu rừng:", depth)
# Chỉ sau khi chọn độ sâu mới đánh giá hai thuật toán trên tập kiểm tra.
fig, axes = plt.subplots(1,2,figsize=(8.0,3.65))
tests = []
for ax,name in zip(axes,["Logistic",best_rf]):
    model = clfs[name]
    t0 = perf_counter()
    model.fit(xc,yc)
    elapsed = 1000 * (perf_counter()-t0)
    yp = model.predict(xc_test)
    tests.append([name, f1_score(yc_test,yp,average="macro"), accuracy_score(yc_test,yp),elapsed])
    print(name,classification_report(yc_test,yp,labels=labels,target_names=codes,
                                     digits=4,zero_division=0))
    cm = confusion_matrix(yc_test,yp,labels=labels)
    table(pd.DataFrame(cm,columns=codes).assign(thuc=codes), "C_ma_tran_"+name)
    ax.imshow(cm,cmap="Blues",vmin=0,vmax=yc_test.value_counts().max())
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=12,
                color="white" if cm[i,j]>yc_test.value_counts().max()*.55 else NAVY)
    ax.set_xticks(range(4),codes)
    ax.set_yticks(range(4),codes)
    ax.set(xlabel="Dự đoán (mã lớp)",ylabel="Thực tế (mã lớp)")
    ax.set_title("Hồi quy logistic" if name=="Logistic" else f"Rừng ngẫu nhiên, độ sâu {depth}",fontsize=11)
save(fig,"C_nham_lan")
test_c = pd.DataFrame(tests,columns=["model","F1","accuracy","ms"])
res_final = res_c.merge(test_c,on="model")
table(res_final,"C_phan_lop")

# D. Hai miền được chú thích dựa vào diễn biến thực nghiệm của D68.
fig,ax = plt.subplots(figsize=(8.1,3.55))
ax.plot(depths,curve.train,"o-",label="Huấn luyện",color=NAVY,ms=5)
ax.plot(depths,curve.CV,"o-",label="Kiểm định chéo",color=TEAL,ms=5)
ax.axvline(depth,ls="--",color=ORANGE,label=f"Chọn độ sâu {depth}")
ax.axvspan(.45,1.55,color="#fbe7da",zorder=-2)
ax.axvspan(9,20.4,color="#e3edf6",zorder=-2)
ax.text(1,.8,"Dưới khớp",ha="center",va="center",fontsize=9,rotation=90)
ax.text(14.6,.79,"Quá khớp",ha="center")
ax.set(xticks=depths,xlabel="Độ sâu tối đa của cây (mức)",ylabel="F1-macro trung bình (0–1)",
       ylim=(.18,1.04),xlim=(.45,20.4))
ax.legend(loc="lower right",fontsize=9,frameon=False,ncol=3)
ax.grid(axis="y",alpha=.25)
save(fig,"D_do_sau")
# Ghi thời gian của một lần fit đầy đủ, tách khỏi thời gian CV và dự đoán.
summary = pd.concat([res_b.assign(task="B",metric="RMSE",test=res_b.RMSE),
                     res_final.assign(task="C",metric="F1-macro",test=res_final.F1)],
                    ignore_index=True)
table(summary[["task","model","metric","test","CV","SD","ms"]],"D_tong_hop")
print("Thư mục kết quả:", OUT)
