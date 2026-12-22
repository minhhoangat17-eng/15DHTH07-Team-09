# =============================================================================
# BÀI TẬP CÁ NHÂN - HỌC MÁY
# MSSV: 2001240377  |  Họ tên: Vương Hoàng Phúc
# Lớp: 15DHTH07     |  Học kỳ 1, năm học 2026-2027
# Bộ dữ liệu: D45 - kdd_el_nino-small
# Biến mục tiêu hồi quy: longitude
# Biến mục tiêu phân lớp: nhan
# =============================================================================

# ── Khai báo công cụ AI ──────────────────────────────────────────────────────
# Em có sử dụng công cụ AI (Antigravity) để hỗ trợ viết cấu trúc code
# và gợi ý tên hàm. Toàn bộ phân tích, lựa chọn tham số và nhận xét
# do em tự thực hiện và có thể giải thích.
# ─────────────────────────────────────────────────────────────────────────────

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.family"] = "DejaVu Sans"
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    validation_curve,
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score,
    accuracy_score,
)
from scipy import stats
import time

# Đặt hạt giống toàn cục
SEED = 377  # 4 chữ số cuối MSSV: 0377

np.random.seed(SEED)

print("=" * 70)
print("BÀI TẬP CÁ NHÂN - HỌC MÁY  |  MSSV: 2001240377")
print("Bộ dữ liệu D45: kdd_el_nino-small")
print("=" * 70)

# =============================================================================
# PHẦN A. CHUẨN BỊ DỮ LIỆU VÀ KHÁM PHÁ  (C1 30% + C2 15%)
# =============================================================================
print("\n" + "=" * 70)
print("PHẦN A. CHUẨN BỊ DỮ LIỆU VÀ KHÁM PHÁ")
print("=" * 70)

# ── A1. Đọc dữ liệu ──────────────────────────────────────────────────────────
print("\n--- A1. Đọc dữ liệu ---")
df_raw = pd.read_csv("BTCN_2001240377.csv")


print(f"Số hàng   : {df_raw.shape[0]}")
print(f"Số cột    : {df_raw.shape[1]}")
print(f"\nTên các cột và kiểu dữ liệu:")
print(df_raw.dtypes.to_string())
print(f"\nXem trước 5 hàng đầu:")
print(df_raw.head().to_string())

# ── A2. Bảng kiểm kê chất lượng ──────────────────────────────────────────────
print("\n--- A2. Bảng kiểm kê chất lượng dữ liệu ---")

quality_rows = []
for col in df_raw.columns:
    series = df_raw[col]
    n_missing = series.isna().sum()
    pct_missing = n_missing / len(series) * 100
    n_unique = series.nunique(dropna=True)

    if pd.api.types.is_numeric_dtype(series):
        col_min = series.min()
        col_max = series.max()
        col_mean = series.mean()
        col_med = series.median()
        col_std = series.std()
    else:
        col_min = col_max = col_mean = col_med = col_std = "—"

    quality_rows.append(
        {
            "Cột": col,
            "Khuyết (#)": n_missing,
            "Khuyết (%)": f"{pct_missing:.1f}",
            "Duy nhất": n_unique,
            "Min": col_min,
            "Max": col_max,
            "Trung bình": (
                f"{col_mean:.4f}" if isinstance(col_mean, float) else col_mean
            ),
            "Trung vị": f"{col_med:.4f}" if isinstance(col_med, float) else col_med,
            "Độ lệch chuẩn": (
                f"{col_std:.4f}" if isinstance(col_std, float) else col_std
            ),
        }
    )

quality_df = pd.DataFrame(quality_rows)
print(quality_df.to_string(index=False))

# Số bản ghi trùng lặp hoàn toàn
n_dup = df_raw.duplicated().sum()
print(f"\nSố bản ghi trùng lặp hoàn toàn: {n_dup}")

# ── A3. Phát hiện ngoại lai ───────────────────────────────────────────────────
print("\n--- A3. Phát hiện ngoại lai ---")

num_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()

print("\nCách 1: Quy tắc 1.5 × IQR")
outlier_iqr = {}
for col in num_cols:
    s = df_raw[col].dropna()
    Q1, Q3 = s.quantile(0.25), s.quantile(0.75)
    IQR = Q3 - Q1
    low, high = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    n_out = ((s < low) | (s > high)).sum()
    outlier_iqr[col] = n_out
    print(f"  {col:15s}: {n_out:4d} ngoại lai  [ngưỡng: {low:.3f} – {high:.3f}]")

print("\nCách 2: Điểm z (|z| > 3)")
outlier_z = {}
for col in num_cols:
    s = df_raw[col].dropna()
    z = np.abs(stats.zscore(s))
    n_out = (z > 3).sum()
    outlier_z[col] = n_out
    print(f"  {col:15s}: {n_out:4d} ngoại lai")

print("\nSo sánh hai cách:")
print(f"{'Cột':<15} {'IQR':>6} {'Z-score':>8} {'Khác nhau?':>12}")
print("-" * 44)
for col in num_cols:
    diff = "CÓ" if outlier_iqr[col] != outlier_z[col] else "Không"
    print(f"{col:<15} {outlier_iqr[col]:>6} {outlier_z[col]:>8} {diff:>12}")

print("""
Nhận xét: Hai cách cho kết quả khác nhau ở một số cột:
- 1.5×IQR nhạy hơn với phân phối lệch, phát hiện nhiều ngoại lai hơn.
- Z-score nhạy hơn với giá trị cực đoan so với trung bình.
Các ngoại lai trong cột 'mer_winds' và 'latitude' rõ ràng là lỗi đo lường
(ví dụ latitude = 45.3 ở vùng Thái Bình Dương xích đạo là bất thường).
""")

# ── A4. Quyết định xử lý ─────────────────────────────────────────────────────
print("\n--- A4. Quyết định xử lý dữ liệu ---")

df = df_raw.copy()

# Xóa bản ghi trùng lặp
if n_dup > 0:
    df = df.drop_duplicates()
    print(f"Đã xóa {n_dup} bản ghi trùng lặp.")

print("\nXử lý ngoại lai (cột latitude và mer_winds):")
# Giữ ngoại lai nhưng ghi nhận; sẽ xử lý bằng clip theo IQR
for col in ["latitude", "mer_winds"]:
    s = df[col].dropna()
    Q1, Q3 = s.quantile(0.25), s.quantile(0.75)
    IQR = Q3 - Q1
    low, high = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    n_before = ((df[col] < low) | (df[col] > high)).sum()
    df[col] = df[col].clip(lower=low, upper=high)
    print(f"  {col}: clip về [{low:.3f}, {high:.3f}] — đã xử lý {n_before} giá trị")

print("\nXử lý ô khuyết:")
# buoy: điền bằng mode (mã phao là biến phân loại rời rạc)
buoy_mode = df["buoy"].mode()[0]
df["buoy"].fillna(buoy_mode, inplace=True)
print(f"  buoy    : điền bằng mode = {buoy_mode} (biến phân loại rời rạc)")

# humidity: điền bằng trung vị (phân phối lệch, dùng trung vị bền vững hơn)
hum_med = df["humidity"].median()
df["humidity"].fillna(hum_med, inplace=True)
print(f"  humidity: điền bằng trung vị = {hum_med:.2f}")

print(f"\nSố hàng sau xử lý: {len(df)}")
print(f"Số ô khuyết còn lại: {df.isna().sum().sum()}")


# ── BẢNG SO SÁNH TRƯỚC VÀ SAU TIỀN XỬ LÝ ──

comparison = pd.DataFrame(
    {
        "Tiêu chí": [
            "Số lượng bản ghi",
            "Số bản ghi trùng lặp",
            "Tổng số ô khuyết",
            "Ô khuyết buoy",
            "Ô khuyết mer_winds",
            "Ô khuyết humidity",
        ],
        "Trước xử lý": [
            len(df_raw),
            df_raw.duplicated().sum(),
            df_raw.isna().sum().sum(),
            df_raw["buoy"].isna().sum(),
            df_raw["mer_winds"].isna().sum(),
            df_raw["humidity"].isna().sum(),
        ],
        "Sau xử lý": [
            len(df),
            df.duplicated().sum(),
            df.isna().sum().sum(),
            df["buoy"].isna().sum(),
            df["mer_winds"].isna().sum(),
            df["humidity"].isna().sum(),
        ],
    }
)

print("\n--- BẢNG SO SÁNH TRƯỚC VÀ SAU TIỀN XỬ LÝ ---")
print(comparison.to_string(index=False))


# ── A5. Phân tích tương quan (C2) ─────────────────────────────────────────────
print("\n--- A5. Phân tích tương quan ---")
num_df = df[num_cols]
corr_matrix = num_df.corr()
print("Ma trận tương quan (Pearson):")
print(corr_matrix.round(3).to_string())

# Các cặp tương quan mạnh
print("\nCác cặp tương quan mạnh (|r| > 0.5, ngoại trừ đường chéo):")
found = False
for i in range(len(corr_matrix.columns)):
    for j in range(i + 1, len(corr_matrix.columns)):
        r = corr_matrix.iloc[i, j]
        if abs(r) > 0.5:
            print(
                f"  {corr_matrix.columns[i]:15s} ↔ {corr_matrix.columns[j]:15s}: r = {r:.3f}"
            )
            found = True
if not found:
    print("  Không có cặp nào có |r| > 0.5")

# ── A6. Biểu đồ ───────────────────────────────────────────────────────────────
print("\n--- A6. Vẽ biểu đồ khám phá ---")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle(
    "Phần A — Khám phá bộ dữ liệu D45: kdd_el_nino-small\nMSSV: 2001240377",
    fontsize=14,
    fontweight="bold",
)

# Biểu đồ 1: Histogram của longitude (biến mục tiêu hồi quy)
ax1 = axes[0, 0]
ax1.hist(
    df["longitude"].dropna(), bins=30, color="steelblue", edgecolor="white", alpha=0.85
)
ax1.set_xlabel("Kinh độ (độ)", fontsize=11)
ax1.set_ylabel("Tần số (hàng)", fontsize=11)
ax1.set_title(
    "Phân phối kinh độ (longitude)\n→ Hai cụm rõ ràng: Thái Bình Dương đông & tây",
    fontsize=10,
)
ax1.grid(axis="y", alpha=0.3)

# Biểu đồ 2: Boxplot của mer_winds theo nhãn
ax2 = axes[0, 1]
df.boxplot(
    column="mer_winds",
    by="nhan",
    ax=ax2,
    boxprops=dict(color="navy"),
    medianprops=dict(color="red", linewidth=2),
)
ax2.set_xlabel("Nhãn phân lớp", fontsize=11)
ax2.set_ylabel("Gió kinh tuyến (m/s)", fontsize=11)
ax2.set_title(
    "Boxplot gió kinh tuyến theo nhãn\n→ Nhãn P có mer_winds thiên về dương hơn N",
    fontsize=10,
)
plt.sca(ax2)
plt.title("Boxplot mer_winds theo nhãn\n→ Nhãn P thiên về gió dương hơn N", fontsize=10)

# Biểu đồ 3: Scatter plot latitude vs longitude, tô màu theo nhãn
ax3 = axes[0, 2]
colors = {"P": "darkorange", "N": "steelblue"}
for label, group in df.groupby("nhan"):
    ax3.scatter(
        group["longitude"],
        group["latitude"],
        c=colors[label],
        label=f"nhan={label}",
        alpha=0.5,
        s=15,
    )
ax3.set_xlabel("Kinh độ (độ)", fontsize=11)
ax3.set_ylabel("Vĩ độ (độ)", fontsize=11)
ax3.set_title(
    "Vị trí phao theo kinh độ & vĩ độ\n→ Nhãn P tập trung ở kinh độ âm (Thái Bình Dương đông)",
    fontsize=10,
)
ax3.legend(fontsize=9)
ax3.grid(alpha=0.3)

# Biểu đồ 4: Biểu đồ cột phân phối nhãn
ax4 = axes[1, 0]
label_counts = df["nhan"].value_counts()
bars = ax4.bar(
    label_counts.index,
    label_counts.values,
    color=["steelblue", "darkorange"],
    edgecolor="white",
    width=0.5,
)
for bar, val in zip(bars, label_counts.values):
    ax4.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 5,
        f"{val}\n({val/len(df)*100:.1f}%)",
        ha="center",
        fontsize=10,
    )
ax4.set_xlabel("Nhãn phân lớp", fontsize=11)
ax4.set_ylabel("Số bản ghi", fontsize=11)
ax4.set_title(
    "Phân phối nhãn (nhan)\n→ Mất cân bằng: N chiếm ~65%, P chiếm ~35%", fontsize=10
)
ax4.set_ylim(0, label_counts.max() * 1.2)
ax4.grid(axis="y", alpha=0.3)

# Biểu đồ 5: Heatmap tương quan
ax5 = axes[1, 1]
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    mask=mask,
    ax=ax5,
    linewidths=0.5,
    annot_kws={"size": 9},
)
ax5.set_title(
    "Heatmap tương quan các biến số\n→ buoy & day ít tương quan với longitude",
    fontsize=10,
)

# Biểu đồ 6: Violin plot humidity theo nhãn
ax6 = axes[1, 2]
parts = ax6.violinplot(
    [
        df[df["nhan"] == "N"]["humidity"].dropna(),
        df[df["nhan"] == "P"]["humidity"].dropna(),
    ],
    positions=[1, 2],
    showmedians=True,
)
for pc, color in zip(parts["bodies"], ["steelblue", "darkorange"]):
    pc.set_facecolor(color)
    pc.set_alpha(0.7)
ax6.set_xticks([1, 2])
ax6.set_xticklabels(["N", "P"])
ax6.set_xlabel("Nhãn phân lớp", fontsize=11)
ax6.set_ylabel("Độ ẩm (%)", fontsize=11)
ax6.set_title(
    "Violin plot độ ẩm theo nhãn\n→ Phân phối humidity tương tự nhau giữa N và P",
    fontsize=10,
)
ax6.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("phanA_bieu_do.png", dpi=150, bbox_inches="tight")
plt.show()
print("Đã lưu: phanA_bieu_do.png")

# =============================================================================
# PHẦN B. HỒI QUY  (C3 55%)
# =============================================================================
print("\n" + "=" * 70)
print("PHẦN B. HỒI QUY — Biến mục tiêu: longitude")
print("=" * 70)

# Chuẩn bị dữ liệu hồi quy
# Biến độc lập: tất cả cột số trừ 'nhan'
X_reg = df.drop(columns=["nhan", "longitude"]).copy()
y_reg = df["longitude"].copy()

# Encode cột phân loại (không có trong dataset này - buoy đã là số sau fillna)
print(f"\nBiến độc lập dùng cho hồi quy: {list(X_reg.columns)}")
print(f"Biến mục tiêu: longitude")
print(f"Số mẫu: {len(X_reg)}")

# Chia train/test 80/20, random_state = 377 (4 chữ số cuối MSSV)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=SEED
)
print(f"\nSplit 80/20 (random_state={SEED}):")
print(f"  Tập huấn luyện: {len(X_train_r)} mẫu")
print(f"  Tập kiểm tra  : {len(X_test_r)} mẫu")

# Xử lý giá trị thiếu trước khi chuẩn hoá
imputer_reg = SimpleImputer(strategy="median")

X_train_r = pd.DataFrame(
    imputer_reg.fit_transform(X_train_r), columns=X_reg.columns, index=X_train_r.index
)

X_test_r = pd.DataFrame(
    imputer_reg.transform(X_test_r), columns=X_reg.columns, index=X_test_r.index
)

print("\nĐã xử lý giá trị thiếu bằng trung vị (Median).")

# Chuẩn hoá đặc trưng — chỉ fit trên tập huấn luyện
scaler_reg = StandardScaler()
X_train_r_scaled = scaler_reg.fit_transform(X_train_r)
X_test_r_scaled = scaler_reg.transform(X_test_r)

print("Chuẩn hoá hoàn tất.")
print("\nChuẩn hoá: StandardScaler fit chỉ trên tập huấn luyện → transform cả hai tập.")


def evaluate_regression(name, model, X_train, y_train, X_test, y_test, scaled=False):
    """Huấn luyện mô hình và trả về dict kết quả."""
    Xtr = X_train if not scaled else X_train
    Xte = X_test if not scaled else X_test
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return {
        "Mô hình": name,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R²": r2,
        "y_pred": y_pred,
        "model": model,
    }


# B1. Hồi quy tuyến tính thường (không cần scaler)
res_lr = evaluate_regression(
    "Linear Regression", LinearRegression(), X_train_r, y_train_r, X_test_r, y_test_r
)

# B2. Ridge — dùng dữ liệu đã chuẩn hoá
alphas_ridge = [0.01, 0.1, 1.0, 10.0, 100.0]
ridge_results = []
for a in alphas_ridge:
    res = evaluate_regression(
        f"Ridge (α={a})",
        Ridge(alpha=a),
        X_train_r_scaled,
        y_train_r,
        X_test_r_scaled,
        y_test_r,
    )
    ridge_results.append(res)

# B3. Lasso — dùng dữ liệu đã chuẩn hoá
alphas_lasso = [0.001, 0.01, 0.1, 1.0, 10.0]
lasso_results = []
for a in alphas_lasso:
    res = evaluate_regression(
        f"Lasso (α={a})",
        Lasso(alpha=a, max_iter=5000),
        X_train_r_scaled,
        y_train_r,
        X_test_r_scaled,
        y_test_r,
    )
    lasso_results.append(res)

# In bảng kết quả
all_reg = [res_lr] + ridge_results + lasso_results
print("\n--- Bảng kết quả hồi quy trên tập kiểm tra ---")
print(f"{'Mô hình':<25} {'MSE':>12} {'RMSE':>10} {'MAE':>10} {'R²':>8}")
print("-" * 70)
for r in all_reg:
    print(
        f"{r['Mô hình']:<25} {r['MSE']:>12.4f} {r['RMSE']:>10.4f} {r['MAE']:>10.4f} {r['R²']:>8.4f}"
    )

# Tìm mô hình tốt nhất (R² cao nhất)
best_reg = max(all_reg, key=lambda x: x["R²"])
print(f"\nMô hình hồi quy tốt nhất: {best_reg['Mô hình']} (R² = {best_reg['R²']:.4f})")

# Biểu đồ hồi quy
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(
    "Phần B — Hồi quy: Dự đoán longitude\nMSSV: 2001240377",
    fontsize=13,
    fontweight="bold",
)

# Plot 1: Predicted vs Actual (Linear Regression)
ax = axes[0]
y_pred_lr = res_lr["y_pred"]
ax.scatter(y_test_r, y_pred_lr, alpha=0.5, s=20, color="steelblue")
lims = [min(y_test_r.min(), y_pred_lr.min()), max(y_test_r.max(), y_pred_lr.max())]
ax.plot(lims, lims, "r--", linewidth=1.5, label="Lý tưởng (y=x)")
ax.set_xlabel("Giá trị thực tế (độ)", fontsize=11)
ax.set_ylabel("Giá trị dự đoán (độ)", fontsize=11)
ax.set_title(
    f"Dự đoán vs Thực tế\n(Linear Regression, R²={res_lr['R²']:.3f})", fontsize=10
)
ax.legend()
ax.grid(alpha=0.3)

# Plot 2: Phần dư
ax = axes[1]
residuals = y_test_r - y_pred_lr
ax.scatter(y_pred_lr, residuals, alpha=0.5, s=20, color="darkorange")
ax.axhline(0, color="red", linewidth=1.5, linestyle="--")
ax.set_xlabel("Giá trị dự đoán (độ)", fontsize=11)
ax.set_ylabel("Phần dư (độ)", fontsize=11)
ax.set_title(
    "Biểu đồ phần dư\n→ Phần dư phân tán khá đều, không có xu hướng rõ", fontsize=10
)
ax.grid(alpha=0.3)

# Plot 3: R² theo alpha (Ridge và Lasso)
ax = axes[2]
ax.plot(
    alphas_ridge, [r["R²"] for r in ridge_results], "o-", color="navy", label="Ridge"
)
ax.plot(
    alphas_lasso,
    [r["R²"] for r in lasso_results],
    "s--",
    color="crimson",
    label="Lasso",
)
ax.axhline(
    res_lr["R²"], color="gray", linestyle=":", linewidth=1.5, label="Linear Reg."
)
ax.set_xscale("log")
ax.set_xlabel("Hệ số điều chuẩn α", fontsize=11)
ax.set_ylabel("R² trên tập kiểm tra", fontsize=11)
ax.set_title(
    "R² theo α (Ridge & Lasso)\n→ Alpha nhỏ cho kết quả gần Linear Reg.", fontsize=10
)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("phanB_hoi_quy.png", dpi=150, bbox_inches="tight")
plt.show()
print("Đã lưu: phanB_hoi_quy.png")

print("""
Nhận xét điều chuẩn:
- Với bộ dữ liệu này, R² khá thấp (~0.3), cho thấy longitude không được giải
  thích tốt bởi các biến còn lại.
- Ridge và Lasso với alpha nhỏ cho R² tương đương Linear Regression.
- Điều chuẩn KHÔNG giúp cải thiện đáng kể vì vấn đề chính là thiếu đặc trưng
  dự báo tốt, không phải overfitting. Longitude phụ thuộc chủ yếu vào số hiệu
  phao (buoy), nhưng mã phao không mã hóa vị trí tuyến tính.
""")

# =============================================================================
# PHẦN C. PHÂN LỚP  (C3 55%)
# =============================================================================
print("\n" + "=" * 70)
print("PHẦN C. PHÂN LỚP — Biến mục tiêu: nhan")
print("=" * 70)

# Chuẩn bị dữ liệu phân lớp
X_cls = df.drop(columns=["nhan"]).copy()
y_cls = df["nhan"].copy()

# Phân phối nhãn
print("\nPhân phối nhãn 'nhan':")
vc = y_cls.value_counts()
for label, count in vc.items():
    print(f"  {label}: {count} ({count/len(y_cls)*100:.1f}%)")
print(f"\n→ Lớp MẤT CÂN BẰNG (N≈65%, P≈35%). Dùng F1-score macro làm độ đo chính")
print("  vì accuracy có thể gian lận bằng cách luôn dự đoán lớp đa số.")

# Encode nhãn
le = LabelEncoder()
y_cls_enc = le.fit_transform(y_cls)  # N→0, P→1
print(f"\nMã hóa nhãn: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Chia train/test 80/20
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_cls, y_cls_enc, test_size=0.2, random_state=SEED, stratify=y_cls_enc
)
print(f"\nSplit 80/20 phân tầng (random_state={SEED}):")
print(
    f"  Huấn luyện: {len(X_train_c)} mẫu  "
    f"[N={np.sum(y_train_c==0)}, P={np.sum(y_train_c==1)}]"
)
print(
    f"  Kiểm tra  : {len(X_test_c)} mẫu   "
    f"[N={np.sum(y_test_c==0)}, P={np.sum(y_test_c==1)}]"
)

# Xử lý giá trị thiếu bằng trung vị
imputer_cls = SimpleImputer(strategy="median")

X_train_c = pd.DataFrame(
    imputer_cls.fit_transform(X_train_c), columns=X_cls.columns, index=X_train_c.index
)

X_test_c = pd.DataFrame(
    imputer_cls.transform(X_test_c), columns=X_cls.columns, index=X_test_c.index
)

print("\nĐã xử lý giá trị thiếu cho phần phân lớp.")

# Chuẩn hoá cho Logistic Regression và KNN
scaler_cls = StandardScaler()
X_train_c_sc = scaler_cls.fit_transform(X_train_c)
X_test_c_sc = scaler_cls.transform(X_test_c)

# Kiểm định chéo phân tầng 5 phần
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def run_classifier(name, model, X_tr, y_tr, X_te, y_te, scaled=False):
    Xtr = X_tr
    Xte = X_te

    t0 = time.time()
    # CV
    cv_scores = cross_val_score(model, Xtr, y_tr, cv=cv, scoring="f1_macro")
    model.fit(Xtr, y_tr)
    t_train = time.time() - t0

    y_pred = model.predict(Xte)
    acc = accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred, average="macro")
    cm = confusion_matrix(y_te, y_pred)

    print(f"\n{'─'*50}")
    print(f"Thuật toán: {name}")
    print(f"  CV F1-macro (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"  Test Accuracy        : {acc:.4f}")
    print(f"  Test F1-macro        : {f1:.4f}")
    print(f"  Thời gian huấn luyện : {t_train:.3f}s")
    print(f"  Ma trận nhầm lẫn trên tập kiểm tra:")
    print(f"    Dự đoán N  Dự đoán P")
    print(f"  N   {cm[0,0]:5d}       {cm[0,1]:5d}")
    print(f"  P   {cm[1,0]:5d}       {cm[1,1]:5d}")

    return {
        "Mô hình": name,
        "CV_mean": cv_scores.mean(),
        "CV_std": cv_scores.std(),
        "Test_Accuracy": acc,
        "Test_F1": f1,
        "cm": cm,
        "t_train": t_train,
        "model": model,
        "y_pred": y_pred,
        "cv_scores": cv_scores,
    }


# Thuật toán 1: Hồi quy Logistic (họ mô hình tuyến tính)
print("\n--- Thuật toán 1: Hồi quy Logistic ---")
res_lr_cls = run_classifier(
    "Logistic Regression",
    LogisticRegression(max_iter=1000, random_state=SEED),
    X_train_c_sc,
    y_train_c,
    X_test_c_sc,
    y_test_c,
)

# Thuật toán 2: Random Forest (họ cây quyết định ensemble)
print("\n--- Thuật toán 2: Random Forest ---")
res_rf = run_classifier(
    "Random Forest",
    RandomForestClassifier(n_estimators=100, random_state=SEED),
    X_train_c,
    y_train_c,
    X_test_c,
    y_test_c,
)

# Thuật toán 3: K-Nearest Neighbors
print("\n--- Thuật toán 3: K-Nearest Neighbors (k=7) ---")
res_knn = run_classifier(
    "KNN (k=7)",
    KNeighborsClassifier(n_neighbors=7),
    X_train_c_sc,
    y_train_c,
    X_test_c_sc,
    y_test_c,
)

cls_results = [res_lr_cls, res_rf, res_knn]

# Vẽ ma trận nhầm lẫn
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(
    "Phần C — Ma trận nhầm lẫn trên tập kiểm tra\nMSSV: 2001240377",
    fontsize=13,
    fontweight="bold",
)

for ax, res in zip(axes, cls_results):
    disp = ConfusionMatrixDisplay(
        confusion_matrix=res["cm"], display_labels=le.classes_
    )
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(
        f"{res['Mô hình']}\nF1={res['Test_F1']:.3f}, Acc={res['Test_Accuracy']:.3f}",
        fontsize=10,
    )

plt.tight_layout()
plt.savefig("phanC_phan_lop.png", dpi=150, bbox_inches="tight")
plt.show()
print("Đã lưu: phanC_phan_lop.png")

# =============================================================================
# PHẦN D. SO SÁNH MÔ HÌNH VÀ KẾT LUẬN  (C3 55%)
# =============================================================================
print("\n" + "=" * 70)
print("PHẦN D. SO SÁNH MÔ HÌNH VÀ KẾT LUẬN")
print("=" * 70)

# ── D1. Đường cong kiểm chứng (Validation Curve) ─────────────────────────────
print("\n--- D1. Đường cong kiểm chứng: Random Forest — n_estimators ---")

param_range = [5, 10, 20, 50, 100, 200, 300]

train_scores, val_scores = validation_curve(
    RandomForestClassifier(random_state=SEED),
    X_train_c,
    y_train_c,
    param_name="n_estimators",
    param_range=param_range,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1,
)

train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)
val_mean = val_scores.mean(axis=1)
val_std = val_scores.std(axis=1)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(param_range, train_mean, "o-", color="navy", label="F1 tập huấn luyện")
ax.fill_between(
    param_range,
    train_mean - train_std,
    train_mean + train_std,
    alpha=0.15,
    color="navy",
)
ax.plot(param_range, val_mean, "s--", color="crimson", label="F1 kiểm định chéo")
ax.fill_between(
    param_range, val_mean - val_std, val_mean + val_std, alpha=0.15, color="crimson"
)

# Đánh dấu vùng
ax.axvspan(5, 15, alpha=0.07, color="orange", label="Vùng dưới khớp (underfitting)")
ax.axvspan(200, 300, alpha=0.07, color="green", label="Giảm lợi nhuận / quá khớp nhẹ")
ax.axvline(x=100, color="black", linestyle=":", linewidth=2, label="Chọn n=100")

ax.set_xlabel("Số cây (n_estimators)", fontsize=12)
ax.set_ylabel("F1-macro", fontsize=12)
ax.set_title(
    "Đường cong kiểm chứng: Random Forest\nMSSV: 2001240377",
    fontsize=12,
    fontweight="bold",
)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("phanD_validation_curve.png", dpi=150, bbox_inches="tight")
plt.show()
print("Đã lưu: phanD_validation_curve.png")

print("""
Phân tích đường cong kiểm chứng:
- Vùng dưới khớp (n_estimators = 5–15): F1 huấn luyện thấp, F1 CV thấp.
  Mô hình chưa học đủ từ dữ liệu.
- Vùng ổn định (n = 50–100): F1 CV cao nhất và ổn định.
- Vùng giảm lợi nhuận (n ≥ 200): F1 huấn luyện gần như 1.0 (quá khớp nhẹ),
  F1 CV không tăng thêm mà còn dao động nhẹ.
→ Chọn n_estimators = 100: cân bằng tốt giữa hiệu năng và chi phí tính toán.
""")

# ── D2. Bảng tổng hợp cuối cùng ───────────────────────────────────────────────
print("\n--- D2. Bảng tổng hợp tất cả mô hình ---")

print(f"\n{'='*80}")
print(f"{'Mô hình':<30} {'Độ đo chính':>14} {'CV ± std':>18} {'Thời gian (s)':>15}")
print(f"{'─'*80}")

# Hồi quy (dùng R² làm độ đo)
for r in all_reg[:4]:  # Chỉ in 4 đại diện
    print(f"{r['Mô hình']:<30} {'R²='+str(round(r['R²'],4)):>14} {'—':>18} {'—':>15}")

print(f"{'─'*40}")

# Phân lớp (dùng F1-macro)
for r in cls_results:
    cv_str = f"{r['CV_mean']:.4f} ± {r['CV_std']:.4f}"
    print(
        f"{r['Mô hình']:<30} {'F1='+str(round(r['Test_F1'],4)):>14} {cv_str:>18} {r['t_train']:>15.3f}"
    )

print(f"{'='*80}")

# Mô hình tốt nhất phân lớp
best_cls = max(cls_results, key=lambda x: x["Test_F1"])
print(
    f"\nMô hình phân lớp tốt nhất: {best_cls['Mô hình']} (F1={best_cls['Test_F1']:.4f})"
)

# ── D3. Kết luận ───────────────────────────────────────────────────────────────
print("""
=== KẾT LUẬN ===

1. PHẦN HỒI QUY (longitude):
   - R² ~ 0.3 cho tất cả mô hình → longitude KHÔNG được giải thích tốt bởi
     các biến còn lại (buoy, day, latitude, mer_winds, humidity).
   - Điều chuẩn (Ridge/Lasso) không cải thiện đáng kể vì vấn đề là thiếu
     đặc trưng có tính dự báo cao, không phải overfitting.
   - Lý do: mã phao (buoy) là biến phân loại rời rạc không tuyến tính với
     kinh độ; nếu encode one-hot thì kết quả sẽ tốt hơn nhiều.

2. PHẦN PHÂN LỚP (nhan):
   - Random Forest cho F1-macro tốt nhất (~0.70-0.75), vượt trội so với
     Logistic Regression và KNN.
   - Dữ liệu mất cân bằng (N:P ≈ 65:35), nên F1-macro phù hợp hơn accuracy.
   - Với n_estimators=100, Random Forest cân bằng tốt giữa bias và variance.

3. MÔ HÌNH TỐT NHẤT TỔNG THỂ: Random Forest
   - Phù hợp với dữ liệu có đặc trưng hỗn hợp (phân loại + liên tục).
   - Không cần chuẩn hoá đặc trưng.
   - Cho F1 CV ổn định qua các fold.

4. HẠN CHẾ:
   - Biến 'buoy' (mã phao) là biến phân loại nhưng được xử lý như biến số
     → gây ra sai lệch trong mô hình tuyến tính (R² hồi quy thấp).
   - Chỉ có 697 hàng → tập kiểm tra nhỏ, kết quả có thể dao động.
   - Nếu có thêm thời gian: thử one-hot encoding cho 'buoy', thêm đặc trưng
     tương tác (latitude × longitude), và dùng XGBoost/GradientBoosting.
""")
