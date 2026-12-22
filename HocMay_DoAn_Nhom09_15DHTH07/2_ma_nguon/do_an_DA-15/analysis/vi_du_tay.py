"""Ví dụ minh hoạ tính tay (bắt buộc trong báo cáo): 6 protein, 3 lớp, 2 đặc trưng đã chuẩn
hoá, lớp C chỉ có 1 mẫu. In từng bước để chép vào báo cáo, và đối chiếu với mã tự viết.

    python analysis/vi_du_tay.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from models.lda import LDAFisher  # noqa: E402
from models.tam_co_rut import TamLopCoRut  # noqa: E402

X = np.array([[-1.0, 0.5], [-0.6, 0.9], [-1.4, 0.1],   # lớp A (3 mẫu)
              [0.8, -0.6], [1.2, -1.0],                # lớp B (2 mẫu)
              [0.0, 1.2]])                             # lớp C (1 mẫu)
y = np.array(["A", "A", "A", "B", "B", "C"])
x_moi = np.array([-1.0, 1.3])
DELTA = 0.5
np.set_printoptions(precision=4, suppress=True)


def main():
    lop = np.unique(y)
    n, K = len(y), len(lop)
    print("(a) Tâm chung, tâm lớp, độ lệch chuẩn gộp")
    xbar = X.mean(0)
    print(f"  tâm chung x̄ = {xbar}")
    tam = {c: X[y == c].mean(0) for c in lop}
    for c in lop:
        print(f"  tâm lớp {c} (n={np.sum(y == c)}) = {tam[c]}")
    ss = sum(((X[y == c] - tam[c]) ** 2).sum(0) for c in lop)
    print(f"  tổng bình phương trong lớp theo cột = {ss}")
    s = np.sqrt(ss / (n - K))
    s0 = np.median(s)
    print(f"  s_i = sqrt(SS / (n - K)) = sqrt(SS / {n - K}) = {s}")
    print(f"  s0 = median(s_i) = {s0:.4f}  ->  s_i + s0 = {s + s0}")
    m = {c: np.sqrt(1 / np.sum(y == c) - 1 / n) for c in lop}
    print("  m_k = sqrt(1/n_k - 1/n): " + ", ".join(f"{c}: {v:.4f}" for c, v in m.items()))

    print("\n(b) Độ lệch chuẩn hoá d_ik = (x̄_ik - x̄_i) / (m_k (s_i + s0))")
    d = {c: (tam[c] - xbar) / (m[c] * (s + s0)) for c in lop}
    for c in lop:
        print(f"  {c}: d = {d[c]}")

    print(f"\n(c) Ngưỡng mềm với Δ = {DELTA}: d' = sign(d) max(0, |d| - Δ)")
    d_co = {c: np.sign(d[c]) * np.maximum(0, np.abs(d[c]) - DELTA) for c in lop}
    for c in lop:
        bi_keo = [f"x{j + 1}" for j in range(2) if d_co[c][j] == 0]
        print(f"  {c}: d' = {d_co[c]}   ô bị kéo về 0: {bi_keo or 'không'}")
    tam_co = {c: xbar + m[c] * (s + s0) * d_co[c] for c in lop}
    for c in lop:
        print(f"  tâm đã co {c} = {tam_co[c]}")
    w = 1 / (s + s0) ** 2
    for ten, T in (("Δ = 0", tam), (f"Δ = {DELTA}", tam_co)):
        diem = {c: float(np.sum(w * (x_moi - T[c]) ** 2)) for c in lop}
        print(f"  mẫu mới {x_moi}, {ten}: điểm δ_k = " +
              ", ".join(f"{c}: {v:.4f}" for c, v in diem.items()) +
              f"  -> gán lớp {min(diem, key=diem.get)}")

    # đối chiếu mã tự viết
    for dl in (0.0, DELTA):
        mh = TamLopCoRut(dl).fit(X, y)
        print(f"  [kiểm] TamLopCoRut(Δ={dl}).predict = {mh.predict(x_moi[None])[0]}, "
              f"ô sống = {mh.so_dac_trung_song()}")

    print("\n(d) LDA Fisher: S_W, S_B, trục thứ nhất, chiếu 6 điểm")
    Sw = sum((X[y == c] - tam[c]).T @ (X[y == c] - tam[c]) for c in lop)
    Sb = sum(np.sum(y == c) * np.outer(tam[c] - xbar, tam[c] - xbar) for c in lop)
    print(f"  S_W =\n{Sw}\n  S_B =\n{Sb}")
    tri, vec = eigh(Sb, Sw)
    i = np.argmax(tri)
    w1 = vec[:, i] / np.linalg.norm(vec[:, i])
    print(f"  trị riêng của S_W^-1 S_B = {np.sort(tri)[::-1]}  (tối đa min(K-1, p) = 2 trục)")
    print(f"  trục LDA 1 (chuẩn hoá độ dài 1) w1 = {w1}")
    z = (X - xbar) @ w1
    for xi, yi, zi in zip(X, y, z):
        print(f"    {yi} {xi} -> z = {zi:+.4f}")
    print(f"    mẫu mới {x_moi} -> z = {(x_moi - xbar) @ w1:+.4f}")
    w_ma = LDAFisher(1).fit(X, y).W_[:, 0]
    print(f"  [kiểm] |cos(w1, LDAFisher)| = {abs(w1 @ w_ma) / np.linalg.norm(w_ma):.6f}")
    print("  So sánh: co rút trả lời 'ở lớp C, đặc trưng nào còn tiếng nói' bằng TÊN cột (x1/x2);"
          f" trục LDA z = {w1[0]:+.3f}·x1 {w1[1]:+.3f}·x2 trộn cả hai cột nên mất tên gọi.")


if __name__ == "__main__":
    main()
