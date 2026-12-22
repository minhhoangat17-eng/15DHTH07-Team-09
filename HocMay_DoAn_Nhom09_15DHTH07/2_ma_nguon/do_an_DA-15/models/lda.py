"""B5. LDA Fisher đa lớp, tự viết (phép CHIẾU có giám sát).

    S_W = Σ_c Σ_{x∈c} (x - m_c)(x - m_c)ᵀ        tán xạ trong lớp
    S_B = Σ_c n_c (m_c - m)(m_c - m)ᵀ           tán xạ giữa lớp
    S_B w = λ S_W w                             bài toán trị riêng TỔNG QUÁT

rank(S_B) <= C - 1 và mọi trục nằm trong R^p, nên số chiều tối đa = min(C - 1, p).
Yeast: C = 10, p = 8 -> trần THẬT là 8, không phải 9. Đây là tính chất của bài toán.
"""
import numpy as np
from scipy.linalg import eigh


class LDAFisher:
    def __init__(self, k=None, chinh_quy=1e-8):
        self.k = k
        self.chinh_quy = chinh_quy

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n, p = X.shape
        C = len(self.classes_)
        self.k_toi_da_ = min(C - 1, p)
        k = self.k_toi_da_ if self.k is None else int(self.k)
        if k < 1:
            raise ValueError("k phải >= 1")
        self.k_ = min(k, self.k_toi_da_)          # không bao giờ vượt min(C-1, p)
        self.tam_ = X.mean(axis=0)
        Sw = np.zeros((p, p))
        Sb = np.zeros((p, p))
        for c in self.classes_:
            Xc = X[y == c]
            mc = Xc.mean(axis=0)
            D = Xc - mc
            Sw += D.T @ D
            Sb += len(Xc) * np.outer(mc - self.tam_, mc - self.tam_)
        Sw += self.chinh_quy * np.trace(Sw) / p * np.eye(p)   # ổn định số học rất nhẹ
        tri, vec = eigh(Sb, Sw)                    # tăng dần
        thu_tu = np.argsort(tri)[::-1]
        self.tri_rieng_ = np.clip(tri[thu_tu], 0, None)
        self.vec_rieng_ = vec[:, thu_tu]
        self.W_ = self.vec_rieng_[:, :self.k_]
        tong = self.tri_rieng_[:self.k_toi_da_].sum()
        self.ty_le_phan_biet_ = self.tri_rieng_[:self.k_toi_da_] / tong if tong > 0 else \
            np.zeros(self.k_toi_da_)
        self.S_W_, self.S_B_ = Sw, Sb
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.tam_) @ self.W_

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)
