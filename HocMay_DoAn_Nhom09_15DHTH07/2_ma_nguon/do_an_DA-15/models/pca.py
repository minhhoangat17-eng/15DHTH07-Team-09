"""B5. PCA tự viết qua SVD (phép chiếu KHÔNG nhìn nhãn, dùng làm phép so thứ ba).

    Xc = X - mean(X)                 BẮT BUỘC trừ trung bình, nếu quên thì trục thứ nhất
                                     chỉ hướng về phía trung bình chứ không theo phương sai
    Xc = U Σ Vᵀ
    thành phần chính = hàng của Vᵀ (véc-tơ trong không gian ĐẶC TRƯNG, p chiều)
    -> lấy Vt[:k], không lấy U[:, :k] (U nằm trong không gian MẪU, n chiều)
    phương sai giải thích = σ² / (n - 1)
"""
import numpy as np


class PCA_SVD:
    def __init__(self, k=None):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n, p = X.shape
        self.tam_ = X.mean(axis=0)
        U, s, Vt = np.linalg.svd(X - self.tam_, full_matrices=False)
        # cố định dấu giống sklearn (svd_flip theo U) để so sánh dễ hơn
        max_abs = np.argmax(np.abs(U), axis=0)
        dau = np.sign(U[max_abs, range(U.shape[1])])
        dau[dau == 0] = 1
        Vt = Vt * dau[:, None]
        self.k_ = min(p, n) if self.k is None else int(self.k)
        self.gia_tri_ky_di_ = s
        self.phuong_sai_ = s ** 2 / (n - 1)
        self.ty_le_phuong_sai_ = self.phuong_sai_ / self.phuong_sai_.sum()
        self.components_ = Vt[:self.k_]
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.tam_) @ self.components_.T

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.tam_
