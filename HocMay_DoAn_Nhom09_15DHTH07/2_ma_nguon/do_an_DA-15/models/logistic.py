"""Hướng mở rộng (chiều sâu): hồi quy logistic đa lớp CÓ TRỌNG SỐ LỚP, tự viết bằng
gradient descent (toàn bộ lô).

Hàm mất mát:
    L(W, b) = (1 / Σ_i w_i) Σ_i w_{y_i} * CE(softmax(W x_i + b), y_i) + (λ / 2) ||W||²
Trọng số lớp "can_bang": w_c = n / (C * n_c), tỉ lệ nghịch với cỡ lớp -> lớp 5 mẫu
nặng gấp ~93 lần lớp 463 mẫu. Đây là can thiệp vào HÀM MỤC TIÊU, không chạm dữ liệu.
"""
import numpy as np


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class HoiQuyLogisticDaLop:
    def __init__(self, toc_do_hoc=0.5, so_vong=1500, l2=1e-3, trong_so_lop=None,
                 dung_sai=1e-7):
        self.toc_do_hoc, self.so_vong, self.l2 = toc_do_hoc, so_vong, l2
        self.trong_so_lop, self.dung_sai = trong_so_lop, dung_sai

    def _trong_so(self, y_idx, C):
        n = len(y_idx)
        if self.trong_so_lop is None:
            return np.ones(C)
        if self.trong_so_lop == "can_bang":
            dem = np.bincount(y_idx, minlength=C).astype(float)
            return n / (C * np.maximum(dem, 1))
        return np.asarray(self.trong_so_lop, dtype=float)

    def fit(self, X, y, lop=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.array(lop) if lop is not None else np.unique(y)
        vi_tri = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([vi_tri[v] for v in y])
        n, p = X.shape
        C = len(self.classes_)
        self.w_lop_ = self._trong_so(y_idx, C)
        w = self.w_lop_[y_idx]
        w = w / w.sum()
        Y = np.zeros((n, C))
        Y[np.arange(n), y_idx] = 1.0
        W = np.zeros((p, C))
        b = np.zeros(C)
        self.lich_su_mat_mat_ = []
        truoc = np.inf
        for vong in range(self.so_vong):
            P = softmax(X @ W + b)
            mat_mat = -np.sum(w * np.log(P[np.arange(n), y_idx] + 1e-12)) + \
                0.5 * self.l2 * np.sum(W ** 2)
            G = (P - Y) * w[:, None]                 # đạo hàm theo logit, đã nhân trọng số
            gW = X.T @ G + self.l2 * W
            gb = G.sum(axis=0)
            W -= self.toc_do_hoc * gW
            b -= self.toc_do_hoc * gb
            if vong % 50 == 0:
                self.lich_su_mat_mat_.append(float(mat_mat))
            if abs(truoc - mat_mat) < self.dung_sai:
                break
            truoc = mat_mat
        self.W_, self.b_, self.so_vong_da_chay_ = W, b, vong + 1
        return self

    def predict_proba(self, X):
        return softmax(np.asarray(X, dtype=float) @ self.W_ + self.b_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
