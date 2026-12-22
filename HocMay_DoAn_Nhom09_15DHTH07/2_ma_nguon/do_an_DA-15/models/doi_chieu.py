"""Bản scikit-learn CHỈ để ĐỐI CHIẾU / KIỂM CHỨNG bản tự viết (mở ra sau khi bản tự viết
đã chạy). Không phần lõi nào của đồ án gọi các hàm này; chỉ tests/ và bảng so sánh.

Tự kiểm tra: xoá file này đi, `experiments/chay.py` vẫn ra toàn bộ kết quả chính.
"""
import numpy as np


def nc_sklearn(delta):
    from sklearn.neighbors import NearestCentroid
    return NearestCentroid(shrink_threshold=(delta if delta > 0 else None))


def lda_sklearn(k):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    return LinearDiscriminantAnalysis(n_components=k, solver="eigen")


def pca_sklearn(k):
    from sklearn.decomposition import PCA
    return PCA(n_components=k)


def logistic_sklearn(l2, n, can_bang=True):
    """Cùng mục tiêu với HoiQuyLogisticDaLop: C = 1 / (λ n) khi trọng số chuẩn hoá theo n."""
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1.0 / (l2 * n), class_weight=("balanced" if can_bang else None),
                              max_iter=5000, tol=1e-10)


def f1_sklearn(y_that, y_doan, lop):
    from sklearn.metrics import f1_score
    return f1_score(y_that, y_doan, labels=list(lop), average=None, zero_division=0)


def ari_sklearn(a, b):
    from sklearn.metrics import adjusted_rand_score
    return adjusted_rand_score(a, b)


def kmeans_sklearn(k, tam_ban_dau):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, init=np.asarray(tam_ban_dau), n_init=1, max_iter=300, tol=0)
