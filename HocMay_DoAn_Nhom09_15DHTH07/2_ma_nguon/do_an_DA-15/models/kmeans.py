"""K-means tự viết (thuật toán Lloyd, khởi tạo k-means++) cho phần gom cụm đối chứng."""
import numpy as np


def _khoang_cach_binh_phuong(X, C):
    return (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]


def khoi_tao_kmeanspp(X, k, rng):
    n = X.shape[0]
    tam = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(_khoang_cach_binh_phuong(X, np.array(tam)), axis=1)
        d2 = np.clip(d2, 0, None)
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        tam.append(X[rng.choice(n, p=p)])
    return np.array(tam)


class KMeansTuViet:
    def __init__(self, k=10, so_lan_khoi_tao=10, so_vong=300, dung_sai=1e-6, hat_giong=0,
                 tam_ban_dau=None):
        self.k, self.so_lan_khoi_tao, self.so_vong = k, so_lan_khoi_tao, so_vong
        self.dung_sai, self.hat_giong, self.tam_ban_dau = dung_sai, hat_giong, tam_ban_dau

    def _chay_mot_lan(self, X, tam):
        for vong in range(self.so_vong):
            nhan = np.argmin(_khoang_cach_binh_phuong(X, tam), axis=1)
            tam_moi = tam.copy()
            for j in range(self.k):
                if np.any(nhan == j):
                    tam_moi[j] = X[nhan == j].mean(axis=0)
            dich = np.sum((tam_moi - tam) ** 2)
            tam = tam_moi
            if dich <= self.dung_sai:
                break
        nhan = np.argmin(_khoang_cach_binh_phuong(X, tam), axis=1)
        quan_tinh = float(np.sum((X - tam[nhan]) ** 2))
        return tam, nhan, quan_tinh, vong + 1

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.hat_giong)
        tot = None
        lan = 1 if self.tam_ban_dau is not None else self.so_lan_khoi_tao
        for _ in range(lan):
            tam0 = np.array(self.tam_ban_dau, dtype=float) if self.tam_ban_dau is not None \
                else khoi_tao_kmeanspp(X, self.k, rng)
            kq = self._chay_mot_lan(X, tam0)
            if tot is None or kq[2] < tot[2]:
                tot = kq
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = tot
        return self

    def predict(self, X):
        return np.argmin(_khoang_cach_binh_phuong(np.asarray(X, float), self.cluster_centers_), 1)
