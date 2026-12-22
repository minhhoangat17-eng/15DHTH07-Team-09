"""Hướng mở rộng (chiều sâu): bộ lấy mẫu lại tự viết, ba chế độ, có hạt giống.

- "tang"       : lấy mẫu lặp lại (có hoàn lại) các lớp nhỏ cho tới cỡ lớp lớn nhất
- "giam"       : bớt các lớp đông xuống cỡ TRUNG VỊ của các lớp (không giảm tới 4 mẫu
                 như ERL, vì như vậy sẽ vứt đi > 97% dữ liệu)
- "lang_gieng" : sinh mẫu tổng hợp theo láng giềng (ý tưởng SMOTE, Chawla 2002):
                 x_moi = x + u (x_lang_gieng - x), u ~ U(0, 1), láng giềng cùng lớp.
                 GIỚI HẠN: lớp ERL chỉ có 4 mẫu trong tập huấn luyện -> mọi mẫu mới nằm
                 trên 6 đoạn thẳng nối 4 điểm, gần như là nhân bản.

CHỈ được gọi trên tập huấn luyện của từng fold. Lấy mẫu lại trước khi chia là rò rỉ.
"""
import numpy as np


def lay_mau_lai(X, y, che_do, hat_giong, k_lang_gieng=5):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    rng = np.random.default_rng(hat_giong)
    lop, dem = np.unique(y, return_counts=True)
    if che_do == "tang":
        dich = {c: dem.max() for c in lop}
    elif che_do == "giam":
        tv = int(np.median(dem))
        dich = {c: min(n, tv) for c, n in zip(lop, dem)}
    elif che_do == "lang_gieng":
        dich = {c: dem.max() for c in lop}
    else:
        raise ValueError(che_do)

    X_moi, y_moi = [], []
    for c, n in zip(lop, dem):
        idx = np.flatnonzero(y == c)
        muc_tieu = dich[c]
        if che_do == "giam":
            chon = rng.choice(idx, size=muc_tieu, replace=False)
            X_moi.append(X[chon]); y_moi.append(y[chon])
            continue
        X_moi.append(X[idx]); y_moi.append(y[idx])
        thieu = muc_tieu - n
        if thieu <= 0:
            continue
        if che_do == "tang" or n < 2:
            chon = rng.choice(idx, size=thieu, replace=True)
            X_moi.append(X[chon]); y_moi.append(y[chon])
        else:
            Xc = X[idx]
            k = min(k_lang_gieng, n - 1)
            d2 = ((Xc[:, None, :] - Xc[None, :, :]) ** 2).sum(-1)
            np.fill_diagonal(d2, np.inf)
            lang_gieng = np.argsort(d2, axis=1)[:, :k]
            goc = rng.integers(n, size=thieu)
            ban = lang_gieng[goc, rng.integers(k, size=thieu)]
            u = rng.random((thieu, 1))
            X_moi.append(Xc[goc] + u * (Xc[ban] - Xc[goc]))
            y_moi.append(np.full(thieu, c))
    return np.vstack(X_moi), np.concatenate(y_moi)
