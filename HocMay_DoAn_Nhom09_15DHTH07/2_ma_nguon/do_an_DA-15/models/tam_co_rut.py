"""B4. Bộ phân lớp TÂM LỚP CO RÚT (Nearest Shrunken Centroids), tự viết bằng NumPy.

Theo Tibshirani, Hastie, Narasimhan, Chu (PNAS 2002):

    x̄_i        tâm chung của đặc trưng i
    x̄_ik       tâm lớp k ở đặc trưng i
    s_i         độ lệch chuẩn gộp trong lớp: s_i² = Σ_k Σ_{j∈k} (x_ij - x̄_ik)² / (n - K)
    s_0         median(s_i), hằng số ổn định (tránh chia cho s_i quá nhỏ, vd cột erl)
    m_k         sqrt(1/n_k - 1/n)  -> lớp càng ít mẫu, m_k càng LỚN
    d_ik        (x̄_ik - x̄_i) / (m_k (s_i + s_0))          độ lệch chuẩn hoá
    d'_ik       sign(d_ik) * max(0, |d_ik| - Δ)            ngưỡng mềm
    x̄'_ik       x̄_i + m_k (s_i + s_0) d'_ik                 tâm đã co

Điểm số phân lớp: δ_k(x) = Σ_i (x_i - x̄'_ik)² / (s_i + s_0)² - 2 log π_k, chọn k nhỏ nhất.
Mặc định dung_tien_nghiem=False nghĩa là tiên nghiệm ĐỀU π_k = 1/K (số hạng log là hằng
số nên bỏ được) - khớp với độ đo chính macro-F1; True dùng π_k = n_k / n.

Vì m_k lớn khi lớp nhỏ, cùng một độ lệch thô x̄_ik - x̄_i cho ra |d_ik| NHỎ hơn ở lớp
hiếm -> lớp hiếm bị kéo về tâm chung trước (tin ít hơn vào trung bình của 5 mẫu).

Hai cờ để kiểm chứng với sklearn.neighbors.NearestCentroid(shrink_threshold=Δ), vốn
dùng khoảng cách Euclid thường và không có tiên nghiệm:
    dung_tien_nghiem=False, chuan_hoa_khoang_cach=False  -> trùng khớp sklearn.
"""
import numpy as np


class TamLopCoRut:
    def __init__(self, delta=0.0, dung_tien_nghiem=False, chuan_hoa_khoang_cach=True):
        self.delta = float(delta)
        self.dung_tien_nghiem = dung_tien_nghiem
        self.chuan_hoa_khoang_cach = chuan_hoa_khoang_cach

    # ------------------------------------------------------------------ khớp
    def fit(self, X, y, lop=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.array(lop) if lop is not None else np.unique(y)
        n, p = X.shape
        K = len(self.classes_)
        self.n_k_ = np.array([np.sum(y == c) for c in self.classes_], dtype=float)
        if np.any(self.n_k_ == 0):
            raise ValueError("Có lớp không có mẫu nào trong tập huấn luyện.")
        self.tam_chung_ = X.mean(axis=0)
        self.tam_lop_ = np.vstack([X[y == c].mean(axis=0) for c in self.classes_])
        # độ lệch chuẩn gộp theo từng cột
        vi_tri = {c: i for i, c in enumerate(self.classes_)}
        chi_so = np.array([vi_tri[v] for v in y])
        phan_du = X - self.tam_lop_[chi_so]
        self.s_ = np.sqrt((phan_du ** 2).sum(axis=0) / (n - K))
        self.s0_ = float(np.median(self.s_))
        self.m_ = np.sqrt(1.0 / self.n_k_ - 1.0 / n)
        self.thang_ = self.m_[:, None] * (self.s_ + self.s0_)[None, :]   # K x p
        self.d_ = (self.tam_lop_ - self.tam_chung_) / self.thang_
        self.tien_nghiem_ = self.n_k_ / n
        self.so_mau_ = n
        return self

    # ------------------------------------------------------------------ co rút
    def d_co(self, delta=None):
        delta = self.delta if delta is None else float(delta)
        return np.sign(self.d_) * np.maximum(0.0, np.abs(self.d_) - delta)

    def tam_co(self, delta=None):
        return self.tam_chung_ + self.thang_ * self.d_co(delta)

    def so_dac_trung_song(self, delta=None):
        """Số cặp (lớp, đặc trưng) có d'_ik != 0. Δ = 0 -> K * p (= 80 với Yeast)."""
        return int(np.count_nonzero(self.d_co(delta)))

    def song_theo_lop(self, delta=None):
        return np.count_nonzero(self.d_co(delta), axis=1)

    def delta_tat_lop(self):
        """Với mỗi lớp: Δ nhỏ nhất làm lớp đó mất HẾT đặc trưng = max_i |d_ik|."""
        return np.abs(self.d_).max(axis=1)

    def delta_tat_het(self):
        return float(np.abs(self.d_).max())

    # ------------------------------------------------------------------ dự đoán
    def diem_so(self, X, delta=None):
        X = np.asarray(X, dtype=float)
        tam = self.tam_co(delta)
        if self.chuan_hoa_khoang_cach:
            w = 1.0 / (self.s_ + self.s0_) ** 2
        else:
            w = np.ones(X.shape[1])
        # ||x - c||²_w = Σ w x² - 2 Σ w x c + Σ w c²
        diem = (X ** 2) @ w[:, None] - 2.0 * X @ (tam * w).T + ((tam ** 2) * w).sum(axis=1)[None, :]
        if self.dung_tien_nghiem:
            diem = diem - 2.0 * np.log(self.tien_nghiem_)[None, :]
        return diem

    def predict(self, X, delta=None):
        return self.classes_[np.argmin(self.diem_so(X, delta), axis=1)]

    def predict_proba(self, X, delta=None):
        """Xác suất hậu nghiệm ước lượng: softmax(-δ_k / 2) (Tibshirani 2002, mục 2.3)."""
        z = -0.5 * self.diem_so(X, delta)
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------------ lưu / nạp
    def to_dict(self):
        return {"classes": self.classes_, "n_k": self.n_k_, "tam_chung": self.tam_chung_,
                "tam_lop": self.tam_lop_, "s": self.s_, "s0": np.array(self.s0_),
                "m": self.m_, "d": self.d_, "tien_nghiem": self.tien_nghiem_,
                "so_mau": np.array(self.so_mau_), "delta": np.array(self.delta)}

    @classmethod
    def from_dict(cls, t, dung_tien_nghiem=True, chuan_hoa_khoang_cach=True):
        o = cls(float(t["delta"]), dung_tien_nghiem, chuan_hoa_khoang_cach)
        o.classes_ = np.array(t["classes"]).astype(str)
        o.n_k_, o.tam_chung_, o.tam_lop_ = t["n_k"], t["tam_chung"], t["tam_lop"]
        o.s_, o.s0_, o.m_, o.d_ = t["s"], float(t["s0"]), t["m"], t["d"]
        o.tien_nghiem_, o.so_mau_ = t["tien_nghiem"], int(t["so_mau"])
        o.thang_ = o.m_[:, None] * (o.s_ + o.s0_)[None, :]
        return o
