"""Phần CLO1: gom các phép giảm chiều tự viết của đề tài vào một chỗ.

- LDAFisher   : phép CHIẾU có giám sát (trộn 8 cột thành tối đa 8 trục mới, mất tên cột)
- PCA_SVD     : phép CHIẾU không giám sát (đối chứng thứ ba)
- TamLopCoRut : phép CHỌN (giữ tên cột, tắt cột không giúp phân biệt một lớp)
- ChieuRoiCoRut: kết hợp hai lối - chiếu LDA trước rồi co rút trên không gian đã chiếu.
  Cách này đánh mất khả năng đọc tên đặc trưng vì "đặc trưng" bị tắt giờ là trục LDA.
"""
import numpy as np

from models.lda import LDAFisher
from models.pca import PCA_SVD
from models.tam_co_rut import TamLopCoRut

__all__ = ["LDAFisher", "PCA_SVD", "TamLopCoRut", "ChieuRoiCoRut", "tao_bo_chieu"]


def tao_bo_chieu(ten, k):
    if ten == "lda":
        return LDAFisher(k)
    if ten == "pca":
        return PCA_SVD(k)
    raise ValueError(ten)


class ChieuRoiCoRut:
    """Bộ chiếu (LDA/PCA, k chiều) + tâm lớp co rút trên không gian chiếu."""

    def __init__(self, ten_chieu="lda", k=8, delta=0.0, dung_tien_nghiem=False):
        self.ten_chieu, self.k, self.delta = ten_chieu, k, delta
        self.dung_tien_nghiem = dung_tien_nghiem

    def fit(self, X, y, lop=None):
        self.chieu_ = tao_bo_chieu(self.ten_chieu, self.k).fit(X, y)
        Z = self.chieu_.transform(X)
        self.nsc_ = TamLopCoRut(self.delta, self.dung_tien_nghiem).fit(Z, y, lop=lop)
        self.classes_ = self.nsc_.classes_
        return self

    def predict(self, X, delta=None):
        return self.nsc_.predict(self.chieu_.transform(X), delta)

    def predict_proba(self, X, delta=None):
        return self.nsc_.predict_proba(self.chieu_.transform(X), delta)
