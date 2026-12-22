"""Kiểm thử khói cho ứng dụng web: mọi endpoint trả lời đúng (cần đã chạy experiments/chay.py)."""
import sys
import time
from pathlib import Path

import pytest

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC))

if not (GOC / "app" / "models" / "meta.json").exists():
    pytest.skip("Chưa huấn luyện mô hình cho app (python experiments/chay.py --tat-ca)",
                allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

KHACH = TestClient(app)


@pytest.mark.parametrize("url", ["/api/health", "/api/thong_ke", "/api/mau", "/api/mo_hinh",
                                 "/api/mau_kiem_tra", "/api/pca?k=3&phep=lda",
                                 "/api/pca?k=8&phep=pca", "/api/results", "/api/co_rut/duong",
                                 "/api/co_rut/ban_do?delta=1.5", "/api/co_rut/nham_lan?delta=2",
                                 "/", "/static/js/app.js"])
def test_get(url):
    assert KHACH.get(url).status_code == 200


def test_thong_ke_dong():
    tk = KHACH.get("/api/thong_ke").json()
    assert tk["so_mau"] == 1484 and tk["so_dac_trung"] == 8 and tk["so_lop"] == 10


def test_du_doan_du_mo_hinh():
    kq = KHACH.post("/api/du_doan", json={"chi_so": 0}).json()
    ten = {r["mo_hinh"] for r in kq["ket_qua"]}
    assert {"da_so", "nsc", "nc_sklearn", "lda_nsc"} <= ten
    for r in kq["ket_qua"]:
        assert abs(sum(r["xac_suat"].values()) - 1) < 1e-6


def test_du_doan_loi_dau_vao():
    assert KHACH.post("/api/du_doan", json={"gia_tri": [0.1, 0.2]}).status_code == 400


def test_huan_luyen_nen_va_dung():
    assert KHACH.post("/api/train", json={"delta": 0.3, "so_lan": 1, "cham_ms": 0}).status_code == 200
    for _ in range(100):
        s = KHACH.get("/api/train/status").json()
        if s["trang_thai"] != "dang_chay":
            break
        time.sleep(0.1)
    assert s["trang_thai"] == "xong" and s["ket_qua"]["so_lan_do"] == 5
