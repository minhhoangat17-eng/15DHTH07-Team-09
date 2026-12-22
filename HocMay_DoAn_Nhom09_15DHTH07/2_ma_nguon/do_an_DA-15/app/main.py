"""Ứng dụng minh hoạ DA-15: "Cái nút co rút".

Chạy (từ thư mục gốc do_an_DA-15):
    uvicorn app.main:app --reload
Mở http://127.0.0.1:8000 ; tài liệu API tự sinh tại http://127.0.0.1:8000/docs
"""
import sys
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

GOC = Path(__file__).resolve().parents[1]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from app.api import co_rut, du_doan, du_lieu, giam_chieu, huan_luyen, ket_qua  # noqa: E402
from app.trang_thai import ChuaHuanLuyen, bo  # noqa: E402

TINH = Path(__file__).parent / "static"

app = FastAPI(title="DA-15 · Lớp chỉ có năm mẫu: tâm lớp co rút trên dữ liệu Yeast",
              description="Nhóm 09 - 15DHTH07. Ứng dụng chỉ suy luận; mô hình huấn luyện "
                          "ngoại tuyến bằng experiments/chay.py và nạp từ app/models/.",
              version="1.0")


@app.exception_handler(ChuaHuanLuyen)
async def _chua_huan_luyen(_: Request, e: ChuaHuanLuyen):
    return JSONResponse(status_code=503, content={"detail": str(e)})


for r in (du_lieu, du_doan, huan_luyen, giam_chieu, ket_qua, co_rut):
    app.include_router(r.router)


@app.get("/api/health", tags=["0. Hệ thống"])
def health():
    try:
        b = bo()
        return {"ok": True, "delta_chon": b["meta"]["delta_chon"]}
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=503, content={"ok": False, "detail": str(e)})


app.mount("/static", StaticFiles(directory=TINH), name="static")


@app.get("/", include_in_schema=False)
def trang_chu():
    return FileResponse(TINH / "index.html")
