"""Màn hình 5: so sánh và kết quả - CHỈ đọc results/ đã tính sẵn, không tính lại."""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.trang_thai import KQ, csv, json_kq

router = APIRouter(prefix="/api", tags=["5. Kết quả"])

PP_BASELINE = [("da_so", "Đoán luôn CYT (baseline)", "baseline.csv"),
               ("nsc_delta0", "Tâm lớp tự viết, Δ = 0", "baseline.csv"),
               ("nsc_delta0_tien_nghiem_ty_le", "Tâm lớp Δ=0, tiên nghiệm tỉ lệ", "baseline.csv"),
               ("sk_nearest_centroid", "scikit-learn NearestCentroid", "baseline.csv"),
               ("sk_lda_phan_lop", "scikit-learn LDA (bộ phân lớp)", "baseline.csv"),
               ("nsc_long", "Tâm lớp co rút, Δ dò lồng", "long_nhau.csv"),
               ("lda_long", "LDA tự viết, k dò lồng", "long_nhau.csv"),
               ("pca_long", "PCA tự viết, k dò lồng", "long_nhau.csv"),
               ("lda_co_rut_long", "LDA 8 chiều rồi co rút", "long_nhau.csv"),
               ("khong_can_thiep", "Hồi quy logistic, không can thiệp", "mo_rong.csv"),
               ("lay_mau_tang", "LR + lấy mẫu tăng", "mo_rong.csv"),
               ("lay_mau_giam", "LR + lấy mẫu giảm", "mo_rong.csv"),
               ("lay_mau_lang_gieng", "LR + sinh mẫu láng giềng", "mo_rong.csv"),
               ("trong_so_lop", "LR trọng số lớp", "mo_rong.csv")]
CHO_PHEP_TAI = {"baseline.csv", "long_nhau.csv", "mo_rong.csv", "quet_delta.csv",
                "quet_chieu.csv", "gom_cum.csv", "delta_tat_lop.csv", "quet_delta_bo_erl.csv",
                "quet_delta_tien_nghiem.csv", "quet_delta_khong_chuan_hoa_co.csv",
                "gom_cum_so_phan_lop.csv"}


@router.get("/results")
def ket_qua():
    bang = []
    for k, ten, tep in PP_BASELINE:
        df = csv(tep)
        v = df[k + "__macro_f1"]
        h = {"ma": k, "phuong_phap": ten, "nguon": tep, "macro_f1_tb": float(v.mean()),
             "macro_f1_dlc": float(v.std(ddof=1)), "acc_tb": float(df[k + "__acc"].mean()),
             "so_lan_do": int(len(v))}
        for c in ("VAC", "POX", "ERL"):
            h[f"f1_{c}"] = float(df[f"{k}__f1_{c}"].mean())
        bang.append(h)
    q = csv("quet_delta.csv")
    c = csv("quet_chieu.csv")
    return {
        "bang": bang,
        "duong_delta": {"x": q.delta.tolist(), "tb": q.macro_f1_tb.tolist(),
                        "dlc": q.macro_f1_dlc.tolist()},
        "duong_lda": {"x": c[c.phep_chieu == "LDA"].k.tolist(),
                      "tb": c[c.phep_chieu == "LDA"].macro_f1_tb.tolist(),
                      "dlc": c[c.phep_chieu == "LDA"].macro_f1_dlc.tolist()},
        "duong_pca": {"x": c[c.phep_chieu == "PCA"].k.tolist(),
                      "tb": c[c.phep_chieu == "PCA"].macro_f1_tb.tolist(),
                      "dlc": c[c.phep_chieu == "PCA"].macro_f1_dlc.tolist()},
        "kiem_dinh": json_kq("kiem_dinh.json"), "mo_rong": json_kq("mo_rong.json"),
        "gom_cum": {"ari_tb": float(csv("gom_cum.csv").query("khong_gian=='goc_8_chieu'").ari.mean()),
                    "ari_dlc": float(csv("gom_cum.csv").query("khong_gian=='goc_8_chieu'").ari.std(ddof=1)),
                    "so_phan_lop": csv("gom_cum_so_phan_lop.csv").to_dict(orient="records")},
        "tai_ve": sorted(CHO_PHEP_TAI),
    }


@router.get("/results/csv/{ten}")
def tai_csv(ten: str):
    if ten not in CHO_PHEP_TAI or not (KQ / ten).exists():
        raise HTTPException(404, "Không có tệp này")
    return FileResponse(KQ / ten, media_type="text/csv", filename=ten)

