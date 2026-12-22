/* app.js - điều hướng 6 màn hình, gọi API với 3 trạng thái (đang tải / thành công / lỗi).
 * Không dùng alert(): mọi thông báo hiện trong trang. */
"use strict";
const $ = (s) => document.querySelector(s);
const LOP_HIEM = ["VAC", "POX", "ERL"];
const f3 = (v) => (v === null || v === undefined || isNaN(v)) ? "-" : (+v).toFixed(3);
const pm = (a, b) => `${f3(a)} ± ${f3(b)}`;

/* ---------------------------------------------------------------- gọi API */
async function goi(url, tuyChon = {}, oTT = null, chuTai = "Đang tải…") {
  const tt = oTT ? $(oTT) : null;
  if (tt) { tt.className = "trang-thai dang-tai"; tt.textContent = chuTai; }
  try {
    const r = await fetch(url, { headers: { "Content-Type": "application/json" }, ...tuyChon });
    let du = null; try { du = await r.json(); } catch (_) { /* không phải JSON */ }
    if (!r.ok) throw new Error((du && du.detail && (typeof du.detail === "string" ? du.detail : JSON.stringify(du.detail))) || `Lỗi HTTP ${r.status}`);
    if (tt) { tt.className = "trang-thai"; tt.textContent = ""; }
    return du;
  } catch (e) {
    const mat = e instanceof TypeError;   // fetch thất bại = máy chủ không trả lời
    if (tt) { tt.className = "trang-thai loi";
      tt.textContent = mat ? "Không gọi được máy chủ. Máy chủ có đang chạy không? (uvicorn app.main:app)" : `Lỗi: ${e.message}`; }
    if (mat) bangMayChu(true);
    throw e;
  }
}
function thanhCong(oTT, chu) { const t = $(oTT); t.className = "trang-thai tot"; t.textContent = chu; }

/* ---------------------------------------------------------------- máy chủ sống / chết */
function bangMayChu(chet) { $("#bang-may-chu").classList.toggle("hien", chet); }
async function kiemTraMayChu() {
  try { const r = await fetch("/api/health", { cache: "no-store" }); bangMayChu(!r.ok); }
  catch (_) { bangMayChu(true); }
}
setInterval(kiemTraMayChu, 4000);

/* ---------------------------------------------------------------- điều hướng */
const DA_NAP = {};
const NAP = { "tong-quan": napTongQuan, "du-doan": napDuDoan, "huan-luyen": async () => {},
              "giam-chieu": napGiamChieu, "ket-qua": napKetQua, "co-rut": napCoRut };
function diToi() {
  const id = (location.hash || "#tong-quan").slice(1);
  document.querySelectorAll("section.man-hinh").forEach(s => s.classList.toggle("hien", s.id === id));
  document.querySelectorAll("nav a").forEach(a => a.classList.toggle("dang-chon", a.getAttribute("href") === "#" + id));
  if (!DA_NAP[id] && NAP[id]) { DA_NAP[id] = true; NAP[id]().catch(() => { DA_NAP[id] = false; }); }
  else if (VE_LAI[id]) VE_LAI[id]();
}
const VE_LAI = {};
window.addEventListener("hashchange", diToi);
window.addEventListener("resize", () => { const id = (location.hash || "#tong-quan").slice(1); if (VE_LAI[id]) VE_LAI[id](); });

/* ================================================================ 1. TỔNG QUAN */
async function napTongQuan() {
  const [tk, mau] = await Promise.all([goi("/api/thong_ke", {}, "#tt-1"), goi("/api/mau")]);
  const n = tk.phan_bo.map(p => p.so_mau);
  $("#kk-mau").textContent = tk.so_mau.toLocaleString("vi-VN");
  $("#kk-dt").textContent = tk.so_dac_trung;
  $("#kk-lop").textContent = `${tk.so_lop} · ${(Math.max(...n) / Math.min(...n)).toFixed(1)}×`;
  $("#kk-khuyet").textContent = `${tk.o_khuyet} · ${tk.dong_trung} · ${tk.so_dieu_kien}`;
  $("#bang-lop").innerHTML = "<tr><th>Lớp</th><th>Vị trí</th><th class='so'>Số mẫu</th><th class='so'>Huấn luyện</th><th class='so'>Kiểm tra</th></tr>" +
    tk.phan_bo.map(p => `<tr><td><b>${p.lop}</b></td><td>${p.mo_ta}</td><td class="so">${p.so_mau}</td><td class="so">${p.huan_luyen}</td><td class="so">${p.kiem_tra}</td></tr>`).join("");
  const kt = tk.kiem_tra_phan_tang || {};
  $("#ghi-erl").innerHTML = `Phương án ERL đã chốt: <b>${tk.phuong_an_erl === "giu" ? "GIỮ" : tk.phuong_an_erl}</b>. Kiểm tra tường minh:
    mỗi phần kiểm tra của CV 5 phần có ${JSON.stringify(kt.erl_moi_phan_kiem_tra || [])} mẫu ERL; mỗi tập huấn luyện có ${JSON.stringify(kt.erl_moi_tap_huan_luyen || [])}.
    App dùng chia 80/20 phân tầng: ${tk.huan_luyen} huấn luyện / ${tk.kiem_tra} kiểm tra.`;
  $("#bang-mau").innerHTML = "<tr>" + mau.cot.map(c => `<th${c === "ten_protein" || c === "lop" ? "" : " class='so'"}>${c}</th>`).join("") + "</tr>" +
    mau.dong.map(d => "<tr>" + d.map((v, i) => i === 0 || i === d.length - 1 ? `<td>${i === d.length - 1 ? "<b>" + v + "</b>" : v}</td>` : `<td class="so">${(+v).toFixed(2)}</td>`).join("") + "</tr>").join("");
  $("#bang-dt").innerHTML = "<tr><th>Cột</th><th>Ý nghĩa sinh học</th><th class='so'>Min</th><th class='so'>Max</th><th class='so'>Trung bình</th><th class='so'>Số giá trị khác nhau</th></tr>" +
    tk.dac_trung.map(d => `<tr><td><b>${d.ten}</b></td><td>${d.mo_ta}</td><td class="so">${d.min.toFixed(2)}</td><td class="so">${d.max.toFixed(2)}</td><td class="so">${d.tb.toFixed(3)}</td><td class="so">${d.so_gia_tri}</td></tr>`).join("");
  const ve = () => BieuDo.cot($("#bd-phan-bo"), {
    nhan: tk.phan_bo.map(p => p.lop), gia_tri: n.map(v => Math.log10(v)), cao: 320, duoi: 48,
    mau: tk.phan_bo.map(p => LOP_HIEM.includes(p.lop) ? "#c0392b" : "#6c9bd2"),
    dinhDang: (v) => Math.round(Math.pow(10, v)), tieuDe: "Số mẫu theo lớp (đỏ = 3 lớp hiếm nhất)",
    nhanX: "Lớp (vị trí cư trú)", nhanY: "log10(số mẫu)" });
  ve(); VE_LAI["tong-quan"] = ve;
}

/* ================================================================ 2. DỰ ĐOÁN */
let MAU_KT = null;
async function napDuDoan() {
  const [mh, mau] = await Promise.all([goi("/api/mo_hinh", {}, "#tt-2"), goi("/api/mau_kiem_tra")]);
  MAU_KT = mau;
  $("#chon-mau").innerHTML = mau.mau.map(m => `<option value="${m.chi_so}">#${m.chi_so} · ${m.ten} · lớp thật ${m.lop}</option>`).join("");
  const erl = mau.mau.find(m => m.lop === "ERL"); if (erl) $("#chon-mau").value = erl.chi_so;
  $("#o-nhap").innerHTML = mau.dac_trung.map((t, i) => `<label style="display:flex;flex-direction:column;font-size:12.5px">${t}
    <input type="number" step="0.01" min="0" max="1" id="nhap-${i}" style="width:78px" disabled></label>`).join("");
  $("#ds-mo-hinh").innerHTML = Object.entries(mh.mo_hinh).map(([k, t]) => `<div><label><input type="checkbox" value="${k}" checked> ${t}</label></div>`).join("");
  $("#dd-delta").value = mh.delta_chon;
  $("#dd-delta-goi-y").textContent = `(Δ dò bằng CV trong tập huấn luyện = ${mh.delta_chon}; k LDA = ${mh.k_lda})`;
  const dien = () => { const m = MAU_KT.mau[+$("#chon-mau").value]; m.gia_tri.forEach((v, i) => $("#nhap-" + i).value = v); };
  dien();
  $("#chon-mau").onchange = dien;
  $("#tu-nhap").onchange = (e) => { mau.dac_trung.forEach((_, i) => $("#nhap-" + i).disabled = !e.target.checked); $("#chon-mau").disabled = e.target.checked; };
  $("#nut-du-doan").onclick = duDoan;
}
async function duDoan() {
  const mo_hinh = [...document.querySelectorAll("#ds-mo-hinh input:checked")].map(x => x.value);
  if (!mo_hinh.length) { const t = $("#tt-2"); t.className = "trang-thai loi"; t.textContent = "Hãy chọn ít nhất một mô hình."; return; }
  const than = { mo_hinh, delta: +$("#dd-delta").value };
  if ($("#tu-nhap").checked) {
    than.gia_tri = MAU_KT.dac_trung.map((_, i) => +$("#nhap-" + i).value);
    if (than.gia_tri.some(v => isNaN(v))) { const t = $("#tt-2"); t.className = "trang-thai loi"; t.textContent = "Có ô nhập không phải số."; return; }
  } else than.chi_so = +$("#chon-mau").value;
  $("#nut-du-doan").disabled = true;
  try {
    const kq = await goi("/api/du_doan", { method: "POST", body: JSON.stringify(than) }, "#tt-2", "Đang suy luận…");
    thanhCong("#tt-2", kq.nhan_that ? `Lớp thật của mẫu: ${kq.nhan_that}` : "Mẫu tự nhập: không có nhãn thật để so.");
    $("#kq-du-doan").innerHTML = kq.ket_qua.map(r => {
      const top = Object.entries(r.xac_suat).sort((a, b) => b[1] - a[1]).slice(0, 4);
      const huy = r.dung === null ? "" : `<span class="huy-hieu ${r.dung ? "dung" : "sai"}">${r.dung ? "✓ ĐÚNG" : "✗ SAI"}</span>`;
      return `<div class="the c6 the-ket-qua ${r.dung === null ? "" : (r.dung ? "dung" : "sai")}">
        <div class="nhan-nho">${r.ten}</div>
        <div style="display:flex;gap:10px;align-items:baseline"><span class="so-lon">${r.du_doan}</span>${huy}</div>
        <div class="nhan-nho">Độ tin cậy ${(r.do_tin_cay * 100).toFixed(1)}% · suy luận ${r.thoi_gian_ms} ms</div>
        ${top.map(([c, p]) => `<div class="thanh-xs"><span>${c}</span><div class="ong"><div style="width:${(p * 100).toFixed(1)}%"></div></div><span>${(p * 100).toFixed(1)}%</span></div>`).join("")}
      </div>`; }).join("");
  } finally { $("#nut-du-doan").disabled = false; }
}

/* ================================================================ 3. HUẤN LUYỆN */
let HL_HEN = null, HL_DONG = 0, HL_KQ = null;
$("#form-hl").addEventListener("submit", async (e) => {
  e.preventDefault();
  const than = { delta: +$("#hl-delta").value, so_phan: +$("#hl-phan").value, so_lan: +$("#hl-lan").value,
    so_mau: +$("#hl-mau").value, tien_nghiem_ty_le: $("#hl-tn").checked, chuan_hoa_co: $("#hl-co").checked };
  try {
    await goi("/api/train", { method: "POST", body: JSON.stringify(than) }, "#tt-3", "Đang gửi yêu cầu…");
    $("#tt-3").className = "trang-thai dang-tai"; $("#tt-3").textContent = "Đang chạy nền…";
    $("#hl-nhat-ky").textContent = ""; HL_DONG = 0;
    $("#nut-chay").disabled = true; $("#nut-dung").disabled = false;
    clearInterval(HL_HEN); HL_HEN = setInterval(hoiTrangThai, 400);
  } catch (_) { /* đã hiện lỗi */ }
});
$("#nut-dung").onclick = () => goi("/api/train/stop", { method: "POST" }, "#tt-3", "Đang dừng…").catch(() => {});
async function hoiTrangThai() {
  let s;
  try { s = await goi(`/api/train/status?tu_dong=${HL_DONG}`); }
  catch (_) { clearInterval(HL_HEN); $("#nut-chay").disabled = false; $("#nut-dung").disabled = true;
    $("#tt-3").className = "trang-thai loi"; $("#tt-3").textContent = "Mất kết nối máy chủ trong lúc chạy."; return; }
  const nk = $("#hl-nhat-ky");
  if (s.nhat_ky_moi.length) { nk.textContent += s.nhat_ky_moi.join("\n") + "\n"; nk.scrollTop = nk.scrollHeight; HL_DONG = s.so_dong_nhat_ky; }
  const pt = s.tong ? Math.round(100 * s.tien_do / s.tong) : 0;
  $("#hl-thanh > div").style.width = pt + "%"; $("#hl-thanh").setAttribute("aria-valuenow", pt);
  $("#hl-dem").textContent = `${s.tien_do}/${s.tong} fold · ${pt}% · ${s.giay} giây`;
  if (s.trang_thai !== "dang_chay") {
    clearInterval(HL_HEN); $("#nut-chay").disabled = false; $("#nut-dung").disabled = true;
    if (s.trang_thai === "loi") { $("#tt-3").className = "trang-thai loi"; $("#tt-3").textContent = "Lỗi: " + s.loi; return; }
    thanhCong("#tt-3", s.trang_thai === "da_dung" ? "Đã dừng; kết quả bên dưới tính trên các fold đã chạy." : "Hoàn tất.");
    if (s.ket_qua) { HL_KQ = s.ket_qua; veKetQuaHL(); }
  }
}
function veKetQuaHL(chon) {
  const k = HL_KQ; if (!k) return;
  const M = k.nham_lan, mx = Math.max(...M.flat());
  VeCanvas.banDoNhiet($("#hl-nham-lan"), { hang: k.lop, cot: k.lop, M, gioiHan: mx, cao: 400, chon,
    tieuDe: `Ma trận nhầm lẫn cộng dồn ${k.so_lan_do} fold (số mẫu)`, nhanX: "Lớp dự đoán", nhanY: "Lớp thật" },
    (i, j) => { if (j === undefined) return; veKetQuaHL({ hang: i, cot: j });
      const tong = M[i].reduce((a, b) => a + b, 0);
      $("#hl-o").innerHTML = i === j ? `<b>${M[i][j]}</b> lượt mẫu lớp <b>${k.lop[i]}</b> được đoán ĐÚNG (${(100 * M[i][j] / tong).toFixed(1)}% recall).`
        : `<b>${M[i][j]}</b> lượt mẫu lớp thật <b>${k.lop[i]}</b> bị đoán NHẦM thành <b>${k.lop[j]}</b> (${(100 * M[i][j] / tong).toFixed(1)}% số lượt của ${k.lop[i]}).`; });
  $("#hl-macro").textContent = `· macro-F1 = ${pm(k.macro_f1_tb, k.macro_f1_dlc)} (${k.so_lan_do} lần đo)`;
  $("#hl-bang").innerHTML = "<tr><th>Lớp</th><th class='so'>Precision</th><th class='so'>Recall</th><th class='so'>F1</th><th class='so'>Số lượt</th></tr>" +
    k.theo_lop.map(r => `<tr><td><b>${r.lop}</b>${LOP_HIEM.includes(r.lop) ? " (hiếm)" : ""}</td><td class="so">${f3(r.precision)}</td><td class="so">${f3(r.recall)}</td><td class="so">${f3(r.f1)}</td><td class="so">${r.so_mau}</td></tr>`).join("");
}
VE_LAI["huan-luyen"] = () => veKetQuaHL();

/* ================================================================ 4. GIẢM CHIỀU */
let GC = { phep: "lda", k: 2, du: null, hen: null };
async function napGiamChieu() {
  $("#gc-lda").onclick = () => { GC.phep = "lda"; $("#gc-lda").classList.add("chon"); $("#gc-pca").classList.remove("chon"); taiGC(); };
  $("#gc-pca").onclick = () => { GC.phep = "pca"; $("#gc-pca").classList.add("chon"); $("#gc-lda").classList.remove("chon"); taiGC(); };
  $("#gc-k").oninput = (e) => { GC.k = +e.target.value; $("#gc-k-so").textContent = GC.k; clearTimeout(GC.hen); GC.hen = setTimeout(taiGC, 120); };
  await taiGC();
}
async function taiGC() {
  GC.du = await goi(`/api/pca?k=${GC.k}&phep=${GC.phep}`, {}, "#tt-4");
  veGC();
}
function veGC() {
  const d = GC.du; if (!d) return;
  const T = d.ten_truc, ten = d.phep.toUpperCase();
  $("#gc-so").textContent = `macro-F1 tại k=${d.k}: ${pm(d.tai_k.macro_f1, d.tai_k.dlc)} · F1 ERL ${f3(d.tai_k.f1_ERL)} · POX ${f3(d.tai_k.f1_POX)} · VAC ${f3(d.tai_k.f1_VAC)}`;
  BieuDo.phanTan($("#gc-phan-tan"), { x: d.diem.x, y: d.diem.y, nhan: d.diem.nhan, cao: 420,
    lop: ["CYT", "NUC", "MIT", "ME3", "ME2", "ME1", "EXC", "VAC", "POX", "ERL"], lon: LOP_HIEM,
    tieuDe: `${ten}: tập huấn luyện chiếu lên ${T}1 - ${T}2`, nhanX: `${T}1 (đơn vị chuẩn hoá)`, nhanY: `${T}2 (đơn vị chuẩn hoá)` });
  const ks = d.ty_le.map((_, i) => i + 1);
  BieuDo.duong($("#gc-tich-luy"), { cao: 300, xmin: 1, xmax: 8, ymin: 0, ymax: 1, vach: d.k, nhanVach: `k = ${d.k}`,
    tieuDe: d.phep === "lda" ? "Tỉ lệ phân biệt tích luỹ của LDA (trị riêng S_W⁻¹S_B)" : "Phương sai tích luỹ của PCA",
    nhanX: "Số chiều k", nhanY: d.phep === "lda" ? "Tỉ lệ phân biệt (0-1)" : "Tỉ lệ phương sai (0-1)",
    chuoi: [{ ten: "Tích luỹ", x: ks, y: d.tich_luy }, { ten: "Từng trục", x: ks, y: d.ty_le }],
    ngang: d.phep === "pca" ? [{ y: 0.8, ten: "80%" }, { y: 0.95, ten: "95%" }] : [] });
  BieuDo.duong($("#gc-hieu-nang"), { cao: 300, xmin: 1, xmax: 8, vach: d.k, nhanVach: `k = ${d.k}`,
    tieuDe: `macro-F1 theo số chiều ${ten} (TB ± ĐLC, 50 lần đo)`, nhanX: "Số chiều k", nhanY: "macro-F1 (0-1)",
    chuoi: [{ ten: `${ten} k chiều + tâm lớp`, x: d.duong_k.k, y: d.duong_k.tb, dlc: d.duong_k.dlc }] });
  const W = d.trong_so;
  $("#gc-trong-so").innerHTML = "<tr><th>Đặc trưng</th>" + W.truc.map(t => `<th class="so">${t}</th>`).join("") + "</tr>" +
    W.dac_trung.map((t, i) => "<tr><td><b>" + t + "</b></td>" + W.gia_tri[i].map(v => {
      const a = Math.min(1, Math.abs(v)); return `<td class="so" style="background:rgba(${v > 0 ? "192,57,43" : "11,83,148"},${(a * 0.45).toFixed(2)})">${v.toFixed(2)}</td>`; }).join("") + "</tr>").join("");
}
VE_LAI["giam-chieu"] = veGC;

/* ================================================================ 5. KẾT QUẢ */
let KQ5 = null, SAP = { cot: "macro_f1_tb", giam: true };
async function napKetQua() {
  KQ5 = await goi("/api/results", {}, "#tt-5");
  $("#kq-tai").innerHTML = "Tải về CSV: " + KQ5.tai_ve.map(t => `<a href="/api/results/csv/${t}" download>${t}</a>`).join(" · ");
  veKQ();
}
function veKQ() {
  const k = KQ5; if (!k) return;
  const cot = [["phuong_phap", "Phương pháp"], ["macro_f1_tb", "macro-F1"], ["macro_f1_dlc", "ĐLC"], ["acc_tb", "Độ chính xác"],
               ["f1_VAC", "F1 VAC"], ["f1_POX", "F1 POX"], ["f1_ERL", "F1 ERL"], ["so_lan_do", "Số lần đo"], ["nguon", "Nguồn"]];
  const dong = [...k.bang].sort((a, b) => { const x = a[SAP.cot], y = b[SAP.cot];
    return (typeof x === "string" ? x.localeCompare(y) : x - y) * (SAP.giam ? -1 : 1); });
  $("#kq-bang").innerHTML = "<tr>" + cot.map(([c, t]) => `<th class="sap-xep ${c === "phuong_phap" || c === "nguon" ? "" : "so"}" data-cot="${c}" tabindex="0">${t}${SAP.cot === c ? (SAP.giam ? " ▼" : " ▲") : ""}</th>`).join("") + "</tr>" +
    dong.map(r => "<tr>" + cot.map(([c]) => typeof r[c] === "number" && c !== "so_lan_do" ? `<td class="so">${f3(r[c])}</td>` : `<td${c === "so_lan_do" ? " class='so'" : ""}>${r[c]}</td>`).join("") + "</tr>").join("");
  document.querySelectorAll("#kq-bang th.sap-xep").forEach(th => {
    const sx = () => { const c = th.dataset.cot; SAP = { cot: c, giam: SAP.cot === c ? !SAP.giam : true }; veKQ(); };
    th.onclick = sx; th.onkeydown = (e) => { if (e.key === "Enter") sx(); }; });
  const ds = [...k.bang].sort((a, b) => b.macro_f1_tb - a.macro_f1_tb);
  BieuDo.cot($("#kq-cot"), { nhan: ds.map(r => r.phuong_phap), gia_tri: ds.map(r => r.macro_f1_tb), dlc: ds.map(r => r.macro_f1_dlc),
    cao: 400, duoi: 130, xoay: true, dinhDang: (v) => v.toFixed(3), tieuDe: "macro-F1 của mọi phương pháp (TB ± ĐLC trên 50 lần đo)",
    nhanX: "", nhanY: "macro-F1 (0-1)", mau: ds.map(r => r.ma.startsWith("sk_") ? "#b0b8c4" : r.ma === "da_so" ? "#d9a3a3" : "#6c9bd2") });
  BieuDo.duong($("#kq-delta"), { cao: 320, tieuDe: "macro-F1 theo Δ (dải = ± 1 ĐLC)", nhanX: "Ngưỡng co rút Δ", nhanY: "macro-F1 (0-1)",
    chuoi: [{ ten: "Tâm lớp co rút tự viết", x: k.duong_delta.x, y: k.duong_delta.tb, dlc: k.duong_delta.dlc, hinh: null }] });
  BieuDo.duong($("#kq-k"), { cao: 320, xmin: 1, xmax: 8, tieuDe: "macro-F1 theo số chiều k (dải = ± 1 ĐLC)", nhanX: "Số chiều k", nhanY: "macro-F1 (0-1)",
    chuoi: [{ ten: "LDA tự viết", x: k.duong_lda.x, y: k.duong_lda.tb, dlc: k.duong_lda.dlc },
            { ten: "PCA tự viết", x: k.duong_pca.x, y: k.duong_pca.tb, dlc: k.duong_pca.dlc }] });
  const kd = k.kiem_dinh, mr = k.mo_rong, p = (v) => v === null || v === undefined ? "-" : (+v < 1e-4 ? (+v).toExponential(1) : (+v).toFixed(4));
  $("#kq-kiem-dinh").innerHTML = `<ul>
    <li>Quy tắc chốt trước: ${kd.quy_tac}. Phương án ERL: <b>${kd.phuong_an_erl}</b>.</li>
    <li>Δ tốt nhất trên đường trung bình = <b>${kd.delta_tot_tren_duong_trung_binh}</b>. Δ dò lồng (không nhìn tập kiểm tra): ${kd.nsc_long.macro_f1}, p so với Δ=0 = ${p(kd.nsc_long.p_so_voi_nsc_delta0)} → ${kd.nsc_long.p_so_voi_nsc_delta0 < 0.05 ? "khác biệt THẬT" : "KHÔNG khác biệt có ý nghĩa"}.</li>
    <li>LDA k dò lồng: ${kd.lda_long.macro_f1} (p so với Δ=0: ${p(kd.lda_long.p_so_voi_nsc_delta0)}); PCA: ${kd.pca_long.macro_f1}; LDA vs co rút p = ${p(kd.lda_long_vs_nsc_long_p)}.</li>
    <li>Kết hợp LDA 8 chiều rồi co rút: ${kd.lda_co_rut_long.macro_f1} (p = ${p(kd.lda_co_rut_long.p_so_voi_nsc_delta0)}) - nhưng "đặc trưng" bị tắt giờ là trục LDA, không còn tên sinh học.</li>
    <li>Hướng mở rộng (so với hồi quy logistic không can thiệp ${mr.khong_can_thiep.macro_f1}): co rút ${mr.co_rut.macro_f1} (p=${p(mr.co_rut.p_so_voi_khong_can_thiep)}), lấy mẫu tăng ${mr.lay_mau_tang.macro_f1}, láng giềng ${mr.lay_mau_lang_gieng.macro_f1}, trọng số lớp ${mr.trong_so_lop.macro_f1}.</li>
    <li>Rò rỉ: lấy mẫu láng giềng TRƯỚC khi chia cho ${mr.ro_ri_lay_mau_truoc_khi_chia.sai_macro_f1} so với ${mr.ro_ri_lay_mau_truoc_khi_chia.dung_macro_f1} khi làm đúng → tăng ảo <b>${(+mr.ro_ri_lay_mau_truoc_khi_chia.muc_tang_ao).toFixed(3)}</b>.</li>
    <li>Gom cụm k-means (k=10, không nhãn): ARI = ${pm(k.gom_cum.ari_tb, k.gom_cum.ari_dlc)}. Lớp bị nuốt vào cụm của lớp khác: ${k.gom_cum.so_phan_lop.filter(r => r.bi_nuot).map(r => `${r.lop} (vào cụm của ${r.lop_dong_nhat_cua_cum})`).join(", ")}.</li></ul>`;
}
VE_LAI["ket-qua"] = veKQ;

/* ================================================================ 6. CÁI NÚT CO RÚT */
const CR = { duong: null, ban: null, nl: null, delta: 0, lopChon: 9, che_do: "co", k: 8, hen: null };
async function napCoRut() {
  CR.duong = await goi("/api/co_rut/duong", {}, "#tt-6");
  CR.mo_ta = await goi("/api/co_rut/mo_ta");
  $("#cr-delta").oninput = (e) => { CR.delta = +e.target.value; $("#cr-delta-so").textContent = CR.delta.toFixed(1);
    veDuongCR(); clearTimeout(CR.hen); CR.hen = setTimeout(taiCR, 60); };
  $("#cr-k").oninput = (e) => { CR.k = +e.target.value; $("#cr-k-so").textContent = CR.k; veCR(); };
  $("#cr-erl").onchange = () => veCR();
  $("#cr-che-do-co").onclick = () => doiCheDo("co");
  $("#cr-che-do-lda").onclick = () => doiCheDo("lda");
  await taiCR();
}
function doiCheDo(m) {
  CR.che_do = m;
  $("#cr-che-do-co").classList.toggle("chon", m === "co"); $("#cr-che-do-lda").classList.toggle("chon", m === "lda");
  $("#cr-hang-delta").style.display = m === "co" ? "" : "none"; $("#cr-hang-k").style.display = m === "lda" ? "" : "none";
  veCR();
}
async function taiCR() {
  const [b, nl] = await Promise.all([goi(`/api/co_rut/ban_do?delta=${CR.delta}`, {}, "#tt-6"), goi(`/api/co_rut/nham_lan?delta=${CR.delta}`)]);
  CR.ban = b; CR.nl = nl; veCR();
}
function veCR() {
  const b = CR.ban, D = CR.duong; if (!b || !D) return;
  const coERL = $("#cr-erl").checked;
  if (CR.che_do === "co") {
    $("#cr-macro").textContent = f3(coERL ? b.cv.macro_f1 : b.cv.macro_9_lop);
    $("#cr-macro-phu").textContent = (coERL ? `± ${f3(b.cv.macro_dlc)} · 10 lớp` : "trung bình F1 của 9 lớp (bỏ ERL khỏi trung bình)") +
      ` · Δ gần nhất trên lưới = ${b.cv.delta_gan_nhat.toFixed(1)} · p so với Δ=0 = ${b.cv.p_so_voi_delta0 < 1e-4 ? b.cv.p_so_voi_delta0.toExponential(1) : b.cv.p_so_voi_delta0.toFixed(4)}`;
    $("#cr-song").textContent = `${b.so_o_song} / 80`;
    $("#cr-erl-f1").textContent = `${f3(b.cv.f1_ERL)} ± ${f3(b.cv.f1_ERL_dlc)}`;
  } else {
    const j = D.lda.k.indexOf(CR.k), f = D.lda.f1_lop;
    const m9 = Object.keys(f).filter(c => c !== "ERL").reduce((s, c) => s + f[c][j], 0) / 9;
    $("#cr-macro").textContent = f3(coERL ? D.lda.tb[j] : m9);
    $("#cr-macro-phu").textContent = coERL ? `± ${f3(D.lda.dlc[j])} · LDA ${CR.k} chiều + tâm lớp` : "9 lớp (bỏ ERL khỏi trung bình)";
    $("#cr-song").textContent = `${CR.k} trục LDA (mỗi trục trộn cả 8 cột)`;
    $("#cr-erl-f1").textContent = f3(f.ERL[j]);
  }
  $("#cr-tat").innerHTML = b.lop.map((c, i) => `${c}: <b>${b.delta_tat_lop[i].toFixed(2)}</b>${b.song_theo_lop[i] === 0 ? " (đã tắt hết)" : ""}`).join(" · ");
  const gh = 8;
  VeCanvas.banDoNhiet($("#cr-ban-do"), { hang: b.lop.map((c, i) => `${c} (${b.n_k[i]})`), cot: b.dac_trung, M: b.d, gioiHan: gh, phanKy: true, cao: 420,
    chon: CR.chon, chuoiO: (v) => v === 0 ? "·" : v.toFixed(1),
    tieuDe: `d′ ở Δ = ${CR.delta.toFixed(1)}: ${b.so_o_song} ô còn sáng (tâm lớp khớp trên tập huấn luyện của app)`,
    nhanX: "Đặc trưng", nhanY: "Lớp (số mẫu huấn luyện)" }, (i, j) => {
      CR.lopChon = i; CR.chon = j === undefined ? { hang: i } : { hang: i, cot: j }; veCR(); veDuongLopCR();
      if (j !== undefined) {
        const t = b.dac_trung[j];
        $("#cr-mo-ta").innerHTML = `<b>${t}</b>: ${CR.mo_ta.cot[t]}.<br>Lớp <b>${b.lop[i]}</b> (${CR.mo_ta.lop[b.lop[i]]}): d gốc = ${b.d_goc[i][j].toFixed(2)}, sau co rút = ${b.d[i][j].toFixed(2)}${b.d[i][j] === 0 ? " → đặc trưng này đã MẤT tiếng nói cho lớp này" : ""}. Hệ số m<sub>k</sub> = ${b.m_k[i].toFixed(3)}.`;
      } else $("#cr-mo-ta").innerHTML = `Lớp <b>${b.lop[i]}</b>: ${CR.mo_ta.lop[b.lop[i]]}. Mất hết đặc trưng ở Δ = ${b.delta_tat_lop[i].toFixed(2)}.`;
    });
  veDuongCR(); veDuongLopCR();
  const nl = CR.nl, mx = Math.max(...nl.hien_tai.ma_tran.flat(), ...nl.delta0.ma_tran.flat());
  [["#cr-nl-hien", nl.hien_tai, `Δ hiện tại = ${CR.delta.toFixed(1)}`], ["#cr-nl-0", nl.delta0, "Δ = 0 (không co rút)"]].forEach(([id, m, t]) =>
    VeCanvas.banDoNhiet($(id), { hang: nl.lop, cot: nl.lop, M: m.ma_tran, gioiHan: mx, cao: 360,
      tieuDe: `${t}: macro-F1 = ${f3(m.macro_f1)} trên ${nl.so_mau_kiem_tra} mẫu kiểm tra`, nhanX: "Lớp dự đoán", nhanY: "Lớp thật" }));
}
function veDuongCR() {
  const D = CR.duong; if (!D) return;
  const coERL = $("#cr-erl").checked;
  const chuoi = [{ ten: coERL ? "macro-F1 (10 lớp)" : "trung bình F1 9 lớp (ERL bỏ khỏi TB)", x: D.delta, y: coERL ? D.macro_tb : D.macro_bo_erl_khoi_tb, dlc: coERL ? D.macro_dlc : null, hinh: null },
                 { ten: "số ô còn sống (trục phải)", x: D.delta, y: D.song, truc2: true, hinh: null, mau: "#a4161a" }];
  if (!coERL) chuoi.splice(1, 0, { ten: "huấn luyện lại KHÔNG có ERL (9 lớp)", x: D.bo_erl_huan_luyen.delta, y: D.bo_erl_huan_luyen.tb, dlc: D.bo_erl_huan_luyen.dlc, hinh: null, mau: "#7b3fa0" });
  BieuDo.duong($("#cr-duong"), { cao: 330, chuoi, vach: CR.delta, nhanVach: `Δ = ${CR.delta.toFixed(1)}`, y2min: 0, y2max: 80,
    tieuDe: "macro-F1 và số ô (lớp, đặc trưng) còn sống theo Δ - chung trục hoành", nhanX: "Ngưỡng co rút Δ (không đơn vị)",
    nhanY: "macro-F1 (0-1)", nhanY2: "Số ô còn sống (0-80)" });
}
function veDuongLopCR() {
  const D = CR.duong, b = CR.ban; if (!D || !b) return;
  const c = b.lop[CR.lopChon ?? 9];
  const ds = [...new Set([c, ...LOP_HIEM])];
  BieuDo.duong($("#cr-duong-lop"), { cao: 300, vach: CR.delta, nhanVach: `Δ = ${CR.delta.toFixed(1)}`, ymin: 0, ymax: 1,
    tieuDe: `F1 theo Δ của lớp đang chọn (${c}) và ba lớp hiếm - bấm tên lớp trên bản đồ để đổi`,
    nhanX: "Ngưỡng co rút Δ", nhanY: "F1 của lớp (0-1)",
    chuoi: ds.map((l, i) => ({ ten: `F1 ${l}${l === c ? " (đang chọn)" : ""}`, x: D.delta, y: D.f1_lop[l].tb, dlc: l === c ? D.f1_lop[l].dlc : null, hinh: null })) });
}
VE_LAI["co-rut"] = veCR;

/* ---------------------------------------------------------------- khởi động */
kiemTraMayChu();
diToi();
