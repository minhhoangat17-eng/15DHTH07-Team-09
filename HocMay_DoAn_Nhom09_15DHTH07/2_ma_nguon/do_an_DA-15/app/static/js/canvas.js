/* canvas.js - bản đồ nhiệt bấm được (10 lớp x 8 đặc trưng) và ma trận nhầm lẫn 10 x 10. */
const VeCanvas = (() => {
  function mauPhanKy(v, gh) {            // xanh (âm) - trắng (0) - đỏ (dương)
    const t = Math.max(-1, Math.min(1, v / gh));
    const a = Math.abs(t);
    const [r, g, b] = t >= 0 ? [178, 24, 43] : [33, 102, 172];
    return `rgb(${Math.round(255 + (r - 255) * a)},${Math.round(255 + (g - 255) * a)},${Math.round(255 + (b - 255) * a)})`;
  }
  function mauDon(t) {                   // trắng -> xanh đậm
    const a = Math.max(0, Math.min(1, t));
    return `rgb(${Math.round(255 - 224 * a)},${Math.round(255 - 170 * a)},${Math.round(255 - 75 * a)})`;
  }

  /* cf: {hang[], cot[], M[][], gioiHan, tieuDe, nhanX, nhanY, chon:{hang,cot}, phanKy, chuoiO(v)} */
  function banDoNhiet(cv, cf, khiBam) {
    const dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth || 600, H = cf.cao || 380;
    cv.style.height = H + "px"; cv.width = W * dpr; cv.height = H * dpr;
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    g.font = "11.5px Segoe UI, Arial";
    const rongNhan = Math.max(...cf.hang.map(t => g.measureText(String(t)).width));
    const o = { trai: Math.ceil(rongNhan) + 34, phai: 70, tren: 34, duoi: 48 };
    const nh = cf.hang.length, nc = cf.cot.length;
    const cw = (W - o.trai - o.phai) / nc, ch = (H - o.tren - o.duoi) / nh;
    g.font = "600 14px Segoe UI, Arial"; g.fillStyle = "#1c2430"; g.textAlign = "left";
    g.fillText(cf.tieuDe || "", o.trai, 20);
    g.font = "11.5px Segoe UI, Arial";
    for (let i = 0; i < nh; i++) for (let j = 0; j < nc; j++) {
      const v = cf.M[i][j];
      g.fillStyle = cf.phanKy ? mauPhanKy(v, cf.gioiHan) : mauDon(v / (cf.gioiHan || 1));
      g.fillRect(o.trai + j * cw, o.tren + i * ch, cw - 1, ch - 1);
      const dam = cf.phanKy ? Math.abs(v) / cf.gioiHan > 0.55 : v / (cf.gioiHan || 1) > 0.55;
      g.fillStyle = dam ? "#fff" : "#1c2430"; g.textAlign = "center";
      g.fillText(cf.chuoiO ? cf.chuoiO(v, i, j) : v, o.trai + (j + .5) * cw, o.tren + (i + .5) * ch + 4);
      if (cf.chon && (cf.chon.hang === i && (cf.chon.cot === j || cf.chon.cot === undefined))) {
        g.strokeStyle = "#f0b400"; g.lineWidth = 3; g.strokeRect(o.trai + j * cw + 1, o.tren + i * ch + 1, cw - 3, ch - 3);
      }
    }
    g.fillStyle = "#1c2430"; g.textAlign = "right";
    cf.hang.forEach((t, i) => g.fillText(t, o.trai - 6, o.tren + (i + .5) * ch + 4));
    g.textAlign = "center";
    cf.cot.forEach((t, j) => g.fillText(t, o.trai + (j + .5) * cw, H - o.duoi + 15));
    g.fillText(cf.nhanX || "", o.trai + (W - o.trai - o.phai) / 2, H - 8);
    g.save(); g.translate(14, o.tren + (H - o.tren - o.duoi) / 2); g.rotate(-Math.PI / 2);
    g.fillText(cf.nhanY || "", 0, 0); g.restore();
    // thang màu
    const x0 = W - o.phai + 18, h0 = H - o.tren - o.duoi;
    for (let k = 0; k <= 100; k++) {
      const t = cf.phanKy ? (1 - k / 50) * cf.gioiHan : (1 - k / 100) * (cf.gioiHan || 1);
      g.fillStyle = cf.phanKy ? mauPhanKy(t, cf.gioiHan) : mauDon(t / (cf.gioiHan || 1));
      g.fillRect(x0, o.tren + k * h0 / 101, 14, h0 / 101 + 1);
    }
    g.strokeStyle = "#555"; g.lineWidth = 1; g.strokeRect(x0, o.tren, 14, h0);
    g.fillStyle = "#333"; g.textAlign = "left";
    g.fillText(cf.phanKy ? "+" + cf.gioiHan.toFixed(1) : (cf.gioiHan || 1), x0 + 17, o.tren + 8);
    g.fillText(cf.phanKy ? "-" + cf.gioiHan.toFixed(1) : "0", x0 + 17, o.tren + h0);
    if (cf.phanKy) g.fillText("0", x0 + 17, o.tren + h0 / 2 + 4);
    cv.onclick = khiBam ? (e) => {
      const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      const j = Math.floor((x - o.trai) / cw), i = Math.floor((y - o.tren) / ch);
      if (i >= 0 && i < nh && j >= 0 && j < nc) khiBam(i, j);
      else if (i >= 0 && i < nh && x < o.trai) khiBam(i, undefined);
    } : null;
    cv.style.cursor = khiBam ? "pointer" : "default";
  }
  return { banDoNhiet };
})();
