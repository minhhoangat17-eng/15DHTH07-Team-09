/* charts.js - thư viện biểu đồ nhỏ tự viết bằng Canvas 2D (không CDN, chạy offline).
 * Mọi biểu đồ có tiêu đề, nhãn hai trục kèm đơn vị và chú giải khi có nhiều đường.
 * Phân biệt chuỗi bằng cả màu, kiểu nét và hình điểm (không chỉ dựa vào màu). */
const BieuDo = (() => {
  const MAU = ["#0b5394", "#c0392b", "#1b7a43", "#7b3fa0", "#b35900", "#00708a", "#8a5a00",
               "#4d4d4d", "#a3195b", "#2f4f7f"];
  const NET = [[], [6, 4], [2, 3], [10, 3, 2, 3]];
  const HINH = ["tron", "vuong", "tamgiac", "thoi"];

  function chuanBi(cv, cao) {
    const dpr = window.devicePixelRatio || 1;
    const rong = cv.clientWidth || cv.parentElement.clientWidth || 600;
    cv.style.height = cao + "px";
    cv.width = Math.round(rong * dpr); cv.height = Math.round(cao * dpr);
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, rong, cao);
    g.font = "12px Segoe UI, Arial";
    return { g, rong, cao };
  }

  function veHinh(g, x, y, hinh, r) {
    g.beginPath();
    if (hinh === "vuong") g.rect(x - r, y - r, 2 * r, 2 * r);
    else if (hinh === "tamgiac") { g.moveTo(x, y - r); g.lineTo(x + r, y + r); g.lineTo(x - r, y + r); g.closePath(); }
    else if (hinh === "thoi") { g.moveTo(x, y - r); g.lineTo(x + r, y); g.lineTo(x, y + r); g.lineTo(x - r, y); g.closePath(); }
    else g.arc(x, y, r, 0, 2 * Math.PI);
  }

  function nice(min, max, n = 5) {
    if (min === max) { min -= 1; max += 1; }
    const buoc0 = (max - min) / n, mu = Math.pow(10, Math.floor(Math.log10(buoc0)));
    const buoc = [1, 2, 2.5, 5, 10].map(v => v * mu).find(v => v >= buoc0);
    const a = Math.floor(min / buoc) * buoc, b = Math.ceil(max / buoc) * buoc;
    const ve = []; for (let v = a; v <= b + buoc / 2; v += buoc) ve.push(+v.toFixed(10));
    return { a, b, ve };
  }

  function khung(g, W, H, o, tieuDe, nhanX, nhanY, nhanY2) {
    g.fillStyle = "#1c2430"; g.font = "600 14px Segoe UI, Arial"; g.textAlign = "left";
    g.fillText(tieuDe || "", o.trai, 18);
    g.font = "12px Segoe UI, Arial"; g.fillStyle = "#333";
    g.textAlign = "center"; g.fillText(nhanX || "", o.trai + (W - o.trai - o.phai) / 2, H - 6);
    g.save(); g.translate(14, o.tren + (H - o.tren - o.duoi) / 2); g.rotate(-Math.PI / 2);
    g.fillText(nhanY || "", 0, 0); g.restore();
    if (nhanY2) {
      g.save(); g.translate(W - 10, o.tren + (H - o.tren - o.duoi) / 2); g.rotate(Math.PI / 2);
      g.fillText(nhanY2, 0, 0); g.restore();
    }
  }

  function truc(g, W, H, o, sx, sy, tx, ty, nhanTx) {
    g.strokeStyle = "#e3e7ec"; g.fillStyle = "#333"; g.lineWidth = 1; g.font = "11.5px Segoe UI, Arial";
    ty.ve.forEach(v => { const y = sy(v); g.beginPath(); g.moveTo(o.trai, y); g.lineTo(W - o.phai, y); g.stroke();
      g.textAlign = "right"; g.fillText(+v.toFixed(3), o.trai - 6, y + 4); });
    tx.forEach((v, i) => { const x = sx(v); g.textAlign = "center";
      g.fillText(nhanTx ? nhanTx[i] : +(+v).toFixed(3), x, H - o.duoi + 15); });
    g.strokeStyle = "#555"; g.beginPath(); g.moveTo(o.trai, o.tren); g.lineTo(o.trai, H - o.duoi);
    g.lineTo(W - o.phai, H - o.duoi); g.stroke();
  }

  function chuGiai(g, ds, x0, y0, rongToiDa) {
    let x = x0, y = y0;
    ds.forEach((d, i) => {
      const w = g.measureText(d.ten).width + 46;
      if (x + w > x0 + rongToiDa) { x = x0; y += 18; }
      g.strokeStyle = d.mau; g.lineWidth = 2.2; g.setLineDash(d.net || []);
      g.beginPath(); g.moveTo(x, y); g.lineTo(x + 24, y); g.stroke(); g.setLineDash([]);
      if (d.hinh) { g.fillStyle = d.mau; veHinh(g, x + 12, y, d.hinh, 3.5); g.fill(); }
      g.fillStyle = "#222"; g.textAlign = "left"; g.fillText(d.ten, x + 30, y + 4);
      x += w;
    });
    return y;
  }

  /* Đường có dải sai số. chuoi: [{ten, x[], y[], dlc[]?, mau?, truc2?}] ; vach: giá trị x vạch dọc */
  function duong(cv, cf) {
    const H = cf.cao || 320, { g, rong: W } = chuanBi(cv, H);
    const coTruc2 = cf.chuoi.some(c => c.truc2);
    const o = { trai: 56, phai: coTruc2 ? 58 : 18, tren: 50, duoi: 40 };
    const ds = cf.chuoi.map((c, i) => ({ ...c, mau: c.mau || MAU[i % MAU.length],
      net: c.net || NET[i % NET.length], hinh: c.hinh === undefined ? HINH[i % HINH.length] : c.hinh }));
    g.font = "12px Segoe UI, Arial";
    const yCG = chuGiai(g, ds, o.trai, 36, W - o.trai - o.phai);
    o.tren = yCG + 14;
    const tatX = ds.flatMap(c => c.x);
    const xmin = cf.xmin ?? Math.min(...tatX), xmax = cf.xmax ?? Math.max(...tatX);
    const gt1 = ds.filter(c => !c.truc2).flatMap(c => c.y.map((v, i) => [v - (c.dlc ? c.dlc[i] : 0), v + (c.dlc ? c.dlc[i] : 0)]).flat());
    const ty = nice(cf.ymin ?? Math.min(...gt1), cf.ymax ?? Math.max(...gt1));
    const sx = v => o.trai + (v - xmin) / (xmax - xmin || 1) * (W - o.trai - o.phai);
    const sy = v => H - o.duoi - (v - ty.a) / (ty.b - ty.a) * (H - o.tren - o.duoi);
    khung(g, W, H, o, cf.tieuDe, cf.nhanX, cf.nhanY, cf.nhanY2);
    truc(g, W, H, o, sx, sy, nice(xmin, xmax, 8).ve.filter(v => v >= xmin && v <= xmax), ty);
    let sy2 = null;
    if (coTruc2) {
      const gt2 = ds.filter(c => c.truc2).flatMap(c => c.y);
      const t2 = nice(cf.y2min ?? Math.min(...gt2), cf.y2max ?? Math.max(...gt2));
      sy2 = v => H - o.duoi - (v - t2.a) / (t2.b - t2.a) * (H - o.tren - o.duoi);
      g.textAlign = "left"; g.fillStyle = "#333";
      t2.ve.forEach(v => g.fillText(v, W - o.phai + 6, sy2(v) + 4));
    }
    ds.forEach(c => {
      const syc = c.truc2 ? sy2 : sy;
      if (c.dlc) {
        g.fillStyle = c.mau + "2e"; g.beginPath();
        c.x.forEach((x, i) => { const p = [sx(x), syc(c.y[i] + c.dlc[i])]; i ? g.lineTo(...p) : g.moveTo(...p); });
        for (let i = c.x.length - 1; i >= 0; i--) g.lineTo(sx(c.x[i]), syc(c.y[i] - c.dlc[i]));
        g.closePath(); g.fill();
      }
      g.strokeStyle = c.mau; g.lineWidth = 2.2; g.setLineDash(c.net); g.beginPath();
      c.x.forEach((x, i) => { const p = [sx(x), syc(c.y[i])]; i ? g.lineTo(...p) : g.moveTo(...p); });
      g.stroke(); g.setLineDash([]);
      if (c.hinh && c.x.length <= 20) { g.fillStyle = c.mau; c.x.forEach((x, i) => { veHinh(g, sx(x), syc(c.y[i]), c.hinh, 3.5); g.fill(); }); }
    });
    if (cf.vach !== undefined && cf.vach !== null) {
      const x = sx(cf.vach); g.strokeStyle = "#111"; g.lineWidth = 1.5; g.setLineDash([4, 3]);
      g.beginPath(); g.moveTo(x, o.tren); g.lineTo(x, H - o.duoi); g.stroke(); g.setLineDash([]);
      g.fillStyle = "#111"; g.textAlign = "center"; g.fillText(cf.nhanVach || "", x, o.tren - 4);
    }
    (cf.ngang || []).forEach((n, i) => {
      const y = sy(n.y); g.strokeStyle = n.mau || "#777"; g.setLineDash([2, 4]); g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(o.trai, y); g.lineTo(W - o.phai, y); g.stroke(); g.setLineDash([]);
      g.fillStyle = n.mau || "#555"; g.textAlign = "right"; g.fillText(n.ten, W - o.phai - 4, y - 4);
    });
  }

  /* Cột có thanh sai số */
  function cot(cv, cf) {
    const H = cf.cao || 320, { g, rong: W } = chuanBi(cv, H);
    const o = { trai: 56, phai: 16, tren: 34, duoi: cf.duoi || 80 };
    const n = cf.nhan.length, tren = cf.gia_tri.map((v, i) => v + (cf.dlc ? cf.dlc[i] : 0));
    const ty = nice(cf.ymin ?? 0, cf.ymax ?? Math.max(...tren));
    const bw = (W - o.trai - o.phai) / n;
    const sy = v => H - o.duoi - (v - ty.a) / (ty.b - ty.a) * (H - o.tren - o.duoi);
    khung(g, W, H, o, cf.tieuDe, cf.nhanX, cf.nhanY);
    truc(g, W, H, o, () => 0, sy, [], ty);
    cf.nhan.forEach((t, i) => {
      const x = o.trai + i * bw + bw * 0.15, w = bw * 0.7, v = cf.gia_tri[i];
      g.fillStyle = (cf.mau && cf.mau[i]) || "#6c9bd2"; g.fillRect(x, sy(v), w, sy(ty.a) - sy(v));
      g.strokeStyle = "#1c2430"; g.lineWidth = 1; g.strokeRect(x, sy(v), w, sy(ty.a) - sy(v));
      if (cf.dlc) { const c = x + w / 2; g.beginPath(); g.moveTo(c, sy(v - cf.dlc[i])); g.lineTo(c, sy(v + cf.dlc[i]));
        g.moveTo(c - 5, sy(v - cf.dlc[i])); g.lineTo(c + 5, sy(v - cf.dlc[i]));
        g.moveTo(c - 5, sy(v + cf.dlc[i])); g.lineTo(c + 5, sy(v + cf.dlc[i])); g.stroke(); }
      g.fillStyle = "#1c2430"; g.textAlign = "center";
      g.fillText(cf.dinhDang ? cf.dinhDang(v) : v, x + w / 2, sy(v + (cf.dlc ? cf.dlc[i] : 0)) - 5);
      g.save(); g.translate(x + w / 2, H - o.duoi + 10); g.rotate(cf.xoay ? -Math.PI / 5 : 0);
      g.textAlign = cf.xoay ? "right" : "center"; g.fillText(t, 0, cf.xoay ? 4 : 6); g.restore();
    });
  }

  /* Phân tán 2D tô theo nhãn, mỗi lớp một màu + một hình */
  function phanTan(cv, cf) {
    const H = cf.cao || 420, { g, rong: W } = chuanBi(cv, H);
    const o = { trai: 56, phai: 16, tren: 50, duoi: 40 };
    const lop = cf.lop, ds = lop.map((c, i) => ({ ten: c, mau: MAU[i % 10], hinh: HINH[i % 4], net: [] }));
    const yCG = chuGiai(g, ds.map(d => ({ ...d, net: [] })), o.trai, 36, W - o.trai - o.phai);
    o.tren = yCG + 14;
    const tx = nice(Math.min(...cf.x), Math.max(...cf.x)), ty = nice(Math.min(...cf.y), Math.max(...cf.y));
    const sx = v => o.trai + (v - tx.a) / (tx.b - tx.a) * (W - o.trai - o.phai);
    const sy = v => H - o.duoi - (v - ty.a) / (ty.b - ty.a) * (H - o.tren - o.duoi);
    khung(g, W, H, o, cf.tieuDe, cf.nhanX, cf.nhanY);
    truc(g, W, H, o, sx, sy, tx.ve, ty);
    const thuTu = cf.nhan.map((n, i) => i).sort((a, b) => cf.lon.includes(cf.nhan[a]) - cf.lon.includes(cf.nhan[b]));
    thuTu.forEach(i => {
      const k = lop.indexOf(cf.nhan[i]); const lon = cf.lon.includes(cf.nhan[i]);
      g.fillStyle = MAU[k % 10] + (lon ? "ff" : "99"); veHinh(g, sx(cf.x[i]), sy(cf.y[i]), HINH[k % 4], lon ? 5 : 2.6); g.fill();
      if (lon) { g.strokeStyle = "#000"; g.lineWidth = 1; g.stroke(); }
    });
  }
  return { duong, cot, phanTan, MAU };
})();
