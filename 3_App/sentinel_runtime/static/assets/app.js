/* SENTINELAI shared front-end: navigation bar, activity colours, helpers and small SVG charts (offline). */
(function () {
  const ACT = ["Downstairs", "Jogging", "Sitting", "Standing", "Upstairs", "Walking"];
  const COLORS = { Downstairs: "#a855f7", Jogging: "#f97316", Sitting: "#eab308", Standing: "#14b8a6", Upstairs: "#3b82f6", Walking: "#22c55e" };
  const ICONS = { Downstairs: "⬇️", Jogging: "🏃", Sitting: "🪑", Standing: "🧍", Upstairs: "⬆️", Walking: "🚶" };
  const PAGES = [["/", "Home"], ["/har", "Sensor Pipeline"], ["/live-sensor", "Live Sensor"], ["/model", "Model Performance"],
                 ["/report", "Report"], ["/video", "Video Analysis"], ["/camera", "Live Camera"]];
  const NS = "http://www.w3.org/2000/svg";

  // ---------- theme + nav
  function store(k, v) { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } }
  const saved = store("sx-theme");
  if (saved) document.documentElement.dataset.theme = saved;

  function nav() {
    const css = `.sx-nav{position:sticky;top:0;z-index:50;display:flex;align-items:center;gap:6px;padding:10px 18px;flex-wrap:wrap;
      background:rgba(11,16,32,.82);backdrop-filter:blur(14px);border-bottom:1px solid rgba(148,163,184,.16);font:14px "Segoe UI",system-ui,sans-serif}
      .sx-nav .brand{display:flex;align-items:center;gap:9px;font-weight:800;color:#fff;letter-spacing:.04em;margin-right:14px;text-decoration:none}
      .sx-nav .brand span{background:linear-gradient(135deg,#22d3ee,#a855f7);-webkit-background-clip:text;background-clip:text;color:transparent}
      .sx-nav a.l{color:#cbd5e1;padding:7px 12px;border-radius:10px;text-decoration:none;font-weight:500}
      .sx-nav a.l:hover{background:rgba(148,163,184,.12);color:#fff}
      .sx-nav a.l.on{background:linear-gradient(135deg,rgba(34,211,238,.18),rgba(168,85,247,.22));color:#fff;box-shadow:inset 0 0 0 1px rgba(148,163,184,.25)}
      .sx-nav button{margin-left:auto;background:transparent;border:1px solid rgba(148,163,184,.3);color:#e2e8f0;border-radius:10px;padding:6px 10px;cursor:pointer}
      @media (max-width:760px){.sx-nav{flex-wrap:nowrap;overflow-x:auto;padding:8px 10px}.sx-nav a.l{white-space:nowrap;padding:6px 9px}.sx-nav .brand{margin-right:6px}}
      @media print{.sx-nav{display:none}}`;
    const st = document.createElement("style"); st.textContent = css; document.head.appendChild(st);
    const bar = document.createElement("nav"); bar.className = "sx-nav";
    const here = location.pathname.replace(/\/$/, "") || "/";
    bar.innerHTML = `<a class="brand" href="/"><svg width="26" height="26" viewBox="0 0 24 24"><defs><linearGradient id="sxg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#22d3ee"/><stop offset="1" stop-color="#a855f7"/></linearGradient></defs>
      <path fill="url(#sxg)" d="M12 2 3 6v6c0 5 3.8 9.4 9 10 5.2-.6 9-5 9-10V6l-9-4Zm0 5a3 3 0 1 1 0 6 3 3 0 0 1 0-6Zm0 13c-2.4-.4-4.5-1.8-5.6-3.8C7.8 14.8 10 14 12 14s4.2.8 5.6 2.2C16.5 18.2 14.4 19.6 12 20Z"/></svg>
      SENTINEL<span>AI</span></a>` +
      PAGES.map(([h, t]) => `<a class="l${h === here ? " on" : ""}" href="${h}">${t}</a>`).join("") +
      `<button title="Light / dark" id="sx-theme">◐</button>`;
    document.body.prepend(bar);
    bar.querySelector("#sx-theme").onclick = () => {
      const r = document.documentElement, next = r.dataset.theme === "light" ? "dark" : "light";
      r.dataset.theme = next; store("sx-theme", next);
    };
  }

  // ---------- helpers
  async function api(url, opt) {
    const r = await fetch(url, opt);
    const ct = r.headers.get("content-type") || "";
    const body = ct.includes("json") ? await r.json() : await r.text();
    if (!r.ok) throw new Error((body && body.detail) || body || r.statusText);
    return body;
  }
  const $ = (s, r) => (r || document).querySelector(s);
  function h(html) { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; }
  const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmtTime = (s) => { s = Math.round(s); const m = Math.floor(s / 60); return m ? `${m}m ${String(s % 60).padStart(2, "0")}s` : `${s}s`; };
  const pill = (a) => `<span class="pill" style="background:${COLORS[a] || "#64748b"}">${ICONS[a] || ""} ${esc(a)}</span>`;

  // ---------- svg charts
  function E(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function T(parent, x, y, text, attrs) { const t = E("text", Object.assign({ x, y }, attrs || {}), parent); t.textContent = text; return t; }
  function ticks(min, max, n) {
    const span = max - min || 1, raw = span / (n || 5), p = Math.pow(10, Math.floor(Math.log10(raw))), e = raw / p;
    const step = (e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1) * p, out = [];
    for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-6; v += step) out.push(+v.toPrecision(12));
    return out;
  }
  const fmtN = (v) => Math.abs(v) >= 1000 ? (v / 1000).toFixed(1) + "k" : Math.abs(v) < 10 && v % 1 ? (+v.toFixed(2)).toString() : (+v.toFixed(1)).toString();
  function holder(target) { const el = typeof target === "string" ? $(target) : target; el.innerHTML = ""; return el; }
  function legend(el, items) {
    el.appendChild(h(`<div class="legend">${items.map(([n, c]) => `<span><i style="background:${c}"></i>${esc(n)}</span>`).join("")}</div>`));
  }

  /* series: [{name, color, data:[y] (x = x0 + i*dx) | xy:[[x,y]], width, dash, area}] */
  function line(target, o) {
    const el = holder(target), W = o.width || 760, H = o.height || 220, m = { l: 48, r: 14, t: 12, b: o.xLabel ? 36 : 24 };
    const pts = o.series.map((s) => s.xy || s.data.map((y, i) => [(o.x0 || 0) + i * (o.dx || 1), y]));
    const all = pts.flat();
    let x0 = o.xMin ?? Math.min(...all.map((p) => p[0])), x1 = o.xMax ?? Math.max(...all.map((p) => p[0]));
    let y0 = o.yMin ?? Math.min(...all.map((p) => p[1])), y1 = o.yMax ?? Math.max(...all.map((p) => p[1]));
    if (o.yMin === undefined || o.yMax === undefined) { const pad = (y1 - y0 || 1) * 0.06; if (o.yMin === undefined) y0 -= pad; if (o.yMax === undefined) y1 += pad; }
    if (x1 === x0) x1 = x0 + 1;
    const X = (v) => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r), Y = (v) => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
    const s = E("svg", { viewBox: `0 0 ${W} ${H}`, class: "sx-chart" }, el);
    (o.bands || []).forEach((b) => {
      E("rect", { x: X(b.x0), y: m.t, width: Math.max(1, X(b.x1) - X(b.x0)), height: H - m.t - m.b, fill: b.color, opacity: b.opacity || 0.12, rx: 3 }, s);
      if (b.label) T(s, X(b.x0) + 4, m.t + 12 + (b.row || 0) * 12, b.label, { style: "font-size:10px" });
    });
    ticks(y0, y1, o.yTicks || 4).forEach((v) => { E("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "gl" }, s); T(s, m.l - 6, Y(v) + 4, fmtN(v), { "text-anchor": "end" }); });
    ticks(x0, x1, o.xTicks || 8).forEach((v) => T(s, X(v), H - m.b + 15, fmtN(v), { "text-anchor": "middle" }));
    if (o.xLabel) T(s, (W + m.l) / 2, H - 4, o.xLabel, { "text-anchor": "middle" });
    if (o.yLabel) T(s, 12, (H - m.b + m.t) / 2, o.yLabel, { "text-anchor": "middle", transform: `rotate(-90 12 ${(H - m.b + m.t) / 2})` });
    (o.lines || []).forEach((l) => E("path", { d: l.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join(""), stroke: "var(--muted)", "stroke-width": 0.7, opacity: 0.45, fill: "none" }, s));
    o.series.forEach((sr, k) => {
      const d = pts[k].map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join("");
      if (sr.area && pts[k].length) E("path", { d: d + `L${X(pts[k].at(-1)[0])},${Y(Math.max(y0, 0))}L${X(pts[k][0][0])},${Y(Math.max(y0, 0))}Z`, fill: sr.color, opacity: 0.12 }, s);
      E("path", { d, fill: "none", stroke: sr.color, "stroke-width": sr.width || 1.7, "stroke-dasharray": sr.dash || "", "stroke-linejoin": "round", opacity: sr.opacity || 1 }, s);
      if (sr.dots) pts[k].forEach((p) => E("circle", { cx: X(p[0]), cy: Y(p[1]), r: 3, fill: sr.color }, s));
    });
    if (o.legend !== false && o.series.length > 1) legend(el, o.series.map((s) => [s.name, s.color]));
    return el;
  }

  /* horizontal bars: {labels, values, colors|color, fmt, max} */
  function bars(target, o) {
    const el = holder(target), n = o.labels.length, rowH = o.rowH || 26, W = o.width || 760, lw = o.labelW || 170, H = n * rowH + 6;
    const max = o.max ?? Math.max(...o.values, 1e-9), s = E("svg", { viewBox: `0 0 ${W} ${H}`, class: "sx-chart" }, el);
    const fmt = o.fmt || ((v) => fmtN(v));
    o.labels.forEach((lab, i) => {
      const y = i * rowH + 3, w = Math.max(2, (o.values[i] / max) * (W - lw - 70)), c = (o.colors && o.colors[i]) || o.color || "url(#sxbar)";
      T(s, lw - 8, y + rowH / 2 + 2, lab, { "text-anchor": "end", style: "font-size:12px" });
      E("rect", { x: lw, y: y + 4, width: W - lw - 70, height: rowH - 10, rx: 6, fill: "var(--grid)" }, s);
      const r = E("rect", { x: lw, y: y + 4, width: 0, height: rowH - 10, rx: 6, fill: c }, s);
      requestAnimationFrame(() => { r.style.transition = "width .7s ease"; r.setAttribute("width", w); });
      T(s, lw + w + 8, y + rowH / 2 + 2, fmt(o.values[i]), { style: "font-size:12px;font-weight:600" });
    });
    const defs = E("defs", {}, s), g = E("linearGradient", { id: "sxbar" }, defs);
    E("stop", { offset: 0, "stop-color": "#22d3ee" }, g); E("stop", { offset: 1, "stop-color": "#a855f7" }, g);
    return el;
  }

  function donut(target, o) {
    const el = holder(target), S = 220, r = 80, cx = S / 2, cy = S / 2, tot = o.values.reduce((a, b) => a + b, 0) || 1;
    const wrap = h(`<div style="display:flex;gap:18px;align-items:center;flex-wrap:wrap"></div>`); el.appendChild(wrap);
    const s = E("svg", { viewBox: `0 0 ${S} ${S}`, class: "sx-chart", style: `max-width:${o.size || 210}px` }, wrap);
    let a0 = -Math.PI / 2;
    o.values.forEach((v, i) => {
      if (!v) return;
      const a1 = a0 + (v / tot) * Math.PI * 2 - 1e-4, big = a1 - a0 > Math.PI ? 1 : 0;
      const p = (a) => `${cx + r * Math.cos(a)},${cy + r * Math.sin(a)}`;
      E("path", { d: `M${p(a0)}A${r},${r} 0 ${big} 1 ${p(a1)}`, stroke: o.colors[i], "stroke-width": 30, fill: "none" }, s);
      a0 = a1 + 1e-4;
    });
    if (o.center) { T(s, cx, cy + 2, o.center, { "text-anchor": "middle", style: "font-size:24px;font-weight:700;fill:var(--text)" }); }
    if (o.sub) T(s, cx, cy + 22, o.sub, { "text-anchor": "middle" });
    wrap.appendChild(h(`<div class="legend" style="flex-direction:column;gap:6px">${o.labels.map((l, i) =>
      `<span><i style="background:${o.colors[i]}"></i>${esc(l)} — <b style="color:var(--text)">${(o.fmt || ((v) => pct(v / tot)))(o.values[i])}</b></span>`).join("")}</div>`));
    return el;
  }

  /* values: 2-D; mode "seq" (0..max, counts) or "div" (-lim..lim) */
  function heat(target, o) {
    const el = holder(target), R = o.values.length, C = o.values[0].length, lw = o.labelW || 110, th = o.topH || 70;
    const cw = o.cell || Math.max(10, Math.min(46, (760 - lw) / C)), ch = o.cellH || Math.min(34, cw), W = lw + C * cw + 4, H = th + R * ch + 4;
    const s = E("svg", { viewBox: `0 0 ${W} ${H}`, class: "sx-chart", style: `max-width:${W * (o.scale || 1.25)}px` }, el);
    const lim = o.lim || 3;
    o.values.forEach((row, i) => {
      const rmax = o.rowNorm ? Math.max(...row, 1) : (o.max || Math.max(...o.values.flat(), 1));
      row.forEach((v, j) => {
        let fill;
        if (o.mode === "div") { const t = Math.max(-1, Math.min(1, v / lim)); fill = t >= 0 ? `rgba(249,115,22,${0.08 + 0.85 * t})` : `rgba(59,130,246,${0.08 - 0.85 * t})`; }
        else fill = `rgba(99,102,241,${0.06 + 0.9 * (v / rmax)})`;
        E("rect", { x: lw + j * cw, y: th + i * ch, width: cw - 2, height: ch - 2, rx: 3, fill }, s);
        if (o.showValues) T(s, lw + j * cw + cw / 2 - 1, th + i * ch + ch / 2 + 3, o.cellText ? o.cellText(v, i, j) : v,
          { "text-anchor": "middle", style: `font-size:${Math.min(12, cw / 3)}px;fill:${v / rmax > 0.55 ? "#fff" : "var(--text)"};font-weight:600` });
      });
      if (o.rowLabels) T(s, lw - 6, th + i * ch + ch / 2 + 3, o.rowLabels[i], { "text-anchor": "end", style: "font-size:11px" });
    });
    if (o.colLabels) o.colLabels.forEach((l, j) => T(s, lw + j * cw + cw / 2, th - 6, l, { transform: `rotate(-45 ${lw + j * cw + cw / 2} ${th - 6})`, style: "font-size:10.5px" }));
    if (o.corner) T(s, 4, 12, o.corner, { style: "font-size:10.5px" });
    return el;
  }

  /* rows: [{label, items:[{start,end,code}]}] */
  function timeline(target, o) {
    const el = holder(target), W = o.width || 760, lw = o.labelW || 90, rh = 26, H = o.rows.length * (rh + 8) + 22;
    const tot = o.total || Math.max(1, ...o.rows.flatMap((r) => r.items.map((i) => i.end)));
    const X = (v) => lw + (v / tot) * (W - lw - 8), s = E("svg", { viewBox: `0 0 ${W} ${H}`, class: "sx-chart" }, el);
    o.rows.forEach((r, k) => {
      const y = k * (rh + 8);
      T(s, lw - 8, y + rh / 2 + 4, r.label, { "text-anchor": "end", style: "font-size:12px" });
      E("rect", { x: lw, y, width: W - lw - 8, height: rh, rx: 6, fill: "var(--grid)" }, s);
      r.items.forEach((it) => {
        const a = ACT[it.code] || "?", rect = E("rect", { x: X(it.start), y, width: Math.max(1, X(it.end) - X(it.start)), height: rh, fill: it.code < 0 ? "#64748b" : COLORS[a], opacity: it.conf ? 0.45 + 0.55 * it.conf : 0.9 }, s);
        E("title", {}, rect).textContent = `${a}  ${it.start}s - ${it.end}s${it.conf ? "  (" + pct(it.conf, 0) + ")" : ""}`;
      });
    });
    ticks(0, tot, 8).forEach((v) => T(s, X(v), H - 4, fmtTime(v), { "text-anchor": "middle" }));
    if (o.legend !== false) legend(el, ACT.map((a) => [a, COLORS[a]]));
    return el;
  }

  window.SX = { ACT, COLORS, ICONS, api, $, h, pct, esc, fmtTime, pill, line, bars, donut, heat, timeline, legend, store };
  document.addEventListener("DOMContentLoaded", nav);
})();
