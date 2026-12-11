"use strict";
/* AI 주식 검증 — reads ../data/app.json (written daily by the pipeline) and renders four screens.
   All data text goes into the DOM through textContent / createTextNode. */

const DATA_URL = "../data/app.json";
const SVG = "http://www.w3.org/2000/svg";
const HZ = ["1M", "3M", "6M", "9M", "12M"];
const HZ_KO = { "1W": "1주", "1M": "1달", "3M": "3달", "6M": "6달", "9M": "9달", "12M": "1년" };
const MODEL_KO = { Ensemble: "3개 평균", GradientBoost: "그래디언트 부스팅", RandomForest: "랜덤 포레스트", DenseLSTM: "Dense-LSTM(딥러닝)" };
let DATA = null;
const state = { record: "live", calH: "1M", eventH: "1M", whyH: "1M", query: "" };

/* ---------- tiny DOM helpers ---------- */
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith("aria-") && v != null) { el.setAttribute(k, String(v)); continue; }
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k === "style") el.setAttribute("style", v);
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  return el;
}
function s(tag, attrs, ...kids) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid != null) el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  return el;
}
/* Charts are drawn at the card's real pixel width so 11px text stays 11px on a phone. */
function chartWidth() {
  const v = document.getElementById("view");
  return Math.max(280, Math.min(660, (v ? v.clientWidth : 640) - 28 - 36));
}
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/* ---------- formatting ---------- */
const pct = (x, d = 1) => (x == null ? "—" : `${x > 0 ? "+" : ""}${(x * 100).toFixed(d)}%`);
const prob = (x) => (x == null ? "—" : `${Math.round(x * 100)}%`);
const pnum = (x, d = 1) => (x == null ? "—" : `${x.toFixed(d)}%`);
const usd = (x) => (x == null ? "—" : "$" + x.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }));
const tval = (x) => (x == null ? "—" : x.toFixed(1));
const monthKo = (m) => `${Number(m.slice(5, 7))}월`;
const ymKo = (m) => `${m.slice(2, 4)}.${m.slice(5, 7)}`;
function kst(iso) {
  const d = new Date(iso);
  return d.toLocaleString("ko-KR", { timeZone: "Asia/Seoul", month: "long", day: "numeric", hour: "2-digit", minute: "2-digit" });
}
function nextWeekday(iso) {
  const d = new Date(iso.slice(0, 10) + "T12:00:00Z");
  do d.setUTCDate(d.getUTCDate() + 1); while ([0, 6].includes(d.getUTCDay()));
  return d.toISOString().slice(0, 10);
}
const dayKo = (ymd) => `${Number(ymd.slice(5, 7))}월 ${Number(ymd.slice(8, 10))}일`;
const signClass = (x) => (x == null ? "" : x >= 0 ? "up" : "down");

/* ---------- tooltip ---------- */
const tip = () => document.getElementById("tip");
function showTip(x, y, title, rows) {
  const t = tip();
  t.replaceChildren(h("div", { class: "t", text: title }),
    ...rows.map((r) => h("div", { class: "r" },
      h("span", {}, r.color ? h("i", { class: "key", style: `background:${r.color}` }) : null, r.name),
      h("b", { text: r.value }))));
  t.hidden = false;
  const w = t.offsetWidth, hh = t.offsetHeight;
  t.style.left = Math.min(window.innerWidth - w - 8, Math.max(8, x + 12)) + "px";
  t.style.top = Math.max(8, y - hh - 12) + "px";
}
const hideTip = () => { tip().hidden = true; };

/* ---------- charts ---------- */
function niceTicks(lo, hi, n = 4) {
  const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((v) => v >= step0);
  const out = [], start = Math.floor(lo / step + 1e-9), end = Math.ceil(hi / step - 1e-9);
  for (let k = start; k <= end; k++) out.push(+(k * step).toFixed(10));
  return out;
}
function legend(items) {
  return h("div", { class: "legend" }, items.map((it) =>
    h("span", {}, h("i", { class: it.line ? "key" : "sw", style: `background:${it.color}` }), it.name)));
}

/* Lines: cumulative growth, one tooltip lists every series at the pointer's X. */
function lineChart({ labels, series, fmt, height = 230 }) {
  const W = chartWidth(), H = height, m = { l: 44, r: W < 420 ? 52 : 70, t: 14, b: 26 };
  const all = series.flatMap((sr) => sr.values);
  const ticks = niceTicks(Math.min(...all), Math.max(...all));
  const y0 = ticks[0], y1 = ticks[ticks.length - 1];
  const X = (i) => m.l + (i / Math.max(1, labels.length - 1)) * (W - m.l - m.r);
  const Y = (v) => m.t + (1 - (v - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: 0,
    "aria-label": series.map((sr) => `${sr.name} ${fmt(sr.values[sr.values.length - 1])}`).join(", ") });
  for (const v of ticks) {
    svg.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: css("--grid"), "stroke-width": 1 }));
    svg.append(s("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, fmt(v)));
  }
  const every = Math.ceil(labels.length / (W < 420 ? 4 : 6));
  labels.forEach((lb, i) => { if (i % every === 0 || i === labels.length - 1) svg.append(s("text", { x: X(i), y: H - 6, "text-anchor": "middle" }, lb)); });
  const cross = s("line", { y1: m.t, y2: H - m.b, stroke: css("--axis"), "stroke-width": 1, visibility: "hidden" });
  svg.append(cross);
  const ends = [];
  for (const sr of series) {
    const d = sr.values.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join("");
    svg.append(s("path", { d, fill: "none", stroke: sr.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    const li = sr.values.length - 1;
    svg.append(s("circle", { cx: X(li), cy: Y(sr.values[li]), r: 4.5, fill: sr.color, stroke: css("--surface"), "stroke-width": 2 }));
    ends.push({ y: Y(sr.values[li]), text: fmt(sr.values[li]) });
  }
  // End labels only when they don't collide; otherwise legend + tooltip carry them.
  const ys = ends.map((e) => e.y).sort((a, b) => a - b);
  if (ys.every((y, i) => i === 0 || y - ys[i - 1] >= 15))
    for (const e of ends) svg.append(s("text", { class: "lbl", x: W - m.r + 8, y: e.y + 4 }, e.text));
  const dots = series.map((sr) => { const c = s("circle", { r: 4.5, fill: sr.color, stroke: css("--surface"), "stroke-width": 2, visibility: "hidden" }); svg.append(c); return c; });
  const hit = s("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
  svg.append(hit);
  let cur = labels.length - 1;
  function show(i, cx, cy) {
    cur = i;
    cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i)); cross.setAttribute("visibility", "visible");
    dots.forEach((c, k) => { c.setAttribute("cx", X(i)); c.setAttribute("cy", Y(series[k].values[i])); c.setAttribute("visibility", "visible"); });
    showTip(cx, cy, labels[i], series.map((sr) => ({ color: sr.color, name: sr.name, value: fmt(sr.values[i]) })));
  }
  function hide() { cross.setAttribute("visibility", "hidden"); dots.forEach((c) => c.setAttribute("visibility", "hidden")); hideTip(); }
  svg.addEventListener("pointermove", (e) => {
    const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
    const i = Math.max(0, Math.min(labels.length - 1, Math.round(((px - m.l) / (W - m.l - m.r)) * (labels.length - 1))));
    show(i, e.clientX, e.clientY);
  });
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    const i = Math.max(0, Math.min(labels.length - 1, cur + (e.key === "ArrowRight" ? 1 : -1)));
    const r = svg.getBoundingClientRect();
    show(i, r.left + (X(i) / W) * r.width, r.top + 20);
  });
  return h("div", { class: "chart" }, svg);
}

/* Bar with a 4px rounded data end, square at the baseline. */
function barPath(x, base, end, w, r = 4) {
  const up = end < base, len = Math.abs(end - base);
  const rr = Math.min(r, len, w / 2);
  if (len < 0.5) return "";
  return up
    ? `M${x},${base}V${end + rr}Q${x},${end} ${x + rr},${end}H${x + w - rr}Q${x + w},${end} ${x + w},${end + rr}V${base}Z`
    : `M${x},${base}V${end - rr}Q${x},${end} ${x + rr},${end}H${x + w - rr}Q${x + w},${end} ${x + w},${end - rr}V${base}Z`;
}

/* Diverging columns around zero: each month's AI return minus the Nasdaq's. */
function divergingBars({ labels, values, tipFor, height = 200 }) {
  const W = chartWidth(), H = height, m = { l: 48, r: 10, t: 12, b: 26 };
  const lim = Math.max(0.01, ...values.map(Math.abs));
  const ticks = niceTicks(-lim, lim, 4);  // symmetric around zero
  const y0 = ticks[0], y1 = ticks[ticks.length - 1];
  const Y = (v) => m.t + (1 - (v - y0) / (y1 - y0)) * (H - m.t - m.b);
  const band = (W - m.l - m.r) / values.length, bw = Math.min(24, band - 2);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "월별 나스닥 대비 초과수익" });
  for (const v of ticks) {
    svg.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: v === 0 ? css("--axis") : css("--grid"), "stroke-width": 1 }));
    svg.append(s("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, pct(v, 0)));
  }
  const every = Math.ceil(values.length / (W < 420 ? 4 : 8));
  values.forEach((v, i) => {
    const x = m.l + i * band + (band - bw) / 2;
    const g = s("g", { tabindex: 0, role: "img", "aria-label": `${labels[i]} ${pct(v)}` });
    g.append(s("rect", { x: m.l + i * band, y: m.t, width: band, height: H - m.t - m.b, fill: "transparent" }));
    const bar = s("path", { d: barPath(x, Y(0), Y(v), bw), fill: v >= 0 ? css("--pos") : css("--neg") });
    g.append(bar);
    const on = (e) => { bar.setAttribute("opacity", 0.75); const r = g.getBoundingClientRect(); showTip(e.clientX ?? r.left + r.width / 2, e.clientY ?? r.top, labels[i], tipFor(i)); };
    const off = () => { bar.removeAttribute("opacity"); hideTip(); };
    g.addEventListener("pointermove", on); g.addEventListener("pointerleave", off);
    g.addEventListener("focus", on); g.addEventListener("blur", off);
    svg.append(g);
    if (i % every === 0 || i === values.length - 1) svg.append(s("text", { x: x + bw / 2, y: H - 6, "text-anchor": "middle" }, labels[i]));
  });
  return h("div", { class: "chart" }, svg);
}

/* Grouped columns: AI accuracy next to "always up" for each horizon. */
function groupedBars({ labels, series, fmt, height = 210 }) {
  const W = chartWidth(), H = height, m = { l: 40, r: 10, t: 22, b: 26 };
  const ticks = [0, 25, 50, 75, 100];
  const Y = (v) => m.t + (1 - v / 100) * (H - m.t - m.b);
  const band = (W - m.l - m.r) / labels.length, bw = Math.min(24, (band - 20) / series.length - 2);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "기간별 적중률" });
  for (const v of ticks) {
    svg.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: v === 0 ? css("--axis") : css("--grid"), "stroke-width": 1 }));
    svg.append(s("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, v + "%"));
  }
  labels.forEach((lb, i) => {
    const gx = m.l + i * band + (band - (bw + 2) * series.length) / 2;
    const g = s("g", { tabindex: 0, role: "img", "aria-label": `${lb}: ` + series.map((sr) => `${sr.name} ${fmt(sr.values[i])}`).join(", ") });
    g.append(s("rect", { x: m.l + i * band, y: m.t, width: band, height: H - m.t - m.b, fill: "transparent" }));
    const bars = series.map((sr, k) => { const b = s("path", { d: barPath(gx + k * (bw + 2), Y(0), Y(sr.values[i]), bw), fill: sr.color }); g.append(b); return b; });
    g.append(s("text", { class: "lbl", x: gx + bw / 2, y: Y(series[0].values[i]) - 6, "text-anchor": "middle" }, Math.round(series[0].values[i])));
    const on = (e) => { bars.forEach((b) => b.setAttribute("opacity", 0.8)); const r = g.getBoundingClientRect();
      showTip(e.clientX ?? r.left + r.width / 2, e.clientY ?? r.top, lb, series.map((sr) => ({ color: sr.color, name: sr.name, value: fmt(sr.values[i]) }))); };
    const off = () => { bars.forEach((b) => b.removeAttribute("opacity")); hideTip(); };
    g.addEventListener("pointermove", on); g.addEventListener("pointerleave", off);
    g.addEventListener("focus", on); g.addEventListener("blur", off);
    svg.append(g);
    svg.append(s("text", { x: m.l + i * band + band / 2, y: H - 6, "text-anchor": "middle" }, lb));
  });
  return h("div", { class: "chart" }, svg);
}

/* Calibration: what the AI said (x) vs how often it really rose (y); the diagonal is "said = happened". */
function calibrationChart(rows) {
  const W = chartWidth(), H = Math.round(Math.min(300, W * 0.75)), m = { l: 44, r: 16, t: 14, b: 40 };
  const X = (v) => m.l + (v / 100) * (W - m.l - m.r);
  const Y = (v) => m.t + (1 - v / 100) * (H - m.t - m.b);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "AI가 말한 확률과 실제로 오른 비율" });
  for (const v of [0, 25, 50, 75, 100]) {
    svg.append(s("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: css("--grid"), "stroke-width": 1 }));
    svg.append(s("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, v + "%"));
    svg.append(s("text", { x: X(v), y: H - m.b + 16, "text-anchor": "middle" }, v + "%"));
  }
  svg.append(s("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, "AI가 말한 오를 확률 →"));
  svg.append(s("line", { x1: X(0), y1: Y(0), x2: X(100), y2: Y(100), stroke: css("--axis"), "stroke-width": 1 }));
  svg.append(s("text", { x: X(88), y: Y(96), "text-anchor": "end" }, "말한 대로 맞았다면 이 선 위"));
  const pts = rows.map((r) => [X(r.SaidPct), Y(r.RosePct)]);
  svg.append(s("path", { d: pts.map((p, i) => `${i ? "L" : "M"}${p[0]},${p[1]}`).join(""), fill: "none", stroke: css("--s1"), "stroke-width": 2 }));
  rows.forEach((r, i) => {
    const g = s("g", { tabindex: 0, role: "img", "aria-label": `${r.Band}: 실제 ${pnum(r.RosePct, 0)}` });
    g.append(s("circle", { cx: pts[i][0], cy: pts[i][1], r: 14, fill: "transparent" }));
    const dot = s("circle", { cx: pts[i][0], cy: pts[i][1], r: 5, fill: css("--s1"), stroke: css("--surface"), "stroke-width": 2 });
    g.append(dot);
    const on = (e) => { dot.setAttribute("r", 7); const b = g.getBoundingClientRect();
      showTip(e.clientX ?? b.left, e.clientY ?? b.top, `AI가 ${r.Band}라고 했을 때`, [
        { name: "실제로 오른 비율", value: pnum(r.RosePct, 0) }, { name: "AI가 말한 평균", value: pnum(r.SaidPct, 0) },
        { name: "건수", value: r.N.toLocaleString() }]); };
    const off = () => { dot.setAttribute("r", 5); hideTip(); };
    g.addEventListener("pointermove", on); g.addEventListener("pointerleave", off);
    g.addEventListener("focus", on); g.addEventListener("blur", off);
    svg.append(g);
  });
  return h("div", { class: "chart" }, svg);
}

/* ---------- shared pieces ---------- */
function closed(months) { return (months || []).filter((m) => !m.Open); }
function growth(months, key) {
  let v = 1; const out = [1];
  for (const mo of months) { v *= 1 + mo[key]; out.push(v); }
  return out;
}
/* ---------- screens ---------- */
/* Rule of thumb for every screen: one message per card, a question as the title,
   one picture or big number, at most one short line; everything else sits in "자세히 보기". */
function more(...kids) {
  const label = typeof kids[0] === "string" ? kids.shift() : "자세히 보기";
  return h("details", { class: "more" }, h("summary", { text: label }), h("div", { class: "morebody" }, ...kids));
}
function card(title, ...kids) { return h("div", { class: "card" }, h("h2", { text: title }), ...kids); }
function line(text) { return h("p", { class: "one", text }); }
function vs(ai, nasdaq) {
  const item = (name, color, v) => h("div", {}, h("span", {}, h("i", { class: "key", style: `background:${color}` }), name), h("strong", { class: signClass(v), text: pct(v, 0) }));
  return h("div", { class: "vs" }, item("AI 5종목", css("--s1"), ai), h("b", { class: "vsx", text: "vs" }), item("나스닥", css("--s2"), nasdaq));
}
function disclaimer(extra) {
  return h("p", { class: "foot" }, extra ? h("span", { class: "footnote", text: extra }) : null,
    "AI 실험 기록이며 투자 권유가 아닙니다 · ", h("a", { href: DATA.repo, target: "_blank", rel: "noopener", text: "GitHub에서 코드 보기" }));
}
function growthChart(months) {
  const labels = ["시작", ...months.map((m) => ymKo(m.HoldMonth))];
  const series = [
    { name: "AI 5종목", color: css("--s1"), values: growth(months, "Top5") },
    { name: "나스닥", color: css("--s2"), values: growth(months, "QQQ") },
  ];
  return [legend(series.map((x) => ({ ...x, line: true }))), lineChart({ labels, series, fmt: (v) => pct(v - 1, 0) })];
}
function lean(p) {
  if (p == null) return { word: "—", cls: "" };
  if (p >= 0.6) return { word: "오를 쪽", cls: "up" };
  if (p <= 0.4) return { word: "내릴 쪽", cls: "down" };
  return { word: "반반", cls: "" };
}
function times(p) {
  if (p == null) return "—";
  return p >= 0.095 ? `10번 중 ${Math.round(p * 10)}번` : `100번 중 ${Math.round(p * 100)}번`;
}
const CALM_KO = { "잔잔": "요즘 조용한 편이라 범위를 좁게 잡았어요.", "보통": "요즘 평소만큼 움직이고 있어요.", "불안": "요즘 많이 출렁여서 범위를 넓게 잡았어요." };

/* consistency meter: 0..3 with the bar at 2 */
function tMeter(t) {
  const pos = Math.max(0, Math.min(3, t)) / 3 * 100;
  return h("div", { class: "tmeter", role: "img", "aria-label": `꾸준함 점수 ${t.toFixed(1)}, 기준 2` },
    h("div", { class: "track" }, h("i", { style: `width:${pos}%` })),
    h("div", { class: "line", style: "left:66.67%" }),
    h("span", { class: "tick", style: "left:0", text: "0" }),
    h("span", { class: "tick goal", style: "left:66.67%", text: "2 · 실력 기준" }),
    h("span", { class: "tick", style: "left:100%", text: "3" }));
}
function luckCard(sum, randomPct, months) {
  const n = months.length, beat = months.filter((m) => m.Top5 > m.QQQ).length, t = sum.ExcessT;
  let head;
  if (n < 6 || t == null) head = "아직 판단하기 일러요";
  else if (t >= 2) head = "실력일 가능성이 높아요";
  else if (t <= -2) head = "나스닥보다 분명히 못했어요";
  else head = "아직은 운일 수도 있어요";
  const c = card("실력일까, 운일까?", h("p", { class: "luckhead", text: head }));
  if (t == null) return c;
  c.append(h("p", { class: "one" }, "꾸준함 점수 ", h("b", { text: t.toFixed(1) }), " · 2를 넘으면 실력"), tMeter(t));
  const body = [
    h("p", {}, h("b", { text: "꾸준함 점수란? " }), "평균으로 이긴 정도를 매달 출렁인 정도로 나눈 값(t값)이에요. 많이 이기고 덜 출렁일수록, 기간이 길수록 커져요."),
    h("p", {}, `• 이긴 횟수: ${n}달 중 `, h("b", { text: `${beat}달` })),
    h("p", {}, "• 평균: 한 달에 ", h("b", { class: signClass(sum.ExcessPerMonth), text: pct(sum.ExcessPerMonth) + "p" }), " 더 벌었어요")];
  if (randomPct != null) {
    const k = Math.round(randomPct);
    body.push(h("p", {}, h("b", { text: "아무거나 골라도 이만큼 벌까? " }), `같은 20종목에서 아무거나 5개를 100번 골랐다면 ${k}번은 AI만큼 벌었어요. 5번 미만이어야 '우연으로는 어렵다'고 봐요.`),
      h("div", { class: "dots", role: "img", "aria-label": `100번 중 ${k}번` }, Array.from({ length: 100 }, (_, i) => h("i", { class: i < k ? "on" : "" }))));
  }
  if (t > 0 && t < 2 && n >= 6) body.push(h("p", {}, h("b", { text: "얼마나 더 봐야 하나? " }), `지금 성적이 계속되면 약 ${Math.ceil((n * (2 / t) ** 2) / 12)}년이 쌓여야 확실해요.`));
  c.append(more(...body));
  return c;
}

/* "Why did the AI say that?" — top-5 signals of the stock itself, plus one market-mood row.
   Each bar is how many %p the chance moved because of that signal (vs. a typical value). */
const pp = (d) => `${d >= 0 ? "+" : "−"}${Math.abs(d * 100).toFixed(1)}%p`;
function reasonRow(label, sub, d, scale, cls) {
  const w = Math.min(50, (Math.abs(d) / scale) * 50);
  return h("div", { class: "why " + (cls || "") },
    h("div", { class: "whytxt" }, h("b", { text: label }), sub ? h("small", { text: sub }) : null),
    h("div", { class: "whybar", role: "img", "aria-label": `${label} ${pp(d)}` },
      h("i", { class: d >= 0 ? "pos" : "neg", style: d >= 0 ? `left:50%;width:${w}%` : `right:50%;width:${w}%` })),
    h("b", { class: "whyd " + (d >= 0 ? "up" : "down"), text: pp(d) }));
}
function reasonsBlock(rs) {
  if (!rs || !rs.top || !rs.top.length) return h("p", { class: "one", text: "근거는 다음 자동 업데이트(매일 아침 6시)부터 보여요." });
  const scale = Math.max(...rs.top.map((r) => Math.abs(r.delta)), Math.abs(rs.market || 0), 0.01);
  const first = rs.top[0];
  const box = h("div", { class: "whys" },
    h("p", { class: "whyhead" }, "가장 큰 근거: ", h("b", { text: first.label }),
      first.side ? ` (보통보다 ${first.side})` : "", " → ", h("b", { class: first.delta >= 0 ? "up" : "down", text: first.delta >= 0 ? "오를 쪽" : "내릴 쪽" })),
    h("div", { class: "whyaxis" }, h("span", { text: "◀ 내릴 쪽으로" }), h("span", { text: "오를 쪽으로 ▶" })),
    ...rs.top.map((r, i) => reasonRow(`${i + 1}. ${r.label}`, r.value ? `지금 ${r.value} · 보통 ${r.typical}` : "이 종목이 과거에 보인 평균적인 움직임", r.delta, scale)));
  if (rs.market != null) box.append(reasonRow("🌐 시장 분위기", "S&P·나스닥·국채·달러·공포지수(VIX)", rs.market, scale, "mkt"));
  return box;
}
function whyMore() {
  return more("근거는 어떻게 계산했나?", h("p", { text: "각 지표를 '보통 값'(지난 4년의 가운데 값)으로 바꿔서 AI에게 다시 물어봤을 때 오를 확률이 얼마나 달라지는지 잰 거예요. +면 그 지표 때문에 오를 쪽으로, −면 내릴 쪽으로 기울었다는 뜻이에요." }),
    h("p", { text: "시장 분위기는 모든 종목에 똑같이 적용돼서 따로 한 줄로 묶었어요. 비슷한 지표(예: 1달 주가 변화와 1달 평균 대비)는 근거를 나눠 가져서, 정확한 증명이 아니라 참고용 설명이에요." }));
}

function homeView() {
  const P = DATA.picks, cur = P.current;
  const out = [h("div", { class: "card hero" },
    h("div", { class: "flow" }, ["찍기", "기록", "채점"].map((w, i) => h("span", {}, h("b", { class: "num", text: i + 1 }), w))),
    line("매달 AI가 고른 5종목을 나스닥과 비교해요"))];
  if (!cur) { out.push(card("이번 달 AI가 고른 5종목은?", line("첫 기록을 기다리는 중이에요."))); return out; }
  const top = cur.ranking.filter((r) => r.group === "Top");
  const thisLive = (P.live.months || []).find((m) => m.HoldMonth === cur.holdMonth);
  const entry = thisLive ? thisLive.Entry : nextWeekday(cur.recordedAt);
  const next = Number(cur.holdMonth.slice(5, 7)) % 12 + 1;

  const list = card(`${monthKo(cur.holdMonth)}에 AI가 고른 5종목은?`);
  const why = cur.reasons || {};
  list.append(line("종목을 누르면 AI가 고른 근거 Top 5가 보여요"));
  top.forEach((r) => list.append(h("details", { class: "pickd" },
    h("summary", { class: "pick" },
      h("div", { class: "rank", text: r.rank }),
      h("div", {}, h("span", { class: "pname", text: r.name }), h("span", { class: "ptick", text: r.ticker })),
      h("div", { class: "pprob", text: prob(r.prob) })),
    h("div", { class: "pickwhy" }, reasonsBlock(why[r.ticker])))));
  if (top.some((r) => why[r.ticker])) list.append(whyMore());
  list.append(line(`${next}월 초에 나스닥과 비교해 채점해요`), more("기록 날짜 · 20개 전체 순위",
    h("p", { text: `${dayKo(cur.recordedAt.slice(0, 10))}에 미리 기록했고, ${dayKo(entry)} 종가에 샀다고 보고 채점해요. % 숫자는 AI가 본 '1달 뒤 오를 확률'이에요.` }),
    thisLive && thisLive.Open ? h("p", {}, "지금까지: AI ", h("b", { class: signClass(thisLive.Top5), text: pct(thisLive.Top5) }), " · 나스닥 ", h("b", { class: signClass(thisLive.QQQ), text: pct(thisLive.QQQ) })) : null,
    h("div", { class: "tablewrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["순위", "종목", "오를 확률"].map((t) => h("th", { text: t })))),
      h("tbody", {}, cur.ranking.map((r) => h("tr", {}, h("td", { text: r.rank }), h("td", { text: `${r.name} (${r.ticker})` }), h("td", { text: prob(r.prob) }))))))));
  out.push(list);

  const ls = P.live.summary, ss = P.simulated.summary;
  const score = card("AI가 나스닥을 이겼나?");
  if (ls.Months > 0) {
    score.append(vs(ls.Top5, ls.QQQ), line(`실제 기록 ${ls.Months}개월 누적`));
  } else if (ss.Months) {
    score.append(h("span", { class: "badge", text: `모의 성적 · 과거 ${ss.Months}개월` }), vs(ss.Top5, ss.QQQ), line(`실제 채점은 ${next}월 초부터예요`));
  } else {
    score.append(h("p", { class: "big", text: "채점 전" }));
  }
  score.append(h("a", { class: "go", href: "#record", onclick: () => { state.record = ls.Months > 0 ? "live" : "sim"; }, text: "성적 자세히 →" }));
  out.push(score, disclaimer());
  return out;
}

function recordView() {
  const P = DATA.picks;
  const seg = h("div", { class: "seg", role: "group", "aria-label": "기록 종류" },
    h("button", { "aria-pressed": state.record === "live", onclick: () => { state.record = "live"; render(); }, text: "실제 기록" }),
    h("button", { "aria-pressed": state.record === "sim", onclick: () => { state.record = "sim"; render(); }, text: "모의 성적" }));
  const part = state.record === "live" ? P.live : P.simulated;
  const all = part.months || [], done = closed(all);
  const out = [h("h1", { text: "AI 성적" }), seg];
  if (state.record === "sim") out.push(h("p", { class: "lead", text: "기록 시작 전 2년을 같은 규칙으로 다시 계산했어요." }));
  if (!done.length) {
    out.push(card("AI가 나스닥을 이겼나?", h("p", { class: "big", text: "채점 전" }), line("첫 채점은 1월 초에 나와요"),
      h("button", { class: "back", onclick: () => { state.record = "sim"; render(); }, text: "모의 성적 보기 →" })));
    out.push(disclaimer());
    return out;
  }
  const sum = part.summary;
  const ex = done.map((m) => m.Top5 - m.QQQ);
  out.push(card("AI가 나스닥보다 많이 벌었나?", vs(sum.Top5, sum.QQQ), ...growthChart(done), line(`${done.length}개월 동안 쌓인 수익률이에요`),
    more(
      h("p", { class: "sub", text: "매달 나스닥보다 더 번 만큼 (빨강 = 이김, 파랑 = 짐)" }),
      divergingBars({ labels: done.map((m) => ymKo(m.HoldMonth)), values: ex, tipFor: (i) => [
        { name: "나스닥 대비", value: pct(ex[i]) }, { color: css("--s1"), name: "AI 5종목", value: pct(done[i].Top5) },
        { color: css("--s2"), name: "나스닥", value: pct(done[i].QQQ) }, { name: "고른 종목", value: done[i].Picks }] }),
      h("div", { class: "tablewrap" }, h("table", {},
        h("thead", {}, h("tr", {}, ["월", "AI", "나스닥", "차이", "고른 종목"].map((t) => h("th", { text: t })))),
        h("tbody", {}, [...done].reverse().map((m) => h("tr", {},
          h("td", { text: ymKo(m.HoldMonth) }), h("td", { text: pct(m.Top5) }), h("td", { text: pct(m.QQQ) }),
          h("td", { class: signClass(m.Top5 - m.QQQ), text: (m.Top5 > m.QQQ ? "○ " : "× ") + pct(m.Top5 - m.QQQ) }),
          h("td", { style: "text-align:left", text: m.Picks })))))),
      h("div", { class: "tiles" },
        tile("S&P 500", pct(sum.SPY), "같은 기간"),
        tile("가장 크게 떨어진 폭", pct(sum.MaxDrawdownTop5), `나스닥 ${pct(sum.MaxDrawdownQQQ)}`),
        tile("AI가 낮게 본 5개", pct(sum.Bottom5), "AI 5종목보다 낮아야 정상"),
        tile("순위 정확도 (IC)", sum.IC == null ? "—" : (sum.IC >= 0 ? "+" : "") + sum.IC.toFixed(2), "0.05 이상이면 쓸 만함")))));
  out.push(luckCard(sum, state.record === "sim" ? part.randomBeatPct : null, done));
  out.push(disclaimer());
  return out;
}
function tile(label, value, note, cls) {
  return h("div", { class: "tile" }, h("span", { text: label }), h("strong", { class: cls || "", text: value }), h("small", { text: note }));
}

function miniRange(st) {
  const r = st.ranges["1M"];
  if (!r) return null;
  const lo = r["90"].low, hi = r["90"].high, at = ((st.close - lo) / (hi - lo)) * 100;
  const c = (v) => { const x = v / st.close - 1; return (x >= 0 ? "+" : "−") + Math.abs(x * 100).toFixed(0) + "%"; };
  return h("span", { class: "mini" }, h("span", { class: "mlo", text: c(lo) }),
    h("span", { class: "mbar", role: "img", "aria-label": `1달 뒤 가격 범위 ${c(lo)} ~ ${c(hi)}` }, h("i", { style: `left:calc(${at}% - 1px)` })),
    h("span", { class: "mhi", text: c(hi) }));
}
function stocksView() {
  const list = [...DATA.stocks].sort((a, b) => (b.up["1M"]?.Ensemble ?? 0) - (a.up["1M"]?.Ensemble ?? 0));
  const box = h("div", {});
  const draw = () => {
    const q = state.query.trim().toLowerCase();
    box.replaceChildren(...list.filter((st) => !q || st.ticker.toLowerCase().includes(q) || st.name.toLowerCase().includes(q)).map((st) => {
      const l = lean(st.up["1M"]?.Ensemble);
      return h("button", { class: "stock", onclick: () => { location.hash = "#stock/" + encodeURIComponent(st.ticker); } },
        h("span", {}, h("span", { class: "nm", text: st.name }), h("span", { class: "ptick", text: st.ticker })),
        h("b", { class: "word " + l.cls, text: l.word }),
        miniRange(st));
    }));
  };
  const search = h("input", { class: "search", type: "search", placeholder: "종목 검색 (예: 애플, NVDA)", value: state.query,
    "aria-label": "종목 검색", oninput: (e) => { state.query = e.target.value; draw(); } });
  draw();
  return [h("h1", { text: "종목" }), h("p", { class: "lead", text: "1달 뒤 AI 예상 · 막대는 가격 범위" }), search, box,
    disclaimer("'오를 쪽/내릴 쪽'은 과거 검증에서 잘 맞지 않았어요. 가격 범위는 잘 맞았어요.")];
}

function stockView(ticker) {
  const st = DATA.stocks.find((x) => x.ticker === ticker);
  if (!st) return [h("p", { text: "종목을 찾을 수 없습니다." })];
  const chg = (v) => { const c = v / st.close - 1; return (c >= 0 ? "+" : "−") + Math.abs(c * 100).toFixed(0) + "%"; };
  const out = [h("button", { class: "back", onclick: () => { location.hash = "#stocks"; }, text: "← 종목 목록" }),
    h("h1", {}, st.name, " ", h("span", { class: "ptick", text: st.ticker })),
    h("p", { class: "lead", text: `지금 ${usd(st.close)} · ${st.date} 종가` })];

  const rows = HZ.filter((k) => st.up[k]).map((k) => {
    const p = st.up[k].Ensemble, l = lean(p);
    return h("div", { class: "hrow" }, h("span", { text: HZ_KO[k] + " 뒤" }),
      h("div", { class: "hbar", role: "img", "aria-label": `${HZ_KO[k]} 뒤 오를 확률 ${prob(p)}` }, h("i", { style: `width:${Math.round(p * 100)}%` })),
      h("b", { class: l.cls, text: l.word }));
  });
  const models = h("table", {}, h("thead", {}, h("tr", {}, h("th", { text: "AI" }), ...HZ.map((k) => h("th", { text: HZ_KO[k] })))),
    h("tbody", {}, ["GradientBoost", "RandomForest", "DenseLSTM", "Ensemble"].map((m) =>
      h("tr", {}, h("td", { text: MODEL_KO[m] }), ...HZ.map((k) => h("td", { text: prob(st.up[k]?.[m]) }))))));
  out.push(card("오를까, 내릴까?",
    h("div", { class: "hscale" }, h("span", { text: "내릴 쪽" }), h("span", { text: "반반" }), h("span", { text: "오를 쪽" })),
    ...rows, line("막대가 길수록 오를 쪽으로 봐요"),
    more(h("p", { text: "막대 길이는 '그 기간 뒤 지금보다 비쌀 확률'이에요. 60% 이상이면 오를 쪽, 40% 이하면 내릴 쪽이라고 적었어요. 성격이 다른 AI 3개(머신러닝 2개 + 딥러닝 1개)에게 따로 묻고 평균을 냈어요." }),
      h("div", { class: "tablewrap" }, models))));

  if (st.reasons && Object.keys(st.reasons).length) {
    const hz = st.reasons[state.whyH] ? state.whyH : "1M";
    out.push(card("AI는 왜 이렇게 봤나?",
      h("div", { class: "chips", role: "group", "aria-label": "기간" }, HZ.filter((k) => st.reasons[k]).map((k) =>
        h("button", { "aria-pressed": k === hz, onclick: () => { state.whyH = k; render(); }, text: HZ_KO[k] + " 뒤" }))),
      reasonsBlock(st.reasons[hz]), whyMore()));
  }

  const r = st.ranges["1M"];
  if (r) {
    const lo = r["90"].low, hi = r["90"].high, span = hi - lo;
    const at = (v) => `${((v - lo) / span) * 100}%`;
    const ev = st.events[state.eventH] ? st.events[state.eventH] : st.events["1M"];
    const evKey = st.events[state.eventH] ? state.eventH : "1M";
    const evLine = (label, v, cls) => h("div", { class: "evrow" }, h("span", { text: label }),
      h("div", { class: "evbar " + cls, role: "img", "aria-label": `${label} ${prob(v)}` }, h("i", { style: `width:${Math.round((v || 0) * 100)}%` })),
      h("b", {}, prob(v), h("small", { text: times(v) })));
    out.push(card("1달 뒤 가격은 어디쯤?",
      h("div", { class: "range", role: "img", "aria-label": `거의 확실한 범위 ${usd(lo)}~${usd(hi)}, 현재 ${usd(st.close)}` },
        h("div", { class: "r90", style: "left:0;right:0" }),
        h("div", { class: "r50", style: `left:${at(r["50"].low)};width:calc(${at(r["50"].high)} - ${at(r["50"].low)})` }),
        h("div", { class: "now", style: `left:calc(${at(st.close)} - 1px)` }),
        h("div", { class: "nowlbl", style: `left:${at(st.close)}`, text: `지금 ${usd(st.close)}` }),
        h("div", { class: "end", style: "left:0", text: `${usd(lo)} (${chg(lo)})` }),
        h("div", { class: "end", style: "right:0", text: `${usd(hi)} (${chg(hi)})` })),
      line("10번 중 9번은 이 막대 안에 들어와요"),
      more(
        h("p", {}, "진한 부분(10번 중 5번): ", h("b", { text: `${usd(r["50"].low)} ~ ${usd(r["50"].high)}` }), ` (${chg(r["50"].low)} ~ ${chg(r["50"].high)})`),
        h("p", { text: CALM_KO[r.calm] || "" }),
        ev ? h("div", {}, h("p", {}, h("b", { text: "크게 오르거나 떨어질 가능성" })),
          h("div", { class: "chips", role: "group", "aria-label": "기간" }, Object.keys(st.events).map((k) =>
            h("button", { "aria-pressed": k === evKey, onclick: () => { state.eventH = k; render(); }, text: HZ_KO[k] + " 안에" }))),
          evLine("+10% 이상", ev.Gain10, "up"), evLine("+20% 이상", ev.Gain20, "up"),
          evLine("−10% 이상", ev.Loss10, "down"), evLine("−20% 이상", ev.Loss20, "down")) : null)));
  }
  out.push(disclaimer("'오를 쪽/내릴 쪽'은 과거 검증에서 잘 맞지 않았어요. 가격 범위는 잘 맞았어요."));
  return out;
}

function checksView() {
  const C = DATA.checks;
  const ens = HZ.map((k) => C.direction.find((d) => d.Horizon === k && d.Model === "Ensemble")).filter(Boolean);
  const better = ens.filter((d) => d.AccuracyPct > d.AlwaysUpPct).length;
  const cov = (hz, lv) => C.rangeCoverage.find((r) => r.Horizon === hz && Math.abs(r.Level - lv) < 1e-6);
  const c90 = cov("1M", 0.9)?.CoveragePct;
  const out = [h("h1", { text: "AI 검증" })];

  out.push(card("AI는 어디서 맞고 어디서 틀렸나?",
    h("div", { class: "okng" },
      h("div", { class: "ok" }, h("b", { text: "⭕ 가격 범위" }), h("span", { text: c90 == null ? "—" : `10번 중 9번이라 했고, 실제 ${(c90 / 10).toFixed(1)}번` })),
      h("div", { class: "ng" }, h("b", { text: better === 0 ? "❌ 오를지 내릴지" : "△ 오를지 내릴지" }),
        h("span", { text: better === 0 ? "'무조건 오른다'보다 덜 맞았어요" : `${ens.length}개 기간 중 ${better}개만 나았어요` })))));

  const acc = [{ name: "AI", color: css("--s1"), values: ens.map((d) => d.AccuracyPct) },
    { name: "무조건 '오른다'", color: css("--neutral"), values: ens.map((d) => d.AlwaysUpPct) }];
  out.push(card("오를지 내릴지, 얼마나 맞혔나?", legend(acc),
    groupedBars({ labels: ens.map((d) => HZ_KO[d.Horizon]), series: acc, fmt: (v) => pnum(v) }),
    line("AI(청록) 막대가 회색보다 높아야 쓸모 있어요"),
    more(h("p", { text: `${ens[0]?.Period || ""} · 20종목 · 기간별 약 7만 번 채점했어요. 길게 볼수록 맞는 건 시장이 대체로 올랐기 때문이에요.` }),
      h("div", { class: "tablewrap" }, h("table", {},
        h("thead", {}, h("tr", {}, ["기간", "AI", "적중률", "무조건 오른다", "건수"].map((t) => h("th", { text: t })))),
        h("tbody", {}, C.direction.map((d) => h("tr", {}, h("td", { text: HZ_KO[d.Horizon] }), h("td", { text: MODEL_KO[d.Model] }),
          h("td", { text: pnum(d.AccuracyPct) }), h("td", { text: pnum(d.AlwaysUpPct) }), h("td", { text: d.N.toLocaleString() })))))))));

  // everything else, folded
  const cal = C.calibration.filter((r) => r.Horizon === state.calH);
  const calChips = h("div", { class: "chips", role: "group", "aria-label": "기간" }, HZ.map((k) =>
    h("button", { "aria-pressed": k === state.calH, onclick: () => { state.calH = k; render(); }, text: HZ_KO[k] })));
  const big = cal.filter((r) => r.N >= 1000);
  const lo = big[0], hi = big[big.length - 1];
  const evRows = C.events.filter((e) => ["1M", "3M"].includes(e.Horizon));
  const evName = { Up: "오른다", Gain10: "+10% 이상", Gain20: "+20% 이상", Loss10: "-10% 이상 하락", Loss20: "-20% 이상 하락" };
  const sec = (title, ...kids) => h("details", { class: "sec" }, h("summary", { text: title }), h("div", { class: "morebody" }, ...kids));
  out.push(card("더 알아보기",
    sec("AI가 말한 확률, 실제로 맞았나",
      h("p", { class: "sub", text: "점이 대각선 위에 있으면 AI의 확률이 정직한 거예요. 평평하면 높게 말하든 낮게 말하든 결과가 같았다는 뜻이에요." }),
      calChips, cal.length ? calibrationChart(cal) : null,
      lo && hi && lo !== hi ? h("p", { text: `AI가 ${lo.Band}라고 했을 때 실제 ${pnum(lo.RosePct, 0)}, ${hi.Band}라고 했을 때 ${pnum(hi.RosePct, 0)} 올랐어요. `
        + (hi.RosePct - lo.RosePct < 10 ? "높게 말해도 더 오르지 않았어요." : "높게 말할수록 더 오른 편이에요.") }) : null,
      h("p", { class: "sub", text: "1,000건 미만 구간은 우연이 커서 판정에서 뺐어요." })),
    sec("가격 범위·큰 움직임 확률 채점표",
      h("div", { class: "tiles" },
        tile("1달 · 10번 중 9번 범위", pnum(cov("1M", 0.9)?.CoveragePct), "목표 90%"),
        tile("1달 · 10번 중 5번 범위", pnum(cov("1M", 0.5)?.CoveragePct), "목표 50%"),
        tile("1주 · 10번 중 9번 범위", pnum(cov("1W", 0.9)?.CoveragePct), "목표 90%"),
        tile("1주 · 10번 중 5번 범위", pnum(cov("1W", 0.5)?.CoveragePct), "목표 50%")),
      h("div", { class: "tablewrap" }, h("table", {},
        h("thead", {}, h("tr", {}, ["기간", "사건", "말한 확률", "실제", "건수"].map((t) => h("th", { text: t })))),
        h("tbody", {}, evRows.map((e) => h("tr", {}, h("td", { text: HZ_KO[e.Horizon] }), h("td", { text: evName[e.Event] || e.Event }),
          h("td", { text: pnum(e.PredictedPct) }), h("td", { text: pnum(e.HappenedPct) }), h("td", { text: e.N.toLocaleString() })))))))),
    sec("정직한 요약", h("ul", { class: "facts" },
      h("li", { text: "1달 뒤 오를지 내릴지는 가격·차트 정보만으로 맞힐 수 없었어요. 가짜 신호를 넣었을 땐 찾아냈으니, 계산이 아니라 데이터의 한계예요." }),
      h("li", { text: "과거에 맞춰 조정하면 과거 점수는 100%까지 나왔지만, 처음 보는 미래에서는 '무조건 오른다'보다 못했어요." }),
      h("li", { text: "지금 기준 인기 종목으로 과거를 보면 수익이 부풀려 보여요(생존자 편향). 그래서 2024년 말 명단으로 고정했어요." }),
      h("li", { text: "AI 5종목은 모의 성적에서 나스닥을 이겼지만 아직 운과 구별되지 않아요. 그래서 미리 공개하는 기록으로 검증 중이에요." }))),
    sec("어떻게 만들었나", h("ol", { class: "steps" },
      h("li", { text: "매일 미국 장 마감 뒤 GitHub Actions가 가격을 받아 AI 3개를 다시 학습해요." }),
      h("li", { text: "학습에는 결과가 이미 나온 과거만 써요. 미래 가격은 채점에만 써요." }),
      h("li", { text: "예측은 먼저 기록 파일에 남기고, 기간이 지나면 실제 가격으로 채점해요. 기록은 고치지 않아요." }),
      h("li", { text: "규칙을 바꾸면 버전을 올리고 기록을 처음부터 다시 세요." })),
      h("p", {}, h("a", { href: DATA.repo, target: "_blank", rel: "noopener", text: "코드와 실험 기록 (GitHub) →" })),
      h("p", {}, h("a", { href: "../", text: "자세한 표가 있는 웹 리포트 →" }))));
  out.push(disclaimer());
  return out;
}

/* ---------- routing ---------- */
function render() {
  const hash = location.hash || "#home";
  const [route, arg] = hash.slice(1).split("/");
  const view = document.getElementById("view");
  hideTip();
  let nodes;
  if (route === "record") nodes = recordView();
  else if (route === "stocks") nodes = stocksView();
  else if (route === "stock") nodes = stockView(decodeURIComponent(arg || ""));
  else if (route === "checks") nodes = checksView();
  else nodes = homeView();
  view.replaceChildren(...nodes);
  const tab = route === "stock" ? "stocks" : ["record", "stocks", "checks"].includes(route) ? route : "home";
  document.querySelectorAll(".tabs a").forEach((a) =>
    a.dataset.tab === tab ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
}
let lastRoute = "";
window.addEventListener("hashchange", () => {
  const r = (location.hash || "#home").split("/")[0];
  render();
  if (r !== lastRoute) window.scrollTo(0, 0);
  lastRoute = r;
});
let resizeTimer, lastWidth = 0;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { const w = chartWidth(); if (DATA && Math.abs(w - lastWidth) > 24) { lastWidth = w; render(); } }, 200);
});
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => DATA && render());

async function load() {
  try {
    const res = await fetch(DATA_URL, { cache: "no-cache" });
    if (!res.ok) throw new Error(res.status);
    DATA = await res.json();
    document.getElementById("asof").textContent = DATA.asOf ? `${DATA.asOf} 종가 기준` : "";
    render();
  } catch (e) {
    document.getElementById("view").replaceChildren(h("p", { class: "loading", text: "데이터를 불러오지 못했습니다. 잠시 뒤 다시 열어 주세요." }));
  }
}
load();
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
