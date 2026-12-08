"use strict";
/* AI 주식 검증 — reads ../data/app.json (written daily by the pipeline) and renders four screens.
   All data text goes into the DOM through textContent / createTextNode. */

const DATA_URL = "../data/app.json";
const SVG = "http://www.w3.org/2000/svg";
const HZ = ["1M", "3M", "6M", "9M", "12M"];
const HZ_KO = { "1W": "1주", "1M": "1달", "3M": "3달", "6M": "6달", "9M": "9달", "12M": "1년" };
const MODEL_KO = { Ensemble: "3개 평균", Logistic: "로지스틱", GradientBoost: "그래디언트 부스팅", RandomForest: "랜덤 포레스트" };
let DATA = null;
const state = { record: "live", calH: "1M", eventH: "1M", query: "" };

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
function compareCards(sum) {
  const item = (name, color, v) => h("div", {}, h("span", {}, h("i", { class: "key", style: `background:${color}` }), name), h("strong", { class: signClass(v), text: pct(v) }));
  return h("div", { class: "compare" }, item("AI 5종목", css("--s1"), sum.Top5), item("나스닥100", css("--s2"), sum.QQQ), item("S&P 500", css("--s3"), sum.SPY));
}
function verdictBox(text, warn) { return h("div", { class: "verdict" + (warn ? " warn" : "") }, h("b", { text: "판정" }), text); }
function disclaimer() {
  return h("p", { class: "foot" }, "AI 실험 기록이며 투자 권유가 아닙니다 · ",
    h("a", { href: DATA.repo, target: "_blank", rel: "noopener", text: "GitHub에서 코드 보기" }));
}
function growthChart(months) {
  const labels = ["시작", ...months.map((m) => ymKo(m.HoldMonth))];
  const series = [
    { name: "AI 5종목", color: css("--s1"), values: growth(months, "Top5") },
    { name: "나스닥100", color: css("--s2"), values: growth(months, "QQQ") },
    { name: "S&P 500", color: css("--s3"), values: growth(months, "SPY") },
  ];
  return [legend(series.map((x) => ({ ...x, line: true }))), lineChart({ labels, series, fmt: (v) => pct(v - 1, 0) })];
}

/* ---------- screens ---------- */
/* "Skill or luck?" in plain words: random-pick odds as 100 dots, consistency (t-value) as a meter. */
function luckCard(sum, randomPct, months) {
  const n = months.length, beat = months.filter((m) => m.Top5 > m.QQQ).length, t = sum.ExcessT;
  let head;
  if (n < 6) head = "아직 판단하기 일러요";
  else if (t >= 2) head = "운이 아닐 가능성이 높아요";
  else if (t <= -2) head = "나스닥보다 분명히 못했어요";
  else head = "아직은 운일 수도 있어요";
  const card = h("div", { class: "card" }, h("h2", { text: "실력일까, 운일까?" }), h("p", { class: "luckhead", text: head }));

  if (randomPct != null) {
    const k = Math.round(randomPct);
    const dots = h("div", { class: "dots", role: "img", "aria-label": `100번 중 ${k}번` },
      Array.from({ length: 100 }, (_, i) => h("i", { class: i < k ? "on" : "" })));
    card.append(h("div", { class: "luck" },
      h("b", { text: "① 아무거나 골라도 이만큼 벌까?" }),
      h("p", {}, "같은 20종목에서 아무거나 5개를 골라 100번 해봤다면, ", h("strong", { text: `${k}번` }), "은 AI만큼 벌었어요."),
      dots,
      h("p", { class: "sub", text: "100번 중 5번 미만이어야 '우연으로는 나오기 어려운 성적'이라고 봐요." })));
  }
  if (t != null) {
    const pos = Math.max(0, Math.min(3, t)) / 3 * 100;
    card.append(h("div", { class: "luck" },
      h("b", { text: "② 꾸준히 이겼나?" }),
      h("p", {}, `이긴 횟수: 나스닥을 ${n}달 중 `, h("strong", { text: `${beat}달` }), " 이겼어요."),
      h("p", {}, "평균: 한 달에 ", h("strong", { class: signClass(sum.ExcessPerMonth), text: pct(sum.ExcessPerMonth) + "p" }), ` 더 벌었지만, 매달 오르내림이 커요.`),
      h("p", {}, "그래서 ", h("strong", { text: `꾸준함 점수는 ${t.toFixed(1)}` }), "예요 (기준 2)."),
      h("div", { class: "tmeter", role: "img", "aria-label": `꾸준함 점수 ${t.toFixed(1)}, 기준 2` },
        h("div", { class: "track" }, h("i", { style: `width:${pos}%` })),
        h("div", { class: "line", style: "left:66.67%" }),
        h("span", { class: "tick", style: "left:0", text: "0" }),
        h("span", { class: "tick goal", style: "left:66.67%", text: "2 · 실력 기준" }),
        h("span", { class: "tick", style: "left:100%", text: "3" })),
      h("p", { class: "sub", text: "꾸준함 점수(t값) = 평균으로 이긴 정도 ÷ 매달 출렁이는 정도. 이긴 횟수와는 달라요. 평균으로 많이 이기고 덜 출렁일수록, 기간이 길수록 커져요. 2를 넘으면 '운만으로는 나오기 어렵다'고 봐요." })));
    if (t > 0 && t < 2 && n >= 6) {
      const years = Math.ceil((n * (2 / t) ** 2) / 12);
      card.append(h("div", { class: "luck" }, h("b", { text: "③ 얼마나 더 지켜봐야 하나?" }),
        h("p", {}, "지금 같은 성적이 계속된다면 기록이 ", h("strong", { text: `약 ${years}년` }), " 쌓여야 확실하게 말할 수 있어요.")));
    }
  }
  return card;
}

function stepsCard() {
  const step = (n, t, d) => h("div", { class: "how" }, h("span", { class: "num", text: n }), h("div", {}, h("b", { text: t }), h("small", { text: d })));
  return h("div", { class: "card intro" },
    h("h2", { text: "AI가 고른 주식, 정말 잘 맞을까?" }),
    h("p", { class: "sub", text: "맞힌 것만 자랑하지 않도록, 시험 전에 답안지를 먼저 내는 방식으로 검증해요." }),
    h("div", { class: "hows" },
      step("1", "고른다", "매달 말, AI가 미국 대형주 20개 중 5개를 골라요"),
      step("2", "먼저 기록한다", "사기 전에 기록해요. 나중에 고칠 수 없어요"),
      step("3", "채점한다", "한 달 뒤 나스닥과 비교해 이겼는지 봐요")));
}

function homeView() {
  const P = DATA.picks, cur = P.current;
  const out = [stepsCard()];
  if (!cur) { out.push(h("div", { class: "card" }, h("p", { text: "첫 기록을 기다리는 중이에요." }))); return out; }
  const top = cur.ranking.filter((r) => r.group === "Top");
  const thisLive = (P.live.months || []).find((m) => m.HoldMonth === cur.holdMonth);
  const entry = thisLive ? thisLive.Entry : nextWeekday(cur.recordedAt);
  const next = Number(cur.holdMonth.slice(5, 7)) % 12 + 1;

  const list = h("div", { class: "card" }, h("h2", { text: `${monthKo(cur.holdMonth)}에 AI가 고른 5종목` }),
    h("p", { class: "sub", text: `${dayKo(cur.recordedAt.slice(0, 10))} 기록 · ${dayKo(entry)} 매수 · ${next}월 초 채점` }));
  top.forEach((r) => list.append(h("div", { class: "pick" },
    h("div", { class: "rank", text: r.rank }),
    h("div", {}, h("span", { class: "pname", text: r.name }), h("span", { class: "ptick", text: r.ticker })),
    h("div", { class: "pprob" }, prob(r.prob), h("small", { text: "오를 확률" })))));
  if (thisLive && thisLive.Open) list.append(h("p", { class: "sub", style: "margin-top:10px" }, "지금까지: AI ",
    h("b", { class: signClass(thisLive.Top5), text: pct(thisLive.Top5) }), " · 나스닥 ", h("b", { class: signClass(thisLive.QQQ), text: pct(thisLive.QQQ) })));
  list.append(h("details", {}, h("summary", { text: "20개 전체 순위 보기" }), h("div", { class: "tablewrap" }, h("table", {},
    h("thead", {}, h("tr", {}, ["순위", "종목", "오를 확률"].map((t) => h("th", { text: t })))),
    h("tbody", {}, cur.ranking.map((r) => h("tr", {}, h("td", { text: r.rank }), h("td", { text: `${r.name} (${r.ticker})` }), h("td", { text: prob(r.prob) }))))))));
  out.push(list);

  const ls = P.live.summary;
  const score = h("div", { class: "card" }, h("h2", { text: "지금까지 성적" }));
  if (ls.Months > 0) {
    score.append(compareCards(ls), h("p", {}, h("a", { href: "#record", onclick: () => { state.record = "live"; }, text: "자세히 보기 →" })));
  } else {
    score.append(h("p", { class: "big", text: "채점 전" }), h("p", { class: "sub", text: `첫 채점 결과는 ${next}월 초에 나와요.` }));
  }
  const ss = P.simulated.summary;
  if (ss.Months) score.append(h("a", { class: "simrow", href: "#record", onclick: () => { state.record = "sim"; } },
    h("span", {}, h("b", { text: "참고: 기록 전 2년 모의 성적" }), h("small", { text: "실력인지 운인지도 함께 봐요" })),
    h("span", { class: "simnums" }, "AI ", h("b", { class: signClass(ss.Top5), text: pct(ss.Top5, 0) }), " vs 나스닥 ", h("b", { class: signClass(ss.QQQ), text: pct(ss.QQQ, 0) }))));
  out.push(score, disclaimer());
  return out;
}

function recordView() {
  const P = DATA.picks;
  const seg = h("div", { class: "seg", role: "group", "aria-label": "기록 종류" },
    h("button", { "aria-pressed": state.record === "live", onclick: () => { state.record = "live"; render(); }, text: "실시간 기록" }),
    h("button", { "aria-pressed": state.record === "sim", onclick: () => { state.record = "sim"; render(); }, text: "기록 전 모의 성적" }));
  const part = state.record === "live" ? P.live : P.simulated;
  const all = part.months || [], done = closed(all), open = all.filter((m) => m.Open);
  const out = [h("h1", { text: "AI 5종목 성적" }), seg,
    h("p", { class: "lead", text: state.record === "live"
      ? "사기 전에 공개한 기록만 채점해요."
      : "기록을 시작하기 전 2년을 같은 규칙으로 다시 계산한 모의 성적이에요. 참고용이에요." })];
  if (!done.length) {
    out.push(h("div", { class: "card" }, h("p", { class: "big", text: "채점 전" }),
      h("p", { class: "sub", text: "첫 기록 뒤 한 달이 지나면 채점이 시작돼요. 1년 이상 쌓여야 실력인지 운인지 알 수 있어요." }),
      h("button", { class: "back", onclick: () => { state.record = "sim"; render(); }, text: "기록 전 모의 성적 보기 →" })));
    out.push(disclaimer());
    return out;
  }
  const sum = part.summary;
  out.push(h("div", { class: "card" }, h("h2", { text: `${done.length}개월 누적 수익` }), compareCards(sum), ...growthChart(done)));
  out.push(luckCard(sum, state.record === "sim" ? part.randomBeatPct : null, done));
  const ex = done.map((m) => m.Top5 - m.QQQ);
  out.push(h("div", { class: "card" }, h("h2", { text: "매달 나스닥보다 얼마나 더 벌었나" }),
    legend([{ name: "나스닥보다 높음", color: css("--pos") }, { name: "나스닥보다 낮음", color: css("--neg") }]),
    divergingBars({ labels: done.map((m) => ymKo(m.HoldMonth)), values: ex, tipFor: (i) => [
      { name: "나스닥 대비", value: pct(ex[i]) }, { color: css("--s1"), name: "AI 5종목", value: pct(done[i].Top5) },
      { color: css("--s2"), name: "나스닥100", value: pct(done[i].QQQ) }, { name: "고른 종목", value: done[i].Picks }] }),
    h("details", {}, h("summary", { text: "월별 표로 보기" }), h("div", { class: "tablewrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["월", "AI 5종목", "나스닥", "차이", "고른 종목"].map((t) => h("th", { text: t })))),
      h("tbody", {}, [...done].reverse().map((m) => h("tr", {},
        h("td", { text: ymKo(m.HoldMonth) }), h("td", { text: pct(m.Top5) }), h("td", { text: pct(m.QQQ) }),
        h("td", { class: signClass(m.Top5 - m.QQQ), text: (m.Top5 > m.QQQ ? "○ " : "× ") + pct(m.Top5 - m.QQQ) }),
        h("td", { style: "text-align:left", text: m.Picks }))))))),
    h("details", {}, h("summary", { text: "전문 지표 보기" }), h("div", { class: "tiles" },
      tile("월평균 초과수익", pct(sum.ExcessPerMonth), "나스닥 대비", signClass(sum.ExcessPerMonth)),
      tile("순위 정확도 (IC)", sum.IC == null ? "—" : (sum.IC >= 0 ? "+" : "") + sum.IC.toFixed(2), "AI 순서와 실제 순서가 맞은 정도 · 0.05 이상이면 쓸 만함"),
      tile("최대 하락", pct(sum.MaxDrawdownTop5), `나스닥 ${pct(sum.MaxDrawdownQQQ)} · 월말 기준`),
      tile("AI가 낮게 본 5개", pct(sum.Bottom5), "AI 5종목보다 낮아야 정상")))));
  if (open.length) {
    const o = open[0];
    out.push(h("p", { class: "sub", style: "margin:4px" }, `${monthKo(o.HoldMonth)} 진행 중 (${dayKo(o.Entry)}~): AI `,
      h("b", { class: signClass(o.Top5), text: pct(o.Top5) }), " · 나스닥 ", h("b", { class: signClass(o.QQQ), text: pct(o.QQQ) })));
  }
  out.push(disclaimer());
  return out;
}
function tile(label, value, note, cls) {
  return h("div", { class: "tile" }, h("span", { text: label }), h("strong", { class: cls || "", text: value }), h("small", { text: note }));
}

function stocksView() {
  const list = [...DATA.stocks].sort((a, b) => (b.up["1M"]?.Ensemble ?? 0) - (a.up["1M"]?.Ensemble ?? 0));
  const box = h("div", {});
  const draw = () => {
    const q = state.query.trim().toLowerCase();
    box.replaceChildren(...list.filter((st) => !q || st.ticker.toLowerCase().includes(q) || st.name.toLowerCase().includes(q)).map((st) =>
      h("button", { class: "stock", onclick: () => { location.hash = "#stock/" + encodeURIComponent(st.ticker); } },
        h("span", {}, h("span", { class: "nm", text: st.name }), h("span", { class: "ptick", text: st.ticker })),
        h("span", { class: "pr" }, prob(st.up["1M"]?.Ensemble), h("small", { text: "1달 오를 확률" })),
        h("span", { class: "px", text: `${usd(st.close)} · ${st.date}` }), h("span", {}))));
  };
  const search = h("input", { class: "search", type: "search", placeholder: "종목 검색 (예: 애플, NVDA)", value: state.query,
    "aria-label": "종목 검색", oninput: (e) => { state.query = e.target.value; draw(); } });
  draw();
  return [h("h1", { text: "종목별 AI 예측" }),
    h("p", { class: "lead", text: "20개 종목의 오를 확률, 1달 뒤 가격 범위, 크게 움직일 확률입니다. 오를 확률은 과거 검증에서 '무조건 오른다'보다 적중률이 낮았으니 참고용으로만 보세요." }),
    search, box, disclaimer()];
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

function stockView(ticker) {
  const st = DATA.stocks.find((x) => x.ticker === ticker);
  if (!st) return [h("p", { text: "종목을 찾을 수 없습니다." })];
  const chg = (v) => { const c = v / st.close - 1; return (c >= 0 ? "+" : "−") + Math.abs(c * 100).toFixed(0) + "%"; };
  const out = [h("button", { class: "back", onclick: () => { location.hash = "#stocks"; }, text: "← 종목 목록" }),
    h("h1", {}, st.name, " ", h("span", { class: "ptick", text: st.ticker })),
    h("p", { class: "lead", text: `지금 ${usd(st.close)} · ${st.date} 종가` })];

  // 한 줄 요약
  const p1 = st.up["1M"]?.Ensemble, p12 = st.up["12M"]?.Ensemble, r = st.ranges["1M"];
  const sumLines = [];
  if (p1 != null) sumLines.push(h("li", {}, "1달 뒤: AI는 ", h("b", { class: lean(p1).cls, text: lean(p1).word }), `으로 봐요 (오를 확률 ${prob(p1)}).`));
  if (p12 != null) sumLines.push(h("li", {}, "1년 뒤: ", h("b", { class: lean(p12).cls, text: lean(p12).word }), `으로 봐요 (오를 확률 ${prob(p12)}).`));
  if (r) sumLines.push(h("li", { text: `1달 뒤 가격은 대부분 ${usd(r["90"].low)} ~ ${usd(r["90"].high)} 사이일 거예요.` }));
  out.push(h("div", { class: "card intro" }, h("h2", { text: "한눈에 보기" }), h("ul", { class: "summary" }, ...sumLines),
    h("p", { class: "note", text: "⚠️ '오를 확률'은 과거 검증에서 '무조건 오른다'고 찍는 것보다 덜 맞았어요. 재미로, 참고로만 보세요. 가격 범위와 '크게 움직일 확률'은 검증에서 잘 맞았어요." })));

  // 오를까 내릴까
  const rows = HZ.filter((k) => st.up[k]).map((k) => {
    const p = st.up[k].Ensemble, l = lean(p);
    return h("div", { class: "hrow" }, h("span", { text: HZ_KO[k] + " 뒤" }),
      h("div", { class: "hbar", role: "img", "aria-label": `${HZ_KO[k]} 뒤 오를 확률 ${prob(p)}` }, h("i", { style: `width:${Math.round(p * 100)}%` })),
      h("b", { class: l.cls, text: `${prob(p)} ${l.word}` }));
  });
  const models = h("table", {}, h("thead", {}, h("tr", {}, h("th", { text: "AI" }), ...HZ.map((k) => h("th", { text: HZ_KO[k] })))),
    h("tbody", {}, ["Logistic", "GradientBoost", "RandomForest", "Ensemble"].map((m) =>
      h("tr", {}, h("td", { text: MODEL_KO[m] }), ...HZ.map((k) => h("td", { text: prob(st.up[k]?.[m]) }))))));
  out.push(h("div", { class: "card" }, h("h2", { text: "오를까, 내릴까?" }),
    h("p", { class: "sub", text: "지금 샀다면 그 기간 뒤 가격이 지금보다 높을 확률이에요. 가운데 선(50%)은 동전 던지기, 오른쪽으로 갈수록 오를 쪽이에요." }),
    h("div", { class: "hscale" }, h("span", { text: "내릴 쪽" }), h("span", { text: "반반" }), h("span", { text: "오를 쪽" })),
    ...rows,
    h("details", {}, h("summary", { text: "AI 3개가 각각 어떻게 봤나" }),
      h("p", { class: "sub", text: "성격이 다른 AI 3개에게 따로 물어보고 평균을 냈어요. 서로 의견이 다르면 그만큼 불확실하다는 뜻이에요." }),
      h("div", { class: "tablewrap" }, models))));

  // 가격 범위
  if (r) {
    const lo = r["90"].low, hi = r["90"].high, span = hi - lo;
    const at = (v) => `${((v - lo) / span) * 100}%`;
    out.push(h("div", { class: "card" }, h("h2", { text: "1달 뒤 가격은 어디쯤?" }),
      h("div", { class: "range", role: "img", "aria-label": `거의 확실한 범위 ${usd(lo)}~${usd(hi)}, 현재 ${usd(st.close)}` },
        h("div", { class: "r90", style: "left:0;right:0" }),
        h("div", { class: "r50", style: `left:${at(r["50"].low)};width:calc(${at(r["50"].high)} - ${at(r["50"].low)})` }),
        h("div", { class: "now", style: `left:calc(${at(st.close)} - 1px)` }),
        h("div", { class: "nowlbl", style: `left:${at(st.close)}`, text: `지금 ${usd(st.close)}` }),
        h("div", { class: "end", style: "left:0", text: usd(lo) }),
        h("div", { class: "end", style: "right:0", text: usd(hi) })),
      h("div", { class: "rlist" },
        h("div", {}, h("i", { class: "sw sw50" }), h("span", {}, h("b", { text: "가장 그럴듯한 범위" }), h("small", { text: "10번 중 5번은 여기" })),
          h("strong", { text: `${usd(r["50"].low)} ~ ${usd(r["50"].high)}` }), h("small", { class: "chg", text: `${chg(r["50"].low)} ~ ${chg(r["50"].high)}` })),
        h("div", {}, h("i", { class: "sw sw90" }), h("span", {}, h("b", { text: "거의 확실한 범위" }), h("small", { text: "10번 중 9번은 여기" })),
          h("strong", { text: `${usd(lo)} ~ ${usd(hi)}` }), h("small", { class: "chg", text: `${chg(lo)} ~ ${chg(hi)}` }))),
      h("p", { class: "sub", style: "margin-top:8px", text: CALM_KO[r.calm] || "" })));
  }

  // 크게 움직일 확률
  const ev = st.events[state.eventH] || st.events["1M"];
  if (ev) {
    const chips = h("div", { class: "chips", role: "group", "aria-label": "기간" }, Object.keys(st.events).map((k) =>
      h("button", { "aria-pressed": k === (st.events[state.eventH] ? state.eventH : "1M"), onclick: () => { state.eventH = k; render(); }, text: HZ_KO[k] + " 안에" })));
    const line = (label, v, cls) => h("div", { class: "evrow" }, h("span", { text: label }),
      h("div", { class: "evbar " + cls, role: "img", "aria-label": `${label} ${prob(v)}` }, h("i", { style: `width:${Math.round((v || 0) * 100)}%` })),
      h("b", {}, prob(v), h("small", { text: times(v) })));
    out.push(h("div", { class: "card" }, h("h2", { text: "크게 오르거나 떨어질 가능성" }),
      h("p", { class: "sub", text: "고른 기간이 끝났을 때 지금 가격보다 이만큼 달라져 있을 확률이에요." }), chips,
      h("p", { class: "evhead", text: "▲ 크게 오를 가능성" }), line("+10% 이상", ev.Gain10, "up"), line("+20% 이상", ev.Gain20, "up"),
      h("p", { class: "evhead", text: "▼ 크게 떨어질 가능성" }), line("−10% 이상", ev.Loss10, "down"), line("−20% 이상", ev.Loss20, "down"),
      h("p", { class: "sub", style: "margin-top:10px", text: "✓ 과거 검증에서 이 확률은 말한 만큼 실제로 일어났어요 (검증 화면 참고)." })));
  }
  out.push(disclaimer());
  return out;
}

function checksView() {
  const C = DATA.checks;
  const ens = HZ.map((k) => C.direction.find((d) => d.Horizon === k && d.Model === "Ensemble")).filter(Boolean);
  const better = ens.filter((d) => d.AccuracyPct > d.AlwaysUpPct).length;
  const out = [h("h1", { text: "AI를 얼마나 믿을 수 있나" }),
    h("p", { class: "lead", text: "좋은 결과도 나쁜 결과도 모두 공개합니다. 모든 검증은 그 시점에 알 수 있던 정보만 썼습니다." })];

  const acc = [{ name: "AI (3개 평균)", color: css("--s1"), values: ens.map((d) => d.AccuracyPct) },
    { name: "무조건 '오른다'", color: css("--neutral"), values: ens.map((d) => d.AlwaysUpPct) }];
  out.push(h("div", { class: "card" }, h("h2", { text: "오를지 내릴지 적중률" }),
    h("p", { class: "sub", text: `${ens[0]?.Period || ""} · 20종목 · 기간별 약 7만 건` }),
    legend(acc), groupedBars({ labels: ens.map((d) => HZ_KO[d.Horizon]), series: acc, fmt: (v) => pnum(v) }),
    verdictBox(better === 0
      ? "모든 기간에서 AI의 적중률이 '무조건 오른다'고 찍은 것보다 낮았습니다. 길게 볼수록 맞는 건 시장이 대체로 올랐기 때문입니다."
      : `${ens.length}개 기간 중 ${better}개에서 AI가 '무조건 오른다'보다 나았습니다.`, better === 0),
    h("details", {}, h("summary", { text: "모델별 표" }), h("div", { class: "tablewrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["기간", "모델", "적중률", "무조건 오른다", "건수"].map((t) => h("th", { text: t })))),
      h("tbody", {}, C.direction.map((d) => h("tr", {}, h("td", { text: HZ_KO[d.Horizon] }), h("td", { text: MODEL_KO[d.Model] }),
        h("td", { text: pnum(d.AccuracyPct) }), h("td", { text: pnum(d.AlwaysUpPct) }), h("td", { text: d.N.toLocaleString() })))))))));

  const cal = C.calibration.filter((r) => r.Horizon === state.calH);
  const calChips = h("div", { class: "chips", role: "group", "aria-label": "기간" }, HZ.map((k) =>
    h("button", { "aria-pressed": k === state.calH, onclick: () => { state.calH = k; render(); }, text: HZ_KO[k] })));
  const big = cal.filter((r) => r.N >= 1000);  // the verdict quotes only well-populated bands
  const lo = big[0], hi = big[big.length - 1];
  out.push(h("div", { class: "card" }, h("h2", { text: "AI가 말한 확률, 실제로 맞았나" }),
    h("p", { class: "sub", text: "점이 대각선 위에 있으면 AI의 확률이 정직한 것입니다. 점들이 평평하면 AI가 높게 말하든 낮게 말하든 결과가 같았다는 뜻입니다." }),
    calChips, cal.length ? calibrationChart(cal) : null,
    lo && hi && lo !== hi ? verdictBox(`AI가 ${lo.Band}라고 했을 때 실제 ${pnum(lo.RosePct, 0)} 올랐고, ${hi.Band}라고 했을 때 ${pnum(hi.RosePct, 0)} 올랐습니다. `
      + (hi.RosePct - lo.RosePct < 10 ? "AI가 높게 말해도 실제로 더 오르지 않았습니다." : "높게 말할수록 더 오른 편입니다."), hi.RosePct - lo.RosePct < 10) : null,
    h("p", { class: "sub", style: "margin-top:8px", text: "1,000건 미만인 구간은 우연이 커서 판정에서 뺐습니다. 점에 대면 건수가 보입니다." })));

  const evRows = C.events.filter((e) => ["1M", "3M"].includes(e.Horizon));
  const evName = { Up: "오른다", Gain10: "+10% 이상", Gain20: "+20% 이상", Loss10: "-10% 이상 하락", Loss20: "-20% 이상 하락" };
  const cov = (hz, lv) => C.rangeCoverage.find((r) => r.Horizon === hz && Math.abs(r.Level - lv) < 1e-6);
  out.push(h("div", { class: "card" }, h("h2", { text: "가격 범위와 큰 움직임 확률은 잘 맞았나" }),
    h("div", { class: "tiles" },
      tile("1달 90% 범위", pnum(cov("1M", 0.9)?.CoveragePct), "실제 가격이 들어온 비율 · 목표 90%"),
      tile("1달 50% 범위", pnum(cov("1M", 0.5)?.CoveragePct), "목표 50%"),
      tile("1주 90% 범위", pnum(cov("1W", 0.9)?.CoveragePct), "목표 90%"),
      tile("1주 50% 범위", pnum(cov("1W", 0.5)?.CoveragePct), "목표 50%")),
    h("div", { class: "tablewrap" }, h("table", {},
      h("thead", {}, h("tr", {}, ["기간", "사건", "말한 확률", "실제", "건수"].map((t) => h("th", { text: t })))),
      h("tbody", {}, evRows.map((e) => h("tr", {}, h("td", { text: HZ_KO[e.Horizon] }), h("td", { text: evName[e.Event] || e.Event }),
        h("td", { text: pnum(e.PredictedPct) }), h("td", { text: pnum(e.HappenedPct) }), h("td", { text: e.N.toLocaleString() })))))),
    verdictBox("가격 범위와 큰 움직임 확률은 말한 확률과 실제가 잘 맞았습니다. 다만 '오를 확률'은 종목 사이를 구별하지 못했습니다.", false)));

  out.push(h("div", { class: "card" }, h("h2", { text: "정직한 요약" }), h("ul", { class: "facts" },
    h("li", { text: "1달 뒤 오를지 내릴지는 가격·차트 지표만으로 맞힐 수 없었습니다. 가짜 신호를 넣었을 땐 찾아냈으니, 계산이 아니라 데이터의 한계입니다." }),
    h("li", { text: "과거에 맞춰 조정하면 과거 점수는 100%까지 나왔지만, 처음 보는 미래에서는 '무조건 오른다'보다 못했습니다." }),
    h("li", { text: "지금 기준으로 고른 종목 명단은 과거 수익이 부풀려 보입니다(생존자 편향). 그래서 2024년 말 명단으로 고정했습니다." }),
    h("li", { text: "AI 5종목은 2025~2026년 시뮬레이션에서 나스닥을 크게 이겼지만 아직 운과 구별되지 않습니다. 그래서 미리 공개하는 기록으로 검증 중입니다." }))));

  out.push(h("div", { class: "card" }, h("h2", { text: "어떻게 만들었나" }), h("ol", { class: "steps" },
    h("li", { text: "매일 미국 장 마감 뒤 GitHub Actions가 가격을 받아 AI 3개(로지스틱·그래디언트 부스팅·랜덤 포레스트)를 다시 학습합니다." }),
    h("li", { text: "학습에는 결과가 이미 나온 과거만 씁니다. 미래 가격은 채점에만 씁니다." }),
    h("li", { text: "예측은 먼저 기록 파일에 남기고, 기간이 지나면 실제 가격으로 채점합니다. 기록은 고치지 않습니다." }),
    h("li", { text: "규칙을 바꾸면 버전을 올리고 기록을 처음부터 다시 셉니다." })),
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
