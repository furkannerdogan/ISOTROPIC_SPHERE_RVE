/* Isotropic sphere RVE explorer. Data: data/site.json (summary of every run) and data/runs/<id>.json (one run).
   Everything is computed from those files in the browser; no library. Voigt order 11, 22, 33, 23, 13, 12. */
'use strict';

const state = { i: 0, mesh: 'h0', z: 0.5 };
let SITE = null;
const RUNS = {};
const $ = (s, el = document) => el.querySelector(s);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const near = (a, b) => Math.abs(a - b) < 1e-9;
const cur = () => SITE.cases[state.i];
const run = () => RUNS[cur().id];

function fmt(v, n = 4) {
  if (v == null || !isFinite(v)) return '–';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e6 || a < 1e-3) {
    const [m, e] = v.toExponential(n - 1).split('e');
    return `${m}×10<sup>${(+e).toString().replace('-', '−')}</sup>`;
  }
  const d = Math.max(0, n - 1 - Math.floor(Math.log10(a)));
  return v.toFixed(d).replace('-', '−');
}
const pct = (v, n = 3) => (v == null ? '–' : fmt(100 * v, n) + ' %');
const fixed = (v, d) => (v == null ? '–' : v.toFixed(d).replace('-', '−'));
const hms = (s) => (s == null ? '–' : s < 3600 ? `${Math.round(s / 60)} min` : `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`);
const VO = ['11', '22', '33', '23', '13', '12'];

/* ---------- tensor tools ---------- */
const evec = (n) => [n[0] * n[0], n[1] * n[1], n[2] * n[2], 2 * n[1] * n[2], 2 * n[0] * n[2], 2 * n[0] * n[1]];
function Cn(C, n) {
  const e = evec(n); let s = 0;
  for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) s += e[i] * C[i][j] * e[j];
  return s;
}
function fibDirs(N) {
  const out = [], g = Math.PI * (3 - Math.sqrt(5));
  for (let k = 0; k < N; k++) {
    const z = 1 - (2 * k + 1) / N, r = Math.sqrt(1 - z * z);
    out.push([r * Math.cos(g * k), r * Math.sin(g * k), z]);
  }
  return out;
}
const DIRS = fibDirs(4000);
function cnStats(C) {
  const v = DIRS.map((n) => Cn(C, n)), m = v.reduce((a, b) => a + b, 0) / v.length;
  const mn = Math.min(...v), mx = Math.max(...v), rms = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length) / m;
  return { mean: m, min: mn, max: mx, delta: mx / mn - 1, rms };
}
function inv6(A) {
  const n = 6, M = A.map((r, i) => [...r, ...Array.from({ length: n }, (_, j) => +(i === j))]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const d = M[c][c]; if (Math.abs(d) < 1e-14) return null;
    for (let j = 0; j < 2 * n; j++) M[c][j] /= d;
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c]; for (let j = 0; j < 2 * n; j++) M[r][j] -= f * M[c][j]; }
  }
  return M.map((r) => r.slice(n));
}
function isoParts(C) {
  const tr = C[0][0] + C[1][1] + C[2][2], off = C[0][1] + C[0][2] + C[1][2], sh = C[3][3] + C[4][4] + C[5][5];
  const KV = (tr + 2 * off) / 9, GV = (tr - off + 3 * sh) / 15;
  const S = inv6(C); if (!S) return null;
  const sT = S[0][0] + S[1][1] + S[2][2], sO = S[0][1] + S[0][2] + S[1][2], sS = S[3][3] + S[4][4] + S[5][5];
  const KR = 1 / (sT + 2 * sO), GR = 15 / (4 * sT - 4 * sO + 3 * sS);
  // distance to the nearest isotropic tensor in the Mandel (tensor) norm
  const w = (i) => (i < 3 ? 1 : Math.SQRT2);
  let d2 = 0, n2 = 0;
  for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) {
    const iso = i < 3 && j < 3 ? (i === j ? KV + (4 / 3) * GV : KV - (2 / 3) * GV) : i === j ? GV : 0;
    const m = C[i][j] * w(i) * w(j), mi = iso * w(i) * w(j);
    d2 += (m - mi) ** 2; n2 += m * m;
  }
  return { K: KV, G: GV, AU: (5 * GV) / GR + KV / KR - 6, diso: Math.sqrt(d2 / n2) };
}
const lameK = (E, nu) => E / (3 * (1 - 2 * nu)), lameG = (E, nu) => E / (2 * (1 + nu));
function hsBounds(phi, c) {
  const Kf = lameK(c.Ef, c.nuf), Gf = lameG(c.Ef, c.nuf), Km = lameK(c.Em, c.num), Gm = lameG(c.Em, c.num);
  const b = (K1, G1, K2, G2, f2) => ({
    K: K1 + f2 / (1 / (K2 - K1) + (3 * (1 - f2)) / (3 * K1 + 4 * G1)),
    G: G1 + f2 / (1 / (G2 - G1) + (6 * (1 - f2) * (K1 + 2 * G1)) / (5 * G1 * (3 * K1 + 4 * G1))),
  });
  return { lo: b(Km, Gm, Kf, Gf, phi), hi: b(Kf, Gf, Km, Gm, 1 - phi) };
}

/* ---------- charts (same construction as the lab's other data pages) ---------- */
const W = 320, H = 214, M = { l: 50, r: 12, t: 10, b: 36 };
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || Math.abs(hi) || 1;
  const step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const t = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) t.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return t;
}
const tickTxt = (v) => (v === 0 ? '0' : String(+v.toPrecision(4)).replace('-', '−'));
function chart(el, o) {
  const pts = o.series.flatMap((s) => [...s.pts.filter((p) => isFinite(p[1])), ...(s.band || []).flatMap((b) => [[b[0], b[1]], [b[0], b[2]]])]);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  let [X0, X1] = o.xrange || [Math.min(...xs), Math.max(...xs)];
  let Y0 = Math.min(...ys), Y1 = Math.max(...ys);
  if (o.yrange) [Y0, Y1] = o.yrange;
  else {
    if (o.yfrom0) Y0 = Math.min(0, Y0);
    const pad = (Y1 - Y0 || Math.abs(Y1) || 1) * 0.08; Y1 += pad; if (!o.yfrom0) Y0 -= pad;
  }
  const xp = (X1 - X0 || 1) * 0.04; X0 -= o.xrange ? 0 : xp; X1 += o.xrange ? 0 : xp;
  const px = (v) => M.l + ((v - X0) / (X1 - X0)) * (W - M.l - M.r);
  const py = (v) => H - M.b - ((v - Y0) / (Y1 - Y0)) * (H - M.t - M.b);
  const cid = 'c' + Math.random().toString(36).slice(2, 8);
  let g = `<defs><clipPath id="${cid}"><rect x="${M.l}" y="${M.t}" width="${W - M.l - M.r}" height="${H - M.t - M.b}"/></clipPath></defs><g clip-path="url(#${cid})">`;
  for (const s of o.series.filter((s) => s.band)) {
    const a = s.band.map((p) => `${px(p[0]).toFixed(1)},${py(p[1]).toFixed(1)}`), b = s.band.map((p) => `${px(p[0]).toFixed(1)},${py(p[2]).toFixed(1)}`).reverse();
    g += `<polygon points="${[...a, ...b].join(' ')}" fill="${css('--grid')}" opacity="0.9"/>`;
  }
  g += '</g>';
  for (const v of niceTicks(Y0, Y1, 4)) g += `<line class="gridline" x1="${M.l}" x2="${W - M.r}" y1="${py(v)}" y2="${py(v)}"/><text class="tick" x="${M.l - 6}" y="${py(v) + 3.5}" text-anchor="end">${tickTxt(v)}</text>`;
  for (const v of o.xticks || niceTicks(X0, X1, 5)) if (v >= X0 - 1e-9 && v <= X1 + 1e-9) g += `<text class="tick" x="${px(v)}" y="${H - M.b + 15}" text-anchor="middle">${o.xtickfmt ? o.xtickfmt(v) : tickTxt(v)}</text>`;
  g += `<g class="axis"><line x1="${M.l}" x2="${M.l}" y1="${M.t}" y2="${H - M.b}"/><line x1="${M.l}" x2="${W - M.r}" y1="${H - M.b}" y2="${H - M.b}"/></g>`;
  g += `<text class="alabel" x="${(M.l + W - M.r) / 2}" y="${H - 4}" text-anchor="middle">${o.xlabel || ''}</text>`;
  if (o.ylabel) g += `<text class="alabel" transform="translate(11 ${(M.t + H - M.b) / 2}) rotate(-90)" text-anchor="middle">${o.ylabel}</text>`;
  if (o.hline != null) g += `<line class="mark" x1="${M.l}" x2="${W - M.r}" y1="${py(o.hline)}" y2="${py(o.hline)}"/>`;
  if (o.cursor != null) g += `<line class="cursor" x1="${px(o.cursor)}" x2="${px(o.cursor)}" y1="${M.t}" y2="${H - M.b}"/>`;
  const hits = [];
  for (const s of o.series) {
    const ok = s.pts.filter((p) => isFinite(p[1]));
    if (s.line !== false && ok.length > 1)
      g += `<path class="series" d="${ok.map((p, k) => `${k ? 'L' : 'M'}${px(p[0]).toFixed(1)},${py(p[1]).toFixed(1)}`).join('')}" stroke="${s.color}" ${s.dash ? 'stroke-dasharray="5 3"' : ''} stroke-width="${s.width ?? 1.8}"/>`;
    for (const p of ok) {
      if (s.dots) {
        const sel = s.sel && s.sel(p);
        g += `<circle class="dot${sel ? ' sel' : ''}" cx="${px(p[0])}" cy="${py(p[1])}" r="${sel ? 4.6 : s.r ?? 3.2}" fill="${s.hollow ? css('--surface') : s.color}" ${s.hollow ? `style="stroke:${s.color};stroke-width:1.8"` : ''}/>`;
      }
      hits.push({ x: px(p[0]), y: py(p[1]), p, s });
    }
  }
  const legend = `<div class="legend">${o.series.filter((s) => s.label).map((s) => s.band
    ? `<span><i class="dotkey" style="background:${css('--grid')};border-radius:2px;width:14px"></i>${s.label}</span>`
    : `<span><i class="${s.dots && s.line === false ? 'dotkey' : ''}${s.dash ? ' dash' : ''}" style="${s.dots && s.line === false ? 'background' : 'border-color'}:${s.color}"></i>${s.label}</span>`).join('')}</div>`;
  el.innerHTML = `<h4>${o.title}${o.sub ? `<small>${o.sub}</small>` : ''}</h4><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.aria || o.title}">${g}</svg>${legend}`;
  const svg = el.querySelector('svg');
  const pick = (ev) => {
    const b = svg.getBoundingClientRect(), sx = ((ev.clientX - b.left) / b.width) * W, sy = ((ev.clientY - b.top) / b.height) * H;
    let best = null, bd = 18;
    for (const h of hits) { const d = Math.hypot(h.x - sx, h.y - sy); if (d < bd) { bd = d; best = h; } }
    return best;
  };
  svg.addEventListener('mousemove', (ev) => {
    const h = pick(ev);
    if (!h) return hideTip();
    showTip(ev, `${h.p[2]?.tip || h.s.label || ''}<br>${o.xname || 'x'} = ${fmt(h.p[0], 3)}<br>${o.yname || 'y'} = ${o.yfmt ? o.yfmt(h.p[1]) : fmt(h.p[1], 4)}`);
  });
  svg.addEventListener('mouseleave', hideTip);
  svg.addEventListener('click', (ev) => { const h = pick(ev); if (h && h.p[2]?.pick != null) pickRun(h.p[2].pick); });
}
function showTip(ev, html) {
  const t = $('#tip'); t.innerHTML = html; t.hidden = false;
  t.style.left = Math.min(ev.clientX + 14, innerWidth - t.offsetWidth - 8) + 'px';
  t.style.top = Math.min(ev.clientY + 14, innerHeight - t.offsetHeight - 8) + 'px';
}
function hideTip() { $('#tip').hidden = true; }

/* ---------- drawings ---------- */
function drawSection(cv, spheres, z, color) {
  const ctx = cv.getContext('2d'), S = cv.width, p = 6, L = S - 2 * p;
  ctx.clearRect(0, 0, S, S);
  ctx.fillStyle = css('--surface'); ctx.fillRect(p, p, L, L);
  ctx.save(); ctx.beginPath(); ctx.rect(p, p, L, L); ctx.clip(); ctx.fillStyle = color;
  for (const [x, y, zc, r] of spheres) for (const sz of [-1, 0, 1]) {
    const d = zc + sz - z; if (Math.abs(d) >= r) continue;
    const rc = Math.sqrt(r * r - d * d);
    for (const sx of [-1, 0, 1]) for (const sy of [-1, 0, 1]) {
      ctx.beginPath(); ctx.arc(p + (x + sx) * L, p + (1 - (y + sy)) * L, rc * L, 0, 2 * Math.PI); ctx.fill();
    }
  }
  ctx.restore(); ctx.strokeStyle = css('--ink'); ctx.lineWidth = Math.max(1, S / 300); ctx.strokeRect(p, p, L, L);
}
function rdf(sph, nb = 40) {
  const n = sph.length, rmax = 0.5, dr = rmax / nb, h = new Array(nb).fill(0);
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    let s = 0; for (let k = 0; k < 3; k++) { let d = sph[i][k] - sph[j][k]; d -= Math.round(d); s += d * d; }
    const r = Math.sqrt(s); if (r < rmax) h[Math.floor(r / dr)]++;
  }
  const dmean = 2 * sph.reduce((a, s) => a + s[3], 0) / n, pairs = (n * (n - 1)) / 2;
  return h.map((c, k) => { const r = (k + 0.5) * dr; return [r / dmean, c / (pairs * 4 * Math.PI * r * r * dr)]; });
}
const hex2 = (h) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16));
const DIV = [hex2('#0a1a2e'), hex2('#f6f3ee'), hex2('#5e2f05')];   // CMML diverging map: DTX navy, cream, gyroid umber
function divColor(t) {   // t in [-1, 1]
  const u = Math.max(-1, Math.min(1, t)), [a, b] = u < 0 ? [DIV[1], DIV[0]] : [DIV[1], DIV[2]], s = Math.abs(u);
  return a.map((c, k) => Math.round(c + (b[k] - c) * s));
}
function drawMap(cv, C, mean, scale) {
  const ctx = cv.getContext('2d'), w = cv.width, h = cv.height, img = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    const lat = Math.PI / 2 - ((y + 0.5) / h) * Math.PI, cl = Math.cos(lat), sl = Math.sin(lat);
    for (let x = 0; x < w; x++) {
      const lon = ((x + 0.5) / w) * 2 * Math.PI - Math.PI, c = divColor((Cn(C, [cl * Math.cos(lon), cl * Math.sin(lon), sl]) / mean - 1) / scale);
      const o = 4 * (y * w + x); img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}
function polarSVG(title, curves, lim) {
  const S = 220, c = S / 2, R0 = 22, R1 = 92, rad = (q) => R0 + ((q - (1 - lim)) / (2 * lim)) * (R1 - R0);
  let g = '';
  for (const q of [1 - lim, 1, 1 + lim]) g += `<circle cx="${c}" cy="${c}" r="${rad(q)}" fill="none" stroke="${css('--grid')}" stroke-width="${q === 1 ? 1.4 : 1}"/>`;
  for (const a of [0, 90]) { const t = (a * Math.PI) / 180; g += `<line x1="${c - R1 * Math.cos(t)}" y1="${c - R1 * Math.sin(t)}" x2="${c + R1 * Math.cos(t)}" y2="${c + R1 * Math.sin(t)}" stroke="${css('--grid')}"/>`; }
  for (const cu of curves) {
    const d = cu.v.map((q, k) => { const t = (2 * Math.PI * k) / cu.v.length, r = rad(q); return `${k ? 'L' : 'M'}${(c + r * Math.cos(t)).toFixed(1)},${(c - r * Math.sin(t)).toFixed(1)}`; }).join('') + 'Z';
    g += `<path d="${d}" fill="none" stroke="${cu.color}" stroke-width="${cu.w}" ${cu.dash ? 'stroke-dasharray="5 3"' : ''}/>`;
  }
  g += `<text class="tick" x="${S - 4}" y="${c - 4}" text-anchor="end">${title[1]}</text><text class="tick" x="${c + 4}" y="12">${title[2]}</text>`;
  return `<h4>C<sub>n</sub> / mean, ${title[0]} plane</h4><svg viewBox="0 0 ${S} ${S}" role="img" aria-label="Polar plot of Cn in the ${title[0]} plane">${g}</svg>`;
}
const PLANES = [['x₁–x₂', 'x₁', 'x₂', (t) => [Math.cos(t), Math.sin(t), 0]], ['x₁–x₃', 'x₁', 'x₃', (t) => [Math.cos(t), 0, Math.sin(t)]], ['x₂–x₃', 'x₂', 'x₃', (t) => [0, Math.cos(t), Math.sin(t)]]];

/* ---------- views ---------- */
const COL = () => ({ random: css('--random'), designed: css('--designed') });
const verdict = (d, tol) => (d <= tol ? `<span class="verdict-yes">isotropic at ${fixed(100 * tol, 1)} %</span>` : `<span class="verdict-no">above ${fixed(100 * tol, 1)} %</span>`);

function renderRail() {
  const s = cur(), r = run();
  $('#rho-out').textContent = s.rho.toFixed(2);
  $('#readout').innerHTML = `
    <dt>spheres</dt><dd>${s.n_spheres}</dd><dt>run time</dt><dd>${hms(s.runtime_s)}</dd>
    <div class="sep"></div>
    <dt>δ<sub>C</sub>, random cell</dt><dd>${pct(s.random.delta_C, 3)}</dd><dt>δ<sub>C</sub>, designed cell</dt><dd>${pct(s.designed.delta_C, 2)}</dd>
    <dt>verdict</dt><dd>${verdict(s.designed.delta_C, s.tol)}</dd>
    <div class="sep"></div>
    <dt>bulk modulus K</dt><dd>${fixed(s.designed.K_iso, 3)} GPa</dd><dt>shear modulus G</dt><dd>${fixed(s.designed.G_iso, 3)} GPa</dd>
    <span class="unit muted">extrapolated to h = 0</span>`;
  const th = $('#thumb'); drawSection(th, r.designed.spheres, 0.5, COL().designed);
}
function renderFlow() {
  const s = cur(), r = run();
  const items = [
    ['1', 'Place the spheres', `${s.n_spheres}`, `spheres at ρ = ${s.rho.toFixed(2)}, radii ${r.config.r_min}–${r.config.r_max}`, '#place'],
    ['2', 'Compute C*', `${r.samples.length + 8}`, 'FEM solves, six load cases each', '#stiffness'],
    ['3', 'Compare C<sub>n</sub>', pct(s.random.delta_C, 3), 'spread δ<sub>C</sub> of the <b>random</b> cell', '#cn'],
    ['4', 'Move the centres', pct(s.designed.delta_C, 2), 'spread δ<sub>C</sub> of the <b>designed</b> cell', '#move'],
    ['5', 'Verify', `${(s.random.delta_C / s.designed.delta_C).toFixed(1)}×`, `smaller spread; ${verdict(s.designed.delta_C, s.tol)}`, '#verify'],
    ['', 'Run time', hms(s.runtime_s), 'on two CPU cores', '#runs'],
  ];
  $('#flow').innerHTML = items.map(([n, t, k, d, h]) => `<li><a href="${h}"><span class="fn">${n ? 'Step ' + n : '&nbsp;'}</span><span class="ft">${t}</span><span class="fk">${k}</span><span class="fd">${d}</span></a></li>`).join('');
}
function renderInputs() {
  const c = SITE.common;
  const rows = [
    ['Volume fraction ρ', SITE.cases.map((s) => s.rho.toFixed(2)).join(', ')],
    ['Sphere radii', `${c.r_min} to ${c.r_max} of the cube edge, scaled by one factor so that ρ is exact`],
    ['Minimum gap', `${c.gap} between sphere surfaces`],
    ['Spheres (glass)', `E = ${c.Ef} GPa, ν = ${c.nuf}`],
    ['Matrix (epoxy)', `E = ${c.Em} GPa, ν = ${c.num}; stiffness contrast ${(c.Ef / c.Em).toFixed(0)}`],
    ['Meshes', `training ${c.N_train}³ voxels; verification ${c.N_verify.join('³, ')}³, extrapolated to h = 0`],
    ['Isotropy criterion', `C<sub>n</sub> in every direction; tolerance δ<sub>C</sub> ≤ ${fixed(100 * c.tol, 1)} %`],
  ];
  $('#inputs tbody').innerHTML = rows.map(([a, b]) => `<tr><th scope="row">${a}</th><td>${b}</td></tr>`).join('');
}
function renderPlace() {
  const r = run(), z = state.z;
  $('#zcut-out').textContent = z.toFixed(2);
  drawSection($('#sec-random'), r.random.spheres, z, COL().random);
  drawSection($('#sec-designed'), r.designed.spheres, z, COL().designed);
  chart($('#rdf-chart'), {
    title: 'Radial distribution g', xlabel: 'centre distance / mean diameter', xname: 'r/d', yname: 'g', yfrom0: true,
    series: [{ label: 'random', color: COL().random, dash: true, pts: rdf(r.random.spheres) },
             { label: 'designed', color: COL().designed, pts: rdf(r.designed.spheres) }],
  });
}
function matrixHTML(C, ref) {
  let h = `<thead><tr><th></th>${VO.map((v) => `<th>${v}</th>`).join('')}</tr></thead><tbody>`;
  C.forEach((row, i) => {
    h += `<tr><th>${VO[i]}</th>` + row.map((v, j) => {
      const zero = (i < 3) !== (j < 3) || (i >= 3 && j >= 3 && i !== j);
      return `<td class="${zero ? 'z' : ''}">${Math.abs(v) < 5e-4 ? '0.000' : v.toFixed(3).replace('-', '−')}</td>`;
    }).join('') + '</tr>';
  });
  return h + '</tbody>';
}
function renderStiffness() {
  const r = run(), meshes = Object.keys(r.designed.verify).filter((k) => k !== 'h0').sort((a, b) => a - b).concat(['h0']);
  if (!meshes.includes(state.mesh)) state.mesh = 'h0';
  $('#mesh-seg').innerHTML = meshes.map((m) => `<button type="button" role="radio" data-mesh="${m}" aria-checked="${m === state.mesh}">${m === 'h0' ? 'h = 0' : m + '³'}</button>`).join('');
  $('#C-random').innerHTML = matrixHTML(r.random.verify[state.mesh].C);
  $('#C-designed').innerHTML = matrixHTML(r.designed.verify[state.mesh].C);
  const a = r.random.verify[state.mesh], b = r.designed.verify[state.mesh];
  $('#moduli').innerHTML = [['Bulk modulus K', a.K_iso, b.K_iso], ['Shear modulus G', a.G_iso, b.G_iso]]
    .map(([t, x, y]) => `<div><dt>${t}, random / designed</dt><dd>${fixed(x, 3)} / ${fixed(y, 3)}<small>GPa</small></dd></div>`).join('')
    + `<div><dt>δ<sub>C</sub> on this mesh, random / designed</dt><dd>${pct(a.delta_C, 3)} / ${pct(b.delta_C, 3)}</dd></div>`;
}
function renderCn() {
  const r = run(), A = r.random.verify.h0, B = r.designed.verify.h0;
  $('#cn-ledger').innerHTML = [
    ['δ<sub>C</sub>', pct(A.delta_C, 3), pct(B.delta_C, 2)], ['C<sub>n</sub> RMS / mean', pct(A.Cn_rms, 2), pct(B.Cn_rms, 2)],
    ['d<sub>iso</sub>', pct(A.d_iso, 2), pct(B.d_iso, 2)], ['A<sup>U</sup> [5]', fmt(A.A_U, 2), fmt(B.A_U, 2)],
    ['E spread', pct(A.E_spread, 3), pct(B.E_spread, 2)],
  ].map(([t, x, y]) => `<div><dt>${t}, random → designed</dt><dd>${x} → ${y}</dd></div>`).join('');
  const NT = 361, curves = PLANES.map((P) => ({
    r: Array.from({ length: NT }, (_, k) => Cn(A.C, P[3]((2 * Math.PI * k) / NT)) / A.Cn_mean),
    d: Array.from({ length: NT }, (_, k) => Cn(B.C, P[3]((2 * Math.PI * k) / NT)) / B.Cn_mean),
  }));
  const dev = Math.max(...curves.flatMap((c) => [...c.r, ...c.d].map((v) => Math.abs(v - 1))));
  const lim = Math.max(0.004, Math.ceil(dev * 1000 * 1.15) / 1000);
  $('#polar').innerHTML = PLANES.map((P, k) => `<div class="chart">${polarSVG([P[0], P[1], P[2]], [
    { v: curves[k].r, color: COL().random, w: 1.6, dash: true }, { v: curves[k].d, color: COL().designed, w: 2.4 }], lim)}
    <div class="legend"><span><i class="dash" style="border-color:${COL().random}"></i>random</span><span><i style="border-color:${COL().designed}"></i>designed</span><span>rings ${fixed(1 - lim, 3)}, 1, ${fixed(1 + lim, 3)}</span></div></div>`).join('');
  let mx = 0;
  for (const n of DIRS) mx = Math.max(mx, Math.abs(Cn(A.C, n) / A.Cn_mean - 1), Math.abs(Cn(B.C, n) / B.Cn_mean - 1));
  const scale = Math.ceil(mx * 1000) / 1000;
  drawMap($('#map-random'), A.C, A.Cn_mean, scale);
  drawMap($('#map-designed'), B.C, B.Cn_mean, scale);
  const cb = $('#cbar'), ctx = cb.getContext('2d');
  for (let x = 0; x < cb.width; x++) { const c = divColor((2 * x) / (cb.width - 1) - 1); ctx.fillStyle = `rgb(${c})`; ctx.fillRect(x, 0, 1, cb.height); }
  $('#cbar-lo').textContent = `−${fixed(100 * scale, 1)} %`; $('#cbar-hi').textContent = `+${fixed(100 * scale, 1)} %`;
}
const KIND = (k) => (k === 'random' ? ['random draws', '--random'] : k === 'targeted' ? ['deliberately anisotropic', '--matrix-edge'] : k === 'theory' ? ['theory-designed', '--accent-text'] : ['learning rounds', '--designed']);
function renderMove() {
  const r = run(), groups = {};
  r.samples.forEach(([k, d], i) => { const [lab] = KIND(k); (groups[lab] ||= { lab, color: css(KIND(k)[1]), pts: [] }).pts.push([i + 1, 100 * d, { tip: `${lab}${k.startsWith('AL') ? ', round ' + k.slice(2) : ''}` }]); });
  chart($('#samples-chart'), {
    title: 'Every FEM solve of the search', sub: `training mesh ${r.config.N_train}³`, xlabel: 'FEM solve number', ylabel: 'δC (%)', xname: 'solve', yname: 'δC', yfmt: (v) => fmt(v, 3) + ' %', yfrom0: true,
    series: Object.values(groups).map((g) => ({ label: g.lab, color: g.color, dots: true, line: false, r: 2.8, pts: g.pts })),
  });
  const init = r.samples.filter(([k]) => !k.startsWith('AL')).map((s) => s[2]).filter((v) => v != null);
  const h = [[0, 100 * Math.min(...init)], ...r.history.map((q) => [q.round, 100 * q.best_cn_geo])];
  chart($('#history-chart'), {
    title: 'Best design after each learning round', sub: 'geometric part, training mesh', xlabel: 'learning round (0 = before learning)', ylabel: 'Cn RMS / mean (%)',
    xname: 'round', yname: 'Cn RMS', yfmt: (v) => fmt(v, 3) + ' %', xticks: h.map((p) => p[0]), yfrom0: true,
    series: [{ label: 'best so far', color: COL().designed, dots: true, pts: h }],
  });
  const R2 = r.cv.physics_R2;
  $('#move-ledger').innerHTML = `<div><dt>FEM solves to learn</dt><dd>${r.samples.length}</dd></div><div><dt>Prediction quality R² (5-fold)</dt><dd>${fixed(R2, 2)}</dd></div>`
    + `<div><dt>Best design came from</dt><dd>${r.designed.kind?.startsWith('AL') ? 'learning round ' + r.designed.kind.slice(2) : r.designed.kind}</dd></div>`
    + `<div><dt>Spheres moved, radii kept</dt><dd>${r.n_spheres}</dd></div>`;
}
function renderVerify() {
  const r = run(), Ns = Object.keys(r.designed.verify).filter((k) => k !== 'h0').map(Number).sort((a, b) => a - b);
  const ser = (w, key, f = 100) => Ns.map((N) => [1 / N, f * r[w].verify[N][key], { tip: `${w}, ${N}³ voxels` }]);
  chart($('#conv-chart'), {
    title: 'δ<sub>C</sub> against element size', xlabel: 'element size h (cube edge = 1)', ylabel: 'δC (%)', xname: 'h', yname: 'δC', yfmt: (v) => fmt(v, 3) + ' %',
    xrange: [0, 1.1 / Ns[0]], yfrom0: true,
    series: [{ label: 'random', color: COL().random, dash: true, dots: true, pts: ser('random', 'delta_C') },
             { label: 'designed', color: COL().designed, dots: true, pts: ser('designed', 'delta_C') },
             { label: 'extrapolated, h = 0', color: css('--ink'), dots: true, line: false, hollow: true, pts: [[0, 100 * r.random.verify.h0.delta_C, { tip: 'random, h = 0' }], [0, 100 * r.designed.verify.h0.delta_C, { tip: 'designed, h = 0' }]] }],
  });
  chart($('#split-chart'), {
    title: 'Mesh part and geometric part', xlabel: 'element size h (cube edge = 1)', ylabel: '% of the stiffness norm', xname: 'h', yname: 'part', yfmt: (v) => fmt(v, 3) + ' %',
    xrange: [0, 1.1 / Ns[0]], yfrom0: true,
    series: [{ label: 'random, mesh (grid-cubic)', color: COL().random, dash: true, pts: ser('random', 'c_grid') },
             { label: 'random, geometric', color: COL().random, dots: true, pts: ser('random', 'noncubic') },
             { label: 'designed, mesh (grid-cubic)', color: COL().designed, dash: true, pts: ser('designed', 'c_grid') },
             { label: 'designed, geometric', color: COL().designed, dots: true, pts: ser('designed', 'noncubic') }],
  });
}
function renderAcross() {
  const S = SITE.cases, x = (s) => s.rho, tag = (s, w) => ({ tip: `${w}, ρ = ${s.rho.toFixed(2)}`, pick: SITE.cases.indexOf(s) });
  const sel = (p) => near(p[0], cur().rho), tol = SITE.common.tol;
  const nOk = S.filter((s) => s.designed.delta_C <= tol).length;
  $('#across-text').innerHTML = `The design lowers δ<sub>C</sub> at every computed volume fraction, by a factor of
    ${Math.min(...S.map((s) => s.random.delta_C / s.designed.delta_C)).toFixed(1)} to ${Math.max(...S.map((s) => s.random.delta_C / s.designed.delta_C)).toFixed(1)}.
    ${nOk} of ${S.length} designed cells meet the tolerance of ${fixed(100 * tol, 1)} %${nOk < S.length ? `; ${S.filter((s) => s.designed.delta_C > tol).map((s) => 'ρ = ' + s.rho.toFixed(2)).join(', ')} does not` : ''}.
    The spread of a random cell grows with ρ, because stiff spheres that sit close together interact more strongly.`;
  const xt = { xlabel: 'volume fraction ρ', xname: 'ρ', cursor: cur().rho };
  const els = $('#across-charts'); els.innerHTML = '<div class="chart"></div><div class="chart"></div><div class="chart"></div>';
  const [c1, c2, c3] = els.children;
  chart(c1, { ...xt, title: 'Spread δ<sub>C</sub>', ylabel: 'δC (%)', yname: 'δC', yfmt: (v) => fmt(v, 3) + ' %', yfrom0: true, hline: 100 * tol,
    series: [{ label: 'random', color: COL().random, dash: true, dots: true, sel, pts: S.map((s) => [x(s), 100 * s.random.delta_C, tag(s, 'random')]) },
             { label: 'designed', color: COL().designed, dots: true, sel, pts: S.map((s) => [x(s), 100 * s.designed.delta_C, tag(s, 'designed')]) },
             { label: `tolerance ${fixed(100 * tol, 1)} %`, color: css('--muted'), dash: true, line: true, pts: [] }] });
  const lo = Math.min(...S.map(x)) - 0.02, hi = Math.max(...S.map(x)) + 0.02, xs = Array.from({ length: 41 }, (_, k) => lo + ((hi - lo) * k) / 40);
  const hs = xs.map((f) => [f, hsBounds(f, SITE.common)]);
  for (const [el, key, name] of [[c2, 'K', 'Bulk modulus K'], [c3, 'G', 'Shear modulus G']]) {
    const vals = S.flatMap((s) => [s.random[key + '_iso'], s.designed[key + '_iso']]), lows = hs.map(([, b]) => b.lo[key]);
    const yr = [0.92 * Math.min(...vals, ...lows), 1.3 * Math.max(...vals)];
    chart(el, { ...xt, title: name, sub: 'GPa; upper bound above the plot', ylabel: `${key} (GPa)`, yname: key, xrange: [lo, hi], yrange: yr,
      series: [{ label: 'Hashin–Shtrikman bounds', band: hs.map(([f, b]) => [f, b.lo[key], b.hi[key]]), pts: [] },
               { label: 'random', color: COL().random, dots: true, line: false, sel, pts: S.map((s) => [x(s), s.random[key + '_iso'], tag(s, 'random')]) },
               { label: 'designed', color: COL().designed, dots: true, line: false, r: 2.4, sel, pts: S.map((s) => [x(s), s.designed[key + '_iso'], tag(s, 'designed')]) }] });
  }
}
function renderRuns() {
  const cols = ['ρ', 'spheres', 'δ<sub>C</sub> random', 'δ<sub>C</sub> designed', 'ratio', 'd<sub>iso</sub> designed', 'A<sup>U</sup> designed', 'K (GPa)', 'G (GPa)', 'verdict', 'run time'];
  $('#run-table thead').innerHTML = `<tr>${cols.map((c, k) => `<th class="${k === 9 ? 'l' : ''}">${c}</th>`).join('')}<th></th></tr>`;
  $('#run-table tbody').innerHTML = SITE.cases.map((s, k) => `<tr data-k="${k}" class="${k === state.i ? 'sel' : ''}"><td>${s.rho.toFixed(2)}</td><td>${s.n_spheres}</td>
    <td>${pct(s.random.delta_C, 3)}</td><td>${pct(s.designed.delta_C, 2)}</td><td>${(s.random.delta_C / s.designed.delta_C).toFixed(1)}×</td>
    <td>${pct(s.designed.d_iso, 2)}</td><td>${fmt(s.designed.A_U, 2)}</td><td>${fixed(s.designed.K_iso, 3)}</td><td>${fixed(s.designed.G_iso, 3)}</td>
    <td class="l">${verdict(s.designed.delta_C, s.tol)}</td><td>${hms(s.runtime_s)}</td><td><button type="button" class="open" data-k="${k}">Open</button></td></tr>`).join('');
  const notes = [];
  const other = SITE.cases.filter((s) => s.mlp_baseline);
  if (other.length) notes.push(`${other.map((s) => 'ρ = ' + s.rho.toFixed(2)).join(', ')} was computed earlier on another computer with the AMG solver; its run time is not comparable with the others, which used the slower block-Jacobi solver.`);
  for (const m of SITE.missing) notes.push(`${m.rho != null ? 'ρ = ' + m.rho.toFixed(2) : m.id} was not computed: placing the spheres stopped${m.reason ? ' (' + m.reason.replace(/^RuntimeError:\s*/, '') + ')' : ''}. The smallest gap reached equals the requested 0.03 to four digits, so the cell is feasible; a slightly smaller gap, for example 0.029, should run.`);
  $('#missing-note').innerHTML = notes.join(' ');
}
async function openRun(k) {
  const s = SITE.cases[k], r = await load(s.id);
  $('#drawer-title').textContent = `Run ρ = ${s.rho.toFixed(2)}`;
  const vt = (w) => `<table><thead><tr><th class="l">mesh</th><th>δ<sub>C</sub></th><th>d<sub>iso</sub></th><th>A<sup>U</sup></th><th>mesh part</th><th>geometric part</th><th>K</th><th>G</th></tr></thead><tbody>${
    Object.entries(r[w].verify).sort((a, b) => (a[0] === 'h0') - (b[0] === 'h0') || a[0] - b[0]).map(([m, v]) => `<tr><td class="l">${m === 'h0' ? 'h = 0' : m + '³'}</td><td>${pct(v.delta_C, 3)}</td><td>${pct(v.d_iso, 3)}</td><td>${fmt(v.A_U, 3)}</td><td>${v.c_grid != null ? pct(v.c_grid, 3) : '–'}</td><td>${v.noncubic != null ? pct(v.noncubic, 3) : '–'}</td><td>${fixed(v.K_iso, 3)}</td><td>${fixed(v.G_iso, 3)}</td></tr>`).join('')}</tbody></table>`;
  const c = r.config;
  $('#drawer-body').innerHTML = `<h3>Inputs</h3><dl class="kv">${[
    ['ρ', c.rho], ['spheres', r.n_spheres], ['radii', `${c.r_min}–${c.r_max}`], ['gap', c.gap], ['glass E, ν', `${c.Ef}, ${c.nuf}`], ['epoxy E, ν', `${c.Em}, ${c.num}`],
    ['training mesh', c.N_train + '³'], ['tolerance', fixed(100 * c.tol, 1) + ' %'], ['search', `${c.n_random} + ${c.n_targeted} + ${c.n_theory} + ${c.rounds}×${c.per_round}`], ['seed', c.seed], ['run time', hms(r.runtime_s)],
  ].map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join('')}</dl>
    <h3>Random RVE</h3>${vt('random')}<h3>Designed RVE</h3>${vt('designed')}
    <h3>C* at h = 0, designed RVE (GPa)</h3><table class="cmat">${matrixHTML(r.designed.verify.h0.C)}</table>
    <h3>C* at h = 0, random RVE (GPa)</h3><table class="cmat">${matrixHTML(r.random.verify.h0.C)}</table>
    <h3>Sphere files</h3><ul class="downloads"><li><a href="data/runs/${s.id}_designed_spheres.csv" download>${s.id}_designed_spheres.csv</a><span>x, y, z, radius of the ${r.n_spheres} spheres</span></li>
    <li><a href="data/runs/${s.id}_random_spheres.csv" download>${s.id}_random_spheres.csv</a><span>x, y, z, radius of the ${r.n_spheres_random} spheres</span></li>
    <li><a href="data/runs/${s.id}.json" download>${s.id}.json</a><span>everything shown on this page for this run</span></li></ul>
    <p class="muted">${r.mlp_baseline ? '' : 'The optional comparison model (scikit-learn) was not available on the computer that ran this case; the design does not use it.'}</p>`;
  $('#drawer').hidden = $('#backdrop').hidden = false; $('#drawer-close').focus();
}
function closeRun() { $('#drawer').hidden = $('#backdrop').hidden = true; }

/* ---------- check your own C* ---------- */
function parseC(txt) {
  const nums = (txt.match(/[-+−]?\d*\.?\d+(?:[eE][-+]?\d+)?/g) || []).map((s) => parseFloat(s.replace('−', '-')));
  if (nums.length !== 36) return { err: `Found ${nums.length} numbers; a 6×6 matrix needs 36.` };
  const C = Array.from({ length: 6 }, (_, i) => nums.slice(6 * i, 6 * i + 6));
  for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) if (Math.abs(C[i][j] - C[j][i]) > 1e-3 * Math.abs(C[i][i])) return { err: `C is not symmetric (entries ${VO[i]}–${VO[j]}).` };
  return { C };
}
function runCheck() {
  const { C, err } = parseC($('#cin').value);
  $('#cerr').textContent = err || '';
  if (err) { $('#cout').innerHTML = ''; $('#cpolar').innerHTML = ''; return; }
  const st = cnStats(C), iso = isoParts(C), tol = (parseFloat($('#ctol').value) || 0.5) / 100;
  $('#cout').innerHTML = `<div><dt>δ<sub>C</sub></dt><dd>${pct(st.delta, 3)}</dd></div><div><dt>C<sub>n</sub> RMS / mean</dt><dd>${pct(st.rms, 3)}</dd></div>
    <div><dt>C<sub>n</sub> min – max</dt><dd>${fixed(st.min, 3)} – ${fixed(st.max, 3)}</dd></div>
    ${iso ? `<div><dt>d<sub>iso</sub></dt><dd>${pct(iso.diso, 3)}</dd></div><div><dt>A<sup>U</sup></dt><dd>${fmt(iso.AU, 3)}</dd></div><div><dt>K / G</dt><dd>${fixed(iso.K, 3)} / ${fixed(iso.G, 3)}</dd></div>` : ''}
    <div><dt>Verdict</dt><dd>${verdict(st.delta, tol)}</dd></div>`;
  const NT = 361, lim = Math.max(0.004, Math.ceil(Math.max(st.max / st.mean - 1, 1 - st.min / st.mean) * 1150) / 1000);
  $('#cpolar').innerHTML = `<div class="polar-row">${PLANES.map((P) => `<div>${polarSVG([P[0], P[1], P[2]], [{ v: Array.from({ length: NT }, (_, k) => Cn(C, P[3]((2 * Math.PI * k) / NT)) / st.mean), color: COL().designed, w: 2.2 }], lim)}</div>`).join('')}</div>`;
}

/* ---------- wiring ---------- */
async function load(id) {
  if (!RUNS[id]) RUNS[id] = await (await fetch(`data/runs/${id}.json`)).json();
  return RUNS[id];
}
async function pickRun(k) { state.i = k; $('#rho').value = k; await load(cur().id); update(); }
function update() {
  renderRail(); renderFlow(); renderPlace(); renderStiffness(); renderCn(); renderMove(); renderVerify(); renderAcross(); renderRuns();
}
function watchSteps() {
  const links = [...document.querySelectorAll('#step-nav a')], secs = links.map((a) => $(a.getAttribute('href')));
  const on = () => {
    let k = -1; secs.forEach((s, n) => { if (s.getBoundingClientRect().top <= innerHeight * 0.3) k = n; });
    links.forEach((a, n) => (n === k ? a.setAttribute('aria-current', 'step') : a.removeAttribute('aria-current')));
  };
  addEventListener('scroll', on, { passive: true }); on();
}
async function init() {
  SITE = await (await fetch('data/site.json')).json();
  const k30 = SITE.cases.findIndex((s) => near(s.rho, 0.3));
  state.i = k30 >= 0 ? k30 : 0;
  const sl = $('#rho'); sl.max = SITE.cases.length - 1; sl.value = state.i;
  $('#rho-ticks').innerHTML = SITE.cases.map((s) => `<span>${s.rho.toFixed(2)}</span>`).join('');
  sl.addEventListener('input', () => pickRun(+sl.value));
  $('#zcut').addEventListener('input', (e) => { state.z = +e.target.value; renderPlace(); });
  $('#mesh-seg').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { state.mesh = b.dataset.mesh; renderStiffness(); } });
  $('#run-table tbody').addEventListener('click', (e) => {
    const b = e.target.closest('button.open'); if (b) return openRun(+b.dataset.k);
    const tr = e.target.closest('tr'); if (tr) pickRun(+tr.dataset.k);
  });
  $('#open-current').addEventListener('click', () => openRun(state.i));
  $('#drawer-close').addEventListener('click', closeRun); $('#backdrop').addEventListener('click', closeRun);
  addEventListener('keydown', (e) => { if (e.key === 'Escape') closeRun(); });
  $('#cgo').addEventListener('click', runCheck);
  renderInputs();
  await load(cur().id);
  $('#cin').value = run().random.verify.h0.C.map((r) => r.map((v) => v.toFixed(4)).join('  ')).join('\n');
  update(); runCheck(); watchSteps();
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', update);
}
init();
