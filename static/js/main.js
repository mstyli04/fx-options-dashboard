/* FX Options Dashboard — tab wiring, API calls, Plotly rendering. */

"use strict";

const $ = (id) => document.getElementById(id);
const num = (id) => parseFloat($(id).value);
const pct = (id) => num(id) / 100; // UI shows %, API takes decimals

/* ---------- shared Plotly styling ---------- */

const FONT = { family: "IBM Plex Mono, monospace", color: "#cdd6e4", size: 11 };
const AMBER = "#ffb454", CYAN = "#67e8f9", GREEN = "#4ade80", RED = "#f87171",
      DIM = "#6b7689";

function baseLayout(extra) {
  return Object.assign({
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: FONT,
    margin: { l: 55, r: 20, t: 42, b: 45 },
    xaxis: { gridcolor: "#1e2533", zerolinecolor: "#1e2533" },
    yaxis: { gridcolor: "#1e2533", zerolinecolor: "#1e2533" },
    showlegend: false,
  }, extra);
}

const PLOT_CONFIG = { responsive: true, displaylogo: false };

/* ---------- plumbing ---------- */

async function postJSON(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
  return data;
}

function toggleVal(group) {
  return document.querySelector(`[data-group="${group}"] button.on`).dataset.val;
}

document.querySelectorAll(".toggle").forEach((tg) => {
  tg.querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      tg.querySelectorAll("button").forEach((b) => b.classList.remove("on"));
      btn.classList.add("on");
    });
  });
});

/* Wrap a tab's run function with button/error/loading state handling. */
function runner(btnId, errId, fn) {
  const btn = $(btnId), err = $(errId);
  const charts = btn.closest(".panel").querySelectorAll(".chart");
  const run = async () => {
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    charts.forEach((c) => { if (!c.hasChildNodes()) c.classList.add("loading"); });
    err.textContent = "";
    try {
      await fn();
    } catch (e) {
      err.textContent = e.message;
    } finally {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
      charts.forEach((c) => c.classList.remove("loading"));
    }
  };
  btn.addEventListener("click", run);
  return run;
}

/* ---------- tabs ---------- */

const firstRun = {};
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => {
      t.classList.remove("active");
      t.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    tab.setAttribute("aria-selected", "true");
    $(`panel-${tab.dataset.panel}`).classList.add("active");
    const auto = firstRun[tab.dataset.panel];
    if (auto) { delete firstRun[tab.dataset.panel]; auto(); }
  });
});

/* ---------- pricer ---------- */

const runPricer = runner("pr-go", "pr-err", async () => {
  const body = await postJSON("/api/price", {
    spot: num("pr-spot"), strike: num("pr-strike"), t: num("pr-t"),
    rd: pct("pr-rd"), rf: pct("pr-rf"), vol: pct("pr-vol"),
    option_type: toggleVal("pr-type"),
  });
  $("pr-price").textContent = body.price.toFixed(6);
  $("g-delta").textContent = body.greeks.delta.toFixed(4);
  $("g-gamma").textContent = body.greeks.gamma.toFixed(4);
  $("g-vega").textContent = body.greeks.vega.toFixed(6);
  $("g-theta").textContent = body.greeks.theta.toFixed(6);
  $("g-rho").textContent = body.greeks.rho.toFixed(6);

  const c = body.value_curve;
  Plotly.react("pr-chart", [
    { x: c.spots, y: c.payoffs, name: "payoff at expiry", mode: "lines",
      line: { color: DIM, dash: "dot", width: 1.5 } },
    { x: c.spots, y: c.prices, name: "value today", mode: "lines",
      line: { color: AMBER, width: 2 } },
    { x: [num("pr-spot")], y: [body.price], mode: "markers",
      marker: { color: CYAN, size: 9, symbol: "diamond" }, name: "current" },
  ], baseLayout({
    title: { text: "OPTION VALUE vs SPOT", font: { size: 12 } },
    xaxis: { title: "spot", gridcolor: "#1e2533" },
    yaxis: { title: "premium", gridcolor: "#1e2533" },
    showlegend: true,
    legend: { orientation: "h", y: 1.12 },
  }), PLOT_CONFIG);
});

/* ---------- greeks surface ---------- */

const runSurface = runner("sf-go", "sf-err", async () => {
  const body = await postJSON("/api/greeks-surface", {
    strike: num("sf-strike"), rd: pct("sf-rd"), rf: pct("sf-rf"),
    vol: pct("sf-vol"), option_type: toggleVal("sf-type"),
  });
  const surface = (z, name, colorscale) => [{
    type: "surface", x: body.spots, y: body.expiries, z,
    colorscale, showscale: false,
  }];
  const layout3d = (title) => baseLayout({
    title: { text: title, font: { size: 12 } },
    margin: { l: 0, r: 0, t: 42, b: 0 },
    scene: {
      xaxis: { title: "spot", gridcolor: "#1e2533", color: "#6b7689" },
      yaxis: { title: "expiry (y)", gridcolor: "#1e2533", color: "#6b7689" },
      zaxis: { title: "", gridcolor: "#1e2533", color: "#6b7689" },
      bgcolor: "rgba(0,0,0,0)",
    },
  });
  Plotly.react("sf-delta", surface(body.delta, "delta", "YlOrBr"),
               layout3d("DELTA SURFACE"), PLOT_CONFIG);
  Plotly.react("sf-gamma", surface(body.gamma, "gamma", "Teal"),
               layout3d("GAMMA SURFACE"), PLOT_CONFIG);
});

/* ---------- monte carlo ---------- */

const runMonteCarlo = runner("mc-go", "mc-err", async () => {
  const body = await postJSON("/api/monte-carlo", {
    spot: num("mc-spot"), strike: num("mc-strike"), t: num("mc-t"),
    rd: pct("mc-rd"), rf: pct("mc-rf"), vol: pct("mc-vol"),
    option_type: toggleVal("mc-type"),
    n_paths: parseInt($("mc-n").value, 10),
    n_steps: parseInt($("mc-steps").value, 10),
    antithetic: $("mc-anti").checked,
  });
  $("mc-price").textContent = body.mc_price.toFixed(6);
  $("mc-se").textContent = body.std_error.toFixed(6);
  $("mc-bs").textContent = body.bs_price.toFixed(6);
  const diff = body.mc_price - body.bs_price;
  const diffEl = $("mc-diff");
  diffEl.textContent = (diff >= 0 ? "+" : "") + diff.toFixed(6);
  diffEl.className = "sval " + (Math.abs(diff) < 2 * body.std_error ? "pos" : "neg");

  const traces = body.paths.map((p) => ({
    x: body.times, y: p, mode: "lines",
    line: { color: "rgba(103,232,249,0.16)", width: 1 },
    hoverinfo: "skip",
  }));
  traces.push({
    x: body.times,
    y: body.times.map(() => num("mc-strike")),
    mode: "lines", line: { color: AMBER, dash: "dash", width: 1.5 },
    name: "strike",
  });
  Plotly.react("mc-paths", traces, baseLayout({
    title: { text: `GBM PRICE PATHS (showing ${body.paths.length})`, font: { size: 12 } },
    xaxis: { title: "time (years)", gridcolor: "#1e2533" },
    yaxis: { title: "spot", gridcolor: "#1e2533" },
  }), PLOT_CONFIG);

  Plotly.react("mc-hist", [{
    x: body.terminal_prices, type: "histogram", nbinsx: 80,
    marker: { color: "rgba(103,232,249,0.55)" },
  }], baseLayout({
    title: { text: "TERMINAL PRICE DISTRIBUTION", font: { size: 12 } },
    xaxis: { title: "S(T)", gridcolor: "#1e2533" },
    yaxis: { title: "count", gridcolor: "#1e2533" },
    shapes: [{
      type: "line", x0: num("mc-strike"), x1: num("mc-strike"),
      y0: 0, y1: 1, yref: "paper",
      line: { color: AMBER, dash: "dash", width: 1.5 },
    }],
  }), PLOT_CONFIG);
});

/* ---------- implied vol ---------- */

const runImpliedVol = runner("iv-go", "iv-err", async () => {
  const body = await postJSON("/api/implied-vol", {
    market_price: num("iv-price"), spot: num("iv-spot"),
    strike: num("iv-strike"), t: num("iv-t"),
    rd: pct("iv-rd"), rf: pct("iv-rf"), option_type: toggleVal("iv-type"),
  });
  $("iv-out").textContent = body.implied_vol_pct.toFixed(3) + " %";

  const c = body.price_curve;
  Plotly.react("iv-chart", [
    { x: c.vols.map((v) => v * 100), y: c.prices, mode: "lines",
      line: { color: AMBER, width: 2 }, name: "BS price(σ)" },
    { x: [body.implied_vol_pct], y: [num("iv-price")], mode: "markers",
      marker: { color: CYAN, size: 10, symbol: "diamond" }, name: "solved root" },
  ], baseLayout({
    title: { text: "PRICE AS A FUNCTION OF VOL — BRENT ROOT", font: { size: 12 } },
    xaxis: { title: "volatility (%)", gridcolor: "#1e2533" },
    yaxis: { title: "premium", gridcolor: "#1e2533" },
    showlegend: true,
    legend: { orientation: "h", y: 1.12 },
    shapes: [{
      type: "line", x0: 0, x1: 1, xref: "paper",
      y0: num("iv-price"), y1: num("iv-price"),
      line: { color: DIM, dash: "dot", width: 1 },
    }],
  }), PLOT_CONFIG);
});

/* ---------- backtester ---------- */

const runBacktest = runner("bt-go", "bt-err", async () => {
  const body = await postJSON("/api/backtest", {
    pair: $("bt-pair").value,
    years: parseInt($("bt-years").value, 10),
    tenor_days: parseInt($("bt-tenor").value, 10),
    vol_window: parseInt($("bt-window").value, 10),
  });
  const finalPnl = body.cumulative_pnl[body.cumulative_pnl.length - 1];
  const totalPrem = body.trades.reduce((a, t) => a + t.premium, 0);
  const mean = body.daily_pnl.reduce((a, b) => a + b, 0) / body.daily_pnl.length;
  const sd = Math.sqrt(body.daily_pnl.reduce((a, b) => a + (b - mean) ** 2, 0)
                       / (body.daily_pnl.length - 1));
  const finEl = $("bt-final");
  finEl.textContent = (finalPnl >= 0 ? "+" : "") + finalPnl.toFixed(5);
  finEl.className = "sval " + (finalPnl >= 0 ? "pos" : "neg");
  $("bt-trades").textContent = body.trades.length;
  $("bt-prem").textContent = totalPrem.toFixed(5);
  $("bt-vol").textContent = sd.toFixed(6);

  Plotly.react("bt-pnl", [
    { x: body.dates, y: body.naked_cumulative_pnl, mode: "lines",
      line: { color: RED, width: 1.2, dash: "dot" }, name: "naked short call" },
    { x: body.dates, y: body.cumulative_pnl, mode: "lines",
      line: { color: GREEN, width: 1.8 }, fill: "tozeroy",
      fillcolor: "rgba(74,222,128,0.08)", name: "delta-hedged" },
  ], baseLayout({
    title: { text: `CUMULATIVE P&L: HEDGED vs NAKED — ${body.pair}`, font: { size: 12 } },
    xaxis: { title: "", gridcolor: "#1e2533" },
    yaxis: { title: "P&L (quote ccy per unit notional)", gridcolor: "#1e2533" },
    showlegend: true,
    legend: { orientation: "h", y: 1.12 },
  }), PLOT_CONFIG);

  Plotly.react("bt-spot", [
    { x: body.dates, y: body.spot, mode: "lines",
      line: { color: CYAN, width: 1.4 }, name: "spot" },
  ], baseLayout({
    title: { text: "UNDERLYING SPOT", font: { size: 12 } },
    xaxis: { title: "", gridcolor: "#1e2533" },
    yaxis: { title: "rate", gridcolor: "#1e2533" },
  }), PLOT_CONFIG);
});

/* ---------- vol smile ---------- */

const runSmile = runner("sm-go", "sm-err", async () => {
  const body = await postJSON("/api/smile", {
    spot: num("sm-spot"), t: num("sm-t"),
    rd: pct("sm-rd"), rf: pct("sm-rf"),
    atm_vol: pct("sm-atm"), skew: num("sm-skew"), curvature: num("sm-curv"),
  });
  Plotly.react("sm-chart", [
    { x: body.strikes, y: body.smile_vols.map((v) => v * 100), mode: "lines",
      line: { color: DIM, width: 1.5, dash: "dot" }, name: "true σ(K)" },
    { x: body.strikes, y: body.implied_vols.map((v) => v * 100),
      mode: "markers", marker: { color: AMBER, size: 8, symbol: "diamond" },
      name: "implied vol from price" },
  ], baseLayout({
    title: { text: "VOLATILITY SMILE — IMPLIED VOL vs STRIKE (SIMULATED CHAIN)",
             font: { size: 12 } },
    xaxis: { title: "strike", gridcolor: "#1e2533" },
    yaxis: { title: "implied vol (%)", gridcolor: "#1e2533" },
    showlegend: true,
    legend: { orientation: "h", y: 1.12 },
  }), PLOT_CONFIG);
});

/* ---------- boot: run each tab's defaults lazily ---------- */

firstRun.surface = runSurface;
firstRun.montecarlo = runMonteCarlo;
firstRun.impliedvol = runImpliedVol;
firstRun.smile = runSmile;
// Backtester is NOT auto-run: it hits the network. The user clicks Run.
runPricer();
