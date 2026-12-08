/* StarSentry dashboard. Runs after D3 has loaded (see index.html).
   All text from the API goes into the page through textContent: repo names, descriptions and
   card sentences come from the internet and from a language model. */
(function () {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const SVG = "http://www.w3.org/2000/svg";

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") node.className = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) {
      if (c === null || c === undefined || c === false) continue;
      node.append(c.nodeType ? c : document.createTextNode(String(c)));
    }
    return node;
  }

  async function api(path, options) {
    const r = await fetch("/api" + path, options);
    if (!r.ok) {
      let detail = r.statusText;
      try { detail = (await r.json()).detail || detail; } catch (e) { /* not JSON */ }
      throw new Error(detail);
    }
    return r.json();
  }
  const repoPath = (repo) => "/repos/" + repo.split("/").map(encodeURIComponent).join("/");

  // formatting -------------------------------------------------------------------------------
  let F;  // filled in start(), needs d3
  const pct = (v) => Math.round(v * 100) + "%";
  const hours = (h) => (h < 1 ? Math.round(h * 60) + " min" : h.toFixed(1) + " h");
  const gap = (s) => (s < 120 ? Math.round(s) + " seconds" : s < 7200 ? Math.round(s / 60) + " minutes" : (s / 3600).toFixed(1) + " hours");
  const age = (d) => (d < 2 ? Math.round(d * 24) + " hours" : d < 730 ? Math.round(d) + " days" : (d / 365).toFixed(1) + " years");
  const CATEGORY = {
    pirated_or_cheat_software: "cracked software or game cheats", crypto: "crypto", ai: "AI tools",
    bot_or_automation: "bots and automation", tutorial_or_portfolio: "tutorials and portfolios",
    software_project: "ordinary software", unclear: "could not be told",
  };
  const STARS = { coordinated: "from accounts acting together, not from ordinary users", organic: "from ordinary users",
                  undetermined: "the measurements cannot tell" };
  const CONCLUSION = {
    coordinated: "Taken together, the clues point to bought stars: they came from accounts acting together, not from ordinary users.",
    organic: "Taken together, the clues point to ordinary interest: the stars came from regular users.",
    undetermined: "The clues do not settle whether the stars were bought.",
  };
  const sentence = (s) => s.charAt(0).toUpperCase() + s.slice(1);
  const count = (n, one, many) => `${F.int(n)} ${n === 1 ? one : many}`;

  // tooltip ------------------------------------------------------------------------------------
  const tip = {
    node: null,
    show(at, strong, ...lines) {
      const t = this.node;
      t.replaceChildren(el("b", null, strong), ...lines.filter(Boolean).map((l) => el("span", null, l)));
      t.hidden = false;
      const box = t.getBoundingClientRect();
      const x = Math.min(window.innerWidth - box.width - 8, Math.max(8, at.x + 14));
      const y = at.y + 18 + box.height > window.innerHeight ? at.y - box.height - 12 : at.y + 18;
      t.style.left = x + "px";
      t.style.top = Math.max(8, y) + "px";
    },
    hide() { this.node.hidden = true; },
  };
  const centerOf = (node) => { const b = node.getBoundingClientRect(); return { x: b.left + b.width / 2, y: b.top + b.height / 2 }; };

  function table(head, rows, numeric = []) {
    return el("table", null,
      el("thead", null, el("tr", null, head.map((h, i) => el("th", { class: numeric.includes(i) ? "num" : null }, h)))),
      el("tbody", null, rows.map((r) => el("tr", null, r.map((c, i) => el("td", { class: numeric.includes(i) ? "num" : null }, c))))));
  }

  /* A plot that can be read with the keyboard: arrows move a cursor over n positions. */
  function cursorKeys(plot, n, move, choose) {
    let i = -1;
    plot.onkeydown = (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        i = Math.max(0, Math.min(n - 1, i + (e.key === "ArrowRight" ? 1 : -1)));
        move(i, true);
        e.preventDefault();
      } else if (e.key === "Enter" && i >= 0 && choose) {
        choose(i);
      } else if (e.key === "Escape") {
        tip.hide();
      }
    };
    plot.onblur = () => tip.hide();
  }

  function svgIn(plot, width, height) {
    plot.replaceChildren();
    return d3.select(plot).append("svg").attr("viewBox", `0 0 ${width} ${height}`).attr("width", width).attr("height", height);
  }

  // the month ----------------------------------------------------------------------------------
  const state = { overview: null, hour: null, repo: null, data: null, view: null };

  function drawMonth() {
    const o = state.overview, plot = $("#month-chart");
    if (!o || !o.alerts_by_hour) return;
    const counts = o.alerts_by_hour.counts, t0 = new Date(o.alerts_by_hour.start).getTime(), H = 3600e3;
    const width = Math.max(320, plot.clientWidth), height = 170, m = { top: 10, right: 8, bottom: 24, left: 32 };
    const x = d3.scaleUtc().domain([t0, t0 + counts.length * H]).range([m.left, width - m.right]);
    const y = d3.scaleLinear().domain([0, d3.max(counts)]).nice(3).range([height - m.bottom, m.top]);
    const svg = svgIn(plot, width, height);
    svg.append("g").attr("class", "grid").selectAll("line").data(y.ticks(3).filter((t) => t > 0)).join("line")
      .attr("x1", m.left).attr("x2", width - m.right).attr("y1", y).attr("y2", y);
    svg.append("g").attr("class", "axis domain-off").attr("transform", `translate(${m.left},0)`)
      .call(d3.axisLeft(y).ticks(3).tickSize(0).tickPadding(6));
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${height - m.bottom})`)
      .call(d3.axisBottom(x).ticks(d3.utcDay.every(width < 640 ? 5 : 2)).tickFormat(d3.utcFormat("%b %-d")).tickSizeOuter(0));
    const pts = counts.map((c, i) => [t0 + i * H, c]).concat([[t0 + counts.length * H, counts[counts.length - 1]]]);
    svg.append("path").attr("d", d3.area().curve(d3.curveStepAfter).x((d) => x(d[0])).y0(y(0)).y1((d) => y(d[1]))(pts))
      .attr("fill", "var(--accent)").attr("fill-opacity", 0.1);
    svg.append("path").attr("d", d3.line().curve(d3.curveStepAfter).x((d) => x(d[0])).y((d) => y(d[1]))(pts))
      .attr("fill", "none").attr("stroke", "var(--accent)").attr("stroke-width", 2).attr("stroke-linejoin", "round");

    const chosen = svg.append("g");
    const showChosen = () => {
      chosen.selectAll("*").remove();
      if (!state.hour) return;
      const cx = x(new Date(state.hour).getTime() + H / 2);   // the middle of that hour's step
      chosen.append("line").attr("x1", cx).attr("x2", cx).attr("y1", m.top).attr("y2", height - m.bottom)
        .attr("stroke", "var(--ink)").attr("stroke-width", 2);
    };
    showChosen();
    const hair = svg.append("line").attr("y1", m.top).attr("y2", height - m.bottom).attr("stroke", "var(--ink-3)").attr("display", "none");
    const dot = svg.append("circle").attr("r", 4).attr("fill", "var(--accent)").attr("stroke", "var(--sheet)").attr("stroke-width", 2).attr("display", "none");
    // counts[i] alerts were raised by the tick at t0 + i hours
    const tickIso = (i) => new Date(t0 + i * H).toISOString().slice(0, 19) + "Z";
    const move = (i, fromKeys) => {
      const cx = x(t0 + (i + 0.5) * H);
      hair.attr("x1", cx).attr("x2", cx).attr("display", null);
      dot.attr("cx", cx).attr("cy", y(counts[i])).attr("display", null);
      const at = fromKeys ? (() => { const b = plot.getBoundingClientRect(); return { x: b.left + cx, y: b.top + y(counts[i]) }; })() : move.pointer;
      tip.show(at, F.int(counts[i]) + (counts[i] === 1 ? " alert" : " alerts"), "raised at " + F.when(new Date(t0 + i * H)) + " UTC");
    };
    // An hour is under 2px wide here. The pointer picks the busiest hour within 3px of it, so a
    // spike can be read and selected without landing on it exactly.
    const reach = Math.ceil(3 / ((width - m.left - m.right) / counts.length));
    const indexAt = (px) => {
      const i = Math.max(0, Math.min(counts.length - 1, Math.floor((x.invert(px).getTime() - t0) / H)));
      let best = i;
      for (let j = Math.max(0, i - reach); j <= Math.min(counts.length - 1, i + reach); j++) {
        if (counts[j] > counts[best]) best = j;
      }
      return best;
    };
    svg.append("rect").attr("x", m.left).attr("y", 0).attr("width", width - m.left - m.right).attr("height", height - m.bottom)
      .attr("fill", "transparent").style("cursor", "pointer")
      .on("pointermove", (e) => { move.pointer = { x: e.clientX, y: e.clientY }; move(indexAt(d3.pointer(e)[0])); })
      .on("pointerleave", () => { hair.attr("display", "none"); dot.attr("display", "none"); tip.hide(); })
      .on("click", (e) => { chooseHour(tickIso(indexAt(d3.pointer(e)[0]))); showChosen(); });
    cursorKeys(plot, counts.length, move, (i) => { chooseHour(tickIso(i)); showChosen(); });
    drawMonth.showChosen = showChosen;

    $("#month-table").replaceChildren(table(["Hour (UTC)", "Alerts"],
      counts.map((c, i) => [F.when(new Date(t0 + i * H)), F.int(c)]).filter((r, i) => counts[i] > 0), [1]));
  }

  function lede() {
    const o = state.overview, p = $("#month-title");
    let parts;
    if (o.detector) {
      parts = ["StarSentry watches GitHub for repositories that buy their stars. In July 2024 it checked ",
        el("b", null, F.int(o.held_out_repos)), " repositories and flagged ", el("b", null, F.int(o.alerts)), "."];
      const pr = o.detector_precision && Math.min(o.detector_precision.at_least_50, o.detector_precision.small);
      if (pr) parts.push(" About ", el("b", null, `${Math.round(pr * 10)} in 10`), " of the flagged repositories likely bought their stars.");
    } else {
      parts = ["StarSentry watches GitHub for repositories that buy their stars. In July 2024 its hourly rule flagged ",
        el("b", null, F.int(o.alerts)), " of them."];
    }
    p.replaceChildren(...parts);
  }

  // alert log ----------------------------------------------------------------------------------
  async function chooseHour(hour) {
    state.hour = hour;
    const rows = await api("/alerts?" + (hour ? "hour=" + encodeURIComponent(hour) + "&limit=500" : "limit=120"));
    const scope = $("#log-scope");
    if (hour) {
      scope.replaceChildren(`${rows.length} flagged at ${F.when(new Date(hour))} UTC. `,
        el("button", { class: "linklike", onclick: () => { chooseHour(null); if (drawMonth.showChosen) drawMonth.showChosen(); } }, "Show the latest"));
    } else {
      scope.replaceChildren("The latest ones. Click a bar in the chart to see another hour.");
    }
    $("#log").replaceChildren(...rows.map((a) => el("li", null, el("a", { href: "#/" + a.repo },
      el("span", { class: "repo" }, a.repo),
      el("span", { class: "when" }, `${F.when(new Date(a.alert_time))}: ${a.n_recent} stars in a burst, flagged ${hours(a.delay_hours)} in`)))));
    if (!rows.length) $("#log").replaceChildren(el("li", { class: "note" }, "Nothing was flagged in this hour."));
  }

  // landing ------------------------------------------------------------------------------------
  function renderLanding() {
    const o = state.overview, main = $("#main");
    const blocks = [el("div", null,
      el("h1", null, "Pick a repository to see why it was flagged"),
      el("p", { class: "note" }, "Click one in the list on the right, click a bar in the chart, or search by name. " +
        `Covers ${F.int(o.repos)} repositories that got 20 or more stars in July 2024.`))];
    if (o.removed_offered) {
      const rows = Object.entries(o.removed_offered).sort((a, b) => b[1] - a[1]);
      const total = d3.sum(rows, (r) => r[1]), max = rows[0][1];
      blocks.push(el("div", null,
        el("h2", null, "What the deleted repositories offered"),
        el("p", { class: "note" }, `A random sample of ${total} repositories that later vanished from GitHub, grouped by what they offered (judged by an AI model from their names and texts).`),
        el("div", { class: "bars", role: "img", "aria-label": "Removed repositories by category" }, rows.map(([k, v]) =>
          el("div", { class: "row" }, el("span", null, sentence(CATEGORY[k] || k)),
            el("span", null, el("span", { class: "bar", style: `display:block;width:${(100 * v) / max}%` })), el("span", { class: "n" }, v))))));
    }
    if (o.detectors && o.detectors.length) {
      const heldOut = o.detectors_scope === "held_out";
      const name = (d) => (d.ours ? el("b", null, d.name + " (our method)") : d.name);
      const num = (d, v) => (d.ours ? el("b", null, v) : v);
      const row = (d) => [name(d), ...(heldOut ? [d.hourly ? "Within the hour" : "Only after the month ends"] : []),
        num(d, d.precision.toFixed(3)), num(d, d.recall.toFixed(3)), num(d, (100 * d.flagged_among_still_up).toFixed(1) + "%")];
      blocks.push(el("div", null,
        el("h2", null, heldOut ? "How StarSentry compares with other methods" : "How well each method works"),
        el("p", { class: "note" }, "How we judge a flag: months later, we looked to see whether the repository was still on GitHub. " +
          "Repositories that buy stars are often taken down, so a flag counts as right when the repository has vanished. This is a strong hint of bought stars, not proof."),
        el("p", { class: "note" }, "Precision is the share of flags that were right. Recall is the share of vanished repositories that got a flag. " +
          "False alarms: out of every 100 repositories that are still on GitHub, and so probably did nothing wrong, how many got a flag anyway. Lower is better."),
        el("p", { class: "note" }, "The table covers repositories with 50 or more stars." +
          (heldOut ? " StarSentry and the simple rule flag a repository while its stars are still arriving. The other methods have to wait for the whole month of data." : "")),
        heldOut
          ? table(["Method", "When it can tell", "Precision", "Recall", "False alarms"], o.detectors.map(row), [2, 3, 4])
          : table(["Method", "Precision", "Recall", "False alarms"], o.detectors.map(row), [1, 2, 3])));
    }
    main.replaceChildren(...blocks);
  }

  // repo: timeline -----------------------------------------------------------------------------
  function bins(data, view, alertTs) {
    const ts = data.ts, lock = data.lockstep;
    let lo, hi, step;
    if (view === "month") {
      lo = Date.UTC(2024, 6, 1) / 1000; hi = Date.UTC(2024, 7, 1) / 1000; step = 86400;
    } else {
      let best = [0, 0];                                   // the 24 hours with the most stars
      for (let i = 0, j = 0; j < ts.length; j++) {
        while (ts[j] - ts[i] > 86400) i++;
        if (j - i > best[1] - best[0]) best = [i, j];
      }
      const a = ts[best[0]], b = ts[best[1]];
      step = [5, 10, 30, 60, 300, 900, 3600, 10800].find((s) => (b - a) / s <= 40) || 10800;
      lo = Math.floor(a / step) * step - step; hi = (Math.floor(b / step) + 2) * step;
      if (alertTs && alertTs > hi && alertTs - hi <= 12 * step) hi = (Math.floor(alertTs / step) + 2) * step;
    }
    const n = Math.round((hi - lo) / step), locked = new Array(n).fill(0), other = new Array(n).fill(0);
    ts.forEach((t, k) => { const i = Math.floor((t - lo) / step); if (i >= 0 && i < n) (lock[k] ? locked : other)[i]++; });
    return { lo, hi, step, n, locked, other };
  }
  const STEP_NAME = { 5: "5 seconds", 10: "10 seconds", 30: "30 seconds", 60: "minute", 300: "5 minutes", 900: "15 minutes",
                      3600: "hour", 10800: "3 hours", 86400: "day" };

  function drawTimeline(plot, tableBox, caption, data, summary, view) {
    const alert = shownAlert(summary), alertTs = alert ? new Date(alert.alert_time).getTime() / 1000 : null;
    const b = bins(data, view, alertTs);
    const width = Math.max(320, plot.clientWidth), height = 230, m = { top: 22, right: 10, bottom: 26, left: 34 };
    const inner = width - m.left - m.right, slot = inner / b.n;
    const total = b.locked.map((v, i) => v + b.other[i]);
    const x = d3.scaleUtc().domain([b.lo * 1000, b.hi * 1000]).range([m.left, width - m.right]);
    const y = d3.scaleLinear().domain([0, Math.max(1, d3.max(total))]).nice(4).range([height - m.bottom, m.top]);
    const svg = svgIn(plot, width, height);
    const ticks = y.ticks(4).filter(Number.isInteger);
    svg.append("g").attr("class", "grid").selectAll("line").data(ticks.filter((t) => t > 0)).join("line")
      .attr("x1", m.left).attr("x2", width - m.right).attr("y1", y).attr("y2", y);
    svg.append("g").attr("class", "axis domain-off").attr("transform", `translate(${m.left},0)`)
      .call(d3.axisLeft(y).tickValues(ticks).tickFormat(d3.format(",d")).tickSize(0).tickPadding(6));
    const oneDay = b.hi - b.lo <= 86400 && new Date(b.lo * 1000).getUTCDate() === new Date((b.hi - 1) * 1000).getUTCDate();
    const xfmt = b.step === 86400 ? d3.utcFormat("%b %-d") : b.step < 60 ? d3.utcFormat("%H:%M:%S")
      : oneDay ? d3.utcFormat("%H:%M") : d3.utcFormat("%b %-d %H:%M");
    const edge = (i) => (b.lo + i * b.step) * 1000;
    const axis = d3.axisBottom(x).offset(0).tickFormat(xfmt).tickSizeOuter(0);
    if (b.n <= 12) axis.tickValues(d3.range(b.n + 1).map(edge));
    else axis.ticks(Math.max(2, Math.min(8, Math.floor(inner / (oneDay || b.step === 86400 ? 70 : 110)))));
    const timeAxis = svg.append("g").attr("class", "axis").attr("transform", `translate(0,${height - m.bottom})`).call(axis);

    // Keep edge labels inside the SVG. Stagger crowded labels without moving their ticks.
    const rowEnds = [];
    timeAxis.selectAll(".tick text").each(function (t) {
      const w = this.getComputedTextLength(), left = Math.max(1, Math.min(x(t) - w / 2, width - w - 1));
      let row = 0;
      while (row < rowEnds.length && rowEnds[row] + 4 > left) row++;
      rowEnds[row] = left + w;
      d3.select(this).attr("x", left + w / 2 - x(t)).attr("y", 9 + row * 15);
    });
    if (rowEnds.length > 1) {
      const h = height + (rowEnds.length - 1) * 15;
      svg.attr("viewBox", `0 0 ${width} ${h}`).attr("height", h);
    }

    // a column: lockstep stars at the baseline, the others above a 2px gap, rounded at the top
    const top = (x0, y0, w, h) => { const r = Math.min(4, h, w / 2); return `M${x0},${y0 + h}V${y0 + r}Q${x0},${y0} ${x0 + r},${y0}H${x0 + w - r}Q${x0 + w},${y0} ${x0 + w},${y0 + r}V${y0 + h}Z`; };
    const cols = svg.append("g");
    for (let i = 0; i < b.n; i++) {
      if (!total[i]) continue;
      const x0 = x(edge(i)), bar = Math.max(1, x(edge(i + 1)) - x0 - 2);
      const g = cols.append("g").attr("class", "col").attr("data-i", i);
      const yl = y(b.locked[i]), yt = y(total[i]), base = y(0);
      if (b.locked[i]) {
        const h = base - yl;
        g.append("path").attr("fill", "var(--accent)").attr("d", b.other[i] ? `M${x0},${base}V${yl}H${x0 + bar}V${base}Z` : top(x0, yl, bar, h));
      }
      if (b.other[i]) {
        const cut = b.locked[i] ? 2 : 0, h = Math.max(1, yl - yt - cut);
        g.append("path").attr("fill", "var(--plain)").attr("d", top(x0, yl - cut - h, bar, h));
      }
    }
    if (alertTs && alertTs >= b.lo && alertTs <= b.hi) {
      const ax = x(alertTs * 1000);
      svg.append("line").attr("x1", ax).attr("x2", ax).attr("y1", m.top - 6).attr("y2", height - m.bottom).attr("stroke", "var(--ink)");
      svg.append("text").attr("x", ax + (ax > width - 120 ? -6 : 6)).attr("y", m.top - 10).attr("text-anchor", ax > width - 120 ? "end" : "start")
        .style("fill", "var(--ink-2)").text("Flagged " + d3.utcFormat("%H:%M")(new Date(alertTs * 1000)));
    }
    const label = (i) => {
      const t = new Date((b.lo + i * b.step) * 1000);
      return b.step === 86400 ? d3.utcFormat("%b %-d")(t)
        : d3.utcFormat(b.step < 60 ? "%b %-d, %H:%M:%S" : "%b %-d, %H:%M")(t) + " UTC, " + STEP_NAME[b.step];
    };
    const move = (i, fromKeys) => {
      cols.selectAll(".col").attr("opacity", function () { return +this.dataset.i === i ? 0.75 : 1; });
      const box = plot.getBoundingClientRect();
      const at = fromKeys ? { x: box.left + m.left + (i + 0.5) * slot, y: box.top + y(total[i]) } : move.pointer;
      tip.show(at, F.int(total[i]) + (total[i] === 1 ? " star" : " stars"),
        total[i] ? F.int(b.locked[i]) + " from accounts in lockstep groups" : null, label(i));
    };
    svg.append("rect").attr("x", m.left).attr("y", 0).attr("width", inner).attr("height", height - m.bottom).attr("fill", "transparent")
      .on("pointermove", (e) => { move.pointer = { x: e.clientX, y: e.clientY }; move(Math.max(0, Math.min(b.n - 1, Math.floor((d3.pointer(e)[0] - m.left) / slot)))); })
      .on("pointerleave", () => { cols.selectAll(".col").attr("opacity", 1); tip.hide(); });
    cursorKeys(plot, b.n, move);
    plot.setAttribute("aria-label", `Stars per ${STEP_NAME[b.step]}: ${d3.sum(total)} stars shown, ${d3.sum(b.locked)} from accounts acting together`);
    caption.textContent = `Stars per ${STEP_NAME[b.step]}, UTC` + (oneDay && b.step !== 86400 ? d3.utcFormat(", on %b %-d.")(new Date(b.lo * 1000)) : ".")
      + (b.step < 86400 ? ` Each bar covers the ${STEP_NAME[b.step]} that ${b.step === 60 || b.step === 3600 ? "starts" : "start"} at its left edge.` : "")
      + (view === "burst" && d3.sum(total) < data.ts.length
        ? ` This view holds ${F.int(d3.sum(total))} of the ${F.int(data.ts.length)} stars: the busiest 24 hours.` : "")
      + (alertTs && (alertTs < b.lo || alertTs > b.hi) ? ` The alert was raised at ${F.when(new Date(alertTs * 1000))}, outside this view.` : "");
    tableBox.replaceChildren(table(["Starting (UTC)", "Stars", "From coordinated accounts"],
      total.map((v, i) => [v, i]).filter((r) => r[0] > 0).map(([v, i]) => [d3.utcFormat(b.step < 60 ? "%b %-d, %H:%M:%S" : "%b %-d, %H:%M")(new Date((b.lo + i * b.step) * 1000)), F.int(v), F.int(b.locked[i])]), [1, 2]));
  }

  // repo: shared stargazers --------------------------------------------------------------------
  const riskStep = (r) => (r === null ? null : r <= 0.1 ? 1 : r <= 0.5 ? 2 : r <= 0.9 ? 3 : 4);

  function drawGraph(plot, g) {
    const others = g.nodes.filter((n) => !n.center), center = g.nodes.find((n) => n.center);
    const toCenter = new Map(g.edges.filter((e) => e.source === g.repo || e.target === g.repo).map((e) => [e.source === g.repo ? e.target : e.source, e.shared]));
    const width = Math.max(340, plot.clientWidth), wide = width >= 620, labelRoom = wide ? 190 : 0;
    const R = Math.max(90, Math.min(170, (width - 2 * labelRoom) / 2 - 24)), height = 2 * R + 76, cx = width / 2, cy = height / 2;
    const size = d3.scaleSqrt().domain([0, d3.max(g.nodes, (n) => n.stargazers)]).range([5, 17]);
    const pos = new Map([[g.repo, [cx, cy, 0]]]);
    others.forEach((n, i) => { const a = -Math.PI / 2 + (2 * Math.PI * i) / others.length; pos.set(n.id, [cx + R * Math.cos(a), cy + R * Math.sin(a), a]); });
    const svg = svgIn(plot, width, height).attr("class", "graph");
    const maxShared = d3.max(g.edges, (e) => e.shared) || 1;
    // Only the spokes to this repository are drawn: links among the neighbours made the picture
    // unreadable. The number of shared stargazers rides the label and the tooltip instead.
    svg.append("g").selectAll("line").data(g.edges.filter((e) => e.source === g.repo || e.target === g.repo)).join("line")
      .attr("class", "edge to-center")
      .attr("x1", (e) => pos.get(e.source)[0]).attr("y1", (e) => pos.get(e.source)[1])
      .attr("x2", (e) => pos.get(e.target)[0]).attr("y2", (e) => pos.get(e.target)[1])
      .attr("stroke-width", (e) => 1 + (2.5 * e.shared) / maxShared)
      .attr("stroke-opacity", 0.85);
    const short = (id) => { const s = id.split("/")[1] || id; return s.length > 26 ? s.slice(0, 25) + "…" : s; };
    const node = svg.append("g").selectAll("a").data(g.nodes).join("a")
      .attr("href", (n) => "#/" + n.id).attr("class", (n) => "node" + (n.center ? " center" : "") + (n.risk === null ? " unscored" : ""))
      .attr("aria-label", (n) => `${n.id}, ${n.stargazers} stargazers` + (n.center ? "" : `, ${toCenter.get(n.id) || 0} shared`))
      .attr("transform", (n) => `translate(${pos.get(n.id)[0]},${pos.get(n.id)[1]})`);
    node.append("circle").attr("r", (n) => Math.max(14, size(n.stargazers) + 4)).attr("fill", "transparent").attr("stroke", "none");
    node.filter((n) => n.center).append("circle").attr("class", "halo").attr("r", (n) => size(n.stargazers) + 5);
    node.append("circle").attr("r", (n) => size(n.stargazers)).attr("fill", (n) => (n.risk === null ? null : `var(--risk-${riskStep(n.risk)})`));
    if (wide) {
      node.filter((n) => !n.center).append("text").text((n) => `${short(n.id)} (${F.int(toCenter.get(n.id) || 0)})`)
        .attr("x", (n) => (Math.cos(pos.get(n.id)[2]) >= -0.01 ? 1 : -1) * (size(n.stargazers) + 8))
        .attr("y", (n) => 4 + 10 * Math.sin(pos.get(n.id)[2]))
        .attr("text-anchor", (n) => (Math.cos(pos.get(n.id)[2]) >= -0.01 ? "start" : "end"));
    }
    const show = (n, at) => tip.show(at, n.id,
      n.center ? "the repository on this page" : `${F.int(toCenter.get(n.id) || 0)} of this repository's ${F.int(center.stargazers)} stargazers also starred it`,
      `${F.int(n.stargazers)} stargazers in July 2024` + (n.risk === null ? ", no risk score" : `, risk score ${n.risk.toFixed(2)}`), n.description || null);
    node.on("pointermove", (e, n) => show(n, { x: e.clientX, y: e.clientY })).on("pointerleave", () => tip.hide())
      .on("focus", function (e, n) { show(n, centerOf(this)); }).on("blur", () => tip.hide());
  }

  // repo: the page -----------------------------------------------------------------------------
  function flagRow(on, text, cls, why) { return el("li", { class: cls || (on ? "on" : "off") }, el("span", { class: "mark", "aria-hidden": "true" }, cls === "gone" ? "✕" : cls === "up" ? "✓" : on ? "●" : "○"), el("span", null, text, why ? el("small", null, why) : null)); }

  // Which hourly alert a repository page shows. With the detector's tables loaded, a held-out
  // repository shows the StarSentry detector's alert and any other repository shows the simple
  // rule's. Without them the API sends the rule's alert as online_alert.
  const shownAlert = (s) => (s.detector && s.held_out !== true ? s.flags.rule_alert : s.flags.online_alert);
  const DETECTOR_WHY = "Every hour, StarSentry scores each repository that got stars from 10 or more accounts in the past 24 hours. " +
    "The score comes from a model that learned what bought stars look like from repositories that later disappeared from GitHub. A high enough score raises a flag.";
  const RULE_WHY = "Every hour, the rule takes each repository that got stars from 20 or more accounts in the past 24 hours and asks one question: " +
    "how many of these accounts also starred the same other repositories this week? It flags the repository if the answer is 20 accounts or more, " +
    "and those accounts are at least 30% of everyone who starred it that day.";

  function header(s) {
    const f = s.flags, a = shownAlert(s), st = s.status;
    const byStarSentry = s.detector && s.held_out === true, who = byStarSentry ? "StarSentry" : s.detector ? "A simple hourly rule" : "The hourly rule";
    const untested = s.detector && s.held_out !== true
      ? el("p", { class: "note untested" }, (s.held_out === false ? "StarSentry learned from this repository, so it was not tested on it. " : "This repository is not in StarSentry's test set. ") +
          "StarSentry learns from half of the repositories and is tested only on the other half. The first line below comes from a simple hourly rule instead.")
      : null;
    const found = [a, f.lockstep_rule, f.all_stars_within_24h, f.starscout].filter(Boolean).length;
    const status = !st ? flagRow(false, "We have not checked whether this repository is still on GitHub", null, "Only flagged repositories and a random sample of the others were checked.")
      : st.state === "gone" ? flagRow(true, `Removed from GitHub (checked ${st.checked_on})`, "gone", "Repositories that buy stars are often taken down later, so this supports the warning signs.")
      : flagRow(true, (st.state === "renamed" ? "Still on GitHub under a new name" : st.state === "blocked" ? "Blocked on GitHub for legal reasons" : "Still on GitHub") + ` (checked ${st.checked_on})`, st.state === "blocked" ? "off" : "up", st.state === "blocked" ? null : "It has not been taken down so far.");
    const score = s.risk === null
      ? el("div", { class: "score" }, el("p", { class: "figure none" }, "No risk score"),
          el("p", { class: "note" }, "Only repositories with 50 or more stars in the month get a score. The checks still apply."))
      : el("div", { class: "score" }, el("p", { class: "figure" }, s.risk.toFixed(2)),
          el("div", { class: "meter", role: "img", "aria-label": `Risk score ${s.risk.toFixed(2)} out of 1` }, el("i", { style: `width:${100 * s.risk}%` })),
          el("p", { class: "note" }, "Risk score, from 0 to 1. The closer to 1, the more the stars look bought."));
    return el("div", null,
      el("h1", null, s.repo),
      el("p", { class: "note" }, `${F.int(s.n_stars)} stars in July 2024 from ${count(s.n_stargazers, "account", "accounts")}, between ${F.when(new Date(s.first_star))} and ${F.when(new Date(s.last_star))} UTC.`),
      el("div", { class: "verdict" }, score, el("div", { class: "checks" },
        el("h2", null, `Warning signs: ${found} of 4 found`), untested,
        el("ul", { class: "flags" },
          flagRow(!!a, a ? `${who} flagged it on ${F.when(new Date(a.alert_time))} UTC, ${hours(a.delay_hours)} after the stars began` : `${who} did not flag it`,
            null, byStarSentry ? DETECTOR_WHY : RULE_WHY),
          flagRow(f.lockstep_rule, f.lockstep_rule ? "Many of the accounts that starred it are acting together" : "The accounts that starred it look independent of each other",
            null, "Real people pick repositories on their own. Accounts that keep starring the same repositories at the same time are probably run by one seller."),
          flagRow(f.all_stars_within_24h, f.all_stars_within_24h ? "All of its stars arrived within 24 hours" : `Its stars arrived over ${s.n_star_days} days`,
            null, "Bought stars usually arrive in one batch."),
          flagRow(f.starscout, f.starscout ? "It is on StarScout's public list of fake-star repositories" : "It is not on StarScout's public list of fake-star repositories",
            null, "StarScout is a separate research project that also looks for bought stars.")),
        el("h2", null, "What happened afterwards"),
        el("ul", { class: "flags" }, status))));
  }

  function timelineBlock(s, data, timing) {
    const plot = el("div", { class: "plot", tabindex: "0", role: "img" }), tableBox = el("div"), caption = el("p", { class: "small" });
    state.view = state.view || (s.span_hours <= 72 ? "burst" : "month");
    const buttons = [["burst", "Busiest 24 hours"], ["month", "Whole month"]].map(([v, text]) =>
      el("button", { type: "button", "aria-pressed": String(state.view === v), onclick: (e) => {
        state.view = v;
        e.target.parentNode.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === e.target)));
        drawTimeline(plot, tableBox, caption, data, s, v);
      } }, text));
    const block = el("div", null,
      el("h2", null, "When the stars arrived"),
      el("div", { class: "toolbar" }, el("div", { class: "legend" },
        el("span", null, el("i", { style: "background:var(--accent)" }), "From accounts acting together"),
        el("span", null, el("i", { style: "background:var(--plain)" }), "From other accounts"),
        shownAlert(s) ? el("span", null, el("i", { class: "line" }), "Alert raised") : null),
        el("div", { class: "segmented", role: "group", "aria-label": "Time range" }, buttons)),
      plot, caption, el("details", { class: "table-view" }, el("summary", null, "Show as table"), tableBox));
    if (timing.length) block.append(el("div", { class: "findings" }, timing));
    const versus = compareBlock(s, data);
    block.append(versus);
    // Append once the comparison has rendered, returned empty or failed.
    versus.ready.then(() => block.append(activityBlock(s)));
    block.redraw = () => { drawTimeline(plot, tableBox, caption, data, s, state.view); versus.redraw(); };
    return block;
  }

  // The same month for a normal repository with a similar description: two bars per day, each
  // the share of that repository's July stars. The API answers other=null for a normal repository.
  function compareBlock(s, data) {
    const box = el("div", { class: "compare" }), plot = el("div", { class: "plot", role: "img" });
    let got = null;
    box.redraw = () => { if (got) drawCompare(plot, data.ts, got.ts, s.repo, got.other); };
    box.ready = api(repoPath(s.repo) + "/compare").then((g) => {
      if (state.repo !== s.repo || !g.other || !g.ts.length || !data.ts.length) return;
      got = g;
      const peak = (ts) => { const days = new Map(); ts.forEach((t) => days.set(Math.floor(t / 86400), (days.get(Math.floor(t / 86400)) || 0) + 1)); return Math.max(...days.values()) / ts.length; };
      const why = g.basis === "description" ? "a normal repository with a similar description" : "a normal repository with a similar number of stars";
      box.append(
        el("h3", null, "Compared with a normal repository"),
        el("p", { class: "note" }, "For comparison: ", el("a", { href: "#/" + g.other }, g.other), `, ${why} (${count(g.n_stars, "star", "stars")} in July). ` +
          "Each bar is the share of a repository's July stars that arrived on that day, so the two can be compared whatever their size."),
        el("div", { class: "legend" },
          el("span", null, el("i", { style: "background:var(--accent)" }), "This repository"),
          el("span", null, el("i", { style: "background:var(--normal)" }), g.other + " (normal)")),
        plot,
        el("p", { class: "small" }, `Busiest day: ${pct(peak(data.ts))} of this repository's stars, ${pct(peak(g.ts))} of ${g.other}'s.`));
      box.redraw();
    }).catch(() => {});
    return box;
  }

  function drawCompare(plot, mine, theirs, name, otherName) {
    const first = new Date(Math.min(mine[0], theirs[0]) * 1000);
    const start = Date.UTC(first.getUTCFullYear(), first.getUTCMonth(), 1) / 1000;
    const n = new Date(Date.UTC(first.getUTCFullYear(), first.getUTCMonth() + 1, 0)).getUTCDate();
    const share = (ts) => { const out = new Array(n).fill(0); ts.forEach((t) => { const i = Math.floor((t - start) / 86400); if (i >= 0 && i < n) out[i] += 1 / ts.length; }); return out; };
    const a = share(mine), b = share(theirs);
    const width = Math.max(320, plot.clientWidth), height = 210, m = { top: 12, right: 10, bottom: 26, left: 40 };
    const slot = (width - m.left - m.right) / n, bar = Math.max(1.5, Math.min(11, (slot - 3) / 2));
    const y = d3.scaleLinear().domain([0, Math.max(0.05, d3.max(a.concat(b)))]).nice(4).range([height - m.bottom, m.top]);
    const svg = svgIn(plot, width, height), ticks = y.ticks(4);
    svg.append("g").attr("class", "grid").selectAll("line").data(ticks.filter((t) => t > 0)).join("line")
      .attr("x1", m.left).attr("x2", width - m.right).attr("y1", y).attr("y2", y);
    svg.append("g").attr("class", "axis domain-off").attr("transform", `translate(${m.left},0)`)
      .call(d3.axisLeft(y).tickValues(ticks).tickFormat(d3.format(".0%")).tickSize(0).tickPadding(6));
    const day = (i) => d3.utcFormat("%b %-d")(new Date((start + i * 86400) * 1000));
    const marks = d3.range(0, n, 7);
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${height - m.bottom})`)
      .call(d3.axisBottom(d3.scaleLinear().domain([0, n]).range([m.left, width - m.right])).tickValues(marks.map((i) => i + 0.5)).tickFormat((v) => day(Math.floor(v))).tickSizeOuter(0));
    const draw = (values, offset, fill, who) => svg.append("g").selectAll("rect").data(values).join("rect")
      .attr("x", (v, i) => m.left + i * slot + slot / 2 + offset).attr("width", bar)
      .attr("y", (v) => (v ? Math.min(y(v), y(0) - 1.5) : y(0))).attr("height", (v) => (v ? Math.max(1.5, y(0) - y(v)) : 0))
      .attr("rx", Math.min(2, bar / 2)).attr("fill", fill)
      .append("title").text((v, i) => `${day(i)}: ${pct(v)} of ${who}'s July stars`);
    draw(a, -bar - 0.5, "var(--accent)", name);
    draw(b, 0.5, "var(--normal)", otherName);
    plot.setAttribute("aria-label", `Share of July stars per day, ${name} next to ${otherName}`);
  }

  // Timing and account characteristics: one card per finding. Each card is a big number, a plain sentence that
  // finishes it, and the same number for a normal repository. HIDDEN_MEASURES are not shown.
  const MEASURE_TEXT = {
    p_max_1d: "of its stars arrived on a single day",
    p_lockstep: "of its stars came from accounts that are acting together",
    p_age_lt_30d: "of the accounts were less than 30 days old when they starred it",
    p_star_only: "of the accounts did nothing on GitHub in July except give stars",
  };
  const HIDDEN_MEASURES = new Set(["p_star_only"]);

  function findingCard(figure, text, normal, unusual) {
    return el("div", { class: "finding" + (unusual ? " unusual" : "") },
      el("b", null, figure), el("span", { class: "what" }, text),
      normal ? el("span", { class: "normal" }, normal) : null,
      unusual ? el("span", { class: "tag" }, "Far above normal") : null);
  }

  function findingCards(s) {
    const f = s.facts, timing = [], accounts = [];
    for (const mm of s.measures) {
      if (HIDDEN_MEASURES.has(mm.key) || mm.value === null) continue;
      const group = mm.key === "p_max_1d" ? timing : accounts;
      group.push(findingCard(pct(mm.value), MEASURE_TEXT[mm.key] || mm.label,
        mm.typical === null ? null : `Normal repository: ${pct(mm.typical)}`,
        mm.typical !== null && mm.value - mm.typical >= 0.25));
    }
    if (f.median_gap_seconds !== null) timing.push(findingCard(f.median_gap_seconds < 1 ? "Under 1 second" : gap(f.median_gap_seconds), "between one star and the next, typically"));
    if (f.median_account_age_days !== null) accounts.push(findingCard(age(f.median_account_age_days), "is the typical age of an account when it starred this repository"));
    return { timing, accounts };
  }

  function measuresBlock(accounts) {
    return el("div", null,
      el("h2", null, "Who gave the stars"),
      el("p", { class: "note" }, accounts.length
        ? "What the accounts that starred this repository look like. Where a normal repository's figure is known, the card shows it (risk score 0.1 or lower)."
        : "No account measurements for this repository."),
      accounts.length ? el("div", { class: "findings" }, accounts) : null);
  }

  // Forks and issue or pull-request events next to what a normal repository with the same number
  // of stars usually gets (per-star medians of low-risk repositories, scaled to this one).
  function activityBlock(s) {
    const f = s.facts, expect = (perStar) => (perStar ? Math.round(perStar * s.n_stars) : 0);
    const rows = [["Forks", f.forks, expect(f.normal_forks_per_star)],
      ["Issues and pull requests", f.issues_and_prs, expect(f.normal_issues_and_prs_per_star)]].filter((r) => r[2] >= 1);
    if (!rows.length) {
      return el("p", { class: "note facts" }, `Besides stars, the repository got ${count(f.forks, "fork", "forks")} and ` +
        `${count(f.issues_and_prs, "issue or pull-request event", "issue or pull-request events")}.`);
    }
    const top = Math.max(...rows.map((r) => Math.max(r[1], r[2])));
    const bar = (v, cls) => el("span", { class: "track" }, el("i", { class: cls, style: `width:${100 * v / top}%` }));
    return el("div", { class: "versus-block" },
      el("h3", null, "What came with the stars"),
      el("p", { class: "note" }, `Real fans also fork a project and open issues or pull requests. This repository next to a normal one with ${count(s.n_stars, "star", "stars")}:`),
      el("div", { class: "versus", role: "img", "aria-label": rows.map((r) => `${r[0]}: this repository ${r[1]}, a normal repository about ${r[2]}`).join(". ") },
        rows.flatMap((r) => [
          el("span", { class: "group" }, r[0]),
          el("span", { class: "who" }, "This repository"), bar(r[1], "this"), el("b", null, F.int(r[1])),
          el("span", { class: "who" }, "Normal repository"), bar(r[2], "normal"), el("span", { class: "n" }, "about " + F.int(r[2]))])));
  }

  // A ranked list instead of a node-link picture: one row per repository, with how many of this
  // repository's accounts also starred it. drawGraph above is kept but no longer called.
  function graphBlock(s, g) {
    const title = "Where else these accounts gave stars";
    const shared = new Map(g.edges.filter((e) => e.source === g.repo || e.target === g.repo).map((e) => [e.source === g.repo ? e.target : e.source, e.shared]));
    const others = g.nodes.filter((n) => !n.center).sort((x, y) => (shared.get(y.id) || 0) - (shared.get(x.id) || 0));
    if (!others.length) {
      return el("div", null, el("h2", null, title),
        el("p", { class: "note" }, "No other repository has 10 or more accounts in common with it."));
    }
    const total = s.n_stargazers, high = others.filter((n) => n.risk !== null && n.risk > 0.9).length;
    return el("div", null,
      el("h2", null, title),
      el("p", { class: "note" }, `${count(total, "account", "accounts")} starred this repository. Many of the same accounts also starred the ${others.length === 1 ? "repository" : others.length + " repositories"} below. ` +
        "When two repositories get their stars from nearly the same accounts, one group of accounts was probably used for both. " +
        (high ? `${high} of the ${others.length} ${high === 1 ? "has" : "have"} a risk score above 0.9.` : "")),
      el("div", { class: "overlap", role: "table" },
        el("div", { class: "head", role: "row" }, el("span", { role: "columnheader" }, "Repository"), el("span", { role: "columnheader" }, `Of this repository's ${count(total, "account", "accounts")}, how many also starred it`), el("span", { role: "columnheader" }, "Risk score")),
        others.map((n) => {
          const k = shared.get(n.id) || 0, share = total ? Math.min(1, k / total) : 0;
          return el("a", { class: "row", role: "row", href: "#/" + n.id, title: n.description || null },
            el("span", { class: "repo", role: "cell" }, n.id),
            el("span", { class: "common", role: "cell" },
              el("span", { class: "meter", "aria-hidden": "true" }, el("i", { style: `width:${100 * share}%` })),
              el("span", { class: "n" }, el("b", null, pct(share)), ` ${count(k, "account", "accounts")}`)),
            el("span", { class: "risk", role: "cell" }, n.risk === null ? "none"
              : [el("i", { class: "dot", style: `background:var(--risk-${riskStep(n.risk)})` }), n.risk.toFixed(2)]));
        })),
      el("p", { class: "small" }, "Click a row to open that repository."));
  }

  function evidenceBlocks(s, ev) {
    const items = el("ol", { class: "items" }, ev.items.map((it) => el("li", { id: "item-" + it.id }, el("span", { class: "id" }, it.id), el("span", null, it.text))));
    // Pointing at (or tabbing to) a sentence lights up the items it cites and scrolls the item
    // list, not the page, to the first of them.
    const light = (ids) => {
      items.querySelectorAll(".lit").forEach((x) => x.classList.remove("lit"));
      const hit = (ids || []).map((id) => $("#item-" + CSS.escape(id), items)).filter(Boolean);
      hit.forEach((li) => li.classList.add("lit"));
      if (hit.length && items.scrollHeight > items.clientHeight) items.scrollTo({ top: Math.max(0, hit[0].offsetTop - 8), behavior: "smooth" });
    };
    const cited = (tag, cls, ids, ...content) => el(tag, { class: cls, tabindex: "0", onmouseenter: () => light(ids), onmouseleave: () => light(),
      onfocus: () => light(ids), onblur: () => light() }, ...content, el("sup", { class: "refs" }, ids.join(", ")));
    // Each point of a card is a few sentences. The short view keeps the opening of the first
    // three points, with times shortened; the button shows everything as written. Nothing is reworded, so the checked text stays as written.
    const SHORT = 3;   // points in the short view
    const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    // Times without the date when a sentence stays within one day; otherwise "Jul 18 15:17" (the data are all 2024).
    const plainTimes = (t) => {
      const days = new Set((t.match(/\d{4}-\d{2}-\d{2}/g) || []));
      const day = (m, d) => `${MONTHS[+m - 1]} ${+d}`;
      return t.replace(/(\d{4})-(\d{2})-(\d{2}) (\d{2}:\d{2})/g, (_, y, m, d, hm) => (days.size === 1 ? hm : `${day(m, d)} ${hm}`))
        .replace(/(\d{4})-(\d{2})-(\d{2})/g, (_, y, m, d) => day(m, d));
    };
    const firstSentences = (t) => t.match(/.*?[.!?](?=\s+[A-Z0-9"'(\[]|$)/gs) || [t];
    // The first sentence of a point, plus the next one when the first is a bare claim that needs its reason.
    const lead = (t) => { const s = firstSentences(t).map((x) => x.trim()); return plainTimes(s[0].length < 60 && s.length > 1 ? s[0] + " " + s[1] : s[0]); };
    const summary = (points) => {
      const para = el("p", { class: "summary" });
      const draw = (full) => para.replaceChildren(...(full ? points : points.slice(0, SHORT)).flatMap((x) => [cited("span", "sent", x.evidence, full ? x.text : lead(x.text)), " "]));
      draw(false);
      if (points.length <= SHORT && !points.some((x) => lead(x.text) !== x.text)) return para;
      const more = el("button", { type: "button", class: "more", "aria-expanded": "false", onclick: () => {
        const full = more.getAttribute("aria-expanded") !== "true";
        draw(full); more.setAttribute("aria-expanded", String(full)); more.textContent = full ? "Show less" : "Show the details";
      } }, "Show the details");
      return el("div", null, para, more);
    };
    const card = el("div", { class: "card" }, el("h2", null, "What the evidence says"));
    const fill = (e) => {
      card.replaceChildren(el("h2", null, "What the evidence says"));
      if (e.card) {
        const c = e.card;
        card.append(
          el("p", { class: "note" }, "Point at a sentence to see the evidence behind it."),
          el("dl", { class: "reading" },
            el("dt", null, "What the repository offers"), cited("dd", "sent", c.category_evidence, el("b", null, sentence(CATEGORY[c.category] || c.category)))),
          el("p", { class: "step" }, "The clues"),
          summary(c.sentences),
          el("p", { class: "step" }, "What they add up to"),
          el("p", { class: "conclusion" }, CONCLUSION[c.stars] || sentence(STARS[c.stars] || c.stars) + "."),
          e.check && e.check.valid
            ? el("p", { class: "check ok" }, `All ${e.check.numbers} numbers match the evidence. Written by ${e.model || "a language model"}${e.written_at ? " on " + e.written_at.slice(0, 10) : ""}.`)
            : el("p", { class: "check bad" }, "This summary failed the check: " + ((e.check && e.check.problems) || []).join("; ") + "."));
      } else if (s.cards_on_demand) {
        const button = el("button", { type: "button", class: "action", onclick: async () => {
          button.disabled = true; button.textContent = "Writing, about 10 seconds";
          try { const made = await api(repoPath(s.repo) + "/card", { method: "POST" }); made.card ? fill(made) : (button.textContent = "No summary came back: " + (made.error || "unknown error")); }
          catch (err) { button.disabled = false; button.textContent = "Write the summary"; card.append(el("p", { class: "note" }, "The summary could not be written: " + err.message)); }
        } }, "Write the summary");
        card.append(el("p", { class: "note" }, "No written summary for this repository yet. An AI model can write one now, using only the items below."), button);
      } else {
        card.append(el("p", { class: "note" }, "No written summary for this repository yet. The items below are the facts a summary would be built from."));
      }
    };
    fill(ev);
    return el("div", { class: "evidence" }, card, el("div", null, el("h2", null, "Evidence items"),
      el("p", { class: "note" }, "These are all the facts a summary is allowed to use. The small codes after each sentence of the summary name the facts it relies on. The first letter of a code tells you what kind of fact it is:"),
      el("div", { class: "legend kinds" }, [["R", "the repository's name"], ["S", "measurements of its stars"], ["N", "other repositories starred by the same accounts"],
        ["T", "the repository's own texts"], ["D", "repositories with similar descriptions"]].map(([k, t]) => el("span", null, el("b", null, k), t))),
      items));
  }

  async function renderRepo(repo) {
    const main = $("#main");
    main.style.opacity = 0.5;                       // hold the previous frame while loading
    let s;
    try { s = await api(repoPath(repo)); }
    catch (err) {
      main.style.opacity = 1;
      main.replaceChildren(el("div", null, el("p", { class: "error" }, sentence(err.message) + "."),
        el("p", { class: "note" }, "Check the spelling, or pick a repository from the alert log.")));
      return;
    }
    if (state.repo !== repo) return;                // the reader moved on
    state.view = null;
    const waiting = (title, text) => el("div", null, el("h2", null, title), el("p", { class: "note" }, text));
    const slots = [waiting("When the stars arrived", "Loading the stars."),
                   waiting("Where else these accounts gave stars", "Looking for accounts in common."),
                   waiting("What the evidence says", "Collecting the evidence.")];
    const { timing, accounts } = findingCards(s);
    main.replaceChildren(header(s), slots[0], measuresBlock(accounts), slots[1], slots[2]);
    main.style.opacity = 1;
    document.title = repo + " – StarSentry";
    window.scrollTo({ top: $(".columns").offsetTop - 8 });
    const redraws = [];
    state.redraw = () => redraws.forEach((f) => f());
    const fill = (slot, path, build) => api(repoPath(repo) + path).then((got) => {
      if (state.repo !== repo) return;
      const blocks = [].concat(build(got));
      slot.replaceWith(...blocks);
      blocks.forEach((b) => { if (b.redraw) { b.redraw(); redraws.push(b.redraw); } });
    }).catch((err) => { slot.lastChild.textContent = "This part could not be loaded: " + err.message + "."; });
    fill(slots[0], "/timeline", (data) => timelineBlock(s, data, timing));
    fill(slots[1], "/graph", (g) => graphBlock(s, g));
    fill(slots[2], "/evidence", (ev) => evidenceBlocks(s, ev));
  }

  // search -------------------------------------------------------------------------------------
  function search() {
    const input = $("#q"), list = $("#results"), box = $(".search");
    let found = [], active = -1, timer = null;
    const close = () => { list.hidden = true; box.setAttribute("aria-expanded", "false"); active = -1; };
    const go = (repo) => { close(); input.value = ""; input.blur(); location.hash = "#/" + repo; };
    const paint = () => {
      list.replaceChildren(...(found.length ? found.map((r, i) => el("li", { role: "option", id: "opt-" + i, "aria-selected": String(i === active), onmousedown: (e) => { e.preventDefault(); go(r.repo); } },
        el("span", { class: "name" }, r.repo),
        el("span", { class: "meta" }, `${F.int(r.n_stars)} stars` + (r.risk === null ? "" : `, risk ${r.risk.toFixed(2)}`))))
        : [el("li", { class: "note" }, "No match among repositories with 20 or more stars in July 2024.")]));
      list.hidden = false; box.setAttribute("aria-expanded", "true");
      input.setAttribute("aria-activedescendant", active >= 0 ? "opt-" + active : "");
    };
    input.addEventListener("input", () => {
      clearTimeout(timer);
      const q = input.value.trim();
      if (q.length < 2) return close();
      timer = setTimeout(async () => { found = await api("/search?limit=12&q=" + encodeURIComponent(q)); active = -1; if (input.value.trim() === q) paint(); }, 140);
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") { if (!found.length) return; active = (active + (e.key === "ArrowDown" ? 1 : -1) + found.length) % found.length; paint(); e.preventDefault(); }
      else if (e.key === "Enter") { const pick = found[Math.max(0, active)]; if (pick && !list.hidden) go(pick.repo); else if (input.value.includes("/")) go(input.value.trim()); }
      else if (e.key === "Escape") close();
    });
    input.addEventListener("blur", close);
  }

  // start --------------------------------------------------------------------------------------
  function route() {
    const repo = decodeURIComponent(location.hash.replace(/^#\/?/, ""));
    state.repo = repo.includes("/") ? repo : null;
    state.redraw = null;
    if (state.repo) renderRepo(state.repo);
    else { document.title = "StarSentry"; renderLanding(); $("#main").style.opacity = 1; }
  }

  window.startStarSentry = async function () {
    F = { int: d3.format(","), when: d3.utcFormat("%b %-d, %H:%M") };
    tip.node = $("#tooltip");
    try { state.overview = await api("/overview"); }
    catch (err) { $("#month-title").textContent = "The API did not answer: " + err.message; return; }
    lede(); drawMonth(); search(); chooseHour(null); route();
    const normal = state.overview.example_normal;
    if (normal) $(".search").append(el("p", { class: "example" }, "New here? Open a normal repository first, to compare: ", el("a", { href: "#/" + normal }, normal)));
    window.addEventListener("hashchange", route);
    let t = null;
    window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(() => { drawMonth(); if (state.redraw) state.redraw(); }, 150); });
  };
})();
