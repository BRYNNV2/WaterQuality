(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const prefersReducedMotion = () =>
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function svgEl(tag, attrs = {}, textContent = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== undefined && v !== null) {
        el.setAttribute(k, String(v));
      }
    }
    if (textContent !== null) {
      el.textContent = String(textContent);
    }
    return el;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function createShell(container, legendItems = [], onLegendToggle = null) {
    container.innerHTML = "";
    const wrap = document.createElement("div");
    wrap.className = "hydro-chart-wrap";

    let legendEl = null;
    if (legendItems.length > 0) {
      legendEl = document.createElement("div");
      legendEl.className = "hydro-chart-legend";
      legendItems.forEach((item, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `hydro-legend-btn${item.hidden ? " is-hidden" : ""}`;
        btn.dataset.idx = String(idx);
        btn.innerHTML = `<span class="hydro-legend-swatch${item.dashed ? " dashed" : ""}" style="--swatch-color:${item.color}"></span><span>${escapeHtml(item.label)}</span>`;
        if (onLegendToggle && !item.locked) {
          btn.addEventListener("click", () => onLegendToggle(idx));
        } else if (item.locked) {
          btn.classList.add("is-locked");
        }
        legendEl.appendChild(btn);
      });
      wrap.appendChild(legendEl);
    }

    const svgHolder = document.createElement("div");
    svgHolder.className = "hydro-chart-svg-holder";
    wrap.appendChild(svgHolder);

    const tooltip = document.createElement("div");
    tooltip.className = "hydro-chart-tooltip hidden";
    wrap.appendChild(tooltip);

    container.appendChild(wrap);
    return { wrap, svgHolder, tooltip };
  }

  function positionTooltip(wrap, tooltip, clientX, clientY, html) {
    tooltip.innerHTML = html;
    tooltip.classList.remove("hidden");
    const wrapRect = wrap.getBoundingClientRect();
    const tipRect = tooltip.getBoundingClientRect();

    let left = clientX - wrapRect.left + 12;
    let top = clientY - wrapRect.top - tipRect.height - 10;

    if (left + tipRect.width > wrapRect.width - 8) {
      left = clientX - wrapRect.left - tipRect.width - 12;
    }
    if (left < 6) left = 6;
    if (top < 6) {
      top = clientY - wrapRect.top + 14;
    }
    tooltip.style.left = `${Math.round(left)}px`;
    tooltip.style.top = `${Math.round(top)}px`;
  }

  function hideTooltip(tooltip) {
    tooltip.classList.add("hidden");
  }

  function niceBounds(minVal, maxVal, forceZero = false) {
    let lo = forceZero ? Math.min(0, minVal) : minVal;
    let hi = maxVal;
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { min: 0, max: 1 };
    if (lo === hi) {
      lo = lo === 0 ? 0 : lo * 0.9;
      hi = hi === 0 ? 1 : hi * 1.1;
    }
    const span = hi - lo;
    const pad = span * 0.08;
    if (!forceZero) lo = lo - pad;
    hi = hi + pad;
    return { min: lo, max: hi };
  }

  function animateStrokeDraw(pathEl, durationMs = 950, delayMs = 0) {
    if (prefersReducedMotion()) return;
    try {
      const length = pathEl.getTotalLength();
      if (!length || !Number.isFinite(length)) return;
      pathEl.style.strokeDasharray = `${length}`;
      pathEl.style.strokeDashoffset = `${length}`;
      pathEl.style.transition = "none";
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          pathEl.style.transition = `stroke-dashoffset ${durationMs}ms cubic-bezier(0.22, 1, 0.36, 1) ${delayMs}ms`;
          pathEl.style.strokeDashoffset = "0";
        });
      });
    } catch (_) {
      // Ignore if SVG not attached
    }
  }

  function buildSmoothPath(points) {
    if (!points.length) return "";
    if (points.length === 1) return `M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`;
    let d = `M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`;
    for (let i = 0; i < points.length - 1; i++) {
      const p0 = points[Math.max(0, i - 1)];
      const p1 = points[i];
      const p2 = points[i + 1];
      const p3 = points[Math.min(points.length - 1, i + 2)];
      const cp1x = p1.x + (p2.x - p0.x) / 6;
      const cp1y = p1.y + (p2.y - p0.y) / 6;
      const cp2x = p2.x - (p3.x - p1.x) / 6;
      const cp2y = p2.y - (p3.y - p1.y) / 6;
      d += ` C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`;
    }
    return d;
  }

  function buildLinearPath(points) {
    return points
      .map((p, idx) => `${idx === 0 ? "M" : "L"} ${p.x.toFixed(2)} ${p.y.toFixed(2)}`)
      .join(" ");
  }

  // =========================================================================
  // 1. LINE CHART (Kategori/Epoch atau Linear X-Y seperti ROC)
  // =========================================================================
  function renderLineChart(container, config) {
    if (!container) return;
    const hiddenSet = new Set();

    const draw = () => {
      const legendItems = config.series.map((s, idx) => ({
        label: s.label,
        color: s.color,
        dashed: Boolean(s.dashed),
        hidden: hiddenSet.has(idx),
        locked: Boolean(s.locked),
      }));

      const { wrap, svgHolder, tooltip } = createShell(container, legendItems, (idx) => {
        if (hiddenSet.has(idx)) hiddenSet.delete(idx);
        else hiddenSet.add(idx);
        draw();
      });

      const W = Math.max(480, container.clientWidth || 620);
      const H = config.height || 265;
      const pad = { top: 14, right: 20, bottom: config.xTitle ? 42 : 30, left: config.yTitle ? 56 : 48 };
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;

      const isXY = config.xMode === "linear";
      const visibleSeries = config.series.filter((_, idx) => !hiddenSet.has(idx));

      let xMin = 0;
      let xMax = 1;
      if (!isXY) {
        xMin = 0;
        xMax = Math.max(1, (config.labels ? config.labels.length : 2) - 1);
      } else if (config.xDomain) {
        xMin = config.xDomain[0];
        xMax = config.xDomain[1];
      }

      let allY = [];
      (visibleSeries.length ? visibleSeries : config.series).forEach((s) => {
        s.data.forEach((pt) => {
          const val = isXY ? pt.y : pt;
          if (Number.isFinite(val)) allY.push(val);
        });
      });

      let yMin, yMax;
      if (config.yDomain) {
        [yMin, yMax] = config.yDomain;
      } else {
        const bounds = niceBounds(Math.min(...allY), Math.max(...allY), Boolean(config.beginAtZero));
        yMin = bounds.min;
        yMax = bounds.max;
      }

      const xScale = (xVal) => pad.left + ((xVal - xMin) / (xMax - xMin || 1)) * plotW;
      const yScale = (yVal) => pad.top + plotH - ((yVal - yMin) / (yMax - yMin || 1)) * plotH;

      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "hydro-svg-chart" });

      // Horizontal grid & Y ticks
      const yTicksCount = 5;
      for (let i = 0; i <= yTicksCount; i++) {
        const val = yMin + ((yMax - yMin) * i) / yTicksCount;
        const y = yScale(val);
        svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: "#E4E8E5", "stroke-width": 1 }));
        svg.appendChild(
          svgEl(
            "text",
            { x: pad.left - 8, y: y + 4, "text-anchor": "end", class: "hydro-axis-text" },
            config.yFormat ? config.yFormat(val) : val.toFixed(2)
          )
        );
      }

      // X ticks
      const xTicksCount = isXY ? 5 : Math.min(8, (config.labels?.length || 2) - 1);
      for (let i = 0; i <= xTicksCount; i++) {
        if (isXY) {
          const val = xMin + ((xMax - xMin) * i) / xTicksCount;
          const x = xScale(val);
          svg.appendChild(svgEl("line", { x1: x, y1: pad.top, x2: x, y2: pad.top + plotH, stroke: "#F1F4F2", "stroke-width": 1 }));
          svg.appendChild(svgEl("text", { x, y: pad.top + plotH + 17, "text-anchor": "middle", class: "hydro-axis-text" }, val.toFixed(1)));
        } else if (config.labels && config.labels.length > 0) {
          const idx = Math.round(((config.labels.length - 1) * i) / Math.max(1, xTicksCount));
          const x = xScale(idx);
          svg.appendChild(svgEl("text", { x, y: pad.top + plotH + 17, "text-anchor": "middle", class: "hydro-axis-text" }, config.labels[idx]));
        }
      }

      if (config.xTitle) {
        svg.appendChild(svgEl("text", { x: pad.left + plotW / 2, y: H - 6, "text-anchor": "middle", class: "hydro-axis-title" }, config.xTitle));
      }
      if (config.yTitle) {
        svg.appendChild(
          svgEl(
            "text",
            {
              x: 14,
              y: pad.top + plotH / 2,
              "text-anchor": "middle",
              transform: `rotate(-90 14 ${pad.top + plotH / 2})`,
              class: "hydro-axis-title",
            },
            config.yTitle
          )
        );
      }

      // Axis baseline
      svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top + plotH, x2: W - pad.right, y2: pad.top + plotH, stroke: "#CDD5D0", "stroke-width": 1.2 }));

      // Render series
      config.series.forEach((s, idx) => {
        if (hiddenSet.has(idx)) return;
        const pts = s.data.map((d, i) => ({
          x: xScale(isXY ? d.x : i),
          y: yScale(isXY ? d.y : d),
        }));
        if (!pts.length) return;

        const linePathD = config.smooth ? buildSmoothPath(pts) : buildLinearPath(pts);

        if (s.fill) {
          const areaD = `${linePathD} L ${pts[pts.length - 1].x.toFixed(2)} ${(pad.top + plotH).toFixed(2)} L ${pts[0].x.toFixed(2)} ${(pad.top + plotH).toFixed(2)} Z`;
          const areaEl = svgEl("path", { d: areaD, fill: s.fill, class: "hydro-area-fade" });
          svg.appendChild(areaEl);
        }

        const pathEl = svgEl("path", {
          d: linePathD,
          fill: "none",
          stroke: s.color,
          "stroke-width": s.width || 2.2,
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
        });
        if (s.dashed) {
          pathEl.setAttribute("stroke-dasharray", "6 4");
        } else {
          animateStrokeDraw(pathEl, 950, idx * 80);
        }
        svg.appendChild(pathEl);
      });

      // Crosshair & Hover Overlay
      const crosshair = svgEl("line", {
        x1: pad.left,
        y1: pad.top,
        x2: pad.left,
        y2: pad.top + plotH,
        stroke: "#7C878D",
        "stroke-width": 1,
        "stroke-dasharray": "3 3",
        class: "hidden",
      });
      svg.appendChild(crosshair);

      const dotGroup = svgEl("g");
      svg.appendChild(dotGroup);

      const hitRect = svgEl("rect", {
        x: pad.left,
        y: pad.top,
        width: plotW,
        height: plotH,
        fill: "transparent",
        style: "cursor:crosshair",
      });

      hitRect.addEventListener("mousemove", (ev) => {
        const rect = svg.getBoundingClientRect();
        const relX = ((ev.clientX - rect.left) / rect.width) * W;
        const clampedX = Math.max(pad.left, Math.min(W - pad.right, relX));
        const xVal = xMin + ((clampedX - pad.left) / (plotW || 1)) * (xMax - xMin);

        dotGroup.innerHTML = "";
        let headerText = "";
        const rows = [];

        if (!isXY) {
          const idx = Math.max(0, Math.min((config.labels?.length || 1) - 1, Math.round(xVal)));
          const cx = xScale(idx);
          crosshair.setAttribute("x1", String(cx));
          crosshair.setAttribute("x2", String(cx));
          crosshair.classList.remove("hidden");
          headerText = config.labels?.[idx] || `Index ${idx}`;

          config.series.forEach((s, sIdx) => {
            if (hiddenSet.has(sIdx)) return;
            const yVal = s.data[idx];
            if (!Number.isFinite(yVal)) return;
            dotGroup.appendChild(svgEl("circle", { cx, cy: yScale(yVal), r: 4, fill: s.color, stroke: "#FFFFFF", "stroke-width": 1.5 }));
            rows.push(`<div class="tip-row"><span class="tip-dot" style="background:${s.color}"></span><span>${escapeHtml(s.label)}</span><strong>${config.yFormat ? config.yFormat(yVal) : yVal.toFixed(4)}</strong></div>`);
          });
        } else {
          crosshair.setAttribute("x1", String(clampedX));
          crosshair.setAttribute("x2", String(clampedX));
          crosshair.classList.remove("hidden");
          headerText = `FPR = ${xVal.toFixed(3)}`;

          config.series.forEach((s, sIdx) => {
            if (hiddenSet.has(sIdx) || !s.data.length) return;
            let bestPt = s.data[0];
            let bestDist = Math.abs(bestPt.x - xVal);
            for (const pt of s.data) {
              const dist = Math.abs(pt.x - xVal);
              if (dist < bestDist) {
                bestDist = dist;
                bestPt = pt;
              }
            }
            dotGroup.appendChild(svgEl("circle", { cx: xScale(bestPt.x), cy: yScale(bestPt.y), r: 4, fill: s.color, stroke: "#FFFFFF", "stroke-width": 1.5 }));
            rows.push(`<div class="tip-row"><span class="tip-dot" style="background:${s.color}"></span><span>${escapeHtml(s.label)}</span><strong>TPR ${bestPt.y.toFixed(3)}</strong></div>`);
          });
        }

        if (rows.length) {
          positionTooltip(wrap, tooltip, ev.clientX, ev.clientY, `<div class="tip-title">${escapeHtml(headerText)}</div>${rows.join("")}`);
        }
      });

      hitRect.addEventListener("mouseleave", () => {
        crosshair.classList.add("hidden");
        dotGroup.innerHTML = "";
        hideTooltip(tooltip);
      });

      svg.appendChild(hitRect);
      svgHolder.appendChild(svg);
    };

    draw();
  }

  // =========================================================================
  // 2. DONUT CHART (Animated SVG Arcs)
  // =========================================================================
  function renderDonutChart(container, config) {
    if (!container) return;
    const total = config.items.reduce((s, it) => s + Number(it.value || 0), 0);
    const legendItems = config.items.map((it) => ({ label: it.label, color: it.color, locked: true }));
    const { wrap, svgHolder, tooltip } = createShell(container, legendItems);

    const size = 210;
    const cx = size / 2;
    const cy = size / 2;
    const radius = 74;
    const strokeWidth = 26;
    const circumference = 2 * Math.PI * radius;

    const svg = svgEl("svg", { viewBox: `0 0 ${size} ${size}`, class: "hydro-svg-donut" });

    svg.appendChild(
      svgEl("circle", {
        cx,
        cy,
        r: radius,
        fill: "none",
        stroke: "#F1F4F2",
        "stroke-width": strokeWidth,
      })
    );

    let cumulative = 0;
    config.items.forEach((item, idx) => {
      const val = Number(item.value || 0);
      if (val <= 0 || total <= 0) return;
      const frac = val / total;
      const arcLen = frac * circumference;
      const gap = config.items.filter((x) => x.value > 0).length > 1 ? 2.5 : 0;
      const visibleLen = Math.max(0, arcLen - gap);
      const startAngle = -90 + cumulative * 360;

      const circle = svgEl("circle", {
        cx,
        cy,
        r: radius,
        fill: "none",
        stroke: item.color,
        "stroke-width": strokeWidth,
        "stroke-dasharray": `${visibleLen} ${circumference}`,
        "stroke-dashoffset": prefersReducedMotion() ? "0" : `${visibleLen}`,
        transform: `rotate(${startAngle} ${cx} ${cy})`,
        style: "cursor:pointer; transition: stroke-width 0.18s ease, stroke-dashoffset 0.85s cubic-bezier(0.22, 1, 0.36, 1)",
      });

      if (!prefersReducedMotion()) {
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            circle.style.transitionDelay = `${idx * 90}ms`;
            circle.setAttribute("stroke-dashoffset", "0");
            circle.style.strokeDashoffset = "0";
          });
        });
      }

      circle.addEventListener("mouseenter", () => circle.setAttribute("stroke-width", String(strokeWidth + 4)));
      circle.addEventListener("mousemove", (ev) => {
        const pct = ((val / total) * 100).toFixed(2);
        positionTooltip(
          wrap,
          tooltip,
          ev.clientX,
          ev.clientY,
          `<div class="tip-row"><span class="tip-dot" style="background:${item.color}"></span><span>${escapeHtml(item.label)}</span><strong>${val.toLocaleString("id-ID")} (${pct}%)</strong></div>`
        );
      });
      circle.addEventListener("mouseleave", () => {
        circle.setAttribute("stroke-width", String(strokeWidth));
        hideTooltip(tooltip);
      });

      svg.appendChild(circle);
      cumulative += frac;
    });

    svg.appendChild(svgEl("text", { x: cx, y: cy - 2, "text-anchor": "middle", class: "hydro-donut-total" }, total.toLocaleString("id-ID")));
    svg.appendChild(svgEl("text", { x: cx, y: cy + 16, "text-anchor": "middle", class: "hydro-donut-sub" }, config.centerLabel || "Total Sampel"));

    svgHolder.appendChild(svg);
  }

  // =========================================================================
  // 3. GROUPED BAR CHART (Perbandingan 4 Model x 5 Metrik)
  // =========================================================================
  function renderGroupedBarChart(container, config) {
    if (!container) return;
    const hiddenSet = new Set();

    const draw = () => {
      const legendItems = config.series.map((s, idx) => ({
        label: s.label,
        color: s.color,
        hidden: hiddenSet.has(idx),
      }));

      const { wrap, svgHolder, tooltip } = createShell(container, legendItems, (idx) => {
        if (hiddenSet.has(idx)) hiddenSet.delete(idx);
        else hiddenSet.add(idx);
        draw();
      });

      const W = Math.max(460, container.clientWidth || 560);
      const H = config.height || 265;
      const pad = { top: 14, right: 16, bottom: 32, left: 46 };
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;

      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "hydro-svg-chart" });

      const yMax = config.yMax || 1.05;
      for (let i = 0; i <= 5; i++) {
        const val = (i * 0.2);
        const y = pad.top + plotH - (val / yMax) * plotH;
        svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: "#E4E8E5", "stroke-width": 1 }));
        svg.appendChild(svgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", class: "hydro-axis-text" }, `${Math.round(val * 100)}%`));
      }

      svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top + plotH, x2: W - pad.right, y2: pad.top + plotH, stroke: "#CDD5D0", "stroke-width": 1.2 }));

      const groupsCount = config.labels.length;
      const groupSlotW = plotW / groupsCount;
      const activeIndices = config.series.map((_, idx) => idx).filter((idx) => !hiddenSet.has(idx));
      const barGroupW = groupSlotW * 0.72;
      const barW = Math.max(8, (barGroupW - Math.max(0, activeIndices.length - 1) * 4) / Math.max(1, activeIndices.length));

      config.labels.forEach((catLabel, gIdx) => {
        const groupCenterX = pad.left + (gIdx + 0.5) * groupSlotW;
        svg.appendChild(svgEl("text", { x: groupCenterX, y: pad.top + plotH + 18, "text-anchor": "middle", class: "hydro-axis-text" }, catLabel));

        const totalBarsW = activeIndices.length * barW + Math.max(0, activeIndices.length - 1) * 4;
        const startX = groupCenterX - totalBarsW / 2;

        activeIndices.forEach((sIdx, pos) => {
          const s = config.series[sIdx];
          const val = Number(s.data[gIdx] || 0);
          const barH = Math.max(2, (val / yMax) * plotH);
          const x = startX + pos * (barW + 4);
          const yTarget = pad.top + plotH - barH;
          const baseY = pad.top + plotH;

          const rect = svgEl("rect", {
            x,
            y: prefersReducedMotion() ? yTarget : baseY,
            width: barW,
            height: prefersReducedMotion() ? barH : 0,
            rx: 4,
            fill: s.color,
            class: "hydro-bar-rect",
          });

          if (!prefersReducedMotion()) {
            const delay = gIdx * 45 + pos * 55;
            requestAnimationFrame(() => {
              requestAnimationFrame(() => {
                rect.style.transition = `y 700ms cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms, height 700ms cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms, opacity 0.15s ease`;
                rect.setAttribute("y", String(yTarget));
                rect.setAttribute("height", String(barH));
              });
            });
          }

          rect.addEventListener("mousemove", (ev) => {
            positionTooltip(
              wrap,
              tooltip,
              ev.clientX,
              ev.clientY,
              `<div class="tip-title">${escapeHtml(catLabel)}</div><div class="tip-row"><span class="tip-dot" style="background:${s.color}"></span><span>${escapeHtml(s.label)}</span><strong>${(val * 100).toFixed(2)}%</strong></div>`
            );
          });
          rect.addEventListener("mouseleave", () => hideTooltip(tooltip));

          svg.appendChild(rect);
        });
      });

      svgHolder.appendChild(svg);
    };

    draw();
  }

  // =========================================================================
  // 4. DIVERGING HORIZONTAL BAR CHART (Faktor Pengaruh Lokal BPNN)
  // =========================================================================
  function renderDivergingBarChart(container, config) {
    if (!container) return;
    const { wrap, svgHolder, tooltip } = createShell(container, []);
    const items = config.items || [];
    const W = Math.max(380, container.clientWidth || 440);
    const rowH = 27;
    const pad = { top: 8, right: 54, bottom: 26, left: 118 };
    const H = Math.max(220, pad.top + pad.bottom + items.length * rowH);
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxAbs = Math.max(5, ...items.map((it) => Math.abs(it.value)));
    const zeroX = pad.left + plotW / 2;
    const halfW = plotW / 2;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "hydro-svg-chart" });

    // Vertical grid lines
    [-maxAbs, -maxAbs / 2, 0, maxAbs / 2, maxAbs].forEach((tickVal) => {
      const x = zeroX + (tickVal / maxAbs) * halfW;
      svg.appendChild(
        svgEl("line", {
          x1: x,
          y1: pad.top,
          x2: x,
          y2: pad.top + plotH,
          stroke: tickVal === 0 ? "#9BA5AA" : "#EDF0EE",
          "stroke-width": tickVal === 0 ? 1.4 : 1,
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          { x, y: pad.top + plotH + 16, "text-anchor": "middle", class: "hydro-axis-text" },
          `${tickVal > 0 ? "+" : ""}${tickVal.toFixed(0)}%`
        )
      );
    });

    items.forEach((item, idx) => {
      const cy = pad.top + idx * rowH + rowH / 2;
      const barH = 16;
      const y = cy - barH / 2;
      const targetW = Math.max(2, (Math.abs(item.value) / maxAbs) * halfW);
      const isPos = item.value >= 0;
      const color = isPos ? "#137A55" : "#B9382C";
      const targetX = isPos ? zeroX : zeroX - targetW;

      svg.appendChild(svgEl("text", { x: pad.left - 8, y: cy + 4, "text-anchor": "end", class: "hydro-axis-label" }, item.label));

      const rect = svgEl("rect", {
        x: prefersReducedMotion() ? targetX : zeroX,
        y,
        width: prefersReducedMotion() ? targetW : 0,
        height: barH,
        rx: 4,
        fill: color,
        class: "hydro-bar-rect",
      });

      if (!prefersReducedMotion()) {
        const delay = idx * 45;
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            rect.style.transition = `x 650ms cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms, width 650ms cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms, opacity 0.15s ease`;
            rect.setAttribute("x", String(targetX));
            rect.setAttribute("width", String(targetW));
          });
        });
      }

      const valLabelX = isPos ? targetX + targetW + 6 : targetX - 6;
      const valAnchor = isPos ? "start" : "end";
      svg.appendChild(
        svgEl(
          "text",
          { x: valLabelX, y: cy + 4, "text-anchor": valAnchor, class: "hydro-axis-text", style: `fill:${color}; font-weight:600` },
          `${item.value >= 0 ? "+" : ""}${item.value.toFixed(1)}%`
        )
      );

      rect.addEventListener("mousemove", (ev) => {
        positionTooltip(
          wrap,
          tooltip,
          ev.clientX,
          ev.clientY,
          `<div class="tip-title">${escapeHtml(item.label)}</div><div class="tip-row"><span class="tip-dot" style="background:${color}"></span><span>Pengaruh vs median</span><strong>${item.value >= 0 ? "+" : ""}${item.value.toFixed(2)}%</strong></div>`
        );
      });
      rect.addEventListener("mouseleave", () => hideTooltip(tooltip));

      svg.appendChild(rect);
    });

    svgHolder.appendChild(svg);
  }

  // =========================================================================
  // 5. HISTOGRAM + SMOOTH CURVE (Distribusi Probabilitas Batch)
  // =========================================================================
  function renderHistogramChart(container, config) {
    if (!container) return;
    const bins = config.bins || [];
    const threshold = Number(config.threshold ?? 0.5);

    const legendItems = [
      { label: `Tidak Aman (< ${(threshold * 100).toFixed(0)}%)`, color: "#B9382C", locked: true },
      { label: `Aman (≥ ${(threshold * 100).toFixed(0)}%)`, color: "#137A55", locked: true },
      { label: "Kurva Distribusi", color: "#0F6B73", locked: true },
    ];
    const { wrap, svgHolder, tooltip } = createShell(container, legendItems);

    const W = Math.max(460, container.clientWidth || 560);
    const H = config.height || 235;
    const pad = { top: 18, right: 18, bottom: 38, left: 46 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxCount = Math.max(1, ...bins.map((b) => Number(b.count || 0)));
    const yMax = Math.ceil(maxCount * 1.15);

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "hydro-svg-chart" });

    for (let i = 0; i <= 4; i++) {
      const val = Math.round((yMax * i) / 4);
      const y = pad.top + plotH - (val / yMax) * plotH;
      svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: "#E4E8E5", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", class: "hydro-axis-text" }, String(val)));
    }
    svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top + plotH, x2: W - pad.right, y2: pad.top + plotH, stroke: "#CDD5D0", "stroke-width": 1.2 }));

    const slotW = plotW / Math.max(1, bins.length);
    const barW = Math.max(14, slotW * 0.72);
    const curvePts = [];

    bins.forEach((bin, idx) => {
      const mid = (bin.start + bin.end) / 2;
      const isSafeBin = mid >= threshold;
      const color = isSafeBin ? "#137A55" : "#B9382C";
      const fill = isSafeBin ? "rgba(19, 122, 85, 0.28)" : "rgba(185, 56, 44, 0.28)";
      const count = Number(bin.count || 0);
      const barH = count === 0 ? 0 : Math.max(2, (count / yMax) * plotH);
      const x = pad.left + idx * slotW + (slotW - barW) / 2;
      const yTarget = pad.top + plotH - barH;
      const baseY = pad.top + plotH;

      curvePts.push({ x: pad.left + (idx + 0.5) * slotW, y: yTarget });

      const rect = svgEl("rect", {
        x,
        y: prefersReducedMotion() ? yTarget : baseY,
        width: barW,
        height: prefersReducedMotion() ? barH : 0,
        rx: 4,
        fill,
        stroke: color,
        "stroke-width": 1.4,
        class: "hydro-bar-rect",
      });

      if (!prefersReducedMotion()) {
        const delay = idx * 40;
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            rect.style.transition = `y 680ms cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms, height 680ms cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms`;
            rect.setAttribute("y", String(yTarget));
            rect.setAttribute("height", String(barH));
          });
        });
      }

      rect.addEventListener("mousemove", (ev) => {
        positionTooltip(
          wrap,
          tooltip,
          ev.clientX,
          ev.clientY,
          `<div class="tip-title">Rentang ${(bin.start * 100).toFixed(0)}%–${(bin.end * 100).toFixed(0)}%</div><div class="tip-row"><span class="tip-dot" style="background:${color}"></span><span>Jumlah Sampel</span><strong>${count.toLocaleString("id-ID")}</strong></div>`
        );
      });
      rect.addEventListener("mouseleave", () => hideTooltip(tooltip));
      svg.appendChild(rect);

      svg.appendChild(
        svgEl(
          "text",
          { x: pad.left + (idx + 0.5) * slotW, y: pad.top + plotH + 16, "text-anchor": "middle", class: "hydro-axis-text" },
          `${Math.round(bin.start * 100)}-${Math.round(bin.end * 100)}%`
        )
      );
    });

    if (curvePts.length > 1) {
      const curvePath = svgEl("path", {
        d: buildSmoothPath(curvePts),
        fill: "none",
        stroke: "#0F6B73",
        "stroke-width": 2.2,
        "stroke-linecap": "round",
      });
      animateStrokeDraw(curvePath, 900, 140);
      svg.appendChild(curvePath);
    }

    // Threshold line
    const threshX = pad.left + Math.max(0, Math.min(1, threshold)) * plotW;
    svg.appendChild(
      svgEl("line", {
        x1: threshX,
        y1: pad.top,
        x2: threshX,
        y2: pad.top + plotH,
        stroke: "#B4690E",
        "stroke-width": 1.6,
        "stroke-dasharray": "5 4",
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        { x: threshX + 4, y: pad.top + 11, class: "hydro-axis-text", style: "fill:#B4690E; font-weight:700" },
        `Threshold ${(threshold * 100).toFixed(0)}%`
      )
    );

    svg.appendChild(
      svgEl("text", { x: pad.left + plotW / 2, y: H - 5, "text-anchor": "middle", class: "hydro-axis-title" }, "Probabilitas Aman P(is_safe = 1)")
    );

    svgHolder.appendChild(svg);
  }

  window.HydroCharts = {
    renderLineChart,
    renderDonutChart,
    renderGroupedBarChart,
    renderDivergingBarChart,
    renderHistogramChart,
  };
})();
