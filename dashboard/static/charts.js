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

      // Optional vertical marker (e.g., Optimal Threshold)
      if (isXY && config.verticalMarker && Number.isFinite(config.verticalMarker.x)) {
        const mx = xScale(config.verticalMarker.x);
        const mColor = config.verticalMarker.color || "#B4690E";
        svg.appendChild(
          svgEl("line", {
            x1: mx,
            y1: pad.top,
            x2: mx,
            y2: pad.top + plotH,
            stroke: mColor,
            "stroke-width": 1.6,
            "stroke-dasharray": "5 4",
          })
        );
        if (config.verticalMarker.label) {
          const anchor = mx > pad.left + plotW * 0.72 ? "end" : "start";
          const labelX = anchor === "end" ? mx - 5 : mx + 5;
          svg.appendChild(
            svgEl(
              "text",
              { x: labelX, y: pad.top + 11, "text-anchor": anchor, class: "hydro-axis-text", style: `fill:${mColor}; font-weight:700` },
              config.verticalMarker.label
            )
          );
        }
      }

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
          const xPrefix = config.xLabelPrefix ?? "FPR = ";
          const xFmt = config.xFormat || ((v) => v.toFixed(3));
          headerText = `${xPrefix}${xFmt(xVal)}`;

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
            const yText = config.yTooltipFormat ? config.yTooltipFormat(bestPt.y) : `TPR ${bestPt.y.toFixed(3)}`;
            rows.push(`<div class="tip-row"><span class="tip-dot" style="background:${s.color}"></span><span>${escapeHtml(s.label)}</span><strong>${escapeHtml(yText)}</strong></div>`);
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

    const minScale = config.minScale ?? 5;
    const maxAbs = Math.max(minScale, ...items.map((it) => Math.abs(it.value)));
    const zeroX = pad.left + plotW / 2;
    const halfW = plotW / 2;
    const tickFmt = config.tickFormat || ((v) => `${v > 0 ? "+" : ""}${v.toFixed(0)}%`);
    const valFmt = config.valueFormat || ((v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}%`);
    const tipFmt = config.tooltipValueFormat || ((v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}%`);
    const tipLabel = config.tooltipLabel || "Pengaruh vs median";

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
          tickFmt(tickVal)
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
        const delay = idx * 40;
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
          valFmt(item.value)
        )
      );

      rect.addEventListener("mousemove", (ev) => {
        positionTooltip(
          wrap,
          tooltip,
          ev.clientX,
          ev.clientY,
          `<div class="tip-title">${escapeHtml(item.label)}</div><div class="tip-row"><span class="tip-dot" style="background:${color}"></span><span>${escapeHtml(tipLabel)}</span><strong>${escapeHtml(tipFmt(item.value))}</strong></div>`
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

  // =========================================================================
  // 6. DUAL DISTRIBUTION CHART (Perbandingan Kelas Aman vs Tidak Aman)
  // =========================================================================
  function renderDualDistributionChart(container, config) {
    if (!container) return;
    const bins = config.bins || [];
    const guideline = Number(config.guideline);
    const unit = config.unit || "";

    const legendItems = [
      { label: "Tidak Aman (0)", color: "#B9382C", locked: true },
      { label: "Aman (1)", color: "#137A55", locked: true },
      { label: `Baku Mutu (${guideline} ${unit})`, color: "#B4690E", dashed: true, locked: true },
    ];
    const { wrap, svgHolder, tooltip } = createShell(container, legendItems);

    const W = Math.max(480, container.clientWidth || 580);
    const H = config.height || 265;
    const pad = { top: 20, right: 18, bottom: 38, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxPct = Math.max(10, ...bins.map((b) => Math.max(Number(b.pct_safe || 0), Number(b.pct_unsafe || 0))));
    const yMax = Math.ceil(maxPct * 1.15);

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "hydro-svg-chart" });

    for (let i = 0; i <= 4; i++) {
      const val = (yMax * i) / 4;
      const y = pad.top + plotH - (val / yMax) * plotH;
      svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: "#E4E8E5", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", class: "hydro-axis-text" }, `${val.toFixed(0)}%`));
    }
    svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top + plotH, x2: W - pad.right, y2: pad.top + plotH, stroke: "#CDD5D0", "stroke-width": 1.2 }));

    const slotW = plotW / Math.max(1, bins.length);
    const barW = Math.max(6, slotW * 0.36);
    const unsafePts = [];
    const safePts = [];

    bins.forEach((bin, idx) => {
      const cx = pad.left + (idx + 0.5) * slotW;
      const pctUnsafe = Number(bin.pct_unsafe || 0);
      const pctSafe = Number(bin.pct_safe || 0);

      const hUnsafe = pctUnsafe === 0 ? 0 : Math.max(2, (pctUnsafe / yMax) * plotH);
      const hSafe = pctSafe === 0 ? 0 : Math.max(2, (pctSafe / yMax) * plotH);

      const yUnsafe = pad.top + plotH - hUnsafe;
      const ySafe = pad.top + plotH - hSafe;
      const baseY = pad.top + plotH;

      unsafePts.push({ x: cx, y: yUnsafe });
      safePts.push({ x: cx, y: ySafe });

      const rUnsafe = svgEl("rect", {
        x: cx - barW - 1,
        y: prefersReducedMotion() ? yUnsafe : baseY,
        width: barW,
        height: prefersReducedMotion() ? hUnsafe : 0,
        rx: 3,
        fill: "rgba(185, 56, 44, 0.25)",
        stroke: "#B9382C",
        "stroke-width": 1.1,
      });

      const rSafe = svgEl("rect", {
        x: cx + 1,
        y: prefersReducedMotion() ? ySafe : baseY,
        width: barW,
        height: prefersReducedMotion() ? hSafe : 0,
        rx: 3,
        fill: "rgba(19, 122, 85, 0.28)",
        stroke: "#137A55",
        "stroke-width": 1.1,
      });

      if (!prefersReducedMotion()) {
        const delay = idx * 32;
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            rUnsafe.style.transition = `y 650ms cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms, height 650ms cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms`;
            rUnsafe.setAttribute("y", String(yUnsafe));
            rUnsafe.setAttribute("height", String(hUnsafe));

            rSafe.style.transition = `y 650ms cubic-bezier(0.22, 1, 0.36, 1) ${delay + 30}ms, height 650ms cubic-bezier(0.22, 1, 0.36, 1) ${delay + 30}ms`;
            rSafe.setAttribute("y", String(ySafe));
            rSafe.setAttribute("height", String(hSafe));
          });
        });
      }

      svg.appendChild(rUnsafe);
      svg.appendChild(rSafe);

      if (idx % 2 === 0 || idx === bins.length - 1) {
        const tickLabel = bin.end < 0.1 ? bin.start.toFixed(3) : bin.start < 2 ? bin.start.toFixed(2) : bin.start.toFixed(1);
        svg.appendChild(svgEl("text", { x: pad.left + idx * slotW, y: pad.top + plotH + 16, "text-anchor": "middle", class: "hydro-axis-text" }, tickLabel));
      }
    });

    if (unsafePts.length > 1) {
      const pUnsafe = svgEl("path", { d: buildSmoothPath(unsafePts), fill: "none", stroke: "#B9382C", "stroke-width": 2.1, "stroke-linecap": "round" });
      const pSafe = svgEl("path", { d: buildSmoothPath(safePts), fill: "none", stroke: "#137A55", "stroke-width": 2.1, "stroke-linecap": "round" });
      animateStrokeDraw(pUnsafe, 900, 80);
      animateStrokeDraw(pSafe, 900, 140);
      svg.appendChild(pUnsafe);
      svg.appendChild(pSafe);
    }

    if (bins.length) {
      const minX = bins[0].start;
      const maxX = bins[bins.length - 1].end;
      if (Number.isFinite(guideline) && guideline >= minX && guideline <= maxX && maxX > minX) {
        const gx = pad.left + ((guideline - minX) / (maxX - minX)) * plotW;
        svg.appendChild(
          svgEl("line", {
            x1: gx,
            y1: pad.top,
            x2: gx,
            y2: pad.top + plotH,
            stroke: "#B4690E",
            "stroke-width": 1.6,
            "stroke-dasharray": "5 4",
          })
        );
        const gAnchor = gx > pad.left + plotW * 0.7 ? "end" : "start";
        const gLabelX = gAnchor === "end" ? gx - 5 : gx + 5;
        svg.appendChild(
          svgEl(
            "text",
            { x: gLabelX, y: pad.top + 11, "text-anchor": gAnchor, class: "hydro-axis-text", style: "fill:#B4690E; font-weight:700" },
            `Baku Mutu ${guideline}`
          )
        );
      }
    }

    svg.appendChild(
      svgEl("text", { x: pad.left + plotW / 2, y: H - 5, "text-anchor": "middle", class: "hydro-axis-title" }, `Konsentrasi ${config.label || ""} (${unit})`)
    );

    // Interactive hover columns per bin
    bins.forEach((bin, idx) => {
      const hit = svgEl("rect", {
        x: pad.left + idx * slotW,
        y: pad.top,
        width: slotW,
        height: plotH,
        fill: "transparent",
        style: "cursor:crosshair",
      });
      hit.addEventListener("mousemove", (ev) => {
        positionTooltip(
          wrap,
          tooltip,
          ev.clientX,
          ev.clientY,
          `<div class="tip-title">${bin.start} – ${bin.end} ${escapeHtml(unit)}</div>
           <div class="tip-row"><span class="tip-dot" style="background:#137A55"></span><span>Aman (1)</span><strong>${bin.pct_safe}% (${bin.count_safe})</strong></div>
           <div class="tip-row"><span class="tip-dot" style="background:#B9382C"></span><span>Tidak Aman (0)</span><strong>${bin.pct_unsafe}% (${bin.count_unsafe})</strong></div>`
        );
      });
      hit.addEventListener("mouseleave", () => hideTooltip(tooltip));
      svg.appendChild(hit);
    });

    svgHolder.appendChild(svg);
  }

  // =========================================================================
  // 7. COMPARISON PROFILE CHART (Sampel Uji vs Rata-rata Air Aman & Baku Mutu)
  // =========================================================================
  function renderComparisonProfileChart(container, config) {
    if (!container) return;
    const items = config.items || [];
    const legendItems = [
      { label: "Sampel Uji (Aman)", color: "#0F6B73", locked: true },
      { label: "Sampel Uji (Melebihi Batas)", color: "#B9382C", locked: true },
      { label: "Rata-rata Air Aman", color: "#6BAE92", locked: true },
      { label: "Baku Mutu Referensi", color: "#B4690E", dashed: true, locked: true },
    ];
    const { wrap, svgHolder, tooltip } = createShell(container, legendItems);

    const W = Math.max(400, container.clientWidth || 460);
    const rowH = 34;
    const pad = { top: 8, right: 64, bottom: 24, left: 112 };
    const H = Math.max(240, pad.top + pad.bottom + items.length * rowH);
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "hydro-svg-chart" });

    [0, 0.5, 1].forEach((frac) => {
      const x = pad.left + frac * plotW;
      svg.appendChild(svgEl("line", { x1: x, y1: pad.top, x2: x, y2: pad.top + plotH, stroke: "#EDF0EE", "stroke-width": 1 }));
    });
    svg.appendChild(
      svgEl("text", { x: pad.left + plotW / 2, y: pad.top + plotH + 16, "text-anchor": "middle", class: "hydro-axis-text" }, "Skala Relatif per Parameter (Tooltip = Nilai Riil)")
    );

    items.forEach((item, idx) => {
      const topY = pad.top + idx * rowH + 5;
      const scale = Math.max(Number(item.scale_max || 1), 1e-6);
      const valW = Math.max(2, Math.min(plotW, (item.value / scale) * plotW));
      const meanW = Math.max(2, Math.min(plotW, (item.safe_mean / scale) * plotW));
      const guideX = pad.left + Math.min(plotW, (item.guideline / scale) * plotW);
      const sampleColor = item.exceeded ? "#B9382C" : "#0F6B73";

      svg.appendChild(svgEl("text", { x: pad.left - 8, y: topY + 15, "text-anchor": "end", class: "hydro-axis-label" }, item.label));

      const barSample = svgEl("rect", {
        x: pad.left,
        y: topY,
        width: prefersReducedMotion() ? valW : 0,
        height: 9,
        rx: 3,
        fill: sampleColor,
      });
      const barMean = svgEl("rect", {
        x: pad.left,
        y: topY + 11,
        width: prefersReducedMotion() ? meanW : 0,
        height: 8,
        rx: 3,
        fill: "#6BAE92",
      });

      if (!prefersReducedMotion()) {
        const delay = idx * 45;
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            barSample.style.transition = `width 650ms cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms`;
            barSample.setAttribute("width", String(valW));
            barMean.style.transition = `width 650ms cubic-bezier(0.22, 1, 0.36, 1) ${delay + 40}ms`;
            barMean.setAttribute("width", String(meanW));
          });
        });
      }

      svg.appendChild(barSample);
      svg.appendChild(barMean);

      // Guideline vertical tick + diamond
      svg.appendChild(svgEl("line", { x1: guideX, y1: topY - 2, x2: guideX, y2: topY + 21, stroke: "#B4690E", "stroke-width": 1.6 }));
      svg.appendChild(
        svgEl("polygon", {
          points: `${guideX},${topY - 4} ${guideX + 3.5},${topY - 0.5} ${guideX},${topY + 3} ${guideX - 3.5},${topY - 0.5}`,
          fill: "#B4690E",
        })
      );

      // Value readout on right
      const valText = item.value >= 1 ? item.value.toFixed(2) : item.value.toFixed(3);
      svg.appendChild(
        svgEl(
          "text",
          { x: pad.left + plotW + 6, y: topY + 14, class: "hydro-axis-text", style: `fill:${sampleColor}; font-weight:600` },
          valText
        )
      );

      const hit = svgEl("rect", {
        x: pad.left,
        y: topY - 2,
        width: plotW,
        height: rowH - 4,
        fill: "transparent",
        style: "cursor:pointer",
      });
      hit.addEventListener("mousemove", (ev) => {
        positionTooltip(
          wrap,
          tooltip,
          ev.clientX,
          ev.clientY,
          `<div class="tip-title">${escapeHtml(item.label)} (${escapeHtml(item.unit)})</div>
           <div class="tip-row"><span class="tip-dot" style="background:${sampleColor}"></span><span>Sampel Uji</span><strong>${item.value} ${escapeHtml(item.unit)}</strong></div>
           <div class="tip-row"><span class="tip-dot" style="background:#6BAE92"></span><span>Rata-rata Air Aman</span><strong>${item.safe_mean} ${escapeHtml(item.unit)}</strong></div>
           <div class="tip-row"><span class="tip-dot" style="background:#B4690E"></span><span>Baku Mutu</span><strong>${item.guideline} ${escapeHtml(item.unit)}</strong></div>`
        );
      });
      hit.addEventListener("mouseleave", () => hideTooltip(tooltip));
      svg.appendChild(hit);
    });

    svgHolder.appendChild(svg);
  }

  // =========================================================================
  // 8. SIGMOID DECISION CURVE (Kurva Aktivasi Output BPNN & Posisi Sampel)
  // =========================================================================
  function renderSigmoidDecisionChart(container, config) {
    if (!container) return;
    const logitZ = Number(config.logitZ ?? 0);
    const probSafe = Number(config.probSafe ?? 0.5);
    const threshold = Number(config.threshold ?? 0.5);
    const thresholdLogit = Number(config.thresholdLogit ?? 0);
    const isSafe = Number(config.prediction) === 1;
    const sampleColor = isSafe ? "#137A55" : "#B9382C";

    const legendItems = [
      { label: "Kurva Sigmoid σ(z)", color: "#0F6B73", locked: true },
      { label: `Threshold ${(threshold * 100).toFixed(0)}%`, color: "#B4690E", dashed: true, locked: true },
      { label: `Sampel (${isSafe ? "Aman" : "Tidak Aman"})`, color: sampleColor, locked: true },
    ];
    const { wrap, svgHolder, tooltip } = createShell(container, legendItems);

    const W = Math.max(420, container.clientWidth || 480);
    const H = config.height || 235;
    const pad = { top: 18, right: 18, bottom: 38, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxZ = Math.max(6, Math.ceil(Math.max(Math.abs(logitZ), Math.abs(thresholdLogit)) + 1));
    const xMin = -maxZ;
    const xMax = maxZ;
    const xScale = (z) => pad.left + ((z - xMin) / (xMax - xMin)) * plotW;
    const yScale = (p) => pad.top + plotH - p * plotH;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "hydro-svg-chart" });

    // Decision zones
    const yThresh = yScale(threshold);
    svg.appendChild(svgEl("rect", { x: pad.left, y: pad.top, width: plotW, height: Math.max(0, yThresh - pad.top), fill: "rgba(19, 122, 85, 0.06)" }));
    svg.appendChild(svgEl("rect", { x: pad.left, y: yThresh, width: plotW, height: Math.max(0, pad.top + plotH - yThresh), fill: "rgba(185, 56, 44, 0.05)" }));
    svg.appendChild(svgEl("text", { x: pad.left + 8, y: pad.top + 13, class: "hydro-axis-text", style: "fill:#137A55; font-weight:700" }, "ZONA AMAN (1)"));
    svg.appendChild(svgEl("text", { x: W - pad.right - 8, y: pad.top + plotH - 8, "text-anchor": "end", class: "hydro-axis-text", style: "fill:#B9382C; font-weight:700" }, "ZONA TIDAK AMAN (0)"));

    // Grid & Y ticks
    [0, 0.25, 0.5, 0.75, 1].forEach((p) => {
      const y = yScale(p);
      svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: "#E4E8E5", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", class: "hydro-axis-text" }, `${Math.round(p * 100)}%`));
    });

    // X ticks (z)
    const stepZ = maxZ > 8 ? 4 : 2;
    for (let z = -maxZ; z <= maxZ; z += stepZ) {
      const x = xScale(z);
      svg.appendChild(svgEl("line", { x1: x, y1: pad.top, x2: x, y2: pad.top + plotH, stroke: z === 0 ? "#D5DCD7" : "#F1F4F2", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x, y: pad.top + plotH + 16, "text-anchor": "middle", class: "hydro-axis-text" }, String(z)));
    }
    svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top + plotH, x2: W - pad.right, y2: pad.top + plotH, stroke: "#CDD5D0", "stroke-width": 1.2 }));

    // Threshold cross lines
    const xThresh = xScale(thresholdLogit);
    svg.appendChild(svgEl("line", { x1: pad.left, y1: yThresh, x2: W - pad.right, y2: yThresh, stroke: "#B4690E", "stroke-width": 1.4, "stroke-dasharray": "5 4" }));
    svg.appendChild(svgEl("line", { x1: xThresh, y1: pad.top, x2: xThresh, y2: pad.top + plotH, stroke: "#B4690E", "stroke-width": 1.2, "stroke-dasharray": "4 4", opacity: 0.7 }));

    // Sigmoid curve points
    const pts = [];
    const steps = 80;
    for (let i = 0; i <= steps; i++) {
      const z = xMin + ((xMax - xMin) * i) / steps;
      const p = 1 / (1 + Math.exp(-z));
      pts.push({ x: xScale(z), y: yScale(p) });
    }
    const sigPath = svgEl("path", {
      d: buildLinearPath(pts),
      fill: "none",
      stroke: "#0F6B73",
      "stroke-width": 2.4,
      "stroke-linecap": "round",
    });
    animateStrokeDraw(sigPath, 850, 0);
    svg.appendChild(sigPath);

    // Sample projection + point
    const sx = xScale(Math.max(xMin, Math.min(xMax, logitZ)));
    const sy = yScale(probSafe);
    svg.appendChild(svgEl("line", { x1: sx, y1: sy, x2: sx, y2: pad.top + plotH, stroke: sampleColor, "stroke-width": 1.2, "stroke-dasharray": "3 3", opacity: 0.85 }));
    svg.appendChild(svgEl("line", { x1: pad.left, y1: sy, x2: sx, y2: sy, stroke: sampleColor, "stroke-width": 1.2, "stroke-dasharray": "3 3", opacity: 0.85 }));
    svg.appendChild(svgEl("circle", { cx: sx, cy: sy, r: 9, fill: sampleColor, opacity: 0.16 }));
    svg.appendChild(svgEl("circle", { cx: sx, cy: sy, r: 5.2, fill: sampleColor, stroke: "#FFFFFF", "stroke-width": 2 }));

    const labelAnchor = sx > pad.left + plotW * 0.62 ? "end" : "start";
    const labelDx = labelAnchor === "end" ? -10 : 10;
    const labelY = sy < pad.top + 28 ? sy + 16 : sy - 10;
    svg.appendChild(
      svgEl(
        "text",
        { x: sx + labelDx, y: labelY, "text-anchor": labelAnchor, class: "hydro-axis-text", style: `fill:${sampleColor}; font-weight:700` },
        `z=${logitZ.toFixed(2)} · ${(probSafe * 100).toFixed(1)}%`
      )
    );

    svg.appendChild(svgEl("text", { x: pad.left + plotW / 2, y: H - 5, "text-anchor": "middle", class: "hydro-axis-title" }, "Skor Logit Output Layer (z)"));

    // Hover inspector along Sigmoid curve
    const hoverDot = svgEl("circle", { cx: sx, cy: sy, r: 4, fill: "#0F6B73", stroke: "#FFFFFF", "stroke-width": 1.5, class: "hidden" });
    svg.appendChild(hoverDot);

    const hit = svgEl("rect", { x: pad.left, y: pad.top, width: plotW, height: plotH, fill: "transparent", style: "cursor:crosshair" });
    hit.addEventListener("mousemove", (ev) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((ev.clientX - rect.left) / rect.width) * W;
      const clampedX = Math.max(pad.left, Math.min(W - pad.right, relX));
      const zVal = xMin + ((clampedX - pad.left) / (plotW || 1)) * (xMax - xMin);
      const pVal = 1 / (1 + Math.exp(-zVal));
      hoverDot.setAttribute("cx", String(xScale(zVal)));
      hoverDot.setAttribute("cy", String(yScale(pVal)));
      hoverDot.classList.remove("hidden");
      positionTooltip(
        wrap,
        tooltip,
        ev.clientX,
        ev.clientY,
        `<div class="tip-title">Kurva Sigmoid σ(z)</div>
         <div class="tip-row"><span class="tip-dot" style="background:#0F6B73"></span><span>Logit z</span><strong>${zVal.toFixed(2)}</strong></div>
         <div class="tip-row"><span class="tip-dot" style="background:${pVal >= threshold ? "#137A55" : "#B9382C"}"></span><span>P(Aman)</span><strong>${(pVal * 100).toFixed(2)}%</strong></div>`
      );
    });
    hit.addEventListener("mouseleave", () => {
      hoverDot.classList.add("hidden");
      hideTooltip(tooltip);
    });
    svg.appendChild(hit);

    svgHolder.appendChild(svg);
  }

  // =========================================================================
  // 9. SCORE DISTRIBUTION POSITION CHART (Posisi Sampel vs Populasi Test Set)
  // =========================================================================
  function renderScorePositionChart(container, config) {
    if (!container) return;
    const bins = config.bins || [];
    const sampleProb = Number(config.sampleProb ?? 0.5);
    const threshold = Number(config.threshold ?? 0.5);
    const percentile = Number(config.percentile ?? 50);
    const isSafe = Number(config.prediction) === 1;
    const sampleColor = isSafe ? "#137A55" : "#B9382C";

    const legendItems = [
      { label: "Populasi Tidak Aman (Test)", color: "#B9382C", locked: true },
      { label: "Populasi Aman (Test)", color: "#137A55", locked: true },
      { label: `Threshold ${(threshold * 100).toFixed(0)}%`, color: "#B4690E", dashed: true, locked: true },
      { label: "Posisi Sampel Ini", color: sampleColor, locked: true },
    ];
    const { wrap, svgHolder, tooltip } = createShell(container, legendItems);

    const W = Math.max(420, container.clientWidth || 480);
    const H = config.height || 235;
    const pad = { top: 22, right: 18, bottom: 38, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxPct = Math.max(10, ...bins.map((b) => Math.max(Number(b.pct_safe || 0), Number(b.pct_unsafe || 0))));
    const yMax = Math.ceil(maxPct * 1.15);
    const xScale = (p) => pad.left + Math.max(0, Math.min(1, p)) * plotW;
    const yScale = (pct) => pad.top + plotH - (pct / yMax) * plotH;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "hydro-svg-chart" });

    for (let i = 0; i <= 4; i++) {
      const val = (yMax * i) / 4;
      const y = yScale(val);
      svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: "#E4E8E5", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", class: "hydro-axis-text" }, `${val.toFixed(0)}%`));
    }
    [0, 0.25, 0.5, 0.75, 1].forEach((p) => {
      svg.appendChild(svgEl("text", { x: xScale(p), y: pad.top + plotH + 16, "text-anchor": "middle", class: "hydro-axis-text" }, `${Math.round(p * 100)}%`));
    });
    svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top + plotH, x2: W - pad.right, y2: pad.top + plotH, stroke: "#CDD5D0", "stroke-width": 1.2 }));

    const unsafePts = [];
    const safePts = [];
    bins.forEach((b) => {
      const mid = (b.start + b.end) / 2;
      unsafePts.push({ x: xScale(mid), y: yScale(Number(b.pct_unsafe || 0)) });
      safePts.push({ x: xScale(mid), y: yScale(Number(b.pct_safe || 0)) });
    });

    if (unsafePts.length > 1) {
      const baseBottom = pad.top + plotH;
      const dUnsafe = buildSmoothPath(unsafePts);
      const dSafe = buildSmoothPath(safePts);

      svg.appendChild(
        svgEl("path", {
          d: `${dUnsafe} L ${unsafePts[unsafePts.length - 1].x.toFixed(2)} ${baseBottom} L ${unsafePts[0].x.toFixed(2)} ${baseBottom} Z`,
          fill: "rgba(185, 56, 44, 0.14)",
          class: "hydro-area-fade",
        })
      );
      svg.appendChild(
        svgEl("path", {
          d: `${dSafe} L ${safePts[safePts.length - 1].x.toFixed(2)} ${baseBottom} L ${safePts[0].x.toFixed(2)} ${baseBottom} Z`,
          fill: "rgba(19, 122, 85, 0.16)",
          class: "hydro-area-fade",
        })
      );

      const pUnsafe = svgEl("path", { d: dUnsafe, fill: "none", stroke: "#B9382C", "stroke-width": 2.2, "stroke-linecap": "round" });
      const pSafe = svgEl("path", { d: dSafe, fill: "none", stroke: "#137A55", "stroke-width": 2.2, "stroke-linecap": "round" });
      animateStrokeDraw(pUnsafe, 850, 40);
      animateStrokeDraw(pSafe, 850, 120);
      svg.appendChild(pUnsafe);
      svg.appendChild(pSafe);
    }

    // Threshold line
    const tx = xScale(threshold);
    svg.appendChild(svgEl("line", { x1: tx, y1: pad.top, x2: tx, y2: pad.top + plotH, stroke: "#B4690E", "stroke-width": 1.4, "stroke-dasharray": "5 4" }));

    // Sample position marker line
    const sx = xScale(sampleProb);
    svg.appendChild(svgEl("line", { x1: sx, y1: pad.top, x2: sx, y2: pad.top + plotH, stroke: sampleColor, "stroke-width": 2.2 }));
    svg.appendChild(svgEl("circle", { cx: sx, cy: pad.top + 4, r: 4.5, fill: sampleColor, stroke: "#FFFFFF", "stroke-width": 1.5 }));
    const sAnchor = sx > pad.left + plotW * 0.65 ? "end" : "start";
    const sLabelX = sAnchor === "end" ? sx - 7 : sx + 7;
    svg.appendChild(
      svgEl(
        "text",
        { x: sLabelX, y: pad.top + 11, "text-anchor": sAnchor, class: "hydro-axis-text", style: `fill:${sampleColor}; font-weight:700` },
        `Sampel ${(sampleProb * 100).toFixed(1)}% (P${percentile.toFixed(0)})`
      )
    );

    svg.appendChild(svgEl("text", { x: pad.left + plotW / 2, y: H - 5, "text-anchor": "middle", class: "hydro-axis-title" }, "Skor Probabilitas Kelas Aman P(is_safe = 1)"));

    // Hover columns per bin
    const slotW = plotW / Math.max(1, bins.length);
    bins.forEach((bin, idx) => {
      const hit = svgEl("rect", {
        x: pad.left + idx * slotW,
        y: pad.top,
        width: slotW,
        height: plotH,
        fill: "transparent",
        style: "cursor:crosshair",
      });
      hit.addEventListener("mousemove", (ev) => {
        positionTooltip(
          wrap,
          tooltip,
          ev.clientX,
          ev.clientY,
          `<div class="tip-title">Skor ${(bin.start * 100).toFixed(0)}%–${(bin.end * 100).toFixed(0)}%</div>
           <div class="tip-row"><span class="tip-dot" style="background:#137A55"></span><span>Populasi Aman</span><strong>${bin.pct_safe}% (${bin.count_safe})</strong></div>
           <div class="tip-row"><span class="tip-dot" style="background:#B9382C"></span><span>Populasi Tidak Aman</span><strong>${bin.pct_unsafe}% (${bin.count_unsafe})</strong></div>`
        );
      });
      hit.addEventListener("mouseleave", () => hideTooltip(tooltip));
      svg.appendChild(hit);
    });

    svgHolder.appendChild(svg);
  }

  // =========================================================================
  // 10. BATCH SIGMOID SCATTER CURVE (Sebaran Sampel CSV pada Kurva Sigmoid)
  // =========================================================================
  function renderBatchSigmoidScatterChart(container, config) {
    if (!container) return;
    const points = config.points || [];
    const threshold = Number(config.threshold ?? 0.5);
    const thClip = Math.min(Math.max(threshold, 1e-6), 1 - 1e-6);
    const thresholdLogit = Math.log(thClip / (1 - thClip));

    const safePtsCount = points.filter((p) => p.pred === 1).length;
    const unsafePtsCount = points.length - safePtsCount;

    const legendItems = [
      { label: "Kurva Sigmoid σ(z)", color: "#0F6B73", locked: true },
      { label: `Threshold ${(threshold * 100).toFixed(0)}%`, color: "#B4690E", dashed: true, locked: true },
      { label: `Aman (${safePtsCount} titik)`, color: "#137A55", locked: true },
      { label: `Tidak Aman (${unsafePtsCount} titik)`, color: "#B9382C", locked: true },
    ];
    const { wrap, svgHolder, tooltip } = createShell(container, legendItems);

    const W = Math.max(460, container.clientWidth || 540);
    const H = config.height || 265;
    const pad = { top: 18, right: 18, bottom: 38, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxAbsZ = Math.max(
      6,
      Math.ceil(Math.max(Math.abs(thresholdLogit), ...points.map((p) => Math.abs(Number(p.logit_z || 0)))) + 0.5)
    );
    const xMin = -Math.min(14, maxAbsZ);
    const xMax = Math.min(14, maxAbsZ);
    const xScale = (z) => pad.left + ((Math.max(xMin, Math.min(xMax, z)) - xMin) / (xMax - xMin)) * plotW;
    const yScale = (p) => pad.top + plotH - p * plotH;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "hydro-svg-chart" });

    const yThresh = yScale(threshold);
    svg.appendChild(svgEl("rect", { x: pad.left, y: pad.top, width: plotW, height: Math.max(0, yThresh - pad.top), fill: "rgba(19, 122, 85, 0.06)" }));
    svg.appendChild(svgEl("rect", { x: pad.left, y: yThresh, width: plotW, height: Math.max(0, pad.top + plotH - yThresh), fill: "rgba(185, 56, 44, 0.05)" }));
    svg.appendChild(svgEl("text", { x: pad.left + 8, y: pad.top + 13, class: "hydro-axis-text", style: "fill:#137A55; font-weight:700" }, "ZONA AMAN (1)"));
    svg.appendChild(svgEl("text", { x: W - pad.right - 8, y: pad.top + plotH - 8, "text-anchor": "end", class: "hydro-axis-text", style: "fill:#B9382C; font-weight:700" }, "ZONA TIDAK AMAN (0)"));

    [0, 0.25, 0.5, 0.75, 1].forEach((p) => {
      const y = yScale(p);
      svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: "#E4E8E5", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", class: "hydro-axis-text" }, `${Math.round(p * 100)}%`));
    });

    const stepZ = xMax > 8 ? 4 : 2;
    for (let z = xMin; z <= xMax; z += stepZ) {
      const x = xScale(z);
      svg.appendChild(svgEl("line", { x1: x, y1: pad.top, x2: x, y2: pad.top + plotH, stroke: z === 0 ? "#D5DCD7" : "#F1F4F2", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x, y: pad.top + plotH + 16, "text-anchor": "middle", class: "hydro-axis-text" }, String(z)));
    }
    svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top + plotH, x2: W - pad.right, y2: pad.top + plotH, stroke: "#CDD5D0", "stroke-width": 1.2 }));

    svg.appendChild(svgEl("line", { x1: pad.left, y1: yThresh, x2: W - pad.right, y2: yThresh, stroke: "#B4690E", "stroke-width": 1.4, "stroke-dasharray": "5 4" }));
    const xThresh = xScale(thresholdLogit);
    svg.appendChild(svgEl("line", { x1: xThresh, y1: pad.top, x2: xThresh, y2: pad.top + plotH, stroke: "#B4690E", "stroke-width": 1.2, "stroke-dasharray": "4 4", opacity: 0.7 }));

    const curvePts = [];
    for (let i = 0; i <= 80; i++) {
      const z = xMin + ((xMax - xMin) * i) / 80;
      curvePts.push({ x: xScale(z), y: yScale(1 / (1 + Math.exp(-z))) });
    }
    const curveEl = svgEl("path", { d: buildLinearPath(curvePts), fill: "none", stroke: "#0F6B73", "stroke-width": 2.2, "stroke-linecap": "round" });
    animateStrokeDraw(curveEl, 850, 0);
    svg.appendChild(curveEl);

    points.forEach((pt, idx) => {
      const cx = xScale(Number(pt.logit_z));
      const cy = yScale(Number(pt.prob));
      const color = pt.pred === 1 ? "#137A55" : "#B9382C";
      const dot = svgEl("circle", {
        cx,
        cy,
        r: 4.1,
        fill: color,
        "fill-opacity": prefersReducedMotion() ? "0.78" : "0",
        stroke: "#FFFFFF",
        "stroke-width": 1.1,
        style: "cursor:pointer",
      });

      if (!prefersReducedMotion()) {
        const delay = Math.min(600, idx * 4);
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            dot.style.transition = `fill-opacity 350ms ease ${delay}ms, r 0.14s ease`;
            dot.setAttribute("fill-opacity", "0.78");
          });
        });
      }

      dot.addEventListener("mouseenter", () => dot.setAttribute("r", "6"));
      dot.addEventListener("mousemove", (ev) => {
        positionTooltip(
          wrap,
          tooltip,
          ev.clientX,
          ev.clientY,
          `<div class="tip-title">Baris CSV #${pt.row_index}</div>
           <div class="tip-row"><span class="tip-dot" style="background:${color}"></span><span>Prediksi</span><strong>${pt.pred === 1 ? "Aman (1)" : "Tidak Aman (0)"}</strong></div>
           <div class="tip-row"><span class="tip-dot" style="background:#0F6B73"></span><span>P(Aman) / Logit</span><strong>${(pt.prob * 100).toFixed(2)}% (z=${pt.logit_z})</strong></div>`
        );
      });
      dot.addEventListener("mouseleave", () => {
        dot.setAttribute("r", "4.1");
        hideTooltip(tooltip);
      });
      svg.appendChild(dot);
    });

    svg.appendChild(svgEl("text", { x: pad.left + plotW / 2, y: H - 5, "text-anchor": "middle", class: "hydro-axis-title" }, "Skor Logit Sampel CSV (z)"));
    svgHolder.appendChild(svg);
  }

  // =========================================================================
  // 11. HORIZONTAL PERCENT BAR CHART (Top Pelanggaran Baku Mutu CSV)
  // =========================================================================
  function renderHorizontalPercentBarChart(container, config) {
    if (!container) return;
    const items = config.items || [];
    const { wrap, svgHolder, tooltip } = createShell(container, []);

    const W = Math.max(420, container.clientWidth || 480);
    const rowH = 29;
    const pad = { top: 8, right: 64, bottom: 26, left: 122 };
    const H = Math.max(230, pad.top + pad.bottom + items.length * rowH);
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "hydro-svg-chart" });

    [0, 25, 50, 75, 100].forEach((pct) => {
      const x = pad.left + (pct / 100) * plotW;
      svg.appendChild(svgEl("line", { x1: x, y1: pad.top, x2: x, y2: pad.top + plotH, stroke: pct === 0 ? "#CDD5D0" : "#EDF0EE", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x, y: pad.top + plotH + 16, "text-anchor": "middle", class: "hydro-axis-text" }, `${pct}%`));
    });

    items.forEach((item, idx) => {
      const cy = pad.top + idx * rowH + rowH / 2;
      const barH = 16;
      const y = cy - barH / 2;
      const pct = Math.max(0, Math.min(100, Number(item.pct || 0)));
      const targetW = pct === 0 ? 2 : Math.max(3, (pct / 100) * plotW);
      const color = pct >= 50 ? "#B9382C" : pct >= 20 ? "#C97A1B" : "#0F6B73";

      svg.appendChild(svgEl("text", { x: pad.left - 8, y: cy + 4, "text-anchor": "end", class: "hydro-axis-label" }, item.label));
      svg.appendChild(svgEl("rect", { x: pad.left, y, width: plotW, height: barH, rx: 4, fill: "#F1F4F2" }));

      const rect = svgEl("rect", {
        x: pad.left,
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
            rect.style.transition = `width 650ms cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms, opacity 0.15s ease`;
            rect.setAttribute("width", String(targetW));
          });
        });
      }

      svg.appendChild(rect);
      svg.appendChild(
        svgEl(
          "text",
          { x: pad.left + plotW + 6, y: cy + 4, class: "hydro-axis-text", style: `fill:${color}; font-weight:600` },
          `${pct.toFixed(1)}%`
        )
      );

      const hit = svgEl("rect", { x: pad.left, y: y - 3, width: plotW, height: barH + 6, fill: "transparent", style: "cursor:pointer" });
      hit.addEventListener("mousemove", (ev) => {
        positionTooltip(
          wrap,
          tooltip,
          ev.clientX,
          ev.clientY,
          `<div class="tip-title">${escapeHtml(item.label)}</div>
           <div class="tip-row"><span class="tip-dot" style="background:${color}"></span><span>Melewati Batas</span><strong>${item.count.toLocaleString("id-ID")} baris (${pct.toFixed(2)}%)</strong></div>
           <div class="tip-row"><span class="tip-dot" style="background:#7C878D"></span><span>Baku Mutu Ref</span><strong>${item.guideline} ${escapeHtml(item.unit)}</strong></div>`
        );
      });
      hit.addEventListener("mouseleave", () => hideTooltip(tooltip));
      svg.appendChild(hit);
    });

    svgHolder.appendChild(svg);
  }

  // =========================================================================
  // 12. TREATMENT TRAJECTORY CHART (Kenaikan Probabilitas per Tahap Perbaikan)
  // =========================================================================
  function renderTrajectoryStepChart(container, config) {
    if (!container) return;
    const trajectory = config.trajectory || [];
    const threshold = Number(config.threshold ?? 0.5);

    const legendItems = [
      { label: "Probabilitas Aman BPNN", color: "#0F6B73", locked: true },
      { label: `Threshold ${(threshold * 100).toFixed(0)}%`, color: "#B4690E", dashed: true, locked: true },
    ];
    const { wrap, svgHolder, tooltip } = createShell(container, legendItems);

    const W = Math.max(440, container.clientWidth || 520);
    const H = config.height || 265;
    const pad = { top: 20, right: 24, bottom: 40, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "hydro-svg-chart" });

    const yScale = (p) => pad.top + plotH - p * plotH;
    const yThresh = yScale(threshold);
    svg.appendChild(svgEl("rect", { x: pad.left, y: pad.top, width: plotW, height: Math.max(0, yThresh - pad.top), fill: "rgba(19, 122, 85, 0.06)" }));
    svg.appendChild(svgEl("rect", { x: pad.left, y: yThresh, width: plotW, height: Math.max(0, pad.top + plotH - yThresh), fill: "rgba(185, 56, 44, 0.05)" }));

    [0, 0.25, 0.5, 0.75, 1].forEach((p) => {
      const y = yScale(p);
      svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: "#E4E8E5", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", class: "hydro-axis-text" }, `${Math.round(p * 100)}%`));
    });
    svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top + plotH, x2: W - pad.right, y2: pad.top + plotH, stroke: "#CDD5D0", "stroke-width": 1.2 }));
    svg.appendChild(svgEl("line", { x1: pad.left, y1: yThresh, x2: W - pad.right, y2: yThresh, stroke: "#B4690E", "stroke-width": 1.5, "stroke-dasharray": "5 4" }));

    const n = trajectory.length;
    const xScale = (idx) => (n <= 1 ? pad.left + plotW / 2 : pad.left + (idx / (n - 1)) * plotW);
    const pts = trajectory.map((t, idx) => ({
      x: xScale(idx),
      y: yScale(Number(t.prob_safe || 0)),
      raw: t,
    }));

    if (pts.length > 1) {
      const dLine = buildSmoothPath(pts);
      svg.appendChild(
        svgEl("path", {
          d: `${dLine} L ${pts[pts.length - 1].x.toFixed(2)} ${(pad.top + plotH).toFixed(2)} L ${pts[0].x.toFixed(2)} ${(pad.top + plotH).toFixed(2)} Z`,
          fill: "rgba(15, 107, 115, 0.10)",
          class: "hydro-area-fade",
        })
      );
      const pathEl = svgEl("path", { d: dLine, fill: "none", stroke: "#0F6B73", "stroke-width": 2.4, "stroke-linecap": "round" });
      animateStrokeDraw(pathEl, 850, 0);
      svg.appendChild(pathEl);
    }

    pts.forEach((pt, idx) => {
      const prob = Number(pt.raw.prob_safe || 0);
      const color = prob >= threshold ? "#137A55" : "#B9382C";
      svg.appendChild(svgEl("circle", { cx: pt.x, cy: pt.y, r: 9, fill: color, opacity: 0.15 }));
      const dot = svgEl("circle", { cx: pt.x, cy: pt.y, r: 5, fill: color, stroke: "#FFFFFF", "stroke-width": 2, style: "cursor:pointer" });

      svg.appendChild(
        svgEl("text", { x: pt.x, y: pt.y - 10, "text-anchor": "middle", class: "hydro-axis-text", style: `fill:${color}; font-weight:700` }, `${(prob * 100).toFixed(1)}%`)
      );
      svg.appendChild(svgEl("text", { x: pt.x, y: pad.top + plotH + 17, "text-anchor": "middle", class: "hydro-axis-text" }, pt.raw.label));

      dot.addEventListener("mousemove", (ev) => {
        positionTooltip(
          wrap,
          tooltip,
          ev.clientX,
          ev.clientY,
          `<div class="tip-title">${escapeHtml(pt.raw.label)}</div>
           <div class="tip-row"><span class="tip-dot" style="background:${color}"></span><span>P(Aman)</span><strong>${(prob * 100).toFixed(2)}%</strong></div>
           <div class="tip-row"><span>${escapeHtml(pt.raw.action || "")}</span></div>`
        );
      });
      dot.addEventListener("mouseleave", () => hideTooltip(tooltip));
      svg.appendChild(dot);
    });

    svg.appendChild(svgEl("text", { x: pad.left + plotW / 2, y: H - 5, "text-anchor": "middle", class: "hydro-axis-title" }, "Tahapan Optimasi Parameter Treatment"));
    svgHolder.appendChild(svg);
  }

  // =========================================================================
  // 13. LIVE TELEMETRY TIME-SERIES CHART (Aliran Probabilitas Real-Time)
  // =========================================================================
  function renderTelemetryLineChart(container, config) {
    if (!container) return;
    const readings = config.readings || [];
    const threshold = Number(config.threshold ?? 0.5);
    const animateLine = Boolean(config.animate);

    const legendItems = [
      { label: "Probabilitas Kelayakan Air", color: "#0F6B73", locked: true },
      { label: `Batas Peringatan Dini (${(threshold * 100).toFixed(0)}%)`, color: "#B4690E", dashed: true, locked: true },
      { label: "Aman (1)", color: "#137A55", locked: true },
      { label: "Insiden Kontaminasi (0)", color: "#B9382C", locked: true },
    ];
    const { wrap, svgHolder, tooltip } = createShell(container, legendItems);

    const W = Math.max(580, container.clientWidth || 720);
    const H = config.height || 265;
    const pad = { top: 18, right: 20, bottom: 38, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "hydro-svg-chart" });
    const yScale = (p) => pad.top + plotH - p * plotH;
    const yThresh = yScale(threshold);

    svg.appendChild(svgEl("rect", { x: pad.left, y: pad.top, width: plotW, height: Math.max(0, yThresh - pad.top), fill: "rgba(19, 122, 85, 0.06)" }));
    svg.appendChild(svgEl("rect", { x: pad.left, y: yThresh, width: plotW, height: Math.max(0, pad.top + plotH - yThresh), fill: "rgba(185, 56, 44, 0.05)" }));

    [0, 0.25, 0.5, 0.75, 1].forEach((p) => {
      const y = yScale(p);
      svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: "#E4E8E5", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", class: "hydro-axis-text" }, `${Math.round(p * 100)}%`));
    });
    svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top + plotH, x2: W - pad.right, y2: pad.top + plotH, stroke: "#CDD5D0", "stroke-width": 1.2 }));
    svg.appendChild(svgEl("line", { x1: pad.left, y1: yThresh, x2: W - pad.right, y2: yThresh, stroke: "#B4690E", "stroke-width": 1.5, "stroke-dasharray": "5 4" }));

    if (readings.length > 0) {
      const maxSlots = Math.max(readings.length - 1, 1);
      const xScale = (idx) => (readings.length === 1 ? pad.left + plotW / 2 : pad.left + (idx / maxSlots) * plotW);
      const pts = readings.map((r, idx) => ({
        x: xScale(idx),
        y: yScale(Number(r.prob_safe || 0)),
        raw: r,
      }));

      if (pts.length > 1) {
        const dLine = buildLinearPath(pts);
        svg.appendChild(
          svgEl("path", {
            d: `${dLine} L ${pts[pts.length - 1].x.toFixed(2)} ${(pad.top + plotH).toFixed(2)} L ${pts[0].x.toFixed(2)} ${(pad.top + plotH).toFixed(2)} Z`,
            fill: "rgba(15, 107, 115, 0.08)",
          })
        );
        const pathEl = svgEl("path", { d: dLine, fill: "none", stroke: "#0F6B73", "stroke-width": 2.2, "stroke-linejoin": "round" });
        if (animateLine) {
          animateStrokeDraw(pathEl, 600, 0);
        }
        svg.appendChild(pathEl);
      }

      const tickStep = Math.max(1, Math.floor(readings.length / 8));
      pts.forEach((pt, idx) => {
        const r = pt.raw;
        const isLast = idx === pts.length - 1;
        const color = r.prediction === 1 ? "#137A55" : "#B9382C";
        if (isLast) {
          svg.appendChild(svgEl("circle", { cx: pt.x, cy: pt.y, r: 9, fill: color, opacity: 0.2 }));
        }
        const dot = svgEl("circle", {
          cx: pt.x,
          cy: pt.y,
          r: isLast ? 5 : 3.6,
          fill: color,
          stroke: "#FFFFFF",
          "stroke-width": 1.4,
          style: "cursor:pointer",
        });

        if (idx % tickStep === 0 || isLast) {
          svg.appendChild(svgEl("text", { x: pt.x, y: pad.top + plotH + 16, "text-anchor": "middle", class: "hydro-axis-text" }, `#${r.tickNum}`));
        }

        dot.addEventListener("mousemove", (ev) => {
          const topEx = r.top_exceedances?.[0];
          const exText = topEx ? `${topEx.label}: ${topEx.value} ${topEx.unit}` : "Semua di bawah batas";
          positionTooltip(
            wrap,
            tooltip,
            ev.clientX,
            ev.clientY,
            `<div class="tip-title">Tick #${r.tickNum} (Baris Dataset #${r.dataset_row})</div>
             <div class="tip-row"><span class="tip-dot" style="background:${color}"></span><span>Status</span><strong>${r.label} (${(r.prob_safe * 100).toFixed(1)}%)</strong></div>
             <div class="tip-row"><span class="tip-dot" style="background:#7C878D"></span><span>Pemicu Utama</span><strong>${escapeHtml(exText)}</strong></div>`
          );
        });
        dot.addEventListener("mouseleave", () => hideTooltip(tooltip));
        svg.appendChild(dot);
      });
    }

    svg.appendChild(svgEl("text", { x: pad.left + plotW / 2, y: H - 5, "text-anchor": "middle", class: "hydro-axis-title" }, "Urutan Pembacaan Sensor (Window Rolling 25 Tick)"));
    svgHolder.appendChild(svg);
  }

  window.HydroCharts = {
    renderLineChart,
    renderDonutChart,
    renderGroupedBarChart,
    renderDivergingBarChart,
    renderHistogramChart,
    renderDualDistributionChart,
    renderComparisonProfileChart,
    renderSigmoidDecisionChart,
    renderScorePositionChart,
    renderBatchSigmoidScatterChart,
    renderHorizontalPercentBarChart,
    renderTrajectoryStepChart,
    renderTelemetryLineChart,
  };
})();
