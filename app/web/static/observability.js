(() => {
  const {api, node} = window.MewAdmin;
  const panels = [...document.querySelectorAll("[data-report]")];
  const failure = document.querySelector("#overview-error");
  const running = (job) => ["running", "stopping"].includes(job.state);
  const number = new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 1});
  const percent = (value) => `${(100 * value).toFixed(1)}%`;
  const metric = (value) => value == null ? "—" : Number(value).toFixed(4);
  const timestamp = (value) => value?.replace("T", " ").slice(0, 19) || "—";
  const costTime = new Intl.DateTimeFormat("zh-CN", {
    timeZone: "Asia/Shanghai", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
  });
  let timer;
  let refreshId = 0;

  function table(label, columns, rows) {
    const container = node("div", null, "flywheel-table");
    container.tabIndex = 0;
    container.setAttribute("role", "region");
    container.setAttribute("aria-label", label);
    const data = node("table");
    const head = node("thead");
    const headerRow = node("tr");
    for (const title of columns) {
      const heading = node("th", title);
      heading.scope = "col";
      headerRow.append(heading);
    }
    head.append(headerRow);
    const body = node("tbody");
    for (const row of rows) {
      const line = node("tr");
      row.forEach((value, index) => {
        const cell = node(index === 0 ? "th" : "td");
        if (index === 0) cell.scope = "row";
        cell.append(value);
        line.append(cell);
      });
      body.append(line);
    }
    data.append(head, body);
    container.append(data);
    return container;
  }

  function costs(data) {
    const report = data.report;
    if (!data.present || !report?.rows?.length) {
      return [node("p", "暂无意图成本数据。请先完成几轮对话，再重跑统计。", "muted")];
    }
    const rows = report.rows;
    const highest = rows[0];
    let highestAverage = highest;
    let tokens = 0;
    let requests = 0;
    for (const row of rows) {
      tokens += row.tokens;
      requests += row.count;
      if (row.average_tokens > highestAverage.average_tokens) highestAverage = row;
    }

    const end = report.to ? new Date(report.to) : null;
    const endLabel = end && Number.isFinite(end.getTime()) ? costTime.format(end).replace("/", "-") : "—";
    const overview = node("dl", null, "cost-overview");
    for (const [label, value, note] of [
      ["用量最高意图", tokens ? highest.intent : "—", tokens ? `占 ${percent(highest.share)} · 平均 ${number.format(highest.average_tokens)} token` : "该时段总用量为 0"],
      ["总 token", number.format(tokens), `${number.format(requests)} 次请求 · 最近 ${report.days} 天`],
      ["意图数", number.format(rows.length), "该时段有链路的意图"],
      ["统计截至", endLabel, "北京时间"],
    ]) {
      const card = node("div", null, "cost-card");
      card.append(node("dt", label), node("dd", value, "cost-value"), node("dd", note, "cost-note"));
      overview.append(card);
    }

    const distribution = node("section", null, "cost-section");
    const distributionTitle = node("h3", "token 用量占比");
    distributionTitle.id = "cost-distribution-title";
    distribution.setAttribute("aria-labelledby", distributionTitle.id);
    const list = node("ul", null, "cost-distribution");
    for (const row of rows) {
      const item = node("li", null, "cost-intent");
      const label = node("div", null, "cost-intent-label");
      label.append(node("strong", row.intent),
        node("span", `${number.format(row.count)} 次 · 平均 ${number.format(row.average_tokens)} token`, "cost-note"));
      const line = node("div", null, "cost-intent-line");
      line.append(label, node("span", `${percent(row.share)} · ${number.format(row.tokens)} token`, "cost-intent-total"));
      const track = node("div", null, "cost-track");
      track.setAttribute("aria-hidden", "true");
      const fill = node("div", null, "cost-fill");
      fill.style.width = `${100 * row.share}%`;
      track.append(fill);
      item.append(line, track);
      list.append(item);
    }
    distribution.append(distributionTitle, list);

    const details = node("section", null, "cost-section");
    const detailsTitle = node("h3", "意图明细");
    detailsTitle.id = "cost-details-title";
    details.setAttribute("aria-labelledby", detailsTitle.id);
    details.append(detailsTitle, table("按意图统计 token", ["意图", "请求数", "总 token", "平均 token", "占比"], rows.map(row => [
        row.intent, number.format(row.count), number.format(row.tokens), number.format(row.average_tokens), percent(row.share),
      ])));

    const sections = [overview, distribution, details];
    if (highestAverage !== highest && highestAverage.average_tokens > highest.average_tokens) {
      const insight = node("p", null, "cost-insight");
      insight.append(node("strong", "单次用量最高"),
        ` ${highestAverage.intent}平均 ${number.format(highestAverage.average_tokens)} token，共 ${number.format(highestAverage.count)} 次请求。`);
      sections.push(insight);
    }
    return sections;
  }

  function delta(value, previous) {
    const text = node("span", metric(value));
    if (value != null && previous != null) {
      const movement = value > previous ? "↑" : value < previous ? "⚠ ↓" : "→";
      if (value < previous) text.className = "drop";
      text.append(` ${movement}`);
      text.setAttribute("aria-label", `${metric(value)}，${value > previous ? "上涨" : value < previous ? "下滑" : "持平"}`);
    }
    return text;
  }

  function evaluation(data) {
    if (data.error) return [node("p", data.error, "notice error")];
    if (!data.present) return [node("p", "暂无评估记录。运行一轮飞轮评估后可查看首个结果。", "muted")];
    const fields = Object.keys(data.metric_labels);
    const rows = data.runs.map((run, i) => [(`#${run.id}`), timestamp(run.created_at), run.triggered_by, String(run.dataset_size),
      ...fields.map(key => delta(run.metrics[key], data.runs[i + 1]?.metrics[key]))]);
    const latest = data.runs[0].metrics;
    return [node("p", `最新 ${data.runs.length} 轮 · 箭头表示相对上一轮的变化`, "muted"),
      table("飞轮评估趋势", ["轮次", "运行时间", "触发", "题数", ...Object.values(data.metric_labels)], rows),
      ...(latest.retrieval_source ? [node("p", `最新一轮 · ${latest.retrieval_source} · ${latest.answer_model}`, "muted")] : []),
      ...(latest.retrieval_missing?.length ? [node("p", `检索快照缺失 ${latest.retrieval_missing.length} 题。`, "notice")] : []),
      ...(latest.faithfulness_n == null ? [] : [node("p", `最新一轮评分样本为忠实度 ${latest.faithfulness_n} 题、拒答率 ${latest.refusal_n} 题。可答题被拦截 ${latest.answerable_refused} 题，上游失败 ${latest.failure_count ?? 0} 题。`, "muted")])];
  }

  function plot(canvas, scan, selected) {
    const scale = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height || !scan.length) return;
    canvas.width = width * scale;
    canvas.height = height * scale;
    const context = canvas.getContext("2d");
    context.scale(scale, scale);
    const x = (value) => 38 + value * (width - 55);
    const low = Math.min(0, ...scan.map(row => row.youden_j));
    const y = (value) => height - 28 - (value - low) / (1 - low) * (height - 44);
    context.font = "12px system-ui";
    context.fillStyle = "#34262e";
    context.strokeStyle = "#dfb793";
    for (const tick of [0, .5, 1]) {
      context.fillText(tick.toFixed(1), 5, y(tick) + 4);
      context.fillText(tick.toFixed(1), x(tick) - 8, height - 7);
      context.beginPath();
      context.moveTo(x(0), y(tick));
      context.lineTo(x(1), y(tick));
      context.stroke();
    }
    context.lineWidth = 2;
    for (const [key, color] of [["tpr", "#286751"], ["fpr", "#922b43"], ["youden_j", "#483a89"]]) {
      context.strokeStyle = color;
      context.beginPath();
      for (const [i, row] of scan.entries()) context[i ? "lineTo" : "moveTo"](x(row.threshold), y(row[key]));
      context.stroke();
    }
    context.strokeStyle = "#34262e";
    context.setLineDash([4, 4]);
    context.beginPath();
    context.moveTo(x(selected), y(1));
    context.lineTo(x(selected), height - 28);
    context.stroke();
  }

  function calibration(data) {
    const active = data.active_threshold.toFixed(2);
    const values = node("div", null, "calibration-values");
    values.append(node("span", `在用阈值 ${active}`, "pill"));
    if (!data.present) return [values, node("p", "暂无校准结果。运行阈值校准可比较可答题与应拒题的分数分布。", "muted")];
    const report = data.report;
    const recommendation = report.recommended_threshold.toFixed(2);
    values.append(node("span", `推荐阈值 ${recommendation}`, "pill"), node("span", `Youden J ${metric(report.youden_j)}`, "pill"));
    const distribution = [["可答（A/B/C）", report.distribution.answerable], ["应拒（D）", report.distribution.absent]];
    const chart = node("canvas", null, "calibration-chart");
    chart.setAttribute("role", "img");
    chart.setAttribute("aria-label", `阈值扫描曲线，推荐阈值 ${recommendation}。完整数据见下方。`);
    requestAnimationFrame(() => plot(chart, report.scan, report.recommended_threshold));
    const scan = node("details", null, "calibration-scan");
    scan.append(node("summary", "查看完整阈值扫描数据"), table("阈值扫描数据", ["阈值", "可答通过率", "应拒放行率", "Youden J"],
      report.scan.map(row => [row.threshold.toFixed(2), percent(row.tpr), percent(row.fpr), metric(row.youden_j)])));
    return [values, ...(Math.abs(data.active_threshold - report.recommended_threshold) > 1e-9
      ? [node("p", "推荐阈值与在用值有差异。请将推荐值回填 app/config.py，并检查环境变量覆盖。", "notice")] : []),
    node("p", `${report.data_source} · ${report.dataset}`, "muted"),
    table("证据置信度分布", ["分组", "题数", "最小值", "P25", "P50", "P75", "最大值"], distribution.map(([label, row]) => [
      label, String(row.count), ...["min", "p25", "p50", "p75", "max"].map(key => metric(row[key])),
    ])), chart, node("p", "绿线 可答通过率 · 红线 应拒放行率 · 紫线 Youden J · 虚线 推荐阈值", "calibration-legend muted"), scan];
  }

  const render = {cost: costs, evaluation, calibration};
  const states = {idle: "", running: "正在运行…", stopping: "正在停止…", succeeded: "运行完成，报表已刷新。",
    failed: "运行失败，请查看作业日志后重试。", stopped: "运行已停止。"};

  async function refresh() {
    const request = ++refreshId;
    clearTimeout(timer);
    try {
      const overview = await api("/api/observability/overview");
      if (request !== refreshId) return;
      failure.hidden = true;
      let busy = false;
      for (const panel of panels) {
        const key = panel.dataset.report;
        const {job, ...data} = overview[key];
        const content = panel.querySelector(".report-content");
        const stamp = JSON.stringify(data);
        if (content.dataset.stamp !== stamp) {
          content.replaceChildren(...render[key](data));
          content.dataset.stamp = stamp;
        }
        const button = panel.querySelector("button");
        button.disabled = !job.available || running(job);
        panel.querySelector(".report-job-status").textContent = states[job.state];
        const log = panel.querySelector(".report-job");
        const output = log.querySelector("pre");
        log.hidden = !job.log;
        if (output.textContent !== job.log) {
          output.textContent = job.log;
          output.scrollTop = output.scrollHeight;
        }
        if (running(job)) { busy = true; log.open = true; }
        button.onclick = async () => {
          if (job.heavy && !window.confirm(`确定运行${job.label}？这项作业可能需要几分钟。`)) return;
          button.disabled = true;
          try { await api(`/api/jobs/${job.name}`, "POST"); }
          catch (error) { window.alert(error.message); }
          await refresh();
        };
      }
      if (busy) timer = setTimeout(refresh, 1500);
    } catch (error) {
      if (request !== refreshId) return;
      failure.textContent = error.message;
      failure.hidden = false;
      timer = setTimeout(refresh, 4000);
    }
  }

  window.addEventListener("resize", () => {
    const canvas = document.querySelector(".calibration-chart");
    if (!canvas) return;
    const {report} = JSON.parse(canvas.parentElement.dataset.stamp);
    plot(canvas, report.scan, report.recommended_threshold);
  });
  void refresh();
})();
