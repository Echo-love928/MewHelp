(() => {
  const { api, node } = window.MewAdmin;
  const byId = id => document.getElementById(id);
  const endpoint = "/api/rag-eval";
  const jobPath = "/api/jobs/eval-rag";
  const strategies = { vector: "向量", bm25: "BM25", hybrid: "混合", hybrid_rerank: "混合 + 重排" };
  const buckets = { A_policy: "A 政策", B_model: "B 型号", C_colloquial: "C 口语", E_multi: "E 跨文档" };
  const metrics = { mrr: "MRR", recall_at_5: "Recall@5", evidence: "证据覆盖度" };
  const states = { idle: "尚未从后台启动", running: "评估运行中", stopping: "正在停止", succeeded: "评估完成", failed: "评估失败", stopped: "评估已停止" };
  const statuses = ["未解决", "已解决", "无需解决"];
  const pct = value => Number.isFinite(value) ? `${(100 * value).toFixed(1)}%` : "—";
  const decimal = value => Number.isFinite(value) ? value.toFixed(3) : "—";
  let report;
  let filter = null;
  let page = 1;
  let caseRequest = 0;
  let timer;
  let launching = false;

  function notice(message, error = false) {
    const target = byId("report-status");
    target.hidden = !message;
    target.textContent = message || "";
    target.classList.toggle("error", error);
  }

  function metricValue(strategy, bucket, metric) {
    return metric === "evidence" ? report.evidence_coverage[strategy]?.[bucket] : report.retrieval[strategy]?.[bucket]?.[metric];
  }

  function chart() {
    const metric = byId("retrieval-metric").value;
    const key = node("div", null, "strategy-key");
    for (const [strategy, label] of Object.entries(strategies)) key.append(node("span", label, `strategy-label series-${strategy}`));
    const groups = node("div", null, "bar-groups");
    const format = metric === "mrr" ? decimal : pct;
    for (const [bucket, label] of Object.entries(buckets)) {
      const group = node("section", null, "bar-group");
      const board = node("div", null, "bar-board");
      for (const [strategy, strategyLabel] of Object.entries(strategies)) {
        const value = metricValue(strategy, bucket, metric);
        const bar = node("div", null, `bar-column series-${strategy}`);
        bar.classList.toggle("empty", !Number.isFinite(value));
        bar.classList.toggle("high", value >= .84);
        bar.style.setProperty("--value", `${100 * (value ?? 0)}%`);
        bar.setAttribute("role", "img");
        bar.setAttribute("aria-label", `${label} ${strategyLabel} ${metrics[metric]} ${format(value)}`);
        bar.title = bar.getAttribute("aria-label");
        bar.append(node("span", format(value), "bar-label"));
        board.append(bar);
      }
      group.append(board, node("h3", label));
      groups.append(group);
    }
    byId("retrieval-chart").replaceChildren(key, groups);
    const descriptions = {
      mrr: "看预期章节排在多前。跨文档题按各证据组首个命中的名次分开计分。",
      recall_at_5: "看预期章节是否进入前五条。跨文档题按命中的证据组比例计分。",
      evidence: "看前十条证据原文能覆盖多少标准要点。",
    };
    byId("retrieval-caption").textContent = descriptions[metric];
  }

  function renderKpis() {
    const gain = report.colloquial_mrr_gain;
    const kpis = [
      ["最佳整体 MRR", decimal(report.best?.mrr), strategies[report.best?.strategy]],
      ["口语桶 MRR 变化", Number.isFinite(gain) ? `${gain >= 0 ? "+" : ""}${decimal(gain)}` : "—", "混合 + 重排对比向量"],
      ["答案覆盖度", pct(report.generation?.answer_coverage?.hybrid_rerank?.overall), "混合 + 重排"],
      ["库外拒答率", pct(report.generation?.refusal_rate), report.generation?.refusal_n != null ? `${report.generation.refusal_n} 道已评题` : ""],
    ];
    byId("rag-kpis").replaceChildren(...kpis.map(([label, value, hint]) => {
      const item = node("div");
      item.append(node("dt", label), node("dd", value));
      if (hint) item.append(node("small", hint, "muted"));
      return item;
    }));
  }

  function meter(label, value, series = "") {
    const row = node("div", null, "meter-row " + series);
    const track = node("span", null, "meter-track");
    const fill = node("span", null, "meter-fill");
    fill.style.setProperty("--value", `${100 * (value ?? 0)}%`);
    track.setAttribute("aria-hidden", "true");
    track.append(fill);
    row.append(node("span", label), track, node("strong", pct(value)));
    return row;
  }

  function generation() {
    const target = byId("generation-metrics");
    const status = byId("generation-status");
    const data = report.generation;
    status.hidden = Boolean(data) && report.generation_state === "finished";
    const stopped = ["failed", "stopped"].includes(report.job.state);
    status.textContent = report.generation_state === "running" && !stopped
      ? (data ? `本轮已处理 ${data.completed} / ${data.scheduled} 项。下方为当前结果。` : "本轮生成指标尚未写入，检索结果已就绪。")
      : (report.meta.generation_blocker === 402 ? "模型账户余额不足，本轮仅保留已取得的生成结果。" : "本轮生成评估未取得全部结果。");
    target.replaceChildren();
    if (!data) return;
    const coverage = node("section");
    coverage.append(node("h3", "答案覆盖度"));
    for (const [strategy, label] of Object.entries(strategies)) coverage.append(meter(label, data.answer_coverage?.[strategy]?.overall, `series-${strategy}`));
    const faith = node("section");
    faith.append(node("h3", "混合 + 重排忠实度"));
    for (const [bucket, label] of Object.entries(buckets)) faith.append(meter(label, data.faithfulness?.[bucket]));
    const refusal = node("section");
    const ring = node("div", null, "refusal-ring");
    ring.style.setProperty("--value", `${100 * (data.refusal_rate ?? 0)}%`);
    ring.append(node("strong", pct(data.refusal_rate)));
    refusal.append(node("h3", "库外拒答率"), ring);
    target.append(coverage, faith, refusal);
  }

  function table() {
    const table = node("table");
    table.createCaption().textContent = report.meta.answer_coverage_protocol || "四策略分桶及总体结果";
    const header = table.createTHead().insertRow();
    for (const text of ["策略", "题目分桶", "检索计分题数", "MRR", "Recall@5", "证据覆盖度", "答案覆盖度"]) {
      const cell = node("th", text);
      cell.scope = "col";
      header.append(cell);
    }
    const body = table.createTBody();
    for (const [bucket, label] of Object.entries({ overall: "总体", ...buckets })) {
      for (const [index, [strategy, strategyLabel]] of Object.entries(strategies).entries()) {
        const row = body.insertRow();
        row.classList.toggle("best", bucket === "overall" && report.best?.strategy === strategy);
        row.classList.toggle("bucket-start", index === 0);
        const name = node("th", strategyLabel);
        name.scope = "row";
        row.append(name);
        for (const value of [label, report.retrieval[strategy]?.[bucket]?.n ?? "—", decimal(metricValue(strategy, bucket, "mrr")), pct(metricValue(strategy, bucket, "recall_at_5")), pct(metricValue(strategy, bucket, "evidence")), pct(report.generation?.answer_coverage?.[strategy]?.[bucket])]) {
          row.append(node("td", value));
        }
      }
    }
    byId("detail-table").replaceChildren(table);
  }

  function caseCard(item, editable = false) {
    const card = node("article", null, "fcase");
    const heading = node("div", null, "item-title");
    heading.append(node("h3", `${item.eval_id} · ${item.query}`));
    if (editable) heading.append(node("span", item.status, "pill"));
    card.append(heading, node("p", item.answer, "case-answer"), node("p", `裁判理由 · ${item.reason}`, "muted"));
    if (item.citations?.length) {
      const used = new Set(Array.from(item.answer.matchAll(/\[(\d+)\]/g), match => Number(match[1])));
      const evidence = node("details");
      evidence.append(node("summary", `证据快照 · ${item.citations.length} 条`));
      item.citations.forEach((entry, index) => {
        const n = entry.n ?? index + 1;
        const part = node("section", null, `case-evidence${used.has(n) ? " cited" : ""}`);
        part.append(node("h3", `[${n}] ${entry.section_path || entry.question}${used.has(n) ? " · 已引用" : ""}`));
        part.append(node("p", entry.answer));
        evidence.append(part);
      });
      card.append(evidence);
    }
    if (editable) appendDisposition(card, item);
    return card;
  }

  function appendDisposition(card, item) {
    card.append(node("p", `判出 ${item.seen_count} 次${item.resolved_at && item.status === statuses[0] ? " · 复发" : ""}`, "muted"));
    if (item.resolution) card.append(node("p", `${item.status === statuses[1] ? "怎么解决的" : "为什么不用改"} · ${item.resolution}`));
    const actions = node("div", null, "ledger-actions");
    const form = node("form");
    form.hidden = true;
    const label = node("label", "处置说明");
    const description = node("textarea");
    description.required = true;
    description.maxLength = 300;
    label.append(description);
    const submit = node("button");
    submit.type = "submit";
    const error = node("p", "", "muted");
    error.setAttribute("role", "status");
    form.append(label, submit);
    let selected;
    async function change(status, resolution) {
      const controls = Array.from(card.querySelectorAll("button"));
      controls.forEach(button => { button.disabled = true; });
      error.textContent = "";
      try {
        await api(`${endpoint}/faith-cases/${item.id}/status`, "POST", {status, resolution});
        await Promise.all([loadCases(), refreshReport()]);
      } catch (failure) {
        error.textContent = failure.message;
      } finally {
        controls.forEach(button => { button.disabled = false; });
      }
    }
    for (const status of statuses.filter(status => status !== item.status)) {
      const button = node("button", status === statuses[0] ? "退回未解决" : status);
      button.type = "button";
      button.addEventListener("click", () => {
        if (status === statuses[0]) change(status, null);
        else {
          selected = status;
          form.hidden = false;
          submit.textContent = `标为${status}`;
          description.focus();
        }
      });
      actions.append(button);
    }
    form.addEventListener("submit", event => {
      event.preventDefault();
      const resolution = description.value.trim();
      if (resolution) change(selected, resolution);
      else error.textContent = "请填写处置说明";
    });
    card.append(actions, form, error);
  }

  function rates() {
    const data = report?.hallucination;
    const count = data?.ledger ? Object.values(data.ledger).reduce((sum, value) => sum + value, 0) : null;
    const detail = (rate, total) => Number.isFinite(rate) ? `${pct(rate)}（${total}/${data.size}）` : "—";
    byId("hallucination-rates").replaceChildren(
      node("span", `本轮裁判判出率 ${detail(data?.judge_rate, data?.judged)}`),
      node("span", `本轮人工确认幻觉率 ${detail(data?.confirmed_rate, data?.confirmed)}`),
      node("span", `台账累计 ${count ?? "—"} 条`, "muted"),
    );
  }

  async function loadCases() {
    const request = ++caseRequest;
    const url = new URLSearchParams({page, size: 8});
    if (filter) url.set("status", filter);
    try {
      const data = await api(`${endpoint}/faith-cases?${url}`);
      if (request !== caseRequest) return;
      const pages = Math.max(1, Math.ceil(data.total / data.size));
      if (page > pages) { page = pages; return loadCases(); }
      const target = byId("ledger-cases");
      target.replaceChildren(...(data.items.length ? data.items.map(item => caseCard(item, true)) : [node("p", "该状态下暂无个案。", "muted")]));
      byId("case-tabs").replaceChildren(...[null, ...statuses].map(status => {
        const total = status ? data.counts[status] : Object.values(data.counts).reduce((a, b) => a + b, 0);
        const button = node("button", `${status || "全部"} ${total}`);
        button.type = "button";
        button.setAttribute("aria-pressed", String(filter === status));
        button.onclick = () => { filter = status; page = 1; loadCases(); };
        return button;
      }));
      byId("case-prev").disabled = page <= 1;
      byId("case-next").disabled = page >= pages;
      byId("case-page").textContent = `${page} / ${pages} 页`;
    } catch (error) {
      if (request === caseRequest) {
        byId("ledger-cases").replaceChildren(node("p", error.message, "notice error"));
        byId("case-prev").disabled = byId("case-next").disabled = true;
      }
    }
  }

  function updateJob(job) {
    const running = ["running", "stopping"].includes(job.state);
    const button = byId("run-assessment");
    button.disabled = running || launching || !job.available;
    button.textContent = running ? "评估运行中…" : "重跑 RAG 评估";
    const log = byId("job-log");
    log.hidden = !job.log && job.state === "idle";
    if (running) log.open = true;
    const label = job.state === "idle" && job.log ? "上次运行" : states[job.state] || job.state;
    byId("job-summary").textContent = `评估日志 · ${label}`;
    const output = byId("job-output");
    const bottom = output.scrollHeight - output.scrollTop - output.clientHeight < 25;
    output.textContent = job.log || "等待作业输出…";
    if (bottom) output.scrollTop = output.scrollHeight;
    return running;
  }

  async function refreshReport() {
    try {
      report = await api(`${endpoint}/overview`);
      const running = updateJob(report.job);
      if (running) schedulePoll();
      byId("report").hidden = !report.present;
      rates();
      if (!report.present) {
        byId("report-meta").textContent = "暂无可读取的报告";
        notice("点击「重跑 RAG 评估」生成第一份报告。");
        return;
      }
      const meta = report.meta;
      const timestamp = new Intl.DateTimeFormat("zh-CN", {dateStyle: "medium", timeStyle: "short", timeZone: "Asia/Shanghai"});
      const date = new Date(meta.run_at);
      byId("report-meta").textContent = `${meta.dataset_size} 题 · ${meta.knowledge_chunks} 块 · ${meta.embed_model} / ${meta.rerank_model} / ${meta.judge_model}${Number.isNaN(date.valueOf()) ? "" : ` · ${timestamp.format(date)}`}`;
      const failures = Object.values(meta.failures || {}).reduce((sum, value) => sum + value, 0);
      notice(failures ? `本轮有 ${failures} 次调用失败，相关结果已略过。` : "");
      renderKpis(); chart(); generation(); table();
      const flagged = meta.annotation_issues || [];
      byId("annotations").hidden = !flagged.length;
      byId("annotation-title").textContent = `${flagged.length} 道争议题 · 未计入得分`;
      byId("annotation-list").replaceChildren(...flagged.map(item => node("li", `${item.id} · ${item.reason}`)));
      const cases = report.generation?.faithfulness_cases || [];
      byId("run-cases").hidden = !report.generation;
      byId("run-case-title").textContent = `本轮编造个案 · ${cases.length} 条`;
      byId("run-case-list").replaceChildren(...(cases.length ? cases.map(item => caseCard(item)) : [node("p", "本轮未判出编造个案。", "muted")]));
    } catch (error) {
      notice(error.message, true);
    }
  }

  function schedulePoll() {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      try {
        if (updateJob(await api(jobPath))) schedulePoll();
        else await Promise.all([refreshReport(), loadCases()]);
      } catch (error) {
        notice(error.message, true);
        schedulePoll();
      }
    }, 2200);
  }

  byId("run-assessment").onclick = async () => {
    if (launching || !confirm("重跑会调用上游模型，耗时数分钟。现在开始吗？")) return;
    launching = true;
    byId("run-assessment").disabled = true;
    try {
      const job = await api(jobPath, "POST");
      updateJob(job);
      schedulePoll();
    } catch (error) {
      notice(error.message, true);
    } finally {
      launching = false;
      if (byId("run-assessment").textContent === "重跑 RAG 评估") byId("run-assessment").disabled = false;
    }
  };
  byId("retrieval-metric").onchange = chart;
  byId("case-prev").onclick = () => { page--; loadCases(); };
  byId("case-next").onclick = () => { page++; loadCases(); };
  refreshReport();
  loadCases();
})();
