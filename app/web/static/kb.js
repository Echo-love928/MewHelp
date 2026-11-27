(() => {
  const {api, node} = window.MewAdmin;
  const $ = id => document.getElementById(id);
  const jobAreas = {
    "kb-preview": "material-jobs", "kb-build": "material-jobs",
    "seed-conv": "mining-jobs", "kb-mine": "mining-jobs",
    "kb-vectorize": "vector-jobs", "kb-reset": "vector-jobs",
  };
  const phase = {
    idle: "待运行", running: "运行中", stopping: "正在停止", stopped: "已停止",
    succeeded: "运行成功", failed: "运行失败",
  };
  const stagingPhase = {extracted: "待去重", kept: "保留", discarded: "丢弃"};
  const featureLabels = {recursive: "递归切分", sentence_overlap: "句末重叠", table_split: "表格按行拆"};
  const contentTypes = {policy: "政策", manual: "手册", faq: "常见问题", spec: "商品规格", mined: "对话问答"};
  const cards = new Map();
  let stagingCursor = null;
  let stagingVersion = 0;
  let stockVersion = 0;
  let documentVersion = 0;
  let documentBusy = false;
  const example = [
    "# 配送政策", "", "## [关键] 标准配送费用", "",
    "单笔订单满 99 元包邮，未满收取 10 元运费，偏远地区另计。", "",
    "## 配送服务说明", "", "| 方式 | 说明 |", "| --- | --- |",
    "| 标准配送 | 运费以下单页显示为准 |", "| 偏远地区 | 请核对地址后查看实际运费 |",
  ].join("\n");

  function notice(id, message = "", isError = false) {
    const target = $(id);
    target.textContent = message;
    target.hidden = !message;
    target.classList.toggle("error", isError);
  }

  function empty(message) {
    return node("p", message, "muted");
  }

  function pill(text, state = "") {
    return node("span", text, "pill " + state);
  }

  function featureText(flags) {
    const names = Object.keys(featureLabels).filter(key => flags[key]).map(key => featureLabels[key]);
    return names.length ? names.join(" · ") : "按标题切分";
  }

  function itemTitle(item, question, flag) {
    const title = node("header", null, "item-title");
    title.append(node("h3", question));
    if (flag) title.append(flag);
    item.append(title);
  }

  function renderChunks(data, label) {
    const items = node("div", null, "result-list");
    items.append(empty(label + " · " + data.chunks.length + " 块 · " + featureText(data.features)));
    for (const chunk of data.chunks) {
      const item = node("article", null, "item");
      const duplicate = chunk.duplicate === null ? pill("查重读不到", "neutral") :
        chunk.duplicate ? pill("重复", "warning") : pill("可录入");
      itemTitle(item, chunk.questions, duplicate);
      item.append(node("p", [
        chunk.section_path || "未分节", chunk.length + " 字",
        chunk.is_key_clause && "关键条款", chunk.is_table && "表格块",
      ].filter(Boolean).join(" · ")));
      item.append(node("pre", chunk.answer, "answer"));
      items.append(item);
    }
    $("chunk-preview").replaceChildren(items);
  }

  function renderStock(stock) {
    for (const key of ["total", "pending", "milvus", "key_clauses"]) {
      $("metric-" + key).textContent = stock[key] ?? "读不到";
    }
    const status = $("metric-consistent");
    status.textContent = stock.consistent == null ? "读不到" : stock.consistent ? "一致" : "对不上";
    status.className = "pill " + (stock.consistent == null ? "neutral" : stock.consistent ? "" : "warning");
    for (const key of ["pending", "done", "milvus"]) $("vector-" + key).textContent = stock[key] ?? "读不到";
  }

  function renderSources(sources) {
    $("sources").replaceChildren(...sources.map(source => {
      const row = node("article", null, "source-row");
      const info = node("div");
      info.append(node("h3", source.filename), node("p", source.error ||
        [contentTypes[source.content_type], source.chunks + " 块", source.key_clauses + " 条关键", featureText(source.features)].join(" · ")));
      const preview = node("button", "看切块");
      preview.type = "button";
      preview.disabled = Boolean(source.error);
      preview.addEventListener("click", () => documentAction({filename: source.filename}));
      row.append(info, preview);
      return row;
    }));
  }

  function renderRecent(rows) {
    const target = $("recent-rows");
    if (!rows?.length) {
      target.replaceChildren(empty(rows ? "暂无知识块" : "最近入库暂时读不到"));
      return;
    }
    target.replaceChildren(...rows.map(row => {
      const item = node("article", null, "item");
      const done = row.vectorize_status === "done";
      itemTitle(item, row.questions, done ? pill("已向量化") : pill("待向量化", "warning"));
      item.append(node("p", ["#" + row.id, row.section_path || row.category, row.is_key_clause && "关键条款"].filter(Boolean).join(" · ")));
      return item;
    }));
  }

  async function refresh() {
    const version = ++stockVersion;
    $("refresh").disabled = true;
    try {
      const data = await api("/api/kb/overview");
      if (version !== stockVersion) return;
      renderStock(data.inventory);
      renderSources(data.sources);
      renderRecent(data.recent);
      for (const count of document.querySelectorAll("[data-staging]")) {
        count.textContent = data.staging?.[count.dataset.staging] ?? "读不到";
      }
      for (const job of data.jobs) if (jobAreas[job.name]) mountJob(job);
      if ($("staging-details").open) loadStaging();
      notice("refresh-note");
    } catch (error) {
      if (version === stockVersion) notice("refresh-note", error.message, true);
    } finally {
      if (version === stockVersion) $("refresh").disabled = false;
    }
  }

  function documentInput() {
    return {markdown: $("markdown").value, content_type: $("content-type").value};
  }

  async function documentAction(payload, ingest = false) {
    if (documentBusy) return;
    documentBusy = true;
    const version = ++documentVersion;
    for (const id of ["preview-button", "ingest-button"]) $(id).disabled = true;
    if (payload.filename) $("ingest").scrollIntoView({block: "start"});
    notice("document-note", ingest ? "正在录入知识…" : "正在生成切块…");
    try {
      const data = await api(ingest ? "/api/kb/ingest" : "/api/kb/preview", "POST", payload);
      if (version === documentVersion) {
        renderChunks(data, payload.filename || "Markdown 正文");
        notice("document-note", ingest ?
          "已入库 " + data.inserted + " 块，更新 " + (data.refreshed || 0) + " 块，跳过 " + data.skipped + " 块，补齐向量 " + data.vectorized + " 块。" :
          "预览已更新。");
      }
      if (ingest) refresh();
    } catch (error) {
      if (version === documentVersion) {
        if (error.detail?.chunks) renderChunks(error.detail, "Markdown 正文");
        notice("document-note", error.message, true);
      }
      if (ingest) refresh();
    } finally {
      documentBusy = false;
      for (const id of ["preview-button", "ingest-button"]) $(id).disabled = false;
    }
  }

  function invalidatePreview() {
    documentVersion++;
    $("chunk-preview").replaceChildren();
    notice("document-note");
  }

  $("markdown").addEventListener("input", invalidatePreview);
  $("content-type").addEventListener("change", invalidatePreview);
  $("sample").addEventListener("click", () => {
    $("markdown").value = example;
    $("content-type").value = "policy";
    invalidatePreview();
    $("markdown").focus();
  });
  $("preview-button").addEventListener("click", () => documentAction(documentInput()));
  $("document-form").addEventListener("submit", event => {
    event.preventDefault();
    documentAction({...documentInput(), vectorize: $("auto-vectorize").checked}, true);
  });

  async function loadStaging(append = false) {
    const version = ++stagingVersion;
    const limit = new URLSearchParams({limit: "20"});
    if (append && stagingCursor != null) limit.set("after_id", stagingCursor);
    if ($("staging-filter").value) limit.set("status", $("staging-filter").value);
    $("staging-more").disabled = true;
    notice("staging-note", "正在读取暂存表…");
    try {
      const data = await api("/api/kb/staging?" + limit);
      if (version !== stagingVersion) return;
      if (!append) $("staging-rows").replaceChildren();
      for (const row of data.rows) {
        const item = node("article", null, "item");
        itemTitle(item, row.question, pill(stagingPhase[row.status], row.status === "kept" ? "" : "neutral"));
        item.append(node("pre", row.answer, "answer"));
        item.append(node("p", ["批次 " + row.batch_no.slice(0, 8), row.source_ref].filter(Boolean).join(" · ")));
        $("staging-rows").append(item);
      }
      stagingCursor = data.next_after_id;
      $("staging-more").hidden = stagingCursor == null;
      notice("staging-note", data.rows.length ? "" : "未找到暂存记录。");
    } catch (error) {
      if (version === stagingVersion) {
        if (!append) $("staging-rows").replaceChildren();
        notice("staging-note", error.message, true);
      }
    } finally {
      if (version === stagingVersion) $("staging-more").disabled = false;
    }
  }

  $("staging-details").addEventListener("toggle", () => {
    if ($("staging-details").open) loadStaging();
  });
  $("staging-filter").addEventListener("change", () => loadStaging());
  $("staging-more").addEventListener("click", () => loadStaging(true));

  $("vectorize").addEventListener("click", async () => {
    $("vectorize").disabled = true;
    notice("vector-note", "正在补齐向量…");
    try {
      const data = await api("/api/kb/vectorize", "POST");
      notice("vector-note", "本次补齐 " + data.vectorized + " 块。");
    } catch (error) {
      notice("vector-note", error.message, true);
    } finally {
      $("vectorize").disabled = false;
      refresh();
    }
  });

  $("search-form").addEventListener("submit", async event => {
    event.preventDefault();
    const payload = {query: $("query").value, route: $("route").value};
    if ($("top-k").value) payload.top_k = Number($("top-k").value);
    $("search-button").disabled = true;
    $("search-results").replaceChildren();
    notice("search-note", "正在检索…");
    try {
      const data = await api("/api/kb/search", "POST", payload);
      for (const hit of data.hits) {
        const item = node("article", null, "item");
        itemTitle(item, hit.question, pill(hit.score.toFixed(3)));
        item.append(node("p", "知识块 #" + hit.id), node("pre", hit.answer, "answer"));
        $("search-results").append(item);
      }
      notice("search-note", data.hits.length ? "命中 " + data.hits.length + " 块。" : "没有达到分数阈值的知识块。");
    } catch (error) {
      notice("search-note", error.message, true);
    } finally {
      $("search-button").disabled = false;
    }
  });
  for (const button of document.querySelectorAll("[data-query]")) {
    button.addEventListener("click", () => {
      $("query").value = button.dataset.query;
      $("query").focus();
    });
  }

  const active = job => job.state === "running" || job.state === "stopping";

  function renderJob(card, job) {
    card.job = {...card.job, ...job};
    card.status.textContent = !job.available && job.state === "idle" ? "找不到 GNU Make" : phase[job.state];
    card.run.disabled = !job.available || active(job);
    card.stop.hidden = !active(job);
    card.stop.disabled = job.state === "stopping";
    if (job.log !== undefined) card.log.textContent = job.log || "暂无日志";
    if (active(job) && !card.polling) pollJob(card);
  }

  async function pollJob(card) {
    card.polling = true;
    const name = card.job.name;
    try {
      while (active(card.job)) {
        await new Promise(resolve => setTimeout(resolve, 750));
        renderJob(card, await api("/api/jobs/" + name));
      }
      refresh();
    } catch (error) {
      card.log.textContent = error.message;
    } finally {
      card.polling = false;
    }
  }

  function mountJob(job) {
    if (cards.has(job.name)) {
      renderJob(cards.get(job.name), job);
      return;
    }
    const row = node("article", null, "job");
    const bar = node("div", null, "job-bar");
    const info = node("div");
    const status = node("p", null, "job-status");
    info.append(node("h3", job.label), status);
    const actions = node("div", null, "job-actions");
    const run = node("button", "运行", job.name === "kb-reset" ? "danger" : "");
    const stop = node("button", "停止");
    for (const button of [run, stop]) button.type = "button";
    actions.append(run, stop);
    bar.append(info, actions);
    const logDetails = node("details");
    const log = node("pre", "暂无日志");
    logDetails.append(node("summary", "作业日志"), log);
    row.append(bar, logDetails);
    $(jobAreas[job.name]).append(row);
    const card = {job, status, run, stop, log, polling: false};
    cards.set(job.name, card);
    renderJob(card, job);
    const endpoint = "/api/jobs/" + job.name;
    run.addEventListener("click", async () => {
      if (job.heavy) {
        const message = job.name === "kb-reset" ?
          "这会清空知识块、向量和抽取暂存。确认清空？" :
          "这会使用配置的聊天上游抽取历史对话。确认运行？";
        if (!window.confirm(message)) return;
      }
      run.disabled = true;
      logDetails.open = true;
      try {
        const started = await api(endpoint, "POST");
        renderJob(card, started);
        if (!active(started)) refresh();
      } catch (error) {
        log.textContent = error.message;
        run.disabled = false;
      }
    });
    stop.addEventListener("click", async () => {
      stop.disabled = true;
      try {
        renderJob(card, await api(endpoint + "/stop", "POST"));
      } catch (error) {
        log.textContent = error.message;
        stop.disabled = false;
      }
    });
    logDetails.addEventListener("toggle", async () => {
      if (!logDetails.open || card.polling) return;
      try {
        renderJob(card, await api(endpoint));
      } catch (error) {
        log.textContent = error.message;
      }
    });
  }

  $("refresh").addEventListener("click", refresh);
  refresh();
})();
