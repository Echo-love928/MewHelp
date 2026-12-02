(() => {
  const {api, node} = window.MewAdmin;
  const content = document.getElementById("chapter-content");
  const view = document.body.dataset.chapterPage;
  const topicURL = (label, page = 1) => "/topics/questions?" + new URLSearchParams({label, page});
  const number = value => Number(value ?? 0).toLocaleString("zh-CN");
  const fixed = value => typeof value === "number" ? value.toFixed(3) : "—";
  const pct = value => typeof value === "number" ? (value * 100).toFixed(1) + "%" : "—";
  const date = value => value ? new Date(value.includes("T") ? value : value.replace(" ", "T"))
    .toLocaleString("zh-CN", {hour12: false}) : "—";
  const statusLabels = {pass: "已通过", fail: "未通过", missing: "待验证"};
  const origins = {retrieval_low_conf: "检索低置信度", self_check: "回答自检", user_feedback: "用户反馈"};

  function link(text, href, className) {
    const result = node("a", text, className);
    result.href = href;
    return result;
  }

  function notice(text, error = false) {
    const result = node("p", text, "notice" + (error ? " error" : ""));
    result.setAttribute("role", error ? "alert" : "status");
    return result;
  }

  function pill(text, kind = "neutral") {
    return node("span", text, "pill state-" + kind);
  }

  function metrics(values) {
    const grid = node("dl", null, "chapter-metrics");
    for (const [label, value] of Object.entries(values)) {
      const box = node("div");
      box.append(node("dt", label), node("dd", value ?? "—"));
      grid.append(box);
    }
    return grid;
  }

  function panel(title, id = "") {
    const box = node("section", null, "panel section-panel");
    if (id) box.id = id;
    const head = node("header", null, "panel-heading");
    head.append(node("h2", title));
    box.append(head);
    return box;
  }

  function table(headers, rows, caption = "") {
    const wrap = node("div", null, "table-wrap");
    const result = node("table", null, "chapter-table");
    if (caption) result.append(node("caption", caption));
    const head = result.createTHead().insertRow();
    for (const label of headers) {
      const cell = node("th", label);
      cell.scope = "col";
      head.append(cell);
    }
    const body = result.createTBody();
    for (const row of rows) {
      const tr = body.insertRow();
      if (row.warning) tr.className = "mark-warning";
      for (const [index, value] of row.entries()) {
        const cell = index === 0 ? node("th") : node("td");
        if (index === 0) cell.scope = "row";
        cell.append(value ?? "—");
        tr.append(cell);
      }
    }
    wrap.append(result);
    return wrap;
  }

  function bar(value, threshold, kind = "") {
    const track = node("span", null, "chapter-bar " + kind);
    track.setAttribute("aria-hidden", "true");
    const fill = node("span", null, "chapter-fill");
    fill.style.width = Math.min(100, Math.max(0, value * 100)) + "%";
    track.append(fill);
    if (typeof threshold === "number") {
      const mark = node("span", null, "chapter-mark");
      mark.style.left = (threshold * 100) + "%";
      track.append(mark);
    }
    return track;
  }

  const byCount = (a, b) => b.count - a.count;

  async function distribution() {
    const result = await api("/api/topics/distribution");
    content.replaceChildren(metrics({"已归类问题": number(result.total), "最近归类": date(result.latest)}));
    const box = panel("按类目统计");
    box.append(node("p", "一条多标签问题会计入各命中的类目。点击类目查看全部问题，展开样例可快速预览。", "muted section-description"));
    const categories = result.classes.slice().sort(byCount);
    const max = Math.max(1, ...categories.map(row => row.count));
    const chart = node("div", null, "topic-chart");
    for (const row of categories) {
      const item = node("div", null, "topic-line" + (row.count ? "" : " topic-zero"));
      item.append(link(row.label, topicURL(row.label), "class-link"), bar(row.count / max),
                  node("strong", number(row.count), "topic-count"));
      if (row.samples.length) {
        const details = node("details");
        const list = node("ul");
        for (const sample of row.samples) list.append(node("li", sample));
        details.append(node("summary", "样例"), list, link("查看全部 " + number(row.count) + " 条", topicURL(row.label)));
        item.append(details);
      }
      chart.append(item);
    }
    if (!result.total) box.append(notice("暂无归类结果。可从验收总览运行批量归类。"));
    box.append(chart);
    content.append(box);
  }

  async function questions() {
    const query = new URLSearchParams(location.search);
    const page = Math.max(1, parseInt(query.get("page") || "1", 10) || 1);
    const distribution = await api("/api/topics/distribution");
    const categories = distribution.classes.slice().sort(byCount);
    const label = query.get("label") || categories[0]?.label;
    const tabs = node("nav", null, "topic-tabs");
    tabs.setAttribute("aria-label", "切换主题类目");
    for (const row of categories) {
      const tab = link(row.label + " " + number(row.count), topicURL(row.label), "pill");
      if (row.label === label) tab.setAttribute("aria-current", "page");
      tabs.append(tab);
    }
    content.replaceChildren(tabs);
    const box = panel(label || "类目问题");
    content.append(box);
    let result;
    try {
      result = await api("/api/topics/questions?" + new URLSearchParams({label, page, size: 20}));
    } catch (error) {
      box.append(notice(error.message, true));
      return;
    }
    document.getElementById("topic-title").textContent = result.label + "问题";
    box.append(node("p", "共 " + number(result.total) + " 条", "section-description muted"));
    if (!result.items.length) box.append(notice(result.total ? "此页没有问题。请选择其他页。" : "这个类目暂无归类问题。"));
    const list = node("div", null, "result-list");
    for (const row of result.items) {
      const item = node("article", null, "item");
      const tags = node("div", null, "chapter-tags");
      for (const name of row.labels) tags.append(link(name, topicURL(name), "pill"));
      item.append(node("h3", row.text), node("p", (row.normalized ? "用户原话　" : "未归并 · 用户原话　") +
                 row.raw_question, "raw-question muted"), tags, metrics({
        "落池来源": origins[row.source] || row.source, "同义归并": number(row.occurrence_count) + " 条",
        "审核状态": row.review_status ?? "未归并", "落池时间": date(row.created_at), "归类时间": date(row.classified_at),
      }));
      list.append(item);
    }
    const pagination = node("nav", null, "chapter-pagination");
    pagination.setAttribute("aria-label", "问题分页");
    if (result.page > 1) pagination.append(link("上一页", topicURL(result.label, Math.min(result.pages, result.page - 1)), "button-link"));
    pagination.append(node("span", "第 " + result.page + " / " + result.pages + " 页"));
    if (result.page < result.pages) pagination.append(link("下一页", topicURL(result.label, result.page + 1), "button-link"));
    box.append(list, pagination);
  }

  const jobLabels = {idle: "等待发起", running: "运行中", stopping: "正在停止", stopped: "已停止",
    succeeded: "完成", failed: "运行失败"};
  const jobCache = new Map();
  const jobDialog = node("dialog", null, "chapter-job-dialog");
  jobDialog.setAttribute("aria-labelledby", "job-title");
  const jobTitle = node("h2");
  jobTitle.id = "job-title";
  const jobState = notice("");
  const log = node("pre");
  log.tabIndex = 0;
  const actions = node("div", null, "actions");
  const close = node("button", "关闭");
  const stop = node("button", "停止作业", "danger");
  const jobError = notice("", true);
  jobError.hidden = true;
  let selectedJob;
  actions.append(stop, close);
  jobDialog.append(jobTitle, jobState, jobError, log, actions);
  document.querySelector("main").append(jobDialog);
  close.onclick = () => jobDialog.close();
  stop.onclick = async () => {
    if (!selectedJob) return;
    stop.disabled = true;
    try {
      readJob(await api("/api/jobs/" + selectedJob + "/stop", "POST"));
    } catch (error) {
      jobError.hidden = false;
      jobError.textContent = error.message;
      stop.disabled = false;
    }
  };

  const active = job => ["running", "stopping"].includes(job.state);
  function readJob(job) {
    jobCache.set(job.name, job);
    if (job.name !== selectedJob) return;
    jobTitle.textContent = job.label;
    jobState.textContent = jobLabels[job.state] || job.state;
    log.textContent = job.log || "暂无日志";
    log.scrollTop = log.scrollHeight;
    stop.hidden = !active(job);
    stop.disabled = job.state !== "running";
  }

  const watching = new Set();
  async function watchJob(job) {
    if (watching.has(job.name) || !active(job)) return;
    watching.add(job.name);
    try {
      while (active(job)) {
        await new Promise(resolve => setTimeout(resolve, 1200));
        job = await api("/api/jobs/" + job.name);
        readJob(job);
      }
      await render();
    } catch (error) {
      if (selectedJob === job.name) {
        jobError.hidden = false;
        jobError.textContent = error.message;
      }
    } finally {
      watching.delete(job.name);
    }
  }

  async function showJob(job, launch) {
    if (launch && job.heavy && !window.confirm("运行「" + job.label + "」？" +
        (job.needs ? "\n" + job.needs : ""))) return;
    selectedJob = job.name;
    jobError.hidden = true;
    readJob(jobCache.get(job.name) || job);
    if (!jobDialog.open) jobDialog.showModal();
    try {
      const result = await api("/api/jobs/" + job.name, launch ? "POST" : "GET");
      readJob(result);
      if (active(result)) void watchJob(result);
      else if (launch || active(job)) await render();
    } catch (error) {
      jobError.hidden = false;
      jobError.textContent = error.message;
    }
  }

  function jobButtons(names, jobs) {
    const group = node("div", null, "chapter-jobs");
    for (const name of names) {
      const job = jobs.get(name);
      if (!job) continue;
      const row = node("div", null, "chapter-job");
      const start = node("button", active(job) ? "查看运行状态" : job.label);
      start.type = "button";
      start.disabled = !job.available;
      if (job.needs) start.title = job.needs;
      start.onclick = () => showJob(job, !active(job));
      row.append(start);
      if (job.log_updated_at || job.state !== "idle") {
        const inspect = node("button", "日志", "job-log-control");
        inspect.type = "button";
        inspect.setAttribute("aria-label", job.label + "的日志");
        inspect.onclick = () => showJob(job, false);
        row.append(inspect);
      }
      if (!job.available) row.append(node("span", "需在 PATH 中配置 make", "muted"));
      group.append(row);
    }
    return group;
  }

  let overviewRequest = 0;
  async function overview() {
    const request = ++overviewRequest;
    const result = await api("/api/acceptance/overview");
    if (request !== overviewRequest) return;
    const summary = panel("验收进度");
    summary.append(metrics({"已通过": result.passed + " / " + result.total,
      "分类器 · 8110": result.classifier.online ? "在线" : "离线",
      "评测红线": result.eval_passed == null ? "待评测" : result.eval_passed ? "已达标" : "有类目待改进"}));
    const list = node("div", null, "gate-grid");
    const jobs = new Map(result.jobs.map(job => [job.name, job]));
    for (const gate of result.blocks) {
      const card = node("section", null, "panel gate-card");
      card.id = gate.key;
      const header = node("header", null, "panel-heading");
      header.append(node("h2", gate.no + " · " + gate.title), pill(statusLabels[gate.status], gate.status));
      card.append(header, node("strong", gate.headline), node("p", gate.note, "muted gate-note"),
                  link("查看详情", gate.page), jobButtons(gate.jobs, jobs));
      list.append(card);
    }
    content.replaceChildren(summary, list);
  }

  function missing(report) {
    const box = notice(report.hint);
    box.append(" ", link("去验收总览运行", "/acceptance"));
    return box;
  }

  async function evaluation() {
    const result = await api("/api/acceptance/eval");
    const online = document.getElementById("demo-online");
    online.textContent = result.classifier.online ? "分类器在线" : "分类器离线";
    online.className = "pill state-" + (result.classifier.online ? "pass" : "missing");
    const review = panel("留出集指标");
    const thresholds = panel("九条候选阈值", "threshold");
    const matrices = panel("每类混淆矩阵", "matrices");
    if (result.eval.present) {
      const r = result.eval;
      review.append(metrics({"测试问题": number(r.test_size), "micro-F1": fixed(r.micro.f1), "macro-F1": fixed(r.macro.f1)}),
        node("p", "micro 汇总每次标签判断，macro 给每个类目相同权重，方便发现较小类目的短板。", "muted section-description"),
        table(["汇总", "精确率", "召回率", "F1"], ["micro", "macro"].map(key =>
          [key, fixed(r[key].p), fixed(r[key].r), fixed(r[key].f1)])),
        table(["类目", "档位", "精确率", "召回率", "F1", "Support", "红线", "结果"], r.classes.map(row => {
          const cells = [row.name, row.severity, fixed(row.p), fixed(row.r), fixed(row.f1), number(row.support),
            row.red_line == null ? "—" : fixed(row.red_line), row.passed == null ? "—" : row.passed ? "达标" : "先回头搞数据"];
          cells.warning = row.passed === false;
          return cells;
        })));
      const grid = node("div", null, "matrix-grid");
      for (const row of r.classes) {
        grid.append(table(["标准／预测", "未命中", "命中"],
          [["无此标签", "TN " + number(row.tn), "FP " + number(row.fp)],
           ["有此标签", "FN " + number(row.fn), "TP " + number(row.tp)]], row.name));
      }
      matrices.append(grid);
    } else {
      review.append(missing(result.eval));
      matrices.append(missing(result.eval));
    }
    if (result.scan.present) {
      const s = result.scan;
      thresholds.append(metrics({"验证问题": number(s.val_size), "复算当选": s.best_threshold.toFixed(2),
        "在用阈值": s.in_use_threshold.toFixed(2), "核对": s.consistent ? "一致" : "有差异"}));
      const min = Math.min(...s.scan.map(row => row.micro_f1));
      const max = Math.max(...s.scan.map(row => row.micro_f1));
      thresholds.append(node("p", "条形以本次候选最低和最高 micro-F1 为两端。数值相同时优先使用较低阈值。", "muted section-description"),
        table(["阈值", "micro-F1", "相对分布", "TP", "FP", "FN"], s.scan.map(row => [
          row.threshold.toFixed(2) + (row.threshold === s.best_threshold ? " ✓" : ""), fixed(row.micro_f1),
          bar(max > min ? (row.micro_f1 - min) / (max - min) : 0.5),
          number(row.tp), number(row.fp), number(row.fn),
        ])));
    } else thresholds.append(missing(result.scan));
    content.replaceChildren(review, thresholds, matrices);
  }

  if (view === "eval") {
    document.getElementById("demo-form").onsubmit = async event => {
      event.preventDefault();
      const form = event.currentTarget;
      const button = form.querySelector("button");
      const region = document.getElementById("demo-result");
      const text = form.elements.text.value.trim();
      if (!text) {
        region.replaceChildren(notice("请输入一句客服问题。", true));
        return;
      }
      button.disabled = true;
      region.replaceChildren(notice("正在试分类…"));
      try {
        const resp = await api("/api/acceptance/classify", "POST", {text});
        const summary = node("div", null, "chapter-tags");
        summary.append(node("strong", "命中类目"));
        for (const label of resp.labels) summary.append(pill(label, "pass"));
        const rows = Object.entries(resp.scores).map(([label, score]) => [
          label, bar(score, resp.threshold, resp.labels.includes(label) ? "hit" : ""),
          pct(score), score >= resp.threshold ? "过线" : resp.labels.includes(label) ? "兜底" : "未过线",
        ]);
        region.replaceChildren(summary, node("p", "判定阈值 " + pct(resp.threshold) +
          (resp.fallback ? "。各类均未过线，采用最高分兜底。" : "。主题各自判定，可同时命中。"), "section-description muted"),
          table(["类目", "分数与阈值", "分数", "结果"], rows));
      } catch (error) {
        region.replaceChildren(notice(error.message, true), link("去启动分类器", "/acceptance#onnx"));
      } finally {
        button.disabled = false;
      }
    };
  }

  function bytes(value) {
    if (typeof value !== "number") return "—";
    if (value < 1024) return value + " B";
    const exponent = Math.min(3, Math.floor(Math.log(value) / Math.log(1024)));
    return (value / 1024 ** exponent).toFixed(1) + " " + ["B", "KiB", "MiB", "GiB"][exponent];
  }

  function files(entries) {
    return table(["文件", "状态", "条数", "体积", "更新时间"], entries.map(file => [
      node("code", file.path), file.present ? "已生成" : "待生成",
      file.rows == null ? "—" : number(file.rows), bytes(file.bytes), date(file.updated_at),
    ]));
  }

  async function dataPage() {
    const result = await api("/api/acceptance/data");
    const lineage = panel("语料血缘");
    const stages = node("ol", null, "lineage-grid");
    for (const stage of result.lineage) {
      const item = node("li");
      const rows = stage.files || [stage.file];
      const ready = rows.filter(row => row.present);
      item.append(node("h3", stage.title), pill(ready.length === rows.length ? "齐备" : "待生成",
        ready.length === rows.length ? "pass" : "missing"),
        node("p", ready.map(row => row.name + " · " + number(row.rows)).join("／") || "暂无产物", "muted"));
      stages.append(item);
    }
    if (result.dataset.source === "supplied") {
      lineage.append(notice("当前使用提供的 train／val／test，语料流水线可单独重建和抽审。"));
    }
    lineage.append(stages, files([...result.lineage.flatMap(stage => stage.files || [stage.file]), result.sample_review]));
    const dataset = panel("三份数据与泄漏检查");
    const splits = result.dataset.splits;
    dataset.append(metrics({"训练": splits.train.rows, "验证": splits.val.rows, "测试": splits.test.rows,
      "泄漏自检": result.dataset.clean ? "通过" : result.dataset.present ? "未通过" : "待检查"}));
    if (result.dataset.leaks) dataset.append(metrics(Object.fromEntries(Object.entries(result.dataset.leaks)
      .map(([key, value]) => [key + " 文本交集", number(value)]))));
    if (result.dataset.error) dataset.append(notice(result.dataset.error, true));
    if (splits.train.duplicates) dataset.append(notice("训练文件内有 " + splits.train.duplicates + " 条同文重复，训练时按一致标签去重。"));
    dataset.append(table(["类目", "训练", "验证", "测试"], result.topic_names.map(label => [
      label, ...Object.values(splits).map(split => split.counts?.[label] ?? "—"),
    ])));
    const golden = panel("黄金样例与抽审", "golden");
    golden.append(files([result.golden_samples, result.sample_review]),
      link("查看黄金样例通过率", "/acceptance#golden"));
    const model = panel("模型权重、Tokenizer 与阈值", "model");
    model.append(files(result.model.files));
    if (result.model.training) {
      const training = result.model.training;
      model.append(metrics({"训练设备": training.device, "实际轮次": training.epochs_completed,
        "早停": training.early_stopped ? "已触发" : "未触发", "在用阈值": result.model.threshold}));
      if (!result.model.current) model.append(notice("已保存模型对应的数据集发生变化，请重新训练。", true));
      model.append(table(["轮次", "验证损失", "micro-F1", "macro-F1"], training.history
        .filter(row => typeof row.eval_micro_f1 === "number")
        .map(row => [row.epoch, fixed(row.eval_loss), fixed(row.eval_micro_f1), fixed(row.eval_macro_f1)])));
    }
    const onnx = panel("ONNX 推理产物", "onnx");
    onnx.append(files(result.onnx.files), link("查看一致性验证与服务状态", "/acceptance#onnx"));
    content.replaceChildren(lineage, dataset, golden, model, onnx);
  }

  function tags(labels, style) {
    const result = node("div", null, "chapter-tags");
    for (const label of labels) result.append(pill(label, style(label)));
    return result;
  }

  async function errorPage() {
    const result = await api("/api/acceptance/errors");
    const counts = panel("错误记账");
    if (!result.eval.present) {
      counts.append(missing(result.eval));
      content.replaceChildren(counts);
      return;
    }
    counts.append(metrics({"错例": result.errors.length, "漏打": result.kinds["漏打"], "多打": result.kinds["多打"],
      "错位": result.kinds["错位"], "矩阵错误笔数": result.matrix_entries}),
    node("p", "一条错例可有多个错标标签。每个漏标记一笔 FN，每个多标记一笔 FP，错位同时包含两种。", "muted"),
    metrics({"FN · 放跑": result.total_fn, "FP · 冤枉": result.total_fp}));
    const pairs = panel("常见边界配对");
    if (result.pairs.length) pairs.append(table(["漏掉类目", "多打类目", "同句出现", "边界说明"], result.pairs.map(row => {
      const cells = [row.missed, row.extra, number(row.count), result.recipes[row.missed] + "；" + result.recipes[row.extra]];
      cells.warning = row.count >= 2;
      return cells;
    })));
    else pairs.append(notice("本次未出现同时漏打与多打的类目对。"));
    const examples = panel("逐条复核");
    const list = node("div", null, "result-list");
    if (!result.errors.length) list.append(notice("本次测试集预测与标准标签完全一致。"));
    for (const row of result.errors) {
      const item = node("article", null, "item error-example");
      const grid = node("div", null, "error-columns");
      const gold = node("div");
      const predicted = node("div");
      gold.append(node("strong", "标准标签"), tags(row.gold, name => row.missed.includes(name) ? "fail" : "pass"));
      predicted.append(node("strong", "预测标签"), tags(row.pred, name => row.extra.includes(name) ? "extra" : "pass"));
      grid.append(gold, predicted);
      item.append(pill(row.kind + " · " + row.matrix_entries + " 笔"), node("h3", row.text), grid);
      list.append(item);
    }
    examples.append(list);
    content.replaceChildren(counts, pairs, examples);
  }

  async function render() {
    try {
      await ({distribution, questions, overview, eval: evaluation, data: dataPage, errors: errorPage})[view]();
      const anchor = location.hash.slice(1);
      if (anchor && !content.dataset.rendered) document.getElementById(anchor)?.scrollIntoView();
      content.dataset.rendered = "true";
    } catch (error) {
      content.replaceChildren(notice(error.message, true));
    }
  }

  content.replaceChildren(notice("正在读取数据…"));
  void render();
})();
