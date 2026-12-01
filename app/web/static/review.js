(() => {
  const {api, node} = window.MewAdmin;
  const $ = (selector) => document.querySelector(selector);
  const items = $("#review-items");
  const filters = $("#review-filters");
  const status = $("#review-status");
  const dialog = $("#review-dialog");
  const answer = $("#approved-answer");
  const decisionStatus = $("#decision-status");
  const save = $("#decision-save");
  const cancel = $("#decision-cancel");
  const gates = $("#decision-gates");
  const merge = $("#run-merge");
  const mergeStatus = $("#merge-status");
  const mergeLog = $("#merge-log");
  const pendingCount = $("#pending-merge-count");
  const sources = {retrieval_low_conf: "检索置信度低", self_check: "模型自评不足", user_feedback: "用户反馈未解决"};
  const statuses = ["待审", "通过", "驳回", "全部"];
  let current = "待审";
  let requestId = 0;
  let decision;
  let pendingMerge = 0;
  let mergeStarting = false;
  let mergeTimer;

  function notice(element, message, isError = false) {
    element.textContent = message;
    element.hidden = !message;
    element.classList.toggle("error", isError);
  }

  function startDecision(item, action) {
    decision = {item, action};
    const approve = action === "approve";
    $("#decision-heading").textContent = approve ? "通过并写回知识库" : "驳回知识缺口";
    $("#decision-question").textContent = item.normalized_question;
    $("#answer-field").hidden = !approve;
    $("#reject-note").hidden = approve;
    gates.disabled = !approve;
    for (const gate of gates.querySelectorAll("input")) {
      gate.checked = false;
      gate.required = approve;
    }
    $("#decision-count").textContent = `已归并 ${item.occurrence_count} 次出现`;
    answer.value = approve ? item.ai_suggested_answer || "" : "";
    answer.required = approve;
    $("#answer-hint").textContent = (item.ai_suggested_answer ? "已预填 AI 建议答案，核对后可编辑。" : "请填写核准答案。") +
      "通过后将同步写入知识库。";
    save.textContent = approve ? "通过并写回" : "确认驳回";
    notice(decisionStatus, "");
    dialog.showModal();
    (approve ? gates.querySelector("input") : cancel).focus();
  }

  function originalQuestion(question) {
    const card = node("article", null, "item review-original");
    const heading = node("header", null, "review-line");
    heading.append(node("span", sources[question.source] || question.source, "pill"),
      node("time", question.created_at?.replace("T", " ").slice(0, 19), "muted"));
    card.append(heading, node("h3", question.raw_question));
    if (question.reason) card.append(node("p", question.reason));
    for (const chunk of question.retrieved_chunks || []) {
      const evidence = node("blockquote", null, "recall-evidence");
      const label = node("div", null, "review-line");
      label.append(node("strong", chunk.question || "召回片段"));
      if (Number.isFinite(chunk.rerank_score)) label.append(node("span", `重排 ${chunk.rerank_score.toFixed(4)}`, "pill"));
      evidence.append(label);
      if (chunk.section_path) evidence.append(node("p", chunk.section_path));
      evidence.append(node("p", chunk.answer, "answer"));
      card.append(evidence);
    }
    if (!question.retrieved_chunks?.length) card.append(node("p", "没有可展示的召回片段"));
    return card;
  }

  function reviewItem(item) {
    const card = node("article", null, "item review-item");
    const line = node("header", null, "review-item-head");
    const count = node("span", `×${item.occurrence_count}`, "pill review-frequency");
    count.setAttribute("aria-label", `出现 ${item.occurrence_count} 次`);
    const preview = item.approved_answer || item.ai_suggested_answer;
    const previewLabel = item.approved_answer ? "核准答案" : "AI 建议答案";
    line.append(count, node("h3", item.normalized_question, "review-question"),
      node("p", preview ? `${previewLabel} · ${preview}` : "暂无 AI 建议答案", "suggested-answer"),
      node("span", item.review_status, `pill review-state ${item.review_status === "待审" ? "warning" : "neutral"}`));
    if (item.review_status === "待审") {
      const actions = node("div", null, "review-actions");
      for (const [action, label] of [["approve", "通过"], ["reject", "驳回"]]) {
        const button = node("button", label, `review-${action}`);
        button.type = "button";
        button.setAttribute("aria-label", `${label} ${item.normalized_question}`);
        button.addEventListener("click", () => startDecision(item, action));
        actions.append(button);
      }
      line.append(actions);
    }
    card.append(line);
    const details = node("details", null, "review-detail");
    const original = node("div", null, "result-list");
    original.setAttribute("aria-live", "polite");
    details.append(node("summary", "查看归并原话和召回片段"), original);
    let loaded = false;
    details.addEventListener("toggle", async () => {
      if (!details.open || loaded) return;
      loaded = true;
      original.replaceChildren(node("p", "正在读取记录…", "muted"));
      try {
        const data = await api(`/api/review/${item.id}`);
        original.replaceChildren(...data.raw_questions.map(originalQuestion));
        if (!data.raw_questions.length) original.append(node("p", "暂无归并原话。", "muted"));
      } catch (error) {
        original.replaceChildren(node("p", error.message + "，可收起后重新展开。", "notice error"));
        loaded = false;
      }
    });
    card.append(details);
    return card;
  }

  function updateFilters(counts = {}) {
    for (const button of filters.children) {
      const label = button.dataset.status;
      button.textContent = counts[label] == null ? label : `${label} ${counts[label]}`;
      button.setAttribute("aria-pressed", String(current === label));
    }
  }

  function mergeRunning(job) {
    return job.state === "running" || job.state === "stopping";
  }

  function showMergeJob(job) {
    clearTimeout(mergeTimer);
    const busy = mergeRunning(job);
    merge.disabled = mergeStarting || busy || !job.available || pendingMerge === 0;
    const log = mergeLog.querySelector("pre");
    mergeLog.hidden = !job.log;
    if (log.textContent !== job.log) log.textContent = job.log;
    if (busy) {
      mergeLog.open = true;
      notice(mergeStatus, "正在标准化问题、查重归并并生成 AI 建议答案…");
      mergeTimer = setTimeout(async () => {
        try {
          const latest = await api("/api/jobs/flywheel");
          if (mergeRunning(latest)) showMergeJob(latest);
          else await loadQueue();
        } catch (error) {
          notice(mergeStatus, `${error.message}，可刷新查看归并状态。`, true);
        }
      }, 1500);
    } else if (job.state === "failed") {
      notice(mergeStatus, "归并作业未全部完成，已完成的结果可审核，详情请查看归并日志。", true);
    } else if (job.state === "succeeded") {
      notice(mergeStatus, "查重归并已完成。");
    } else if (job.state === "stopped") {
      notice(mergeStatus, "查重归并已停止。");
    } else {
      notice(mergeStatus, job.available ? "" : "当前运行环境无法启动归并作业。");
    }
  }

  async function loadQueue(message = "") {
    const id = ++requestId;
    $("#refresh-queue").disabled = true;
    items.setAttribute("aria-busy", "true");
    items.replaceChildren();
    $("#queue-count").textContent = "读取中";
    notice(status, message || "正在读取审核队列…");
    try {
      const data = await api(`/api/review/queue?status=${encodeURIComponent(current)}`);
      if (id !== requestId) return;
      updateFilters(data.counts);
      pendingMerge = data.pending_merge;
      pendingCount.hidden = false;
      pendingCount.textContent = `${pendingMerge} 条待归并`;
      pendingCount.classList.toggle("warning", pendingMerge > 0);
      showMergeJob(data.job);
      items.replaceChildren(...data.items.map(reviewItem));
      $("#queue-count").textContent = `${data.items.length} 条`;
      const empty = current === "待审" && pendingMerge
        ? "待审队列为空。运行查重归并后，新缺口会出现在这里。" : "该状态下暂无知识缺口。";
      notice(status, message || (data.items.length ? "" : empty));
    } catch (error) {
      if (id === requestId) {
        $("#queue-count").textContent = "暂不可用";
        pendingCount.hidden = true;
        merge.disabled = true;
        notice(status, error.message, true);
      }
    } finally {
      if (id === requestId) {
        items.removeAttribute("aria-busy");
        $("#refresh-queue").disabled = false;
      }
    }
  }
  $("#refresh-queue").addEventListener("click", () => void loadQueue());
  merge.addEventListener("click", async () => {
    mergeStarting = merge.disabled = true;
    notice(mergeStatus, "正在启动查重归并…");
    try {
      const job = await api("/api/jobs/flywheel", "POST");
      mergeStarting = false;
      showMergeJob(job);
    } catch (error) {
      mergeStarting = false;
      await loadQueue();
      notice(mergeStatus, error.message, true);
    }
  });

  for (const label of statuses) {
    const button = node("button", label);
    button.type = "button";
    button.dataset.status = label;
    button.addEventListener("click", () => {
      current = label;
      for (const filter of filters.children) filter.setAttribute("aria-pressed", String(filter === button));
      void loadQueue();
    });
    filters.append(button);
  }
  cancel.addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", (event) => { if (save.disabled) event.preventDefault(); });
  $("#decision-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const {action, item} = decision;
    const approve = action === "approve";
    const approvedAnswer = answer.value.trim();
    if (approve && !approvedAnswer) {
      notice(decisionStatus, "请填写核准答案。", true);
      answer.focus();
      return;
    }
    save.disabled = cancel.disabled = answer.disabled = true;
    gates.disabled = true;
    notice(decisionStatus, approve ? "正在写入知识库并向量化…" : "正在提交审核结果…");
    try {
      await api(`/api/review/${item.id}/${action}`, "POST", approve ? {approved_answer: approvedAnswer} : undefined);
      dialog.close();
      filters.querySelector('[aria-pressed="true"]').focus();
      await loadQueue(approve ? "审核通过，答案已可检索。" : "已驳回。");
    } catch (error) {
      notice(decisionStatus, error.message, true);
    } finally {
      save.disabled = cancel.disabled = answer.disabled = false;
      gates.disabled = !approve;
    }
  });
  updateFilters();
  void loadQueue();
})();
