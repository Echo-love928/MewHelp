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
  const sources = {retrieval_low_conf: "检索置信度低", self_check: "模型自评不足", user_feedback: "用户反馈未解决"};
  const statuses = ["待审", "通过", "驳回", "全部"];
  let current = "待审";
  let requestId = 0;
  let decision;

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
    answer.value = approve ? item.ai_suggested_answer || "" : "";
    answer.required = approve;
    save.textContent = approve ? "通过并写回" : "确认驳回";
    notice(decisionStatus, "");
    dialog.showModal();
    (approve ? answer : cancel).focus();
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
    const line = node("header", null, "review-line");
    line.append(node("h3", item.normalized_question), node("span", `出现 ${item.occurrence_count} 次`, "pill"),
      node("span", item.review_status, `pill ${item.review_status === "待审" ? "warning" : "neutral"}`));
    card.append(line);
    if (item.ai_suggested_answer) card.append(node("p", item.ai_suggested_answer, "answer suggested-answer"));
    if (item.approved_answer) card.append(node("p", `核准答案 · ${item.approved_answer}`, "answer"));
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
    if (item.review_status === "待审") {
      const actions = node("div", null, "actions");
      for (const [action, label, style] of [["approve", "通过", "primary"], ["reject", "驳回", "danger"]]) {
        const button = node("button", label, style);
        button.type = "button";
        button.addEventListener("click", () => startDecision(item, action));
        actions.append(button);
      }
      card.append(actions);
    }
    return card;
  }

  function updateFilters(counts = {}) {
    for (const button of filters.children) {
      const label = button.dataset.status;
      button.textContent = counts[label] == null ? label : `${label} ${counts[label]}`;
      button.setAttribute("aria-pressed", String(current === label));
    }
  }

  async function loadQueue(message = "") {
    const id = ++requestId;
    items.setAttribute("aria-busy", "true");
    items.replaceChildren();
    $("#queue-count").textContent = "读取中";
    notice(status, message || "正在读取审核队列…");
    try {
      const data = await api(`/api/review/queue?status=${encodeURIComponent(current)}`);
      if (id !== requestId) return;
      updateFilters(data.counts);
      items.replaceChildren(...data.items.map(reviewItem));
      $("#queue-count").textContent = `${data.items.length} 条`;
      notice(status, message || (data.items.length ? "" : "该状态下暂无知识缺口。"));
    } catch (error) {
      if (id === requestId) {
        $("#queue-count").textContent = "暂不可用";
        notice(status, error.message, true);
      }
    } finally {
      if (id === requestId) items.removeAttribute("aria-busy");
    }
  }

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
    }
  });
  updateFilters();
  void loadQueue();
})();
