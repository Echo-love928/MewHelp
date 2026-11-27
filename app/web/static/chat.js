const composer = document.querySelector("#composer");
const input = document.querySelector("#message");
const send = document.querySelector("#send");
const transcript = document.querySelector("#transcript");
const messages = document.querySelector("#messages");
const shortcuts = document.querySelector("#shortcuts");
const announcement = document.querySelector("#announcement");
const citationDialog = document.querySelector("#citation-dialog");
const ticketDialog = document.querySelector("#ticket-dialog");
const ticketForm = document.querySelector("#ticket-form");
const ticketDescription = document.querySelector("#ticket-description");
const ticketError = document.querySelector("#ticket-error");
const ticketSubmit = document.querySelector("#ticket-submit");
const ticketCancel = document.querySelector("#ticket-cancel");

const segmenter = typeof Intl.Segmenter === "function"
  ? new Intl.Segmenter("zh-CN", { granularity: "grapheme" })
  : null;

const userKey = "mewhelp.user_id";
const conversationKey = "mewhelp.conversation_id";
const userId = localStorage.getItem(userKey) || createUserId();
localStorage.setItem(userKey, userId);
const storedConversation = Number(localStorage.getItem(conversationKey));
let conversationId = Number.isSafeInteger(storedConversation) && storedConversation > 0 ? storedConversation : null;
let activeTurn = null;
let ticketTarget = null;

function createUserId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)),
    (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function syncComposer() {
  send.disabled = activeTurn !== null || !input.value.trim();
  send.textContent = activeTurn ? "回复中…" : "发送";
}

function addMessage(role, text) {
  const item = document.createElement("li");
  item.className = "message";
  item.dataset.role = role;

  if (role === "assistant") {
    const avatar = document.createElement("span");
    avatar.className = "avatar";
    avatar.setAttribute("aria-hidden", "true");
    const mark = document.createElement("span");
    mark.className = "cat-mark";
    avatar.append(mark);
    item.append(avatar);
  }

  const content = document.createElement("div");
  content.className = "message-content";
  const sender = document.createElement("span");
  sender.className = "sr-only";
  sender.textContent = role === "assistant" ? "小喵" : "你";
  const bubble = document.createElement(role === "assistant" ? "div" : "p");
  bubble.className = "bubble";
  bubble.textContent = text;
  content.append(sender, bubble);
  item.append(content);
  messages.append(item);
  return bubble;
}

function followLatest(update) {
  const nearBottom = transcript.scrollHeight - transcript.clientHeight - transcript.scrollTop < 64;
  update();
  if (nearBottom) transcript.scrollTop = transcript.scrollHeight;
}

function addCitations(bubble, items) {
  const citations = new Map(items.map((item) => [Number(item.n), item]));
  if (!citations.size) return;
  const walker = document.createTreeWalker(bubble.querySelector(".reply-text"), NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  for (const node of nodes) {
    if (node.parentElement.closest("a, code, pre")) continue;
    const fragment = document.createDocumentFragment();
    let cursor = 0;
    for (const match of node.textContent.matchAll(/\[(\d+)\]/g)) {
      const item = citations.get(Number(match[1]));
      if (!item) continue;
      const marker = document.createElement("sup");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "citation-marker";
      button.textContent = match[0];
      button.setAttribute("aria-label", `查看来源 ${item.n}`);
      button.addEventListener("click", () => {
        citationDialog.querySelector("h2").textContent = item.section_path || item.question || "引用来源";
        citationDialog.querySelector(".citation-question").textContent = item.question;
        citationDialog.querySelector(".citation-text").textContent = item.answer;
        citationDialog.showModal();
      });
      marker.append(button);
      fragment.append(node.textContent.slice(cursor, match.index), marker);
      cursor = match.index + match[0].length;
    }
    if (cursor) {
      fragment.append(node.textContent.slice(cursor));
      node.replaceWith(fragment);
    }
  }
}

function addFeedback(bubble) {
  const bar = document.createElement("div");
  bar.className = "reply-feedback";
  bar.setAttribute("role", "group");
  bar.setAttribute("aria-label", "回答满意度");
  const status = document.createElement("span");
  status.setAttribute("role", "status");
  const buttons = [["👍", "有帮助"], ["👎", "没有帮助"]].map(([icon, label]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = icon;
    button.title = label;
    button.setAttribute("aria-label", label);
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => {
      button.setAttribute("aria-pressed", "true");
      for (const item of buttons) item.disabled = true;
      status.textContent = "已反馈";
    });
    return button;
  });
  bar.append(...buttons, status);
  bubble.after(bar);
}

citationDialog.addEventListener("click", (event) => {
  if (event.target === citationDialog) citationDialog.close();
});

function addActions(bubble, items, cid) {
  const bar = document.createElement("div");
  bar.className = "reply-actions";
  bar.setAttribute("role", "group");
  bar.setAttribute("aria-label", "客服操作");
  const status = document.createElement("span");
  status.className = "ticket-result";
  status.setAttribute("role", "status");

  for (const item of items) {
    const button = document.createElement("button");
    button.type = "button";
    if (item.type === "transfer_human") {
      button.textContent = "转人工";
      button.addEventListener("click", () => {
        button.disabled = true;
        const note = document.createElement("p");
        note.className = "transfer-notice";
        note.textContent = "已转接人工客服";
        followLatest(() => {
          bar.after(note);
          addMessage("assistant", "您好，我是客服小猫，请问有什么可以帮您的");
        });
        announcement.textContent = note.textContent;
      });
    } else if (item.type === "create_ticket") {
      button.textContent = "建工单";
      button.addEventListener("click", () => {
        ticketTarget = { cid, button, status };
        ticketForm.reset();
        ticketDescription.setCustomValidity("");
        ticketError.hidden = true;
        ticketDialog.showModal();
      });
    } else {
      continue;
    }
    bar.append(button);
  }

  if (bar.childElementCount) {
    bar.append(status);
    bubble.after(bar);
  }
}

ticketCancel.addEventListener("click", () => ticketDialog.close());
ticketDialog.addEventListener("cancel", (event) => {
  if (ticketSubmit.disabled) event.preventDefault();
});
ticketDialog.addEventListener("click", (event) => {
  if (event.target === ticketDialog && !ticketSubmit.disabled) ticketDialog.close();
});
ticketDescription.addEventListener("input", () => ticketDescription.setCustomValidity(""));

ticketForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!ticketTarget || ticketSubmit.disabled) return;
  const description = ticketDescription.value.trim();
  ticketDescription.setCustomValidity(description ? "" : "请输入反馈描述。");
  if (!ticketForm.reportValidity()) return;

  const { cid, button, status } = ticketTarget;
  ticketSubmit.disabled = ticketCancel.disabled = true;
  ticketSubmit.textContent = "提交中…";
  ticketError.hidden = true;
  try {
    const response = await fetch("/api/actions/create-ticket", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: cid, ticket_type: ticketForm.elements.ticket_type.value, description }),
    });
    const body = await response.json();
    if (!response.ok || typeof body.ticket_no !== "string") {
      throw new Error(typeof body.detail === "string" ? body.detail : "暂时无法创建工单，请稍后重试。");
    }
    button.disabled = true;
    status.textContent = `工单已创建 ${body.ticket_no}`;
    ticketDialog.close();
    input.focus();
  } catch (error) {
    ticketError.textContent = error instanceof TypeError || error instanceof SyntaxError
      ? "暂时无法创建工单，请稍后重试。" : error.message;
    ticketError.hidden = false;
  } finally {
    ticketSubmit.disabled = ticketCancel.disabled = false;
    ticketSubmit.textContent = "提交工单";
  }
});

function createTypewriter(bubble, signal) {
  const tools = document.createElement("div");
  tools.className = "tool-trace";
  const body = document.createElement("div");
  body.className = "reply-text";
  const dots = document.createElement("span");
  dots.className = "typing-dots";
  dots.setAttribute("aria-hidden", "true");
  for (let i = 0; i < 3; i++) dots.append(document.createElement("span"));
  body.append(dots);
  bubble.append(tools, body);

  const queue = [];
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let raw = "";
  let frame = null;
  let finished = false;
  let resolveRendered;
  const rendered = new Promise((resolve) => { resolveRendered = resolve; });

  function render() {
    frame = null;
    followLatest(() => {
      bubble.dataset.state = "streaming";
      const count = Math.max(1, Math.ceil(queue.length / 40));
      raw += queue.splice(0, count).join("");
      body.replaceChildren(renderMarkdown(raw));
    });
    if (queue.length) frame = requestAnimationFrame(render);
    else if (finished) resolveRendered();
  }

  signal.addEventListener("abort", () => {
    if (frame !== null) cancelAnimationFrame(frame);
    resolveRendered();
  }, { once: true });

  return {
    addTool(name) {
      const badge = document.createElement("span");
      badge.className = "tool-badge";
      badge.textContent = `🔧 调用了 ${name}`;
      followLatest(() => tools.append(badge));
      announcement.textContent = `小喵正在调用 ${name}。`;
    },
    push(delta) {
      if (reduceMotion || !tools.childElementCount) {
        queue.push(delta);
      } else if (segmenter) {
        for (const { segment } of segmenter.segment(delta)) queue.push(segment);
      } else {
        for (const character of delta) queue.push(character);
      }
      if (frame === null) frame = requestAnimationFrame(render);
    },
    finish() {
      finished = true;
      if (frame === null) resolveRendered();
      return rendered;
    },
    get text() { return raw; },
  };
}

async function readChatStream(response, onEvent) {
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body?.detail === "string" ? body.detail : "发送失败，请稍后重试。");
  }
  if (!response.body || !response.headers.get("content-type")?.startsWith("text/event-stream")) {
    throw new Error("服务返回了异常的回复格式，请重试。");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let eventType = "message";
  let data = [];

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) throw new Error("回复意外中断，请重试。");
      buffer += decoder.decode(value, { stream: true });

      let endOfLine = buffer.indexOf("\n");
      while (endOfLine !== -1) {
        const line = buffer.slice(0, endOfLine).replace(/\r$/, "");
        buffer = buffer.slice(endOfLine + 1);
        endOfLine = buffer.indexOf("\n");

        if (line === "") {
          const payload = data.join("\n");
          if (eventType === "message" && payload === "[DONE]") return;
          const event = payload ? parseEvent(payload) : {};
          if (eventType === "error") throw new Error(event?.message || "回复失败，请稍后重试。");
          if (eventType === "message" && payload) onEvent(event);
          eventType = "message";
          data = [];
        } else if (!line.startsWith(":")) {
          const colon = line.indexOf(":");
          const field = colon < 0 ? line : line.slice(0, colon);
          const fieldValue = colon < 0 ? "" : line.slice(colon + 1).replace(/^ /, "");
          if (field === "event") eventType = fieldValue || "message";
          if (field === "data") data.push(fieldValue);
        }
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function parseEvent(data) {
  try {
    return JSON.parse(data);
  } catch {
    throw new Error("服务返回了异常的回复格式，请重试。");
  }
}

function showReplyError(bubble, message) {
  if (bubble.dataset.state === "waiting") {
    bubble.dataset.state = "error";
    bubble.querySelector(".reply-text").textContent = message;
  } else {
    delete bubble.dataset.state;
    const note = document.createElement("p");
    note.className = "message-error";
    note.textContent = message;
    bubble.after(note);
  }
  announcement.textContent = message;
}

async function submitMessage(event) {
  event.preventDefault();
  const message = input.value.trim();
  if (activeTurn || !message) return;

  const turn = new AbortController();
  activeTurn = turn;
  input.value = "";
  syncComposer();
  input.focus();
  shortcuts.hidden = true;
  messages.hidden = false;
  addMessage("user", message);
  const bubble = addMessage("assistant", "");
  bubble.dataset.state = "waiting";
  transcript.scrollTop = transcript.scrollHeight;
  announcement.textContent = "小喵正在回复。";

  const typewriter = createTypewriter(bubble, turn.signal);
  let citations = [];
  let actions = [];
  let replyConversationId = null;
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ user_id: userId, message, conversation_id: conversationId }),
      signal: turn.signal,
    });
    await readChatStream(response, (event) => {
      if (activeTurn !== turn || !event) return;
      if (typeof event.delta === "string" && event.delta) typewriter.push(event.delta);
      if (event.event === "tool" && typeof event.name === "string") typewriter.addTool(event.name);
      if (event.event === "citations" && Array.isArray(event.items)) citations = event.items;
      if (event.event === "actions" && Array.isArray(event.items)) actions = event.items;
      if (event.event === "done" && Number.isSafeInteger(event.conversation_id) && event.conversation_id > 0) {
        conversationId = event.conversation_id;
        replyConversationId = conversationId;
        localStorage.setItem(conversationKey, String(conversationId));
      }
    });
    await typewriter.finish();
    if (activeTurn === turn) {
      delete bubble.dataset.state;
      followLatest(() => {
        if (typewriter.text.trim()) {
          addCitations(bubble, citations);
          addFeedback(bubble);
        }
        if (actions.length && replyConversationId) addActions(bubble, actions, replyConversationId);
      });
      announcement.textContent = `小喵：${typewriter.text}`;
    }
  } catch (error) {
    await typewriter.finish();
    if (activeTurn === turn) {
      const message = error instanceof TypeError ? "连接失败，请稍后重试。" : error.message;
      followLatest(() => showReplyError(bubble, message));
    }
  } finally {
    if (activeTurn === turn) {
      activeTurn = null;
      syncComposer();
    }
  }
}

composer.addEventListener("submit", submitMessage);
input.addEventListener("input", syncComposer);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!send.disabled) composer.requestSubmit();
  }
});

document.querySelector("#new-chat").addEventListener("click", () => {
  const previousTurn = activeTurn;
  activeTurn = null;
  previousTurn?.abort();
  conversationId = null;
  localStorage.removeItem(conversationKey);
  messages.replaceChildren();
  messages.hidden = true;
  shortcuts.hidden = false;
  input.value = "";
  announcement.textContent = "新对话已开始。";
  syncComposer();
  input.focus();
});

document.querySelectorAll("[data-question]").forEach((shortcut) => {
  shortcut.addEventListener("click", () => {
    input.value = shortcut.dataset.question;
    syncComposer();
    input.focus();
  });
});
