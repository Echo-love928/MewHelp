const composer = document.querySelector("#composer");
const input = document.querySelector("#message");
const send = document.querySelector("#send");
const transcript = document.querySelector("#transcript");
const messages = document.querySelector("#messages");
const shortcuts = document.querySelector("#shortcuts");
const announcement = document.querySelector("#announcement");

const segmenter = typeof Intl.Segmenter === "function"
  ? new Intl.Segmenter("zh-CN", { granularity: "grapheme" })
  : null;

let sessionId = createSessionId();
let activeTurn = null;

function createSessionId() {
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
  const bubble = document.createElement("p");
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

function createTypewriter(bubble, signal) {
  const text = document.createTextNode("");
  const queue = [];
  let frame = null;
  let finished = false;
  let resolveRendered;
  const rendered = new Promise((resolve) => { resolveRendered = resolve; });

  function render() {
    frame = null;
    followLatest(() => {
      if (bubble.dataset.state === "waiting") {
        bubble.replaceChildren(text);
        bubble.dataset.state = "streaming";
      }
      text.appendData(queue.shift());
    });
    if (queue.length) frame = requestAnimationFrame(render);
    else if (finished) resolveRendered();
  }

  signal.addEventListener("abort", () => {
    if (frame !== null) cancelAnimationFrame(frame);
    resolveRendered();
  }, { once: true });

  return {
    push(delta) {
      if (segmenter) {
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
  };
}

async function readChatStream(response, onDelta) {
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
          if (eventType === "message" && typeof event?.delta === "string" && event.delta) onDelta(event.delta);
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
    bubble.textContent = message;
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
  const bubble = addMessage("assistant", "小喵正在回复…");
  bubble.dataset.state = "waiting";
  transcript.scrollTop = transcript.scrollHeight;
  announcement.textContent = "小喵正在回复。";

  const typewriter = createTypewriter(bubble, turn.signal);
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ session_id: sessionId, message }),
      signal: turn.signal,
    });
    await readChatStream(response, typewriter.push);
    await typewriter.finish();
    if (activeTurn === turn) {
      delete bubble.dataset.state;
      announcement.textContent = `小喵：${bubble.textContent}`;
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
  sessionId = createSessionId();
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
