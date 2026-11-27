// Build DOM nodes so assistant text and code are never interpreted as HTML.
function appendMarkdownInline(parent, text, allowLinks = true) {
  const tokens = /(`[^`\n]+`|\*\*[^\n]+?\*\*|__[^\n]+?__|\*[^*\n]+\*|_[^_\n]+_|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\)|https?:\/\/[^\s<>()]+|\n)/gi;
  let end = 0;
  for (const match of text.matchAll(tokens)) {
    const part = match[0];
    parent.append(text.slice(end, match.index));
    end = match.index + part.length;

    if (part === "\n") {
      parent.append(document.createElement("br"));
    } else if (part.startsWith("`")) {
      const code = document.createElement("code");
      code.textContent = part.slice(1, -1);
      parent.append(code);
    } else if (/^[*_]/.test(part)) {
      const width = /^(\*\*|__)/.test(part) ? 2 : 1;
      const emphasis = document.createElement(width === 2 ? "strong" : "em");
      appendMarkdownInline(emphasis, part.slice(width, -width), allowLinks);
      parent.append(emphasis);
    } else if (allowLinks) {
      const labeled = part.match(/^\[([^\]]+)\]\((.+)\)$/);
      const address = labeled ? labeled[2] : part.replace(/[.,!?;:。，！？；：]+$/, "");
      let url;
      try { url = new URL(address); } catch { /* An unfinished streaming URL can be plain text. */ }
      if (url && ["https:", "http:"].includes(url.protocol)) {
        const link = document.createElement("a");
        link.href = url.href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        if (labeled) appendMarkdownInline(link, labeled[1], false);
        else link.textContent = address;
        parent.append(link);
        if (!labeled) parent.append(part.slice(address.length));
      } else {
        parent.append(part);
      }
    } else {
      parent.append(part);
    }
  }
  parent.append(text.slice(end));
}

const replySectionIcons = new Map([
  ["温馨提示", "📌"],
  ["影响邮费的因素", "📌"],
  ["影响运费的因素", "📌"],
  ["建议", "💡"],
]);

const deliveryIcons = new Map([
  ["普通快递", "🚚"],
  ["顺丰速运", "🚄"],
  ["大件物流", "📦"],
]);

function replyLabelText(text) {
  return text.trim().replace(/^#{1,6}\s+/, "").replace(/\*\*|__/g, "")
    .replace(/^\p{Extended_Pictographic}\uFE0F?\s*/u, "").replace(/[:：]\s*$/, "").trim();
}

function createReplyIcon(symbol) {
  const icon = document.createElement("span");
  icon.className = "reply-icon";
  icon.setAttribute("aria-hidden", "true");
  icon.textContent = symbol;
  return icon;
}

function renderMarkdown(text) {
  const result = document.createDocumentFragment();
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  const heading = /^(#{1,6})\s+(.+)$/;
  const rule = /^(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})$/;
  const listItem = /^\s*(?:(\d+)[.)]|[-+*])\s+(.+)$/;
  const quote = /^\s*>\s?(.*)$/;
  const fence = /^\s*```/;
  const cells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map((value) => value.trim());
  const tableStarts = (index) => {
    const next = lines[index + 1];
    return lines[index].includes("|") && next?.includes("|")
      && cells(next).length === cells(lines[index]).length
      && cells(next).every((value) => /^:?-{3,}:?$/.test(value));
  };
  const blockStarts = (index) => !lines[index].trim() || heading.test(lines[index])
    || rule.test(lines[index]) || listItem.test(lines[index]) || quote.test(lines[index])
    || fence.test(lines[index]) || tableStarts(index) || replySectionIcons.has(replyLabelText(lines[index]));

  let index = 0;
  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index++;
      continue;
    }
    const title = line.match(heading);
    const item = line.match(listItem);
    const label = replyLabelText(line);
    const labelIcon = replySectionIcons.get(label);
    if (fence.test(line)) {
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      const start = ++index;
      while (index < lines.length && !fence.test(lines[index])) index++;
      code.textContent = lines.slice(start, index++).join("\n");
      pre.append(code);
      result.append(pre);
    } else if (labelIcon) {
      const element = document.createElement(title ? `h${title[1].length}` : "p");
      element.className = "reply-label";
      const text = document.createElement("strong");
      text.textContent = label;
      element.append(createReplyIcon(labelIcon), text);
      result.append(element);
      index++;
    } else if (title) {
      const element = document.createElement(`h${title[1].length}`);
      appendMarkdownInline(element, title[2]);
      result.append(element);
      index++;
    } else if (rule.test(line)) {
      result.append(document.createElement("hr"));
      index++;
    } else if (tableStarts(index)) {
      const wrapper = document.createElement("div");
      wrapper.className = "reply-table";
      const table = document.createElement("table");
      const headers = cells(line);
      const deliveryColumn = headers.findIndex((header) => replyLabelText(header) === "配送方式");
      if (deliveryColumn !== -1) wrapper.classList.add("reply-table--shipping");
      const row = table.createTHead().insertRow();
      for (const value of headers) {
        const cell = document.createElement("th");
        cell.scope = "col";
        appendMarkdownInline(cell, value);
        row.append(cell);
      }
      const body = table.createTBody();
      index += 2;
      while (index < lines.length && lines[index].includes("|") && !blockStarts(index)) {
        const values = cells(lines[index++]);
        const row = body.insertRow();
        headers.forEach((_, column) => {
          const cell = row.insertCell();
          const value = values[column] || "";
          const delivery = column === deliveryColumn ? replyLabelText(value) : "";
          const icon = deliveryIcons.get(delivery);
          if (icon) {
            const label = document.createElement("span");
            label.className = "reply-delivery";
            label.append(createReplyIcon(icon), delivery);
            cell.append(label);
          } else {
            appendMarkdownInline(cell, value);
          }
        });
      }
      wrapper.append(table);
      result.append(wrapper);
    } else if (item) {
      const ordered = Boolean(item[1]);
      const list = document.createElement(ordered ? "ol" : "ul");
      if (ordered) list.start = Number(item[1]);
      let next = item;
      while (next && Boolean(next[1]) === ordered && !rule.test(lines[index])) {
        const entry = document.createElement("li");
        appendMarkdownInline(entry, next[2]);
        list.append(entry);
        next = lines[++index]?.match(listItem);
      }
      result.append(list);
    } else if (quote.test(line)) {
      const block = document.createElement("blockquote");
      const quoted = [];
      while (index < lines.length && quote.test(lines[index])) quoted.push(lines[index++].match(quote)[1]);
      appendMarkdownInline(block, quoted.join("\n"));
      result.append(block);
    } else {
      const paragraph = document.createElement("p");
      const start = index++;
      while (index < lines.length && !blockStarts(index)) index++;
      appendMarkdownInline(paragraph, lines.slice(start, index).join("\n"));
      result.append(paragraph);
    }
  }
  return result;
}
