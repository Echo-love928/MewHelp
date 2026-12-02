(() => {
  const modules = [
    {id: "kb", label: "知识库", href: "/kb"},
    {id: "rag-eval", label: "RAG 评估", href: "/rag-eval"},
    {id: "review", label: "飞轮待审", href: "/review"},
    {id: "observability", label: "观测与成本", href: "/observability"},
    {id: "topics", label: "主题分布", href: "/topics"},
    {id: "acceptance", label: "分类器验收", href: "/acceptance", sections: [
      ["/acceptance", "总览"], ["/acceptance/eval", "评测详情"],
      ["/acceptance/data", "数据产物"], ["/acceptance/errors", "错例复核"],
    ]},
  ];
  const states = {
    ready: ["正常", ""],
    attention: ["待处理", "warning"],
    empty: ["暂无数据", "neutral"],
    unavailable: ["读不到", "neutral"],
  };
  const node = (tag, content, className) => {
    const element = document.createElement(tag);
    if (content != null) element.textContent = content;
    if (className) element.className = className;
    return element;
  };

  function mountAdminNav(active) {
    let target = document.getElementById("admin-nav");
    if (!target) {
      target = node("header");
      target.id = "admin-nav";
      document.body.prepend(target);
    }
    const styles = node("style", `
      .mew-admin-nav {
        border-bottom: 3px solid var(--ink, #34262e);
        background: var(--apricot, #ffa35f);
        color: var(--ink, #34262e);
        font: 700 .875rem/1.3 system-ui, "Microsoft YaHei UI", sans-serif;
      }
      .mew-admin-links, .mew-admin-sections {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        padding: 11px var(--board-padding, 20px);
      }
      .mew-admin-nav a {
        display: inline-flex;
        align-items: center;
        min-height: 44px;
        padding: 5px 10px;
        color: inherit;
        text-decoration: none;
      }
      .mew-admin-nav a:hover, .mew-admin-nav a[aria-current] {
        background: var(--canvas, #fff4df);
      }
      .mew-admin-nav a[aria-current] { box-shadow: inset 0 -2px 0 var(--ink, #34262e); }
      .mew-admin-nav .brand {
        gap: 12px;
        padding-inline: 0;
        margin-inline-end: 10px;
        font-weight: 800;
        font-size: 1.125rem;
      }
      .mew-admin-nav .brand:hover { background: transparent; text-decoration: underline; }
      .mew-admin-nav .back {
        margin-inline-start: auto;
        border: 2px solid var(--ink, #34262e);
        background: var(--paper, #fffaf0);
        box-shadow: 3px 3px 0 var(--ink, #34262e);
      }
      .mew-admin-sections {
        padding-block: 2px;
        border-top: 2px solid var(--ink, #34262e);
        background: var(--sand, #ffedcf);
      }
      .mew-admin-sections a:hover { background: var(--hover-paper, #ffe3b8); }
      @media (max-width: 600px) {
        .mew-admin-links, .mew-admin-sections { gap: 5px; }
        .mew-admin-nav .brand { flex-basis: 100%; margin-inline-end: 0; }
        .mew-admin-nav .brand .avatar { width: 36px; }
        .mew-admin-nav .brand .cat-mark { width: 20px; }
        .mew-admin-sections { display: grid; grid-template-columns: repeat(auto-fit, minmax(68px, 1fr)); }
        .mew-admin-sections a { justify-content: center; padding-inline: 4px; white-space: nowrap; }
      }
    `);
    const nav = node("nav", null, "mew-admin-nav");
    nav.setAttribute("aria-label", "后台导航");
    const links = node("div", null, "mew-admin-links");
    function add(parent, label, href, className, selected) {
      const link = node("a", label, className);
      link.href = href;
      if (selected) link.setAttribute("aria-current", "page");
      parent.append(link);
      return link;
    }
    const brand = add(links, "小喵臻选", "/admin", "brand");
    const avatar = node("span", null, "avatar");
    avatar.setAttribute("aria-hidden", "true");
    avatar.append(node("span", null, "cat-mark"));
    brand.prepend(avatar);
    add(links, "后台管理", "/admin", "", active === "home");
    for (const module of modules.filter(module => module.href)) {
      add(links, module.label, module.href, "", active === module.id);
    }
    add(links, "返回客服", "/", "back");
    nav.append(links);
    if (active === "kb") {
      const sections = node("div", null, "mew-admin-sections");
      for (const [id, label] of [
        ["ingest", "手工录入"], ["materials", "建库材料"], ["mining", "挖知识"],
        ["vector", "向量化"], ["search", "检索自测"], ["recent", "最近入库"],
      ]) add(sections, label, "#" + id);
      nav.append(sections);
    }
    const subpages = modules.find(module => module.id === active)?.sections;
    if (subpages) {
      const sections = node("div", null, "mew-admin-sections");
      for (const [href, label] of subpages) add(sections, label, href, "", location.pathname === href);
      nav.append(sections);
    }
    target.replaceChildren(styles, nav);
  }

  async function api(path, method = "GET", body) {
    const options = {method, headers: {Accept: "application/json"}};
    if (body !== undefined) {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    const response = await fetch(path, options);
    const result = await response.json();
    if (!response.ok) {
      const detail = result.detail;
      const error = new Error(typeof detail === "string" ? detail : detail?.message || "请求失败，请重试");
      error.detail = detail;
      throw error;
    }
    return result;
  }

  function stats(metrics = {}) {
    const list = node("dl", null, "mini-metrics");
    for (const [label, count] of Object.entries(metrics)) {
      const item = node("div");
      item.append(node("dt", label), node("dd", count ?? "—"));
      list.append(item);
    }
    return list;
  }

  async function adminHome() {
    const target = document.getElementById("admin-modules");
    target.replaceChildren(node("p", "正在读取模块状态…", "muted"));
    let data = {};
    try {
      data = (await api("/api/admin/overview")).modules;
    } catch {
      // Render the module links even if no readouts are currently available.
    }
    target.replaceChildren(...modules.map(module => {
      const state = data[module.id] || {state: "unavailable", summary: "模块状态暂时读不到"};
      const [label, color] = states[state.state];
      const card = node("section", null, "panel");
      const heading = node("header", null, "panel-heading");
      heading.append(node("h2", module.label), node("span", module.href ? label : "未接入", "pill " + color));
      card.append(heading, node("p", state.summary, "module-summary"));
      if (state.metrics) card.append(stats(state.metrics));
      if (module.href) {
        const link = node("a", `进入${module.label}`, "primary button-link");
        link.href = module.href;
        card.append(link);
      }
      return card;
    }));
  }

  window.mountAdminNav = mountAdminNav;
  window.MewAdmin = {api, node};
  const active = document.body.dataset.adminPage;
  if (active) mountAdminNav(active);
  if (active === "home") adminHome();
})();
