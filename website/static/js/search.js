(function () {
  "use strict";
  const dialog = document.getElementById("search-dialog");
  if (!dialog || dialog.dataset.searchReady) return;
  dialog.dataset.searchReady = "true";
  const input = document.getElementById("site-search-input");
  const status = document.getElementById("site-search-status");
  const fallback = document.getElementById("search-fallback");
  const results = document.getElementById("site-search-results");
  let index;
  let documents = [];
  let sections;
  let pending = 0;
  let composing = false;
  let renderedQuery;

  function localUrl(path) {
    if (!path) return null;
    try {
      const url = new URL(path, document.baseURI);
      if (url.origin === location.origin && ["http:", "https:"].includes(url.protocol)) return url;
    } catch (_) { /* Ignore invalid index entries. */ }
    return null;
  }

  function loadScript(path) {
    return new Promise(function (resolve, reject) {
      const url = localUrl(path);
      if (!url) return reject(new Error("Invalid search URL"));
      const script = document.createElement("script");
      script.src = url.href;
      const timer = setTimeout(() => script.onerror(), 12000);
      script.onload = function () { clearTimeout(timer); resolve(); };
      script.onerror = function () { clearTimeout(timer); script.remove(); reject(new Error("Search resource unavailable")); };
      document.head.append(script);
    });
  }

  async function loadIndex() {
    if (!window.elasticlunr) await loadScript(dialog.dataset.searchLibrary);
    if (!window.searchIndex) await loadScript(dialog.dataset.searchIndex);
    const loaded = window.elasticlunr.Index.load(window.searchIndex);
    const store = window.searchIndex.documentStore.docs;
    documents = Object.entries(store).map(function ([ref, doc]) {
      return {
        ref, title: String(doc.title || "Untitled"), description: String(doc.description || ""),
        body: String(doc.body || ""), url: localUrl(doc.id || doc.permalink || ref)
      };
    }).filter(doc => doc.url);
    index = loaded;
  }

  // Only the hub ships the heading tree. Never mount fetched markup in the live document.
  async function loadSections() {
    const hub = localUrl(dialog.dataset.docs);
    if (!hub) throw new Error("Invalid docs URL");
    let source = document;
    if (!document.getElementById("section-index")) {
      const response = await fetch(hub, { mode: "same-origin", redirect: "error", signal: AbortSignal.timeout(10000) });
      if (!response.ok) throw new Error("Headings unavailable");
      source = new DOMParser().parseFromString(await response.text(), "text/html");
    }
    const tree = source.getElementById("section-index").content;
    const entries = [];
    for (const page of tree.querySelectorAll("[data-page]")) {
      const aliases = new Map(Array.from(page.querySelectorAll("[data-anchor]"), node => [node.dataset.anchor, node]));
      for (const link of page.querySelectorAll("a[href]")) {
        const url = localUrl(link.getAttribute("href"));
        if (!url || !url.hash || !url.pathname.startsWith(hub.pathname)) continue;
        const alias = aliases.get(url.hash.slice(1));
        const parents = [link.textContent];
        for (let li = link.parentElement.parentElement.closest("li"); li; li = li.parentElement.closest("li")) {
          parents.unshift(li.querySelector(":scope > a").textContent);
        }
        entries.push({
          url, title: [page.dataset.page, ...parents].join(" / "), heading: link.textContent.toLowerCase(),
          terms: alias ? alias.dataset.terms.toLowerCase().split("|") : [],
          priority: alias ? Number(alias.dataset.priority) : 0, description: alias ? alias.textContent : ""
        });
      }
    }
    if (!entries.length) throw new Error("Missing heading tree");
    sections = entries;
  }

  function pageHits(query) {
    const scores = new Map();
    const identifier = /\w[_.]\w/.test(query);
    const options = { fields: { title: { boost: 5 }, description: { boost: 2 }, body: { boost: 1 } }, expand: true, bool: "AND" };
    for (const phrase of new Set([query, identifier ? query.replace(/[_.]+/g, " ") : query])) {
      for (const hit of index.search(phrase, options)) {
        const score = hit.score * (phrase === query ? 1 : 0.8);
        scores.set(hit.ref, Math.max(scores.get(hit.ref) || 0, score));
      }
    }
    const matches = [];
    for (const doc of documents) {
      let score = scores.get(doc.ref) || 0;
      if (doc.title.toLowerCase().includes(query)) score += 30;
      if (doc.description.toLowerCase().includes(query)) score += 12;
      if (identifier && doc.body.toLowerCase().includes(query)) score += 8;
      if (!score) continue;
      const text = (doc.body || doc.description).replace(/\s+/g, " ");
      const start = Math.max(0, text.toLowerCase().indexOf(query) - 55);
      matches.push({ ...doc, score: score * (doc.url.pathname.includes("/docs/") ? 1.2 : 1),
        description: (start ? "…" : "") + text.slice(start, start + 180) + (text.length > start + 180 ? "…" : "") });
    }
    return matches.sort((a, b) => b.score - a.score);
  }

  function sectionHits(query) {
    const hits = [];
    for (const entry of sections || []) {
      const score = entry.terms.includes(query) ? 4 + entry.priority
        : entry.heading === query ? 4 : entry.heading.includes(query) ? 3
        : entry.title.toLowerCase().includes(query) ? 1 : 0;
      if (score) hits.push({ ...entry, score });
    }
    return hits.sort((a, b) => b.score - a.score);
  }

  function render() {
    // A late load must not replace the link currently selected with the keyboard.
    if (results.contains(document.activeElement) && renderedQuery === input.value.trim().toLowerCase()) return;
    results.replaceChildren();
    const query = input.value.trim().toLowerCase();
    renderedQuery = query;
    const partial = !pending && (!sections || !index);
    fallback.hidden = !partial;
    let message = "Search documentation, examples, and guides.";
    if (query && !composing) {
      const headings = sectionHits(query);
      let pages = [];
      let invalid = false;
      try { if (index) pages = pageHits(query); } catch (_) { invalid = true; }
      // Keep room for a general result even for common heading words.
      const seen = new Set();
      for (const hit of [...headings.slice(0, pages.length ? 6 : 8), ...pages]) {
        const key = hit.url.pathname + hit.url.hash;
        if (seen.has(key)) continue;
        seen.add(key);
        const item = document.createElement("li");
        const link = document.createElement("a");
        link.href = hit.url.href;
        link.className = "search-result";
        const title = document.createElement("span");
        title.className = "search-result-title";
        title.textContent = hit.title;
        link.append(title);
        if (hit.description) {
          const detail = document.createElement("span");
          detail.className = "search-result-snippet";
          detail.textContent = hit.description;
          link.append(detail);
        }
        item.append(link);
        results.append(item);
        if (seen.size === 8) break;
      }
      message = seen.size ? seen.size + (seen.size === 1 ? " result." : " results shown.") + " Use arrow keys to browse."
        : invalid ? "Try a shorter phrase." : "No results. Try another phrase.";
    }
    if (pending) message = "Loading search…";
    if (partial) message = !index && !sections ? "Search could not load." : "Partial search. " + message;
    status.textContent = message;
  }

  dialog.addEventListener("site:dialog-open", function () {
    if (!pending) {
      const jobs = [];
      if (!sections) jobs.push(loadSections());
      if (!index) jobs.push(loadIndex());
      pending = jobs.length;
      jobs.forEach(job => job.catch(() => { /* Reopen to retry just this source. */ }).finally(() => {
        pending -= 1;
        render();
      }));
    }
    render();
  });
  input.addEventListener("focus", render);
  input.addEventListener("input", render);
  input.addEventListener("compositionstart", () => { composing = true; render(); });
  input.addEventListener("compositionend", () => { composing = false; render(); });
  dialog.addEventListener("close", () => { composing = false; });
  dialog.addEventListener("keydown", function (event) {
    if (event.isComposing || composing) return;
    if (event.key === "Escape") {
      event.preventDefault();
      dialog.close();
      return;
    }
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const links = Array.from(results.querySelectorAll("a"));
    const current = links.indexOf(document.activeElement);
    if (event.key === "Enter" && pending) {
      event.preventDefault();
      return;
    }
    if (event.key === "Enter" && document.activeElement === input) {
      event.preventDefault();
      if (links.length && renderedQuery === input.value.trim().toLowerCase()) links[0].click();
      return;
    }
    if (pending || !links.length || (event.key !== "ArrowDown" && event.key !== "ArrowUp")) return;
    if (document.activeElement !== input && current < 0) return;
    event.preventDefault();
    if (current === 0 && event.key === "ArrowUp") input.focus();
    else {
      const next = current < 0 ? (event.key === "ArrowDown" ? 0 : links.length - 1) : Math.min(links.length - 1, current + (event.key === "ArrowDown" ? 1 : -1));
      links[next].focus();
    }
  });
  document.addEventListener("keydown", function (event) {
    if (event.defaultPrevented || event.repeat || event.isComposing || event.altKey || event.shiftKey || event.ctrlKey === event.metaKey || event.key.toLowerCase() !== "k") return;
    if (!window.AIAgentsSite) return;
    event.preventDefault();
    window.AIAgentsSite.openDialog(dialog.id, document.activeElement);
  });
})();
