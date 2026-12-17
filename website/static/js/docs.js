(function () {
  "use strict";
  const containers = Array.from(document.querySelectorAll("[data-toc]"));
  if (!containers.length || document.documentElement.dataset.tocReady) return;
  document.documentElement.dataset.tocReady = "true";
  const links = [];
  const headingLinks = new Map();
  containers.forEach(function (container) {
    container.querySelectorAll("a[href]").forEach(function (link) {
      let url;
      try { url = new URL(link.href, document.baseURI); } catch (_) { return; }
      if (url.pathname !== location.pathname || !url.hash) return;
      let id;
      try { id = decodeURIComponent(url.hash.slice(1)); } catch (_) { return; }
      const heading = document.getElementById(id);
      if (!heading) return;
      links.push(link);
      if (!headingLinks.has(heading)) headingLinks.set(heading, []);
      headingLinks.get(heading).push(link);
    });
  });
  const headings = Array.from(headingLinks.keys()).sort(function (a, b) {
    return a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1;
  });
  if (!headings.length) return;
  let active;
  function mark(heading) {
    if (active === heading) return;
    active = heading;
    links.forEach(function (link) {
      link.removeAttribute("aria-current");
      link.classList.remove("is-active");
      link.classList.remove("is-active-ancestor");
    });
    headingLinks.get(heading).forEach(function (link) {
      link.setAttribute("aria-current", "location");
      link.classList.add("is-active");
      let group = link.closest(".docs-toc-children");
      while (group) {
        group.parentElement.querySelector(":scope > a").classList.add("is-active-ancestor");
        group = group.parentElement.closest(".docs-toc-children");
      }
    });
    // A reader's disclosure choices remain theirs; highlighting never closes or opens TOC details.
  }
  let scheduled = false;
  function update() {
    scheduled = false;
    const header = document.querySelector(".site-header");
    const tools = document.querySelector(".docs-mobile-tools");
    const threshold = Math.max(header.getBoundingClientRect().bottom, tools.getBoundingClientRect().bottom) + 32;
    let current = headings[0];
    headings.forEach(function (heading) {
      if (heading.getBoundingClientRect().top <= threshold) current = heading;
    });
    mark(current);
  }
  function schedule() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(update);
  }
  window.addEventListener("scroll", schedule, { passive: true });
  window.addEventListener("resize", schedule);
  // Reveal a direct destination once. Scrolling alone never overrides disclosure choices.
  function reveal() {
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch (_) { return; }
    const target = document.getElementById(id);
    if (!headingLinks.has(target)) return;
    target.tabIndex = -1;
    target.focus({ preventScroll: true });
    headingLinks.get(target).forEach(function (link) {
      let group = link.closest(".docs-toc-children");
      while (group) {
        group.open = true;
        group = group.parentElement.closest(".docs-toc-children");
      }
    });
    mark(target);
  }
  window.addEventListener("hashchange", reveal);
  document.addEventListener("click", function (event) {
    const link = event.target.closest("a[href]");
    if (link && link.href === location.href && !event.ctrlKey && !event.metaKey && !event.shiftKey) requestAnimationFrame(reveal);
  });
  reveal();
  window.addEventListener("load", schedule);
  update();
})();
