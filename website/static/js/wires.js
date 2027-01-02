// Connect only visible pairs, within their own example. Text remains usable without SVG.
(() => {
  if (!window.IntersectionObserver || !window.ResizeObserver) return;
  const ns = "http://www.w3.org/2000/svg";
  const visible = new Set();
  const layers = new Map();
  let frame;
  function draw(box) {
    if (getComputedStyle(layers.get(box)).display === "none") return;
    const origin = box.getBoundingClientRect();
    const rows = [...box.querySelectorAll("[data-row]")].filter(r => r.getClientRects().length);
    const paths = [];
    const stacked = box.classList.contains("walk-pair") && !box.closest(".pinned");
    for (const result of box.querySelectorAll(stacked ? "[data-trace]" : "[data-result]")) {
      if (!result.getClientRects().length) continue;
      const row = rows.find(r => r.dataset.row === (result.dataset.trace || result.dataset.result));
      if (!row) continue;
      const a = row.getBoundingClientRect();
      const file = row.closest(".compare-source, .policy-file") || row.closest("pre");
      const edge = file ? file.getBoundingClientRect() : a;
      const b = result.getBoundingClientRect();
      const side = edge.right + 12 < b.left;
      const x = (side ? edge.right : Math.min(edge.left,b.left) - 12) - origin.left;
      const y = a.top + a.height / 2 - origin.top;
      const end = b.left - origin.left;
      const icon = result.querySelector(".tick")?.getBoundingClientRect();
      const bottom = (icon?.width ? icon.top + icon.height / 2 : b.top + Math.min(18, b.height / 2)) - origin.top;
      const mid = (x + end) / 2;
      const d = side ? `M${x} ${y} C${mid} ${y} ${mid} ${bottom} ${end} ${bottom}`
                     : `M${edge.left-origin.left} ${y} H${x} V${bottom} H${end}`;
      const path = document.createElementNS(ns,"path");
      path.setAttribute("d",d);
      path.dataset.wire = row.dataset.row;
      if (side && box.classList.contains("walk-pair")) {
        const start = document.createElementNS(ns, "circle");
        start.setAttribute("cx", x);
        start.setAttribute("cy", y);
        start.setAttribute("r", "3");
        start.setAttribute("fill", "var(--success)");
        paths.push(start);
      }
      paths.push(path);
    }
    layers.get(box).replaceChildren(...paths);
  }
  function schedule() {
    if (!frame && !document.hidden) frame = requestAnimationFrame(() => {
      frame = null;
      visible.forEach(draw);
    });
  }
  const size = new ResizeObserver(schedule);
  const observer = new IntersectionObserver(entries => {
    for (const item of entries) {
      if (item.isIntersecting) visible.add(item.target);
      else visible.delete(item.target);
    }
    schedule();
  });
  for (const box of document.querySelectorAll("[data-wires]")) {
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("aria-hidden", "true");
    svg.classList.add("wires");
    box.append(svg);
    layers.set(box,svg);
    observer.observe(box);
    size.observe(box);
    box.querySelectorAll("pre, [data-result], .role-controls, .beat").forEach(el => size.observe(el));
    function highlight(event) {
      const target = event.target.closest("[data-result], [data-row], [data-trace]");
      const key = target?.dataset.result || target?.dataset.row || target?.dataset.trace;
      box.querySelectorAll("[data-row],[data-result],[data-trace],[data-wire]").forEach(el => {
        el.classList.toggle("lit", !!key && Object.values(el.dataset).includes(key));
      });
    }
    for (const event of ["pointerover","focusin","pointerdown"]) box.addEventListener(event,highlight);
    for (const event of ["pointerleave","focusout"]) box.addEventListener(event,() =>
      box.querySelectorAll(".lit").forEach(el => el.classList.remove("lit")));
  }
  // A sticky code column moves inside its row without resizing it.
  if (document.querySelector(".lesson[data-wires]")) {
    addEventListener("scroll", () => { if (visible.size) schedule(); }, { passive: true });
  }
  document.addEventListener("wires", schedule);
  document.addEventListener("visibilitychange",schedule);
  document.getElementById("theme-toggle")?.addEventListener("click", schedule);
  addEventListener("resize",schedule);
  document.fonts.ready.then(schedule);
})();
