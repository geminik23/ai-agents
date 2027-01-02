// Filter the canonical Markdown table in place, preserving its links and semantics.
(() => {
  const links = [...document.querySelectorAll(".road-nav a")];
  const sections = links.map(link => document.getElementById(link.hash.slice(1)));
  let frame;
  function indicate() {
    frame = null;
    const active = sections.findLastIndex(section => section.getBoundingClientRect().top <= innerHeight * .4);
    links.forEach((link, i) => {
      if (i === active) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }
  function schedule() {
    if (!frame) frame = requestAnimationFrame(indicate);
  }
  addEventListener("scroll", schedule, { passive: true });
  addEventListener("resize", schedule);
  indicate();

  const table = document.querySelector("#feature-catalog + p + table");
  if (!table) return;
  const rows = [...table.tBodies[0].rows];
  const form = document.createElement("form");
  form.className = "feature-search";
  form.innerHTML = '<label>Search features <input type="search" placeholder="Try memory"></label>' +
    '<button class="btn btn-outline" type="reset">Reset</button><output></output>';
  const input = form.querySelector("input");
  function filter() {
    const words = input.value.trim().toLowerCase().split(/\s+/);
    let count = 0;
    for (const row of rows) {
      const text = row.textContent.toLowerCase();
      row.hidden = !words.every(word => text.includes(word));
      if (!row.hidden) count++;
    }
    form.querySelector("output").textContent = count ? count + " of " + rows.length + " features" : "No matching features";
    schedule();
  }
  form.addEventListener("submit", event => event.preventDefault());
  form.addEventListener("input", filter);
  form.addEventListener("reset", () => { requestAnimationFrame(filter); input.focus(); });
  table.before(form);
  filter();
})();
