// The unenhanced layout is also the short-window and reduced-motion layout.
(() => {
  const walk = document.querySelector("[data-walk]");
  const stage = walk.querySelector(".walk-stage");
  const beats = [...stage.querySelectorAll(".beat")];
  const blocks = [...stage.querySelectorAll("[data-block]")];
  const controls = [...stage.querySelectorAll("nav [data-go]")];
  const adds = [...stage.querySelectorAll("button[data-go]")];
  const wide = matchMedia("(min-width:981px) and (min-height:620px) and (prefers-reduced-motion:no-preference)");
  let current = -1;
  let frame;
  let top, stride;

  function select(index) {
    if (index === current) return;
    current = index;
    stage.classList.toggle("advanced", index > 0);
    stage.classList.toggle("complete", index === beats.length - 1);
    beats.forEach((beat, i) => {
      beat.classList.toggle("past", i < index);
      beat.classList.toggle("future", i > index);
      if (blocks[i]) blocks[i].classList.toggle("future", i > index);
      controls[i].setAttribute("aria-current", i === index ? "step" : "false");
    });
    adds.forEach(button => button.hidden = Number(button.dataset.go) <= index);
    if (stage.contains(document.activeElement) && !document.activeElement.getClientRects().length) {
      controls[index].focus({ preventScroll: true });
    }
    stage.dispatchEvent(new Event("wires", { bubbles: true }));
  }

  function update() {
    frame = null;
    if (walk.classList.contains("pinned")) {
      const step = Math.floor((scrollY - top) / stride);
      select(Math.min(beats.length - 1, Math.max(0, step)));
    } else {
      const index = beats.findLastIndex(beat => beat.getBoundingClientRect().top < innerHeight * .5);
      select(Math.max(0, index));
    }
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(update);
  }

  // Never clip a tall step. Preserve the reader's location when releasing a pinned stage.
  function layout() {
    const wasPinned = walk.classList.contains("pinned");
    const oldTop = walk.getBoundingClientRect().top;
    const oldHeight = walk.offsetHeight;
    const open = walk.querySelector("details[open]");
    const pin = wide.matches && !open;
    walk.classList.toggle("pinned", pin);
    top = scrollY + walk.getBoundingClientRect().top;
    stride = (walk.offsetHeight - innerHeight) / beats.length;
    if (wasPinned !== pin && oldTop < 0) {
      if (oldTop + oldHeight <= 0) scrollBy(0, walk.offsetHeight - oldHeight);
      else if (pin) scrollTo(0, top + (Math.max(0, current) + .5) * stride);
      else (open || beats[current]).scrollIntoView({ block: "center" });
    }
    update();
  }

  function go(i) {
    if (walk.classList.contains("pinned")) {
      scrollTo({ top: top + (i + .5) * stride, behavior: "instant" });
      select(i);
      controls[i].focus({ preventScroll: true });
    } else {
      beats[i].focus({ preventScroll: true });
      beats[i].scrollIntoView({ block: "start" });
    }
  }

  function bookmark() {
    const target = document.getElementById(location.hash.slice(1));
    const i = beats.findIndex(beat => beat.contains(target));
    if (i !== -1) go(i);
  }

  stage.addEventListener("click", event => {
    const full = event.target.closest("[data-full]");
    const step = event.target.closest("[data-go]");
    if (!step && !full || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    if (full) {
      const details = beats.at(-2).querySelector("details");
      details.open = true;
      layout();
      details.querySelector("summary").focus();
      details.scrollIntoView();
    } else go(Number(step.dataset.go));
  });
  stage.querySelectorAll("details").forEach(details => details.addEventListener("toggle", layout));
  walk.querySelector(".walk-controls nav").addEventListener("keydown", event => {
    const i = controls.indexOf(event.target);
    const next = {ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: beats.length - 1, " ": i}[event.key];
    if (next === undefined || i < 0) return;
    event.preventDefault();
    go((next + beats.length) % beats.length);
  });
  wide.addEventListener("change", layout);
  addEventListener("resize", layout);
  addEventListener("hashchange", bookmark);
  addEventListener("pageshow", layout);
  addEventListener("scroll", schedule, { passive: true });
  new ResizeObserver(layout).observe(document.querySelector(".site-header"));
  new ResizeObserver(() => {
    if (walk.classList.contains("pinned") && stage.offsetHeight > innerHeight) {
      walk.classList.remove("pinned");
      beats[current].scrollIntoView({ block: "center" });
    }
  }).observe(stage);
  layout();
  bookmark();
})();
