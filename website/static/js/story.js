// Scrolling drives every desktop step. Reduced motion suppresses only animation.
(() => {
  if (!window.ResizeObserver) return;
  const walk = document.querySelector("[data-walk]");
  const stage = walk.querySelector(".walk-stage");
  const beats = [...stage.querySelectorAll(".beat")];
  const blocks = [...stage.querySelectorAll("[data-block]")];
  const controls = [...stage.querySelectorAll("nav [data-go]")];
  const adds = [...stage.querySelectorAll("button[data-go]")];
  const wide = matchMedia("(min-width:981px) and (min-height:560px)");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let current = -1;
  let transitions = [];
  let frame;
  let top, stride;

  function select(index) {
    if (index === current) return;
    const previous = current;
    transitions.forEach(animation => animation.cancel());
    transitions = [];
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
    if (previous >= 0 && walk.classList.contains("pinned") && !reduced.matches && stage.animate) {
      // Reveal the newly added lines in place, leaving the stored file and hit targets intact.
      const detail = beats[index].querySelector(".beat-detail") || beats[index];
      transitions.push(detail.animate([{opacity: 0}, {opacity: 1}], {duration: 320}));
      if (index > previous && blocks[index]) {
        transitions.push(blocks[index].animate([
          {clipPath: "inset(0 0 100% 0)"}, {clipPath: "inset(0)"}
        ], {duration: 380, easing: "ease-out"}));
      }
    }
    stage.dispatchEvent(new Event("wires", { bubbles: true }));
  }

  function update() {
    frame = null;
    if (walk.classList.contains("pinned")) {
      const step = stride > 0 ? Math.floor((scrollY - top) / stride) : 0;
      select(Math.min(beats.length - 1, Math.max(0, step)));
    } else {
      let index = 0;
      beats.forEach((beat, i) => {
        if (beat.getBoundingClientRect().top < innerHeight * .5) index = i;
      });
      select(index);
    }
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(update);
  }

  // Never clip a tall step. Preserve the reader's location when releasing a pinned stage.
  function layout(forceStack = false) {
    const wasPinned = walk.classList.contains("pinned");
    // Keep a reader below the story at the same content offset. CSS vh would
    // already have changed before resize fires, so use the previous pixel height.
    const oldTop = walk.getBoundingClientRect().top;
    const oldHeight = walk.offsetHeight;
    const open = walk.querySelector("details[open]");
    const pin = forceStack !== true && wide.matches && !open;
    walk.classList.toggle("pinned", pin);
    if (pin) walk.style.height = (innerHeight * 3.7) + "px";
    else walk.style.removeProperty("height");
    top = scrollY + walk.getBoundingClientRect().top;
    stride = (walk.offsetHeight - innerHeight) / beats.length;
    if (oldTop < 0 && oldTop + oldHeight < innerHeight * .5) {
      scrollBy(0, walk.offsetHeight - oldHeight);
    } else if (wasPinned !== pin && oldTop < 0) {
      if (pin) scrollTo(0, top + (Math.max(0, current) + .5) * stride);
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

  function jump(index) {
    const hash = controls[index].hash;
    if (location.hash !== hash) history.pushState(null, "", hash);
    go(index);
  }

  function bookmark() {
    const target = document.getElementById(location.hash.slice(1));
    if (target?.closest(".whole")) {
      target.closest(".whole").open = true;
      layout();
      target.scrollIntoView();
      return;
    }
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
    } else jump(Number(step.dataset.go));
  });
  stage.querySelectorAll("details").forEach(details => details.addEventListener("toggle", layout));
  walk.querySelector(".walk-controls nav").addEventListener("keydown", event => {
    const i = controls.indexOf(event.target);
    const next = {ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: beats.length - 1, " ": i}[event.key];
    if (next === undefined || i < 0) return;
    event.preventDefault();
    jump((next + beats.length) % beats.length);
  });
  reduced.addEventListener("change", () => transitions.forEach(animation => animation.cancel()));
  wide.addEventListener("change", layout);
  addEventListener("resize", layout);
  addEventListener("hashchange", bookmark);
  addEventListener("pageshow", layout);
  addEventListener("scroll", schedule, { passive: true });
  new ResizeObserver(layout).observe(document.querySelector(".site-header"));
  new ResizeObserver(() => {
    if (walk.classList.contains("pinned") && stage.offsetHeight > innerHeight) {
      layout(true);
    }
  }).observe(stage);
  layout();
  bookmark();
})();
