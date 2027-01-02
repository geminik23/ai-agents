(() => {
    "use strict";
    const gallery = document.querySelector("[data-example-gallery]");
    if (!gallery) return;
    const form = gallery.querySelector("[data-example-filters]");
    const count = gallery.querySelector("[data-example-count]");
    const empty = gallery.querySelector("[data-example-empty]");
    const groups = gallery.querySelectorAll("[data-example-group]");
    const cards = Array.from(gallery.querySelectorAll("[data-example-card]"), (element) => {
        const routes = Array.from(element.querySelectorAll("[data-setup]"));
        const common = element.cloneNode(true);
        common.querySelectorAll("[data-setup]").forEach((node) => node.remove());
        const { goal, features, aliases = "" } = element.dataset;
        const title = element.querySelector("h3 a");
        return {
            element, goal, routes, title, defaultUrl: title.href,
            feature: features.split("|"),
            setup: routes.map((route) => route.dataset.setup),
            text: [common.textContent, goal, features, aliases].join(" ").toLowerCase(),
        };
    });
    const fields = form.elements;
    // Populate controls from the rendered catalog so new recipes need only metadata.
    for (const name of ["goal", "feature", "setup"]) {
        const values = new Set(cards.flatMap((card) => card[name]));
        for (const value of [...values].sort()) {
            const option = document.createElement("option");
            option.value = value;
            option.textContent = value;
            fields.namedItem(name).append(option);
        }
    }
    const goals = fields.namedItem("goal");
    const choices = form.querySelector(".goal-choices");
    for (const option of Array.from(goals.options).slice(1)) {
        const button = document.createElement("button");
        button.type = "button";
        button.value = button.textContent = option.value;
        button.addEventListener("click", () => {
            goals.value = goals.value === button.value ? "" : button.value;
            update();
        });
        choices.append(button);
    }
    goals.closest("label").hidden = true;
    const update = () => {
        const terms = fields.namedItem("query").value.trim().toLowerCase()
            .replace(/\bno(?:[\s-]+api)?[\s-]+key\b/g, "no-key").split(/\s+/).filter(Boolean);
        const goal = fields.namedItem("goal").value;
        const feature = fields.namedItem("feature").value;
        const setup = fields.namedItem("setup").value;
        const keyless = fields.namedItem("keyless").checked;
        for (const button of choices.children) button.setAttribute("aria-pressed", button.value === goal);
        let visible = 0;
        for (const card of cards) {
            // A live route cannot satisfy a requirement on the separate fixed check.
            const routes = card.routes.filter((route) => {
                const text = [card.text, route.dataset.setup, route.textContent].join(" ").toLowerCase();
                const needsKey = !["No-key check", "Local model"].includes(route.dataset.setup);
                route.hidden = (keyless && needsKey) || (setup && route.dataset.setup !== setup) || !terms.every((term) => text.includes(term));
                return !route.hidden;
            });
            const matches = routes.length > 0 && (!goal || card.goal === goal) && (!feature || card.feature.includes(feature));
            // Recipe routes are links; workflow routes wrap a link and its prerequisites.
            const selected = routes.length === 1 && (setup || keyless || terms.length) ? routes[0] : null;
            const link = selected?.matches("a") ? selected : selected?.querySelector("a");
            card.title.href = link?.href ?? card.defaultUrl;
            card.element.hidden = !matches;
            if (matches) visible += 1;
        }
        groups.forEach((group) => { group.hidden = !group.querySelector("[data-example-card]:not([hidden])"); });
        count.textContent = `${visible} of ${cards.length} starting points`;
        empty.hidden = visible !== 0;
    };
    form.addEventListener("submit", (event) => event.preventDefault());
    form.addEventListener("input", update);
    form.addEventListener("change", update);
    // Native reset updates field values after the event; refresh once it completes.
    form.addEventListener("reset", () => requestAnimationFrame(update));
    gallery.querySelector("[data-example-reset]").addEventListener("click", () => {
        form.reset();
        fields.namedItem("query").focus();
    });
    form.hidden = false;
    update();
})();
