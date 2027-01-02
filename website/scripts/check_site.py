#!/usr/bin/env python3
"""Check the wrapper's rendered HTML, without a browser or a provider."""

from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import tomllib
from urllib.parse import unquote, urljoin, urlsplit
from xml.etree import ElementTree

from home_story import definitions

SITE = Path(__file__).resolve().parents[1]
PUBLIC = SITE / "public"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


class Page(HTMLParser):
    """Collect HTML destinations, navigation surfaces and cell text in document order."""

    def __init__(self, file):
        super().__init__()
        self.ids = set()
        self.links = []
        self.headings = []
        self.h1 = 0
        self.tables = {}
        self.navs = []
        self.tocs = []
        self.lookup = []
        self.pager = {}
        self.downloads = []
        self.tabs = {}
        self.presets = []
        self.files = []
        self.steps = []
        self._file_copy = False
        self.lines = []
        self.results = []
        self.tutorial = []
        self.fields = []
        self.targets = []
        self.choices = 0
        self.policy = []
        self.actions = []
        self._row_number = None
        self._code = None
        self.cards = 0
        self.canonical = None
        self._nav = self._heading = self._row = self._cell = None
        self._field = False
        self._template = False
        self.file = file
        self.feed(file.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        classes = props.get("class", "").split()
        key = props.get("id")
        if key:
            require(key not in self.ids, f"Duplicate ID: {self.file}#{key}")
            self.ids.add(key)
        if props.get("role") == "tab" or "data-tab" in props:
            self.tabs[key] = (props["aria-controls"], props.get("aria-selected"))
        if "data-policy" in props:
            self.policy.append(props["data-policy"])
        if "data-setting" in props:
            self.actions.append(props["data-setting"])
        if "data-preset" in props:
            self.presets.append(props["data-preset"])
        if tag == "pre" and props.get("data-copy-label") == "Copy YAML":
            self._code = []
        if tag == "pre" and props.get("data-copy-label") == "Copy file":
            self._file_copy = True
            self._code = []
        if tag == "span" and "data-row" in props:
            self.fields.append(props["data-row"])
            self._field = True
        if tag == "dt" and "data-result" in props:
            self.targets.append(props["data-result"])
        if props.get("data-row") == "choice":
            self.choices += 1
        if "data-row" in props and "story-line" in classes:
            self._row_number = int(props["data-row"])
        if tag == "code" and self._row_number is not None:
            self._code = []
        if tag == "h2" and props.get("data-result", "").isdigit():
            self.results.append(int(props["data-result"]))
        if tag == "link" and props.get("rel") == "canonical":
            self.canonical = props["href"]
        if tag == "h1":
            self.h1 += 1
        if tag in ("h2", "h3", "h4", "h5", "h6"):
            self._heading = key
            if key and key not in ("site-menu-title", "search-title", "docs-menu-title", "toc-title"):
                self.headings.append(key)
        if tag == "template" and key == "section-index":
            self._template = True
        if tag == "nav":
            for name, lists in (("docs-page-navigation", self.navs), ("docs-toc-nav", self.tocs)):
                if name in classes:
                    self._nav = []
                    lists.append(self._nav)
        if "data-example-card" in props:
            self.cards += 1
        if tag == "a" and "href" in props:
            href = props["href"]
            self.links.append(href)
            if self._nav is not None:
                self._nav.append(href)
            if self._template:
                self.lookup.append(href)
            if props.get("rel") in ("prev", "next"):
                self.pager[props["rel"]] = href
            if "download" in props:
                self.downloads.append((props["download"], href))
        if tag == "table":
            self._rows = self.tables.setdefault(self._heading, [])
        if tag == "tr":
            self._row = []
        if tag == "td":
            self._cell = []

    def handle_data(self, data):
        if self._field:
            self.tutorial.append(data)
        if self._code is not None:
            self._code.append(data)
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag):
        if tag == "span":
            self._field = False
        if tag == "code" and self._row_number is not None:
            self.lines.append((self._row_number, "".join(self._code)))
            self._row_number = self._code = None
        if tag == "pre" and self._code is not None:
            text = "".join(self._code)
            if self._file_copy:
                self.steps.append(text)
                self._file_copy = False
            else:
                self.files.append(text)
            self._code = None
        if tag == "nav":
            self._nav = None
        if tag == "template":
            self._template = False
        if tag == "td":
            self._row.append("".join(self._cell).strip())
            self._cell = None
        if tag == "tr" and self._row:
            self._rows.append(self._row)


def docs_order():
    docs = []
    for path in (SITE / "content/docs").glob("*.md"):
        if path.stem != "_index":
            meta = tomllib.loads(path.read_text(encoding="utf-8").split("+++", 2)[1])
            docs.append((meta["weight"], path.stem, meta["extra"]))
    require(len({weight for weight, _, _ in docs}) == len(docs), "Duplicate docs weight")
    groups = []
    for _, _, extra in sorted(docs):
        if not groups or groups[-1] != extra["group"]:
            groups.append(extra["group"])
    require(len(set(groups)) == len(groups), f"Discontinuous groups: {groups}")
    return sorted(docs)


def check_navigation(pages, base):
    hub = pages[base + "docs/"]
    docs = docs_order()
    urls = [base + f"docs/{name}/" for _, name, _ in docs]
    require(hub.navs == [urls, urls], "Docs hub order differs from frontmatter")
    getting_started = (SITE / "content/docs/getting-started.md").read_text(encoding="utf-8")
    yaml = getting_started.split("**agent.yaml · complete file**", 1)[1].split("```yaml\n", 1)[1].split("```", 1)[0]
    require("\n".join(hub.tutorial) + "\n" == yaml, "Docs walkthrough differs from Getting Started")
    require(hub.fields == hub.targets and hub.fields, "Wrong order or missing field in the first-run guide")
    headings = []
    for i, (_, name, extra) in enumerate(docs):
        page = pages[urls[i]]
        require(page.h1 == 1 and page.navs == [urls] * 3, f"Title or menu mismatch: {name}")
        expected = {rel: urls[j] for rel, j in (("prev", i - 1), ("next", i + 1))
                    if 0 <= j < len(docs) and docs[j][2]["group"] == extra["group"]}
        require(page.pager == expected, f"Wrong neighbors: {name} {page.pager}")
        links = [urls[i] + "#" + key for key in page.headings]
        require(page.tocs == ([links] * 3 if links else []), f"Incomplete TOC: {name}")
        headings.extend(links)
        # The search dialog keys aliases by heading, so a second entry would hide the first.
        anchors = [entry["anchor"] for entry in extra.get("lookup", [])]
        require(len(set(anchors)) == len(anchors), f"Duplicate search anchor: {name}")
        for entry in extra.get("lookup", []):
            require(entry["anchor"] in page.headings, f"Bad search alias: {name} {entry}")
    require(hub.lookup == headings, "Search headings differ from Docs bodies")
    print(f"Checked {len(docs)} guides and {len(headings)} heading destinations")


def check_comparisons(pages, base):
    sources = json.loads((SITE / "catalog/explore.generated.json").read_text(encoding="utf-8"))
    github = tomllib.loads((SITE / "config.toml").read_text(encoding="utf-8"))["extra"]["github"]
    for name in ("support", "memory", "coordination"):
        path = SITE / f"content/explore/{name}.md"
        views = tomllib.loads(path.read_text(encoding="utf-8").split("+++", 2)[1])["extra"]["views"]
        url = base + f"explore/{name}/"
        page = pages[url]
        require(url in pages[base].links and url in pages[base + "docs/"].links, f"Unlinked comparison: {name}")
        require(page.choices == len(views), f"Missing YAML focus: {name}")
        require(len(page.tabs) == len(views) > 1, f"Missing choices: {name}")
        for i, view in enumerate(views, 1):
            panel = f"view-{i}"
            require(panel in page.ids and page.tabs.get(f"choice-{i}") == (panel, str(i == 1).lower()),
                    f"Missing or miswired choice: {name} {i}")
            source = view["source"]
            require(sources[source] == (SITE.parent / source).read_text(encoding="utf-8"), f"Stale input: {source}")
            require(f"{github}/blob/main/{source}" in page.links, f"Missing example link: {source}")
        for href in page.links:
            if href.startswith(github + "/blob/main/examples/yaml/"):
                require((SITE.parent / href.split("/blob/main/", 1)[1]).is_file(), f"Missing example: {href}")
        print(f"Checked {len(views)} {name} views")


def check_tables(pages, base):
    roadmap = pages[base + "roadmap/"]
    highlights = roadmap.tables.get("highlights-of-v1-3", [])
    require(len(highlights) == 4 and all(len(row) == 2 and all(row) for row in highlights),
            "Missing or malformed v1.3 highlights table")
    examples = pages[base + "examples/"]
    source = (SITE.parent / "examples/README.md").read_text(encoding="utf-8")
    section = source.split("### `yaml/autonomy/`", 1)[1].split("\n### ", 1)[0]
    files = re.findall(r"^\|\s*`([^`]+\.yaml)`\s*\|", section, re.M)
    actual = [row[0] for row in examples.tables["yaml-autonomy"]]
    require(files and Counter(actual) == Counter(files), "Autonomy table does not match source files")
    catalog = tomllib.loads((SITE / "catalog/recipes.toml").read_text(encoding="utf-8"))
    require(examples.cards == len(catalog["recipes"]) + len(catalog["workflows"]), "Missing gallery entry")
    profiles = pages[base + "docs/yaml-reference/"].tables["profile-fields-defaults-and-merging"]
    for key, default, values in (
        ("premature_finish", "continue", "continue ask_user summarize_and_stop fail max_continuations"),
        ("on_limit", "summarize_and_stop", "summarize_and_stop fail ask_user pause_run deterministic"),
        ("hitl", "existing review contract", "pause_run reject auto_if_policy ask_each_time automatic denial"),
    ):
        row = next((r for r in profiles if r[0] == key), [])
        require(len(row) == 3 and default in row[1] and all(v in row[2] for v in values.split()),
                f"Truncated policy: {key}")
    flags = pages[base + "docs/cli/"].tables["eval-options"]
    require(any(len(r) == 2 and r[0].startswith("--tag-mode") and "all" in r[1] and "Default: any" in r[1]
                for r in flags), "Missing tag-mode values or default")
    print(f"Checked {len(files)} autonomy rows, {examples.cards} starting points and policy tables")


def main():
    home = Page(PUBLIC / "index.html")
    require(home.canonical, "Missing home canonical")
    base = home.canonical.rstrip("/") + "/"
    pages = {base: home}
    for file in PUBLIC.glob("*/**/index.html"):
        page = Page(file)
        if not page.canonical:
            require('http-equiv="refresh"' in file.read_text().lower(), f"Missing canonical: {file}")
        if page.canonical:
            url = base + file.parent.relative_to(PUBLIC).as_posix() + "/"
            require(page.canonical == url, f"Wrong canonical URL: {url}")
            pages[url] = page
    for url, page in pages.items():
        for href in page.links:
            dest = urlsplit(urljoin(url, href))
            if dest.netloc != urlsplit(base).netloc or dest.scheme not in ("http", "https"):
                continue
            target = dest._replace(path=dest.path or "/", query="", fragment="").geturl()
            if target in pages:
                require(not dest.fragment or unquote(dest.fragment) in pages[target].ids,
                        f"Missing fragment from {url}: {href}")
            else:
                require((PUBLIC / dest.path.lstrip("/")).is_file(), f"Missing link from {url}: {href}")
    check_navigation(pages, base)
    check_comparisons(pages, base)
    check_tables(pages, base)
    agents = tomllib.loads((SITE / "catalog/home-agents.toml").read_text(encoding="utf-8"))["agents"]
    expected = [(a["id"] + ".yaml", base + a["download_path"]) for a in agents]
    require(home.canonical == base, "Home canonical must include the trailing slash")
    sitemap = ElementTree.parse(PUBLIC / "sitemap.xml")
    entries = [item.text for item in sitemap.findall(".//{*}loc")]
    require(set(entries) == set(pages) and len(entries) == len(pages), "Sitemap and canonical pages differ")
    require("full-catalog" in pages[base + "examples/"].ids, "Missing full example catalog")
    for anchor in ("coding-and-order", "quickstart", "demo-approval", "growth-heading", "install-options"):
        require(anchor in home.ids, f"Missing home bookmark: {anchor}")
    require(home.policy == home.actions == ["ask_user", "continue"], "Missing policy comparison")
    steps = definitions()
    lines = list(enumerate(steps[-1]["yaml"].splitlines(), 1))
    require(home.lines == lines * 2, "Desktop or inline YAML lines differ from their source")
    require(home.results == [step["line"] for step in steps], "Wrong YAML target on a result")
    require(home.steps == [step["yaml"] for step in steps], "Incomplete cumulative file")
    for step in steps:
        name = step["file"]
        require((PUBLIC / "agents" / name).read_bytes() == step["yaml"].encode(), f"Wrong download: {name}")
        expected.append((name, base + "agents/" + name))
    expected.append(expected[-1])  # Summary offers the final definition again.
    for action in ("chat", "approval"):
        panel = f"demo-{action}"
        selected = "true" if action == "chat" else "false"
        require(panel in home.ids and home.tabs.get(f"behavior-{action}") == (panel, selected),
                f"Invalid homepage tab: {action}")
    require(home.presets == [a["id"] for a in agents], "Missing or reordered chat presets")
    require(home.files == [(SITE / a["yaml_path"]).read_text(encoding="utf-8") for a in agents],
            "Rendered chat definitions differ from public YAML")
    require(Counter(home.downloads) == Counter(expected), "Download names do not match the preset list")
    for agent in agents:
        require((SITE / agent["yaml_path"]).read_bytes() == (PUBLIC / agent["download_path"]).read_bytes(),
                f"Changed YAML download: {agent['id']}")
    print(f"Checked links on {len(pages)} pages and {len(set(expected))} downloads")


if __name__ == "__main__":
    main()
