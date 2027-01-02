# AI Agents Framework - Website

Source for [ai-agents.rs](https://ai-agents.rs), built with [Zola](https://www.getzola.org/).

## Prerequisites

Python **3.11 or newer** generates curated example pages using the standard library.
The website build does not execute agents or contact model providers.

Install Zola **0.23.6**, matching the CI pin. Earlier versions do not support the site's `skip_content_templating` configuration.

```sh
# via cargo
cargo install zola --version 0.23.6 --locked

# or download a prebuilt binary from
# https://github.com/getzola/zola/releases/tag/v0.23.6
```

## Build & Serve

Run these commands from the repository root. The wrapper checks the Zola version, syncs `examples/README.md`, generates recipe pages and verifies the recorded demo inputs before invoking Zola. Running Zola directly skips those steps. If Zola is missing, the wrapper attempts a network download of the pinned Linux x86_64 GNU binary; on other platforms install the matching version first.

```sh
sh website/build.sh build
python3 website/scripts/check_site.py
```

The second command reads `website/public/`. Run it only after a successful build so it cannot accidentally validate an earlier output. Check the affected page and its incoming links, not just the exit code. For changes to public contracts, examples or release text, also run `cargo run -p xtask --locked -- public-contract` from the repository root. It checks source consistency, not the rendered pages.

For a local preview, run `sh website/build.sh serve` and open `http://127.0.0.1:1111/`. From inside `website/`, use `sh build.sh serve` instead. The wrapper forwards extra flags, for example `sh website/build.sh serve -i 127.0.0.1 -p 8080`. Stop the preview before the final build.

If the Zola pin changes, update the wrapper's download and version check, the CI download, checksum and version check in `.github/workflows/ci.yml`, and the installation instructions together.

### Check the homepage walkthroughs locally

Scroll down and back up through the pinned opening or use the five step links and + buttons to follow Chat, Tools,
Memory, States and Summary. The compact layout stacks the steps at 980px or
less, when the content cannot fit, or when a full file is open. Reduced motion keeps scroll progression and disables transition animations. Download or copy the entire current file, even
when a narrow screen shows only the added lines. The summary links back to
the final definition. The separate chat picker and approval records follow
the quick start. Check their keyboard controls and bookmarked panels, then
disable scripts to read every example.

Follow **Skip walkthrough** to `/#coding-and-order`. Switch between both
recordings or select one action. Only that excerpt and its outcome should
remain visible when selected. Switching never runs a tool. The Linux walkthrough uses the current checkout; reproducing the recorded comparison uses a pinned revision. Follow the order and research links to check which host and model each requires. Check both themes at desktop and mobile widths. Use subtle borders on labeled controls, a distinct input boundary, and a visible keyboard focus ring.

The editable instructions and recorded results are in `content/docs/verified-workflows.md`. When a recipe or its host changes, replay the documented commands on a fresh checkout before updating those fields. A successful Zola build checks links and the existing demo records, not whether the documented task ran.

## Deployment

The GitHub Actions website job validates the build. It does not deploy the site. Cloudflare Pages builds from `main` using the wrapper and serves `website/public/`. After an authorized deployment, compare its source commit with the intended `main` commit and check the live installation instructions. A local build or a working badge does not confirm package availability.

### Search metadata and canonical URLs

`templates/partials/seo.html` renders the HTML title, description, canonical URL,
Open Graph metadata, and Twitter summary card metadata from one source. Content
uses its own title and description; `[extra].seo_title` can specialize a search
title without changing the visible heading. The homepage uses `extra.home_title`
and the site description from `config.toml`, and includes `WebSite` JSON-LD.
Sharing metadata currently describes the page in text without a social image.

Production builds use the HTTPS `base_url`. Keep it set to the public deployment
URL. Local serve builds use their local URL. Archive pages after page one have
their own canonical URLs and numbered titles. `templates/sitemap.xml` excludes
only the `/page/1/` redirect aliases created by the default pagination path;
later archive pages remain included. Revisit that filter if `paginate_path`
changes. Last-modified dates come from content dates, not the build time.

HTTP-to-HTTPS redirects are a hosting setting, not an HTML template feature.
For a Cloudflare-proxied domain, enable **SSL/TLS → Edge Certificates → Always
Use HTTPS**, or configure an equivalent permanent redirect at the actual host.
See [Cloudflare's HTTPS redirect documentation](https://developers.cloudflare.com/ssl/edge-certificates/additional-options/always-use-https/).
Preserve the requested path and query string. Verify after deploying:

```sh
curl -I 'http://ai-agents.rs/docs/yaml-reference/?source=redirect-check'
curl -I 'https://ai-agents.rs/docs/yaml-reference/'
```

The HTTP response should permanently redirect to the matching HTTPS URL, and the
HTTPS content URL should return 200. This repository does not configure the
hosting account or enable that setting automatically.

Validate generated metadata and links before deployment. After deployment,
inspect the homepage and key reference URLs in Search Console; use the live test
to check accessibility and optionally request indexing for updated pages.
Record the deployment date and compare equivalent reporting periods after Google
has recrawled. Track document indexing, relevant query impressions and clicks;
metadata changes do not guarantee indexing or a particular ranking.

## Project Layout

```
website/
├── build.sh           # Sync + build entry point
├── config.toml        # Zola configuration
├── content/           # All pages & posts as Markdown
├── sass/style.scss    # Site-wide styling
├── static/            # Static assets (images, fonts, etc.)
├── templates/         # Tera HTML templates
└── public/            # Generated site (git-ignored)
```

## Content Guide

| Content | Where to edit | Rebuilt automatically? |
|---------|---------------|----------------------|
| Examples index | `examples/README.md` (project root) | Yes, via `build.sh` |
| Curated recipes | `website/catalog/recipes.toml` and the original `examples/yaml/` files | Yes, via `build.sh` |
| Docs | `website/content/docs/*.md` | No - edit directly |
| Roadmap | `website/content/roadmap.md` with `page.html` | No - edit directly |
| Documentation series | `website/config.toml` under `[extra]` | Templates read `config.extra.version` |
| Blog | `website/content/blog/*.md` | No - edit directly |
| Styles | `website/sass/style.scss` | Yes, Zola compiles Sass |
| Templates | `website/templates/*.html` | Yes, on `zola serve` |

### Links, versions and generated content

- Use Zola source links in site Markdown, for example `[CLI guide](@/docs/cli.md#run)`. For a missing destination, check the source filename and the rendered heading ID. Preserve published fragments when changing headings.
- Keep `skip_content_templating = ["docs/**", "examples/**"]` in `config.toml`. These pages contain literal agent template expressions. Do not escape the runnable YAML or edit generated pages to work around a rendering problem.
- Use the workspace major and minor version for stable guides and the exact version for prerelease guides. Check the rendered footer, homepage install command, README status, CLI install commands and Rust dependency snippets. Preserve historical release notes, tagged examples and pinned walkthroughs.
- Never edit `content/examples/_index.md`, generated `recipe-*.md` pages or `public/` directly. If output is stale, update the original inputs and rerun the wrapper. A clean Git diff for an ignored file does not validate the generated page.

## Adding a Blog Post

For an approved article, create a new `.md` file in `website/content/blog/` from the repository root. Use the intended article date, not an inferred package release date. The blog index sorts dated posts and its template reads `paginator.pages`; review both `content/blog/_index.md` and `templates/blog.html` if pagination changes.

```sh
cat > website/content/blog/my-post.md << 'EOF'
+++
title = "My New Post"
date = 2025-07-01
description = "A short summary."
template = "blog-page.html"
[taxonomies]
tags = ["update"]
+++

Post content goes here.
EOF
```

## Styling

Zola compiles `sass/style.scss` and its partials. Keep class names synchronized with the owning templates and scripts. For theme changes check the `:root` and `[data-theme="light"]` custom properties, the initial theme and saved preference in `templates/base.html`, and the enabled syntax stylesheet in each theme.

Zola generates `giallo-light.css` and `giallo-dark.css` from the configured
high-contrast syntax themes during each build. Do not add copies to `static/`:
static assets are copied after generation and would overwrite those styles.

## Framework experience content

`catalog/recipes.toml` supplies the curated example metadata. The build wrapper
generates `content/examples/recipe-*.md` from the original YAML files under
`examples/yaml/`. Edit the catalog or original examples, then rerun the wrapper.
These generated pages and the README-derived examples index are ignored by Git.
When serving locally, restart the wrapper after changing recipe metadata or source
YAML; Zola watches website sources but does not rerun the generator itself.

Use `[[workflows]]` for a guide with its own commands, host or setup. Give it a Docs page stem and one or more routes with a distinct setup, requirements and real section ID. These entries link to guides; they do not generate recipes. Keep the request and result separate. A no-key check is an alternative route, not proof that the live path works without credentials.

### Maintain the Explore comparisons

`content/explore/{support,memory,coordination}.md` pairs each `extra.views` entry with a public example under `examples/yaml/`. The build wrapper stages these inputs in ignored `catalog/explore.generated.json` for `templates/compare.html`. Zola parses the YAML and renders selected fields, not a playable trace or a standalone agent definition. Edit the view descriptions alongside changes in the examples. Do not edit the generated JSON or add private inputs.

Run the wrapper again after a source change. Check that the state, delegation target, memory policy and team inputs still match the linked definitions. Test arrows, Home and End in each tab list, narrow screens, both themes and the no-script view where all panels remain readable. Neither the comparisons nor the build run agents.

### Add a guide or search term

Set `template = "docs.html"`, a unique `weight` and an `[extra]` `group` in the page frontmatter. Keep each group contiguous. Labels and end-of-group recommendations live in `content/docs/_index.md`. The hub, menus and pager all use the resulting section order. Keep published fragments when moving or retitling a section; use an explicit heading ID if necessary.

The four-step lesson reads the complete file from the first agent section of
Getting Started. Keep the field notes in the docs section's `extra.first_file`
in sync with its keys. Both desktop and narrow navigation use the same groups.
The hub also renders a single inert heading tree for exact section search. The search dialog reads it locally or requests the hub on demand. The existing Elasticlunr index handles page text separately. For a field that does not occur in the heading, add an entry to the owning page’s `extra.lookup` array with `anchor`, `terms` (lowercase aliases separated by `|`), `note` and numeric `priority` (higher first). Use the actual generated ID. Test both matching and ambiguous queries from another page.

After `sh website/build.sh build`, run `python3 website/scripts/check_site.py` from the repository root. This checks generated navigation, anchors, search targets, table content and offered files. Also test the mobile menus, focus after following and dismissing search, no-script links, and clipboard values in a browser. These checks do not run agents or verify published packages.

The role selection explorer at `/explore/roles/` explains mapping-form inheritance
without making model requests. Its generated YAML uses declared aliases and the
same local → role → group → router → main order as the Rust resolver.

The separate simple tools fixture uses `catalog/calculator-demo.json`. It does not supply the cumulative Assistant results. To refresh it, review the public agent and scenario first. The question, tool name and expression come from the reviewed fixture, not private report strings. Verify these labels against `calculator_example()` if the fixture changes. Run the unchanged suite with a fresh output directory, then capture only its public summary:

```sh
cargo run -p ai-agents-cli --locked -- eval \
  --scenarios examples/eval/mocked/basic/simple_tools_mocked.yaml \
  --output target/website-demo/calculator
python3 website/scripts/capture_execution_demo.py --calculator target/website-demo/calculator/summary.json
sh website/build.sh build
```

The approval panel and recipe share an assertion-backed walkthrough of the public HITL mocked
suite. It is a recorded evaluation, with model, HTTP, and approval fixtures; it is
not a live session, raw event trace, or provider benchmark. To refresh it from the
current checkout:

```sh
cargo run -p ai-agents-cli --locked -- eval \
  --scenarios examples/eval/mocked/hitl/hitl_basic_mocked.yaml \
  --output target/website-demo/hitl
python3 website/scripts/capture_execution_demo.py target/website-demo/hitl/summary.json
sh website/build.sh build
```

`catalog/execution-demo.json` contains only an allowlisted summary: source revision,
public input hashes, report hash, passing assertion names, and verified execution
flags. Full reports, raw responses, prompts, paths to local reports, and approval
arguments are not copied into the site. The build verifies the public fixture and
agent hashes and fails if they have changed since capture. The recorded revision
identifies the evaluated runtime; regenerate after relevant runtime changes.

Shared presentation lives in `_shell.scss`; homepage, examples, learning, and
interactive explanations have separate SCSS partials. All primary content remains
readable without JavaScript. JavaScript enhances example filters, recorded outcome
tabs, and the role explorer.

The homepage pairs complete, downloadable definitions in `static/agents/` with
Assistant, Translator, and Tutor conversations. `catalog/home-agents.toml` contains
the public fixed-response fixtures. The recorded replies in
`catalog/home-conversations.json` come from running those definitions through the
normal runtime with a mock model. The visible demo is not a live provider session;
its explanation is available under "About these examples". Refresh after changing
any definition or fixture:

```sh
python3 website/scripts/home_agent_demos.py --record
sh website/build.sh build
```

Recording requires the Rust toolchain and locally cached locked dependencies. The
normal build only checks hashes and does not run a model or agent. Recording
exports only the declared public exchange, not full evaluation reports or local
paths. The specialist recipe requires the separate child definitions in its checkout.

## Brand and typography

The header uses the two transparent Prism SVGs in `static/img/`. Select by
background theme and keep the facets intact. The standalone Prism
favicon uses the browser's color scheme so it stays legible against tab chrome
even when the website theme is different. Keep both palettes in favicon.svg
synchronized with the header assets.
The neutral palette and local variable fonts are defined in `sass/style.scss`.
The Latin WOFF2 files are from Fontsource Variable 6.0.3 (Archivo standard
and JetBrains Mono weight, normal style). Keep the corresponding SIL Open Font
Licenses in `static/fonts/` with the files. Other scripts use system fallbacks.

## Reproduce the Assistant walkthrough

Edit the base file in `static/agents/assistant.yaml` and the ordered additions in
`catalog/home-story.toml`. Each addition names one unique focus line. The wrapper
generates three further downloads and the template data. Do not edit these outputs.
If the base chat changes, refresh its public mock as described above first.

From a clean source checkout, with the pinned dependencies available:

```sh
cargo build --locked -p ai-agents-cli
python3 website/scripts/home_story.py --verify target/debug/ai-agents-cli
sh website/build.sh build
python3 website/scripts/check_site.py
```

The explicit verification command validates four complete agents and runs seven
isolated mock cases without keys. It checks chat, a real calculator call, history
in a subsequent request, a transition and a stay, and tools and history again
on the final stateful definition. It writes only a revision and hashes binding
the files to the checked fixtures in `catalog/home-story-checks.json`. Review
those inputs together. The normal build checks their integrity without invoking
the CLI. These examples illustrate separate runs, not a persistent session.
