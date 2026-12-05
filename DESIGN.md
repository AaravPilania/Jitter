# Jitter: design direction

## Concept: the oscilloscope notebook

A flaky test is a signal that won't hold still. The site treats every test run as a sample, and
every flaky test as a trace that breaks pattern. The visual language is a lab notebook pinned next
to an oscilloscope: graph-paper rules, monospace readouts, a single hot signal colour, and an
editorial serif for the voice.

The site has one signature object, the **flip matrix**: one row per confirmed flaky test, one cell per
execution, filled when the test failed. It is drawn from the committed scan reports, so the hero,
the method section and the dashboard all show what Jitter actually observed.

**Data rule.** Every number, label and matrix on screen comes from JSON files under
`frontend/public/data/`. `scripts/export_frontend_data.py` copies them from `results/scans/` and
`data/results/`. Nothing is typed into a component by hand, and if the data is missing the UI says so.

## Palette

| token | value | use |
|---|---|---|
| `--ink` | `#0C0C0B` | page background (deep, faintly warm void) |
| `--ink-2` | `#151513` | raised planes, matrix background |
| `--bone` | `#ECE7DA` | primary text, passed cells |
| `--bone-dim` | `#8C887E` | secondary text, rules |
| `--rule` | `rgba(236,231,218,.09)` | graph-paper lines |
| `--signal` | `#FF5A1F` | failures, the one accent ("vermilion trace") |
| `--signal-ink` | `#2A1208` | text on signal |
| `--phosphor` | `#B9F18C` | rare positive emphasis (tests saved, CI green) |

The site deliberately uses no gradients, no glass blur and no glowing orbs. Depth comes from
layering opaque planes and from motion.

## Type

- **Display:** *Instrument Serif* (regular and italic), set huge and tight (`clamp(56px, 11vw, 188px)`,
  line-height .86, tracking -0.02em). Italic is reserved for the word that matters.
- **Text:** *Inter Tight* 400/500 for running copy (17–19px, line-height 1.5).
- **Data:** *JetBrains Mono* 400/500 for every number, test id and label, using tabular figures.
  Labels are 11px, uppercase, tracking .14em.

## Motion system

The bar is the reference site's motion and transitions (GSAP, ScrollTrigger, Lenis, SplitType,
canvas pixel transitions). Its colours are not reused.

- **Easing:** `expo.out` = `cubic-bezier(0.16, 1, 0.3, 1)` for reveals; `cubic-bezier(0.85, 0, 0.15, 1)`
  for wipes. Durations sit around 0.9–1.2s for reveals, 0.64s for transitions and 0.25s for hovers.
- **Composite properties only:** DOM animation touches `transform` and `opacity`, nothing else.
  Line drawings reveal behind a cover plate that scales on X, never with `stroke-dashoffset`
  or width. Canvas work (the pixel transition and the boot) paints pixels and never triggers layout.
- **Boot:** a dithered pixel field, a 4×4 Bayer-ordered grid on a canvas, resolves into the page
  while a mono counter runs up to the real total of test executions. It takes 1.4s and runs once per session.
- **Route transition:** clicking a project tile floods the screen with signal-coloured pixels that
  spread from the click point. Each cell's delay mixes its distance from the click with its Bayer
  threshold. The new route mounts under the field, which then dissolves in reverse.
- **Text:** headlines are split into lines, and each line rises from a mask
  (`translate3d(0,110%,0)` to `0`, staggered 0.08s). Mono labels type on character by character.
- **Scroll:** Lenis smooth scroll drives ScrollTrigger. The method section pins and scrubs
  horizontally through the six stages of a scan. Numbers count up when they enter the view.
- **Flip matrix:** cells appear column by column, as if the runs were being replayed, with each
  column `scaleY` 0 to 1. On hover, the row lifts (`translateX(6px)`) and its evidence slides in.
- **Cursor:** `.site-cursor-dot` is a white (`#ffffff`) 8px dot at `z-index: 99999999`, plus a
  lagging 36px ring. Over interactive elements the ring scales to 2.2× and shows a mono verb
  (OPEN, COPY). The dot stays white everywhere and is never re-coloured by a tone detector.
  Both are moved with `translate3d` in a single rAF loop.
- **Magnetic controls:** primary buttons pull up to 10px towards the pointer (transform only).
- **Analog details:** a fixed graph-paper grid (CSS background on a non-animated layer), a static
  SVG grain at 6% opacity, and hand-ruled section numbers (`§01`).
- **Reduced motion:** with `prefers-reduced-motion: reduce`, the boot, the pixel transitions,
  Lenis, pinning and the custom cursor are all skipped. Content is shown immediately and every
  number is still visible.

## Pages

### Landing (`/`)
1. **Hero:** an editorial headline, a mono strap line with real aggregate numbers (projects scanned,
   flaky tests confirmed, test executions), and a live flip-matrix replay of one real scan.
2. **§01 Method:** a pinned horizontal scrub through rank → reverse/shuffle → replay → stress →
   isolate/repeat → classify. Each panel quotes that stage's real counts from the scans.
3. **§02 Ranking:** recall-vs-budget curves from grouped cross-validation over 423 held-out IDoFT
   projects (random, smell heuristic, hybrid model), with the honest ratio and its CI.
4. **§03 Field results:** one row per real project scanned: confirmed, IDoFT-known, overlap, new,
   wall time. Hovering a row previews its matrix; clicking opens the dashboard through the pixel transition.
5. **§04 Limits:** what Jitter does not do yet, in plain words.
6. **Footer:** the CLI command with a copy control, and the reproduce-everything commands.

### Dashboard (`/scan/:project`)
- A left rail lists every project from `summary.json`, with a mode badge (ACTIVE or STATIC-ONLY).
- The header shows repo, commit, build, toolchain, wall time, executions and suite runs.
- The full flip matrix has columns grouped by run mode (original, reverse, shuffle, replay, subset,
  subset+cpu, isolated, repeat-in-session). Hovering a cell shows its run and outcome; clicking a row
  opens a detail plate with the evidence, static signals, IDoFT label and ML rank.
- Cause bars use `scaleX` reveals.
- The prioritisation readout gives tests and seconds needed to reach 50%, 80% and 100% of known
  flaky tests, ranked vs random.
- The risk ranking table (top 200, static) marks IDoFT-known tests.
- Static-only scans get a full-width banner stating that nothing was executed and why.

## Accessibility
Text contrast is at least 7:1 (bone on ink). Every matrix has a text alternative (a counts table).
Keyboard focus is shown with a 2px signal outline. The custom cursor never hides the native cursor
on touch devices or with reduced motion.
