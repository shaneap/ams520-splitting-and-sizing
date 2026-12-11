"""Build the final presentation from the results of a full run.

    python slides/build_deck.py            # writes slides/deck/index.html and slides/final_presentation.pdf
    python slides/build_deck.py --no-pdf   # HTML only

Every chart is drawn as vector SVG from the CSVs in results/, so rerunning
run_all.py and then this script rebuilds the deck with the new numbers.
Prose numbers on the slides come from results/phase*/summary*.txt.
The PDF is printed with headless Google Chrome (fonts and KaTeX load from
Google Fonts and cdnjs, so the first build needs an internet connection).
"""
import argparse, csv, functools, html, http.server, os, re, shutil, subprocess, sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
DECK = os.path.join(ROOT, "slides", "deck")
PDF = os.path.join(ROOT, "slides", "final_presentation.pdf")
NOTES_PDF = os.path.join(ROOT, "slides", "final_presentation_notes.pdf")
NOTES = os.path.join(ROOT, "slides", "notes.md")
REPO = "github.com/shaneap/ams520-splitting-and-sizing"
MINUS = "−"


# ---------------------------------------------------------------- data helpers
def table(path):
    """Read a results CSV into (header, {row label: {column: value}}), keeping row order."""
    with open(os.path.join(RES, path), newline="") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    out = {}
    for r in rows[1:]:
        key = r[0] if head[0] == "" or not head[1] == "" else r[0]
        out[key] = dict(zip(head, r))
    return head, out


def rows_of(path):
    with open(os.path.join(RES, path), newline="") as f:
        return list(csv.DictReader(f))


def fnum(x, d=2, sign=False, pct=False):
    """Round the raw value once (never from an already rounded 3 decimal value)."""
    v = float(x) * (100 if pct else 1)
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    s = s.replace("-", MINUS)
    return s + ("%" if pct else "")


def parse_ci(s):
    a, b = s.strip("[] ").split(",")
    return float(a), float(b)


def esc(s):
    return html.escape(str(s), quote=True)


SHORT = {"MinVar (shrunk)": "Min variance", "Equal Risk Contrib.": "Equal risk contrib.",
         "60/40 (SPY/IEF)": "60/40 SPY/IEF", "Trailing 1m": "Trailing month", "HMM regime": "HMM regime"}


def short(s):
    return SHORT.get(s, s)


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(order):
            r[i] = k + 1.0
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    return 1 - 6 * sum((a - b) ** 2 for a, b in zip(rx, ry)) / (n * (n * n - 1))


# ---------------------------------------------------------------- SVG charts
def _scale(v, lo, hi, a, b):
    return a + (v - lo) / (hi - lo) * (b - a)


def forest(rows, lo, hi, ticks, ref, width=640, row_h=34, label_w=210, val_w=64,
           tick_fmt=lambda t: f"{t:g}", axis_label="", val_fmt=lambda v: f"{v:.2f}", title=""):
    """Dot and whisker chart: rows = [(label, estimate, ci_lo, ci_hi, highlight)]."""
    top, bottom = 8, 46
    h = top + row_h * len(rows) + bottom
    x0, x1 = label_w, width - val_w
    X = lambda v: _scale(v, lo, hi, x0, x1)
    out = [f'<svg class="chart" viewBox="0 0 {width} {h}" role="img" aria-label="{esc(title)}">']
    for t in ticks:
        out.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top}" y2="{h - bottom + 4}"/>')
        out.append(f'<text class="t-num" x="{X(t):.1f}" y="{h - bottom + 22}" text-anchor="middle">{esc(tick_fmt(t))}</text>')
    if ref is not None:
        out.append(f'<line class="ref" x1="{X(ref):.1f}" x2="{X(ref):.1f}" y1="{top}" y2="{h - bottom + 4}"/>')
    for i, (label, est, a, b, hl) in enumerate(rows):
        y = top + row_h * i + row_h / 2
        out.append(f'<text x="0" y="{y + 5:.1f}" class="{"t-hl" if hl else ""}">{esc(label)}</text>')
        out.append(f'<line class="{"whisk-hl" if hl else "whisk"}" x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<circle class="{"dot-hl" if hl else "dot"}" cx="{X(est):.1f}" cy="{y:.1f}" r="{6 if hl else 5}"/>')
        out.append(f'<text class="t-val{" t-hl" if hl else ""}" x="{width}" y="{y + 5:.1f}" text-anchor="end">{esc(val_fmt(est))}</text>')
    if axis_label:
        out.append(f'<text class="t-axis" x="{(x0 + x1) / 2:.1f}" y="{h - 4}" text-anchor="middle">{esc(axis_label)}</text>')
    out.append("</svg>")
    return "".join(out)


def ci_strip(est, a, b, lo=0.3, hi=1.9, ref=1.0, hl=False, w=260, h=26):
    X = lambda v: _scale(v, lo, hi, 6, w - 6)
    y = h / 2
    s = [f'<svg class="chart" viewBox="0 0 {w} {h}" aria-hidden="true">',
         f'<line class="ref" x1="{X(ref):.1f}" x2="{X(ref):.1f}" y1="0" y2="{h}"/>']
    if a is not None:
        s.append(f'<line class="{"whisk-hl" if hl else "whisk"}" x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{y}" y2="{y}"/>')
        s.append(f'<circle class="{"dot-hl" if hl else "dot"}" cx="{X(est):.1f}" cy="{y}" r="5"/>')
    else:
        s.append(f'<circle class="dot-open" cx="{X(est):.1f}" cy="{y}" r="5"/>')
    s.append("</svg>")
    return "".join(s)


def bars(rows, xmax, ticks, ref=None, ref_label="", width=640, row_h=36, label_w=200, val_w=64,
         tick_fmt=lambda t: f"{t:g}", val_fmt=lambda v: f"{v:.2f}", axis_label="", title=""):
    """Horizontal bars: rows = [(label, value, kind)] with kind in {'', 'ink', 'hl'}."""
    top, bottom = 26 if ref_label else 8, 46
    h = top + row_h * len(rows) + bottom
    x0, x1 = label_w, width - val_w
    X = lambda v: _scale(v, 0, xmax, x0, x1)
    out = [f'<svg class="chart" viewBox="0 0 {width} {h}" role="img" aria-label="{esc(title)}">']
    for t in ticks:
        out.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top}" y2="{h - bottom + 4}"/>')
        out.append(f'<text class="t-num" x="{X(t):.1f}" y="{h - bottom + 22}" text-anchor="middle">{esc(tick_fmt(t))}</text>')
    for i, (label, v, kind) in enumerate(rows):
        y = top + row_h * i
        cls = {"hl": "bar-hl", "ink": "bar-ink"}.get(kind, "bar")
        out.append(f'<text x="0" y="{y + row_h / 2 + 5:.1f}" class="{"t-hl" if kind == "hl" else ""}">{esc(label)}</text>')
        out.append(f'<rect class="{cls}" x="{x0}" y="{y + 7:.1f}" width="{X(v) - x0:.1f}" height="{row_h - 14}"/>')
        out.append(f'<text class="t-val{" t-hl" if kind == "hl" else ""}" x="{width}" y="{y + row_h / 2 + 5:.1f}" text-anchor="end">{esc(val_fmt(v))}</text>')
    if ref is not None:
        out.append(f'<line class="ref" x1="{X(ref):.1f}" x2="{X(ref):.1f}" y1="{top - 6}" y2="{h - bottom + 4}"/>')
        if ref_label:
            out.append(f'<text class="t-axis" x="{X(ref):.1f}" y="{top - 12}" text-anchor="middle">{esc(ref_label)}</text>')
    out.append(f'<line class="axis" x1="{x0}" x2="{x0}" y1="{top}" y2="{h - bottom + 4}"/>')
    if axis_label:
        out.append(f'<text class="t-axis" x="{(x0 + x1) / 2:.1f}" y="{h - 4}" text-anchor="middle">{esc(axis_label)}</text>')
    out.append("</svg>")
    return "".join(out)


def scatter(points, xlo, xhi, ylo, yhi, xticks, yticks, width=700, height=420, offsets=None,
            xfmt=lambda v: f"{v:g}", yfmt=lambda v: f"{v:g}", xlabel="", ylabel="", title=""):
    offsets = offsets or {}
    l, r, t, b = 84, 20, 12, 52
    X = lambda v: _scale(v, xlo, xhi, l, width - r)
    Y = lambda v: _scale(v, ylo, yhi, height - b, t)
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    for v in xticks:
        out.append(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{t}" y2="{height - b}"/>')
        out.append(f'<text class="t-num" x="{X(v):.1f}" y="{height - b + 22}" text-anchor="middle">{esc(xfmt(v))}</text>')
    for v in yticks:
        out.append(f'<line class="{"ref" if v == 0 else "grid"}" x1="{l}" x2="{width - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
        out.append(f'<text class="t-num" x="{l - 10}" y="{Y(v) + 5:.1f}" text-anchor="end">{esc(yfmt(v))}</text>')
    for label, x, y in points:
        dx, dy, anchor = offsets.get(label, (10, 5, "start"))
        out.append(f'<circle class="dot-hl" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="6"/>')
        out.append(f'<text x="{X(x) + dx:.1f}" y="{Y(y) + dy:.1f}" text-anchor="{anchor}">{esc(label)}</text>')
    out.append(f'<text class="t-axis" x="{(l + width - r) / 2:.1f}" y="{height - 6}" text-anchor="middle">{esc(xlabel)}</text>')
    out.append(f'<text class="t-axis" transform="translate(14 {(t + height - b) / 2:.1f}) rotate(-90)" text-anchor="middle">{esc(ylabel)}</text>')
    out.append("</svg>")
    return "".join(out)


def regime_chart(dates, prob, vol_dates, vol, width=618, height=300):
    """Filtered turbulent-state probability (magenta, left axis) and next month's SPY realized vol (ink, right axis)."""
    l, r, t, b = 52, 56, 12, 34
    d0, d1 = dates[0].toordinal(), max(dates[-1], vol_dates[-1]).toordinal() + 31
    X = lambda d: _scale(d.toordinal(), d0, d1, l, width - r)
    Yp = lambda p: _scale(p, 0, 1, height - b, t)
    vmax = 0.8
    Yv = lambda v: _scale(min(v, vmax), 0, vmax, height - b, t)
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="Filtered probability of the turbulent regime and SPY realized volatility, 2009 to 2026">']
    for p in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line class="grid" x1="{l}" x2="{width - r}" y1="{Yp(p):.1f}" y2="{Yp(p):.1f}"/>')
        out.append(f'<text class="t-num" x="{l - 8}" y="{Yp(p) + 5:.1f}" text-anchor="end">{p:.2f}</text>')
        out.append(f'<text class="t-num" x="{width - r + 8}" y="{Yp(p) + 5:.1f}">{p * vmax * 100:.0f}%</text>')
    # stepped probability area
    pts = []
    for i, (d, p) in enumerate(zip(dates, prob)):
        nxt = dates[i + 1] if i + 1 < len(dates) else date.fromordinal(d.toordinal() + 31)
        pts += [(X(d), Yp(p)), (X(nxt), Yp(p))]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    out.append(f'<polygon class="area" points="{X(dates[0]):.1f},{Yp(0):.1f} {path} {pts[-1][0]:.1f},{Yp(0):.1f}"/>')
    out.append(f'<polyline class="series" points="{path}"/>')
    vpath = " ".join(f"{X(d):.1f},{Yv(v):.1f}" for d, v in zip(vol_dates, vol))
    out.append(f'<polyline class="line-ink" points="{vpath}"/>')
    for y in range(2010, 2027, 2):
        x = X(date(y, 1, 1))
        out.append(f'<text class="t-num" x="{x:.1f}" y="{height - b + 22}" text-anchor="middle">{y}</text>')
    out.append(f'<line class="axis" x1="{l}" x2="{width - r}" y1="{height - b}" y2="{height - b}"/>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- speaker notes
def inline_md(t):
    t = re.sub(r'"([^"]*)"', "\u201c\\1\u201d", t).replace("'", "\u2019")   # typographic quotes
    t = esc(t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    return re.sub(r"\*([^*]+)\*", r"<em>\1</em>", t)


def load_notes():
    """slides/notes.md -> ([{title, seconds, html}] per slide, Q&A html)."""
    with open(NOTES) as f:
        text = re.sub(r"<!--.*?-->", "", f.read(), flags=re.S)
    parts = re.split(r"^## +(.+)$", text, flags=re.M)
    slides, qa = [], ""
    for head, body in zip(parts[1::2], parts[2::2]):
        lines = [l.strip() for l in body.strip().splitlines()]
        if head.strip().lower().startswith("q&a"):
            blocks = [b for b in re.split(r"\n\s*\n", body.strip()) if b.strip()]
            qa = "".join(f"<p>{'<br>'.join(inline_md(x.strip()) for x in b.splitlines())}</p>" for b in blocks)
            continue
        m = re.match(r"(\d+)\.\s*(.+?)\s*\[(\d+):(\d\d)\]\s*$", head.strip())
        if not m:
            sys.exit(f"notes.md: cannot read the heading '## {head}' (want '## N. Title [m:ss]')")
        items = "".join(f"<li>{inline_md(l[2:])}</li>" for l in lines if l.startswith("- "))
        slides.append({"title": f"{m.group(1)}. {m.group(2)}", "seconds": int(m.group(3)) * 60 + int(m.group(4)),
                       "html": f"<ul>{items}</ul>"})
    return slides, qa


# ---------------------------------------------------------------- slide frame
SLIDES = []


def slide(label, title, body, ink=False, cls=""):
    SLIDES.append((label, title, body, ink, cls))


def tex(s, big=False):
    return f'<div class="tex{" tex--big" if big else ""}" data-tex="{esc(s)}">{esc(s)}</div>'


# formulas (kept out of f-strings for Python 3.10 to 3.11)
F1 = tex(r"w_i = 1/N", big=True)
F2 = tex(r"\min_w\; w^\top \hat\Sigma w \quad \text{s.t.}\quad \mathbf{1}^\top w = 1,\ w \ge 0", big=True) + tex(r"\hat\Sigma = \delta^* F + (1-\delta^*)\, S", big=True)
F3 = tex(r"w_i\,(\Sigma w)_i = \frac{w^\top \Sigma w}{N} \quad \forall i", big=True)
F4 = tex(r"d_{ij} = \sqrt{\tfrac12 (1-\rho_{ij})}, \qquad \alpha = 1 - \frac{V_1}{V_1+V_2}", big=True)
F5 = tex(r"\log RV_{t+1} = \beta_0 + \beta_d \log RV_t^{(d)} + \beta_w \log RV_t^{(w)} + \beta_m \log RV_t^{(m)} \;\; [+\,\gamma \log VIX_t^2]", big=True)
F6 = tex(r"e_t = \min\{1,\ \bar\sigma_t \,/\, \hat\sigma_{t+1|t}\}")
F7 = tex(r"L(RV, F) = \frac{RV}{F} - \log\frac{RV}{F} - 1")
F8 = tex(r"p_t \propto (p_{t-1}A) \odot \phi(r_t;\, \mu_s, \Sigma_s), \qquad \hat\sigma^2_{t+1:t+22} = \tfrac{1}{22}\sum_{h=1}^{22} p_t A^h (\sigma_s^2 + \mu_s^2)")
F9 = tex(r"r_t^{\text{managed}} = \alpha + \beta\, r_t^{\text{unmanaged}} + \varepsilon_t")


def render():
    n = len(SLIDES)
    notes, qa = load_notes()
    if len(notes) != n:
        sys.exit(f"notes.md has notes for {len(notes)} slides, the deck has {n}")
    parts = []
    for i, (label, title, body, ink, cls) in enumerate(SLIDES, 1):
        nt = notes[i - 1]
        head = f"<header><h2>{title}</h2></header>" if title else ""
        foot = (f'<footer class="foot"><span>Splitting and Sizing</span><span>{esc(label)}</span>'
                f'<span class="folio">{i:02d} / {n:02d}</span></footer>')
        k = "slide" + (" slide--ink" if ink else "") + (f" {cls}" if cls else "")
        parts.append(f'<section class="{k}" aria-label="Slide {i}" data-time="{nt["seconds"]}" data-notes-title="{esc(nt["title"])}">'
                     f'{head}<div class="body">{body}</div>{foot}<template class="notes">{nt["html"]}</template></section>')
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Splitting and Sizing</title>
<meta name="description" content="AMS 520 final presentation: machine learning for personal portfolio decisions, built from the results of a full run.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css">
<link rel="stylesheet" href="./deck.css">
</head>
<body>
<main class="deck">
{''.join(parts)}
</main>
<template id="qa">{qa}</template>
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js"></script>
<script>
document.querySelectorAll('[data-tex]').forEach((el) => {{
  try {{ katex.render(el.dataset.tex, el, {{ throwOnError: false, displayMode: false }}); }} catch (e) {{}}
}});
</script>
<script src="./deck.js"></script>
</body>
</html>
"""


# ---------------------------------------------------------------- the slides
def build():
    _, t2 = table("phase2/p2_table2_tests_vs_1N.csv")
    _, t1 = table("phase2/p2_table1_layer1.csv")
    _, t9 = table("phase2/p2_table9_forecast_accuracy.csv")
    _, t10 = table("phase2/p2_table10_layer2.csv")
    _, t12 = table("phase2/p2_table12_long_history.csv")
    _, hmmreg = table("phase3/p3_table4_hmm_regimes.csv")
    _, t5 = table("phase3/p3_table5_accuracy_vs_performance.csv")
    _, t6 = table("phase3/p3_table6_calibration_test.csv")
    t4 = rows_of("phase2/p2_table4_sensitivity.csv")
    c1 = rows_of("phase3/p3_table1_combined_system.csv")
    t8 = rows_of("phase3/p3_table8_deflated_sharpe.csv")
    _, t7 = table("phase3/p3_table7_pbo.csv")

    # 1. Title
    universe = [("SPY", "US stocks"), ("EFA", "International stocks"), ("IEF", "Treasuries, intermediate"),
                ("TLT", "Treasuries, long"), ("LQD", "Corporate bonds"), ("GLD", "Gold")]
    urows = "".join(f'<tr><td class="tick">{a}</td><td>{b}</td></tr>' for a, b in universe)
    slide("AMS 520, final presentation", "", f"""
<div class="title__grid">
  <div>
    <h1>Splitting and Sizing</h1>
    <p class="sub">Machine Learning for Personal Portfolio Decisions</p>
    <p class="lede">How should a retail investor split their money, and how much should be in the market right now? Three phases of honest testing on 22 years of data.</p>
    <div class="byline"><strong>Shane Patandin</strong><span>Stony Brook University</span><span>December 2026</span></div>
  </div>
  <div class="universe">
    <table><thead><tr><th>Ticker</th><th>What it holds</th></tr></thead><tbody>{urows}</tbody></table>
    <p class="cap">The six ETFs, Nov 2004 to Oct 2026, plus T-bills for whatever is not invested.</p>
  </div>
</div>""", ink=True, cls="title")

    # 2. The problem
    slide("The problem", "Two questions every retail investor faces", """
<div class="cols">
  <div class="stack">
    <h3>Layer 1, splitting</h3>
    <p class="lede">How should I split my money across what I own?</p>
    <p>Equal weights vs minimum variance vs equal risk contribution vs Hierarchical Risk Parity (unsupervised clustering).</p>
  </div>
  <div class="stack">
    <h3>Layer 2, sizing</h3>
    <p class="lede">How much should be in the market right now?</p>
    <p>Forecast next month’s volatility (HAR, VIX, gradient boosting) and hold less stock when it looks high.</p>
  </div>
</div>
<dl class="facts">
  <dt>Universe</dt><dd>SPY, EFA, IEF, TLT, LQD and GLD</dd>
  <dt>Period</dt><dd>Nov 2004 to Oct 2026</dd>
  <dt>Rebalancing</dt><dd>Monthly</dd>
  <dt>Positions</dt><dd>Long only, no leverage</dd>
  <dt>Costs</dt><dd>10 bps per unit of turnover</dd>
</dl>""")

    # 3. Layer 1 methods
    slide("Method, layer 1", "Four ways to split the money", f"""
<div class="grid4">
  <div><h3>1/N, equal weights</h3>{F1}
    <p>Estimates nothing, so there is nothing to get wrong. DeMiguel et al. (2009): beat 14 optimizers.</p></div>
  <div><h3>Minimum variance, shrunk covariance</h3>{F2}
    <p>Ledoit-Wolf shrinkage tames the noisy covariance before the optimizer inverts it.</p></div>
  <div><h3>Equal risk contribution</h3>{F3}
    <p>Every asset adds the same share of portfolio risk.</p></div>
  <div><h3>Hierarchical Risk Parity (ML)</h3>{F4}
    <p>Cluster assets into a tree, then split money down it; the riskier branch gets less.</p></div>
</div>""")

    # 4. Layer 2 method
    slide("Method, layer 2", "Forecast the bumpiness, then size the position", f"""
<div class="stack">
  <h3>Forecast next month’s volatility (HAR, Corsi 2009; VIX added in Phase II)</h3>
  {F5}
  <p>Also: trailing month, EWMA, VIX alone, gradient boosting (tuned on pre-sample data only) and a hidden Markov regime model. All refit monthly, past data only.</p>
</div>
<div class="grid4">
  <div><h3>Size the position</h3>{F6}
    <p>Forecast twice as bumpy as usual: hold half as much SPY. Never above 100%; rest in T-bills; traded at the next day’s close.</p></div>
  <div><h3>Score the forecast</h3>{F7}
    <p>QLIKE: zero for a perfect forecast; punishes underestimating risk more than overestimating it.</p></div>
</div>""")

    # 5. Evaluation
    tests = [("Is risk lower than the benchmark?", "Ledoit-Wolf (2011) HAC variance test"),
             ("Is the Sharpe ratio higher?", "Ledoit-Wolf (2008) HAC Sharpe test; block bootstrap check"),
             ("Does a forecaster beat HAR?", "Diebold-Mariano, Holm adjusted for 7 tests; Clark-West for nested HAR + VIX"),
             ("Does timing beat simply holding less?", "Variance and drawdown vs a constant portfolio at the same average exposure"),
             ("Does any edge survive the search?", "Probability of Backtest Overfitting; Deflated Sharpe Ratio per family")]
    trs = "".join(f"<tr><td><strong>{a}</strong></td><td>{b}</td></tr>" for a, b in tests)
    slide("Method, evaluation", "How each idea is judged", f"""
<div class="sheet"><table><thead><tr><th style="width:42%">Question</th><th>Test</th></tr></thead><tbody>{trs}</tbody></table></div>
<p class="takeaway">Primary metrics fixed before Phase II. Trades fill one day after the signal, costs fall on the risky leg only, and every variant tried is logged.</p>""")

    # 6. Result 1: Layer 1
    order = ["1/N", "MinVar (shrunk)", "Equal Risk Contrib.", "HRP", "60/40 (SPY/IEF)"]
    trs = []
    for k in order:
        dd = fnum(t1[k]["Max drawdown"], 0, pct=True)
        if k == "1/N":
            trs.append(f'<tr><td>1/N</td><td class="num">1.00</td><td class="ci">{ci_strip(1.0, None, None)}</td>'
                       f'<td class="num">{fnum(t1[k]["Sharpe"])} (baseline)</td><td class="num">{dd}</td></tr>')
            continue
        r = t2[k]
        a, b = parse_ci(r["Var 95% CI"])
        hl = k == "MinVar (shrunk)"
        trs.append(f'<tr class="{"is-hl" if hl else ""}"><td>{short(k)}</td>'
                   f'<td class="num">{fnum(r["Var ratio"])} [{fnum(a)}, {fnum(b)}]</td>'
                   f'<td class="ci">{ci_strip(float(r["Var ratio"]), a, b, hl=hl)}</td>'
                   f'<td class="num">{fnum(r["Sharpe diff"], sign=True)}, p = {fnum(r["Sharpe p"])}</td>'
                   f'<td class="num">{dd}</td></tr>')
    slide("Result 1, layer 1", "Every method cuts variance; none improves the Sharpe ratio", f"""
<div class="sheet">
  <table><thead><tr><th>Method</th><th class="num">Variance vs 1/N (95% CI)</th><th><span class="visually-hidden">Interval, </span>0.3 to 1.9, dashed at 1/N</th><th class="num">Sharpe vs 1/N</th><th class="num">Max drawdown</th></tr></thead>
  <tbody>{''.join(trs)}</tbody></table>
</div>
<p class="takeaway">The variance cut is a lower risk level, not skill: 1/N mixed with T-bills to the same volatility has smaller drawdowns (−16% vs −20% for min variance). HRP and ERC do not differ significantly on either metric.</p>
<p class="note">Out of sample Dec 2007 to Oct 2026, monthly rebalancing, 3 year lookback, next day execution, net of 10 bps. Ledoit-Wolf HAC tests.</p>""")

    # 7. Result 2: robustness
    lookbacks = ["252", "504", "756", "1260"]
    lbl = {"252": "1 year", "504": "2 years", "756": "3 years", "1260": "5 years"}
    hrows = []
    for m in ["MinVar (shrunk)", "Equal Risk Contrib.", "HRP"]:
        for reb in ["monthly", "quarterly"]:
            cells = []
            for lb in lookbacks:
                r = next(x for x in t4 if x["Lookback"] == lb and x["Rebalance"] == reb and x["Method"] == m)
                p = float(r["Sharpe p"])
                cells.append(f'<td class="num{" sig" if p < 0.05 else ""}">{fnum(r["Sharpe diff"], sign=True)}<small>p = {fnum(p)}</small></td>')
            hrows.append(f"<tr><td>{short(m)}, {reb}</td>{''.join(cells)}</tr>")
    slide("Result 2, robustness", "The pattern holds under every change I tried", f"""
<div class="cols cols--wide-left">
  <div class="sheet">
    <div class="sheet__head"><h3>Sharpe ratio minus 1/N, all 24 configurations</h3></div>
    <table class="heat"><thead><tr><th>Method, rebalancing</th>{''.join(f'<th class="num">{lbl[l]}</th>' for l in lookbacks)}</tr></thead><tbody>{''.join(hrows)}</tbody></table>
    <p class="sheet__foot">Lookback across the top. Shaded where p &lt; 0.05 before adjusting for 24 tests.</p>
  </div>
  <div class="figs">
    <div class="fig"><h3>11 ETF universe</h3><p class="fig__t">Variance ratios 0.28 to 0.48; still no Sharpe gain (all p &gt; 0.3)</p></div>
    <div class="fig"><h3>Costs 0 to 25 bps</h3><p class="fig__t">Sharpe ratios move by 0.02 at most</p></div>
    <div class="fig"><h3>Covariance estimator</h3><p class="fig__t">Swapping Ledoit-Wolf and sample covariance changes no conclusion</p></div>
    <p class="takeaway">No configuration beats 1/N on Sharpe. HRP with a 1 year lookback is worse (p = 0.03 to 0.05, before adjusting for 24 tests).</p>
  </div>
</div>""")

    # 8. Result 3: forecasting
    qrows = []
    for k, r in t9.items():
        kind = "hl" if k == "HAR + VIX" else ("ink" if k == "HAR" else "")
        qrows.append((short(k), float(r["QLIKE"]), kind))
    har_q = float(t9["HAR"]["QLIKE"])
    chart = bars(qrows, 0.6, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], ref=har_q, ref_label="HAR",
                 width=618, label_w=170, tick_fmt=lambda t: f"{t:.1f}", val_fmt=lambda v: f"{v:.3f}",
                 axis_label="QLIKE loss, out of sample, lower is better", title="QLIKE loss by forecaster")
    slide("Result 3, forecasting", "Only VIX adds information, and the edge is fragile", f"""
<div class="cols cols--wide-left">
  <div class="sheet"><div class="sheet__head"><h3>Forecast accuracy, next month’s SPY variance</h3></div>{chart}</div>
  <div class="figs">
    <div class="fig"><span class="fig__n">p = {fnum(t9["HAR + VIX"]["DM p (Holm)"])}</span><p class="fig__t">HAR + VIX beats HAR at p = {fnum(t9["HAR + VIX"]["DM p"])} alone, but not after adjusting for 7 tests</p></div>
    <div class="fig"><span class="fig__n">t = 6.1</span><p class="fig__t">Clark-West: VIX does help forecast log variance (only t = 1.4 in levels)</p></div>
    <div class="fig"><p class="fig__t">No gradient boosting model beats HAR, even with VIX (p = {fnum(t9["GBM + VIX (tuned)"]["DM p"])}). VIX is the only input that matters.</p></div>
  </div>
</div>""")

    # 9. Result 4: regime model
    hmm = rows_of("phase3/p3_hmm_filtered.csv")
    fc = rows_of("phase2/p2_forecasts.csv")
    dts = [date.fromisoformat(r[""][:10]) for r in hmm]
    prob = [float(r["p_turbulent"]) for r in hmm]
    vd = [date.fromisoformat(r[""][:10]) for r in fc if r["Realized"]]
    vv = [(float(r["Realized"]) * 252) ** 0.5 for r in fc if r["Realized"]]
    calm, turb = hmmreg["Calm state"], hmmreg["Turbulent state"]
    regtab = f"""<table><thead><tr><th>State</th><th class="num">SPY vol</th><th class="num">IEF vol</th><th class="num">Corr.</th><th class="num">Days</th></tr></thead><tbody>
<tr><td>Calm</td><td class="num">{float(calm["SPY vol (ann.)"]) * 100:.1f}%</td><td class="num">{float(calm["IEF vol (ann.)"]) * 100:.1f}%</td><td class="num">{fnum(calm["Stock-bond corr"])}</td><td class="num">{float(calm["Expected length (days)"]):.0f}</td></tr>
<tr class="is-hl"><td>Turbulent</td><td class="num">{float(turb["SPY vol (ann.)"]) * 100:.1f}%</td><td class="num">{float(turb["IEF vol (ann.)"]) * 100:.1f}%</td><td class="num">{fnum(turb["Stock-bond corr"])}</td><td class="num">{float(turb["Expected length (days)"]):.0f}</td></tr></tbody></table>"""
    slide("Result 4, regime model", "A regime model finds regimes, but forecasts worse than HAR", f"""
{F8}
<div class="cols cols--wide-left">
  <div class="sheet">
    <div class="sheet__head"><h3>Probability of the turbulent state, filtered, no look ahead</h3></div>
    {regime_chart(dts, prob, vd, vv)}
    <p class="sheet__foot">Magenta: probability, left axis. Ink: SPY realized volatility over the next month, right axis.</p>
  </div>
  <div class="stack">
    <div class="sheet">{regtab}<p class="sheet__foot">Annualized vol; stock-bond correlation; typical length of a spell in trading days. Last refit.</p></div>
    <div class="figs">
      <div class="fig"><p class="fig__t"><strong>Forecaster:</strong> QLIKE {float(t5["HMM regime"]["QLIKE"]):.2f} vs {float(t5["HAR"]["QLIKE"]):.2f} for HAR, worse (p = 0.04)</p></div>
      <div class="fig"><p class="fig__t"><strong>Timing:</strong> best Sharpe, {float(t5["HMM regime"]["Sharpe"]):.2f}, mostly from lower exposure ({float(t5["HMM regime"]["Avg exposure"]) * 100:.0f}%); alpha t = {float(t5["HMM regime"]["Alpha t"]):.1f}</p></div>
    </div>
  </div>
</div>""")

    # 10. Result 5: Layer 2 on SPY
    arows = []
    for k, r in t10.items():
        if not r["Alpha 95% CI"]:
            continue
        a, b = parse_ci(r["Alpha 95% CI"])
        arows.append((short(k), float(r["Alpha (ann.)"]), a, b, k == "HAR"))
    achart = forest(arows, -0.025, 0.03, [-0.02, -0.01, 0, 0.01, 0.02, 0.03], 0, width=500, row_h=30,
                    label_w=150, tick_fmt=lambda t: fnum(t, 0, sign=t != 0, pct=True),
                    val_fmt=lambda v: fnum(v, 1, sign=True, pct=True),
                    axis_label="Timing alpha per year vs SPY, 95% CI", title="Timing alpha by forecaster")
    sp, l2 = t10, t12
    ddtab = f"""<table><thead><tr><th>Max drawdown</th><th class="num">2009 to 2026</th><th class="num">1930 to 2026</th></tr></thead><tbody>
<tr><td>Buy and hold</td><td class="num">{fnum(sp["Buy & hold SPY"]["Max drawdown"], 0, pct=True)}</td><td class="num">{fnum(l2["Buy & hold market"]["Max drawdown"], 0, pct=True)}</td></tr>
<tr><td>Same average exposure</td><td class="num">{fnum(sp["HAR"]["Matched: Max DD"], 0, pct=True)}</td><td class="num">{fnum(l2["HAR"]["Matched: Max DD"], 0, pct=True)}</td></tr>
<tr class="is-hl"><td>HAR timing</td><td class="num">{fnum(sp["HAR"]["Max drawdown"], 0, pct=True)}</td><td class="num">{fnum(l2["HAR"]["Max drawdown"], 0, pct=True)}</td></tr></tbody></table>"""
    slide("Result 5, layer 2 on SPY", "Timing shrinks the worst losses but adds no significant return", f"""
<div class="cols">
  <div class="stack">
    {F9}
    <div class="sheet">{achart}</div>
  </div>
  <div class="stack">
    <div class="sheet">{ddtab}</div>
    <p class="takeaway">No alpha is significant on SPY (best t = 1.1). Over 96 years HAR’s alpha is {float(l2["HAR"]["Alpha (ann.)"]) * 100:.1f}% a year, t = {float(l2["HAR"]["Alpha t"]):.2f}: close, but short of 1.96.</p>
  </div>
</div>
<p class="note">SPY: 202 months from Nov 2009, next day execution, net of 10 bps. 1930 to 2026: US market from Ken French data, 5 years of training from 1926, calendar based annualization.</p>""")

    # 11. Result 6: combined system
    frows = []
    for r in c1:
        lab = f'{short(r["Layer 1"]).replace(" SPY/IEF", "")} + {short(r["Overlay"]).lower() if r["Overlay"] != "HAR" else "HAR"}'
        frows.append((lab, float(r["Var ratio vs matched"]), float(r["Var lo"]), float(r["Var hi"]),
                      r["Layer 1"] == "1/N" and r["Overlay"] == "HAR"))
    fchart = forest(frows, 0.5, 1.1, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1], 1.0, width=618, row_h=30, label_w=250,
                    tick_fmt=lambda t: f"{t:.1f}", axis_label="Variance vs same allocation, same average exposure, 95% CI",
                    title="Variance ratio of each overlay against matched exposure")
    har = {r["Layer 1"]: r for r in c1 if r["Overlay"] == "HAR"}
    v1n, v64 = har["1/N"], har["60/40 (SPY/IEF)"]
    slide("Result 6, combined system", "Both layers: timing lowers risk beyond holding less", f"""
<div class="cols cols--wide-left">
  <div class="sheet">{fchart}</div>
  <div class="figs">
    <div class="fig"><span class="fig__n hl">{fnum(v1n["Var ratio vs matched"])}</span><p class="fig__t">1/N variance ratio vs the same exposure, HAR overlay (p &lt; 0.001); 60/40: {fnum(v64["Var ratio vs matched"])}</p></div>
    <div class="fig"><h3>Drawdowns</h3><p class="fig__t">Smaller on every allocation, but significantly only for 60/40 ({fnum(v64["Matched: Max DD"], 0, pct=True)} → {fnum(v64["Max drawdown"], 0, pct=True)})</p></div>
    <div class="fig"><h3>Sharpe</h3><p class="fig__t">Unchanged vs the same exposure (every p &gt; 0.2)</p></div>
  </div>
</div>
<p class="note">Overlay on each Layer 1 portfolio, Dec 2007 to Oct 2026, next day execution, net of 10 bps. Ledoit-Wolf variance tests; drawdown gaps by 3 month block bootstrap.</p>""")

    # 12. Result 7: accuracy vs returns
    base = ["HAR + VIX", "GBM + VIX (tuned)", "VIX (raw)", "GBM (Phase I)", "GBM (tuned)", "HAR", "HMM regime", "EWMA", "Trailing 1m"]
    xs = [float(t5[k]["QLIKE"]) for k in base]
    ys = [float(t5[k]["Timing alpha (ann.)"]) * 100 for k in base]
    rho = spearman(xs, ys)
    assert abs(rho - float(t6["Median anchor, capped at 1 (pre-registered)"]["Spearman(QLIKE, alpha), base models"])) < 1e-9, rho
    offs = {"HAR + VIX": (10, 5, "start"), "GBM + VIX (tuned)": (10, 5, "start"), "VIX (raw)": (-10, -8, "end"),
            "GBM (Phase I)": (10, -6, "start"), "GBM (tuned)": (10, 14, "start"), "HAR": (10, -8, "start"),
            "HMM regime": (-10, 20, "end"), "EWMA": (8, -10, "start"), "Trailing month": (0, 28, "middle")}
    pts = [(short(k), x, y) for k, x, y in zip(base, xs, ys)]
    sc = scatter(pts, 0.25, 0.6, -0.4, 1.0, [0.3, 0.4, 0.5, 0.6], [-0.4, 0, 0.4, 0.8], width=618, height=360,
                 offsets=offs, xfmt=lambda v: f"{v:.1f}", yfmt=lambda v: fnum(v / 100, 1, sign=v != 0, pct=True),
                 xlabel="QLIKE loss, lower is more accurate", ylabel="Timing alpha per year",
                 title="Forecast accuracy against timing alpha, pre-registered rule")
    rules = [("Median anchor, capped at 1 (pre-registered)", "Pre-registered, capped at 100%"),
             ("Own forecast anchor, capped at 1", "Anchored to its own past forecasts"),
             ("Median anchor, uncapped (up to 2x)", "Uncapped, up to 2x")]
    rr = "".join(f'<tr class="{"is-hl" if i == 0 else ""}"><td>{lab}</td><td class="num">{fnum(t6[k]["Spearman(QLIKE, alpha), base models"], sign=True)}</td></tr>'
                 for i, (k, lab) in enumerate(rules))
    slide("Result 7, accuracy vs returns", "Forecast accuracy and timing value are not reliably linked", f"""
<div class="cols cols--wide-left">
  <div class="sheet"><div class="sheet__head"><h3>Nine forecasters, pre-registered exposure rule</h3></div>{sc}</div>
  <div class="stack">
    <div class="sheet"><table><thead><tr><th>Exposure rule</th><th class="num">Spearman</th></tr></thead><tbody>{rr}</tbody></table></div>
    <p class="takeaway">Pre-registered rule: Spearman +0.68, 95% CI [−0.72, 0.85], so no reliable link. Anchoring each forecaster to its own past forecasts drops it to +0.22: much of the pattern is calibration, not accuracy.</p>
  </div>
</div>""")

    # 13. Result 8: overfitting
    names = {"L1 | MinVar (shrunk) | 11 ETFs": "Min variance, 11 ETFs",
             "L1 | Equal Risk Contrib. with Ledoit-Wolf covariance": "Equal risk contrib., LW cov.",
             "L1 | Equal Risk Contrib. | core": "Equal risk contrib.",
             "L1 | MinVar (shrunk) | core": "Min variance",
             "L1+L2 | 60/40 (SPY/IEF) + Trailing 1m": "60/40 + trailing month",
             "L1+L2 | 60/40 (SPY/IEF) + HAR": "60/40 + HAR",
             "L2 | HMM regime | SPY, Median": "HMM timing, SPY",
             "L2 | HMM regime | SPY, Own": "HMM timing, own anchor"}
    drows = []
    best = max(float(r["DSR"]) for r in t8)
    for r in t8:
        key = next(n for k, n in names.items() if r[""].startswith(k))   # the variant name (second unnamed column)
        drows.append((key, float(r["DSR"]), "hl" if float(r["DSR"]) == best else ""))
    dchart = bars(drows, 1.0, [0, 0.25, 0.5, 0.75, 1.0], ref=0.95, ref_label="needed 0.95", width=618, row_h=32,
                  label_w=190, tick_fmt=lambda t: f"{t:.2f}", axis_label="Deflated Sharpe Ratio, per family",
                  title="Deflated Sharpe Ratio of the top variants")
    pa = float(t7["Layer 1 allocations (all lookbacks, rebalancing, estimators, 6 ETFs)"]["PBO"])
    pt = float(t7["Layer 2 timing of SPY (all forecasters and rules)"]["PBO"])
    slide("Result 8, overfitting checks", "No edge survives the overfitting checks", f"""
<div class="cols cols--wide-right">
  <div class="figs">
    <div class="fig"><div class="pair"><div><span class="fig__n">{pa:.2f}</span><span class="label">Allocation</span></div><div><span class="fig__n">{pt:.2f}</span><span class="label">Timing</span></div></div><p class="fig__t">Probability of Backtest Overfitting, allocation and timing: the best backtest in one half usually lands below median in the other</p></div>
    <div class="fig"><span class="fig__n hl">{best:.2f}</span><p class="fig__t">Best Deflated Sharpe: 60/40 with the trailing month overlay. Best allocation variant: 0.34. Significance needs 0.95</p></div>
  </div>
  <div class="sheet"><div class="sheet__head"><h3>Top four variants in each family</h3></div>{dchart}</div>
</div>""")

    # 14. Conclusions
    cuts = [1 - float(t2[k]["Var ratio"]) for k in ("MinVar (shrunk)", "Equal Risk Contrib.", "HRP")]
    cut_lo, cut_hi = round(min(cuts) * 100), round(max(cuts) * 100)
    qa = [("Does HRP beat 1/N, shrunk minimum variance and equal risk contribution?",
           f"<strong>No.</strong> All cut variance {cut_lo}% to {cut_hi}%, but 1/N plus T-bills at the same risk does as well. No Sharpe gain; HRP ≈ ERC."),
          ("Does ML beat HAR, and does accuracy mean a better portfolio?",
           "<strong>No and no.</strong> Only VIX adds information. Accuracy and timing value are not reliably linked; calibration matters more."),
          ("Do any gains survive costs, HAC tests and overfitting checks?",
           "<strong>Risk reduction does; return gains do not.</strong> Timing beats matched exposure on risk; PBO 0.6, best DSR 0.74.")]
    trs = "".join(f"<tr><td>{q}</td><td>{a}</td></tr>" for q, a in qa)
    slide("Conclusions", "Answers to the three research questions", f"""
<div class="sheet"><table><thead><tr><th style="width:40%">Question</th><th>Answer</th></tr></thead><tbody>{trs}</tbody></table></div>
<p class="closer">Reducing risk is easy to do reliably. Beating simple strategies on risk adjusted return is not.</p>""")

    # 15. For a retail investor
    slide("For a retail investor", "What I would actually do with my own money", """
<div class="steps">
  <div><span class="n">1</span><h3>Split simply</h3><p>Equal risk contribution, or 1/N with some T-bills. Clustering and optimization added complexity, not return.</p></div>
  <div><span class="n">2</span><h3>Size with a simple volatility rule</h3><p>The trailing month works as well as machine learning, and it lowers risk beyond just holding less stock.</p></div>
  <div><span class="n">3</span><h3>Expect safety, not extra return</h3><p>The payoff is smaller crashes that make it easier to stay invested, not a higher Sharpe ratio.</p></div>
</div>""", ink=True)

    # 16. Limitations and reproducibility
    slide("Limitations and reproducibility", "What this doesn’t show, and how to check everything", f"""
<div class="cols cols--wide-right">
  <div class="stack">
    <h3>Limitations</h3>
    <ul class="ruled">
      <li>One 22 year sample and one hand picked universe; gold did unusually well</li>
      <li>Taxes ignored: assumes an IRA or 401k</li>
      <li>Yahoo Finance data, not an audited research database</li>
      <li>Sharpe gaps under about 0.2 are too small to detect with this much data</li>
      <li>Six assets is small for HRP’s intended use</li>
    </ul>
  </div>
  <div class="stack">
    <h3>Reproduce every table and figure</h3>
<pre class="code">git clone https://{REPO}.git
cd ams520-splitting-and-sizing
pip install -r requirements.txt
python run_all.py</pre>
    <p class="note">Repo: {REPO}. About 3 minutes. Data frozen in the repository with checksums, fixed random seeds, pinned package versions.</p>
  </div>
</div>""")


def chrome():
    for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              "/Applications/Chromium.app/Contents/MacOS/Chromium",
              shutil.which("google-chrome") or "", shutil.which("chromium") or "", shutil.which("chrome") or ""):
        if c and os.path.exists(c):
            return c
    sys.exit("Google Chrome or Chromium is needed to print the PDF (or run with --no-pdf).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true", help="skip printing the two PDFs")
    ap.add_argument("--serve", nargs="?", const=8520, type=int, metavar="PORT",
                    help="after building, serve the deck on localhost for presenting (default port 8520)")
    args = ap.parse_args()
    build()
    out = os.path.join(DECK, "index.html")
    with open(out, "w") as f:
        f.write(render())
    print(f"wrote {out} ({len(SLIDES)} slides)")
    if not args.no_pdf:
        for target, url in ((PDF, "file://" + out), (NOTES_PDF, "file://" + out + "?mode=notes")):
            subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                            "--virtual-time-budget=20000", "--run-all-compositor-stages-before-draw",
                            f"--print-to-pdf={target}", url], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"wrote {target}")
    if args.serve:
        base = f"http://localhost:{args.serve}/index.html"
        print(f"\nPresenter (your screen):  {base}?mode=presenter\n"
              f"Audience (projector):     {base}?mode=present   (or the button in the presenter window; F = full screen)\n"
              f"Printable notes:          {base}?mode=notes\nCtrl-C to stop.")
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=DECK)
        handler.log_message = lambda *a: None
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.serve), handler) as srv:
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
