"""Build site/index.html from results/audit.json. No numbers are typed by hand.

Usage:
    python scripts/make_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "audit.json"
SITE = ROOT / "site"

SPLIT_LABELS = {
    "scaffold": "Scaffold split",
    "random": "Random split",
    "series_held_out": "Series held out",
}

CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; padding: 2.5rem 1.25rem 4rem; font: 16px/1.6 -apple-system,
  BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; color: #16202a;
  background: #f7f8fa; }
main { max-width: 860px; margin: 0 auto; }
h1 { font-size: 1.9rem; line-height: 1.25; margin: 0 0 .5rem; }
h2 { font-size: 1.25rem; margin: 2.5rem 0 .75rem; }
h3 { font-size: 1rem; margin: 1.75rem 0 .5rem; color: #3b4a59; }
p { margin: .6rem 0; }
.lede { color: #44535f; font-size: 1.05rem; }
.card { background: #fff; border: 1px solid #e3e7ec; border-radius: 10px;
  padding: 1.1rem 1.25rem; margin: 1rem 0; }
table { border-collapse: collapse; width: 100%; font-size: .93rem; }
th, td { text-align: right; padding: .45rem .5rem; border-bottom: 1px solid #edf0f3; }
th:first-child, td:first-child { text-align: left; }
th { font-weight: 600; color: #4a5a68; }
td.num { font-variant-numeric: tabular-nums; }
.bar { height: 10px; border-radius: 5px; background: #e6eaef; position: relative;
  overflow: hidden; }
.bar > span { display: block; height: 100%; background: #3f6fb5; }
.bar.warn > span { background: #b5693f; }
.pill { display: inline-block; font-size: .78rem; padding: .1rem .5rem;
  border-radius: 999px; background: #eef2f7; color: #3b4a59; margin-right: .35rem; }
.note { color: #5b6a76; font-size: .9rem; }
code { background: #eef1f5; padding: .1rem .3rem; border-radius: 4px;
  font-size: .88em; }
footer { margin-top: 3rem; color: #76838d; font-size: .86rem; }
"""


def f3(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def pct(x) -> str:
    return f"{100 * x:.1f}%"


def bar(value, maximum=1.0, warn=False) -> str:
    width = max(0.0, min(1.0, value / maximum)) * 100
    cls = "bar warn" if warn else "bar"
    return f'<div class="{cls}"><span style="width:{width:.1f}%"></span></div>'


def leakage_table(ds) -> str:
    rows = []
    for key, split in ds["splits"].items():
        leak = split["leakage_fractions"]
        rows.append(
            "<tr>"
            f"<td>{SPLIT_LABELS[key]}</td>"
            f"<td class='num'>{split['n_train']}</td>"
            f"<td class='num'>{split['n_test']}</td>"
            f"<td class='num'>{split['nearest_train_similarity_median']:.2f}</td>"
            f"<td class='num'>{pct(leak['0.5'])}</td>"
            f"<td class='num'>{pct(leak['0.7'])}</td>"
            f"<td class='num'>{pct(leak['0.9'])}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>Split</th><th>Train</th><th>Test</th>"
        "<th>Median nearest-train similarity</th>"
        "<th>&ge;0.5</th><th>&ge;0.7</th><th>&ge;0.9</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def score_table(ds) -> str:
    rows = []
    for key, split in ds["splits"].items():
        before = split["pooled_spearman"]
        after = split["pooled_spearman_after_filter"]
        rows.append(
            "<tr>"
            f"<td>{SPLIT_LABELS[key]}</td>"
            f"<td class='num'>{f3(before)}</td>"
            f"<td class='num'>{f3(after)}</td>"
            f"<td class='num'>{after - before:+.3f}</td>"
            f"<td class='num'>{split['n_train_dropped_by_filter']}</td>"
            f"<td style='width:150px'>{bar(after)}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>Split</th><th>Spearman</th>"
        "<th>After filter</th><th>Change</th><th>Train molecules dropped</th>"
        "<th></th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def series_block(ds) -> str:
    split = ds["splits"]["series_held_out"]
    per = split["within_series_spearman_per_series"]
    rows = []
    for size, rho in sorted(
        zip(split["group_sizes"], per), key=lambda pair: -pair[0]
    ):
        warn = rho < 0.3
        rows.append(
            "<tr>"
            f"<td class='num'>{size}</td>"
            f"<td class='num'>{rho:+.3f}</td>"
            f"<td style='width:220px'>{bar(max(rho, 0.0), warn=warn)}</td>"
            "</tr>"
        )
    return (
        f"<p>Pooled across the held-out series, Spearman is "
        f"<strong>{f3(split['pooled_spearman'])}</strong>. Averaged "
        f"<em>inside</em> each series it is "
        f"<strong>{f3(split['within_series_spearman'])}</strong> over "
        f"{split['n_groups']} series, and {split['n_series_negative']} "
        f"series come out negative.</p>"
        "<table><thead><tr><th>Series size</th><th>Spearman inside the series</th>"
        "<th></th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def dataset_section(ds) -> str:
    return f"""
<h2>{ds['label']}</h2>
<p class="note">
  <span class="pill">{ds['n_molecules']} molecules</span>
  <span class="pill">{ds['n_scaffolds']} Bemis-Murcko scaffolds</span>
  <span class="pill">{ds['n_series_found']} series of 10+ molecules</span>
  <span class="pill">audit took {ds['runtime_seconds']}s</span>
  <a href="{ds['source_url']}">source data</a>
</p>

<h3>How close is each test molecule to the training set?</h3>
<div class="card">{leakage_table(ds)}</div>

<h3>What happens to the score when the close training molecules are removed?</h3>
<div class="card">{score_table(ds)}</div>

<h3>Ranking inside a held-out series</h3>
<div class="card">{series_block(ds)}</div>
"""


def main() -> None:
    report = json.loads(RESULTS.read_text(encoding="utf-8"))
    settings = report["settings"]
    sections = "".join(dataset_section(ds) for ds in report["datasets"])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>splitaudit - how much of a molecular property benchmark is near-duplicates?</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>How much of a molecular property benchmark is near-duplicates?</h1>
<p class="lede">
  Two public datasets, two standard splits, and one simple question: when a model
  scores well on a held-out test set, is it ranking new chemistry, or recognising
  molecules it has already seen? Every number on this page comes from one run of
  <code>scripts/run_audit.py</code> on this machine.
</p>

<div class="card note">
  <strong>Setup.</strong> Features: {settings['features']}.
  Similarity: {settings['similarity']}.
  Model: {settings['model']}.
  The leakage filter drops any training molecule with Tanimoto
  &ge; {settings['leak_threshold_tanimoto']} to any test molecule, then retrains.
  A series is a Butina cluster of at least {settings['min_series_size']} molecules;
  every {settings['hold_out_every_nth_series']}rd series is held out.
</div>

{sections}

<h2>What this does not show</h2>
<div class="card">
  <p>This is one baseline model on two public datasets, not a survey of methods.
  Butina clusters are a stand-in for real drug-program series, which would come
  with their own assay and timeline. Removing similar training molecules also
  shrinks the training set, so part of every drop is less data, not just less
  leakage; the dropped counts are in the tables so the two can be weighed.
  Spearman inside a small series is noisy.</p>
</div>

<footer>
  Built by Arjun Ulag. Code and data sources:
  <a href="https://github.com/arjunulag/splitaudit">github.com/arjunulag/splitaudit</a>.
</footer>
</main>
</body>
</html>
"""
    SITE.mkdir(exist_ok=True)
    (SITE / "index.html").write_text(html, encoding="utf-8")
    print(f"wrote {SITE / 'index.html'}")


if __name__ == "__main__":
    main()
