"""Render monitoring checks as a self-contained HTML page."""

from html import escape

from telco_churn.monitoring import Check

STYLE = """
body { font: 15px/1.5 system-ui, sans-serif; max-width: 860px; margin: 40px auto; padding: 0 16px;
       color: #191919; background: #fff; }
h1 { font-size: 24px; margin-bottom: 4px; } h2 { font-size: 17px; margin-top: 32px; }
.meta { color: #666; } .note { border: 1px solid #ccc; padding: 8px 12px; border-radius: 6px; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: 7px 12px 7px 0; border-bottom: 1px solid #e5e5e5; }
th { color: #666; font-weight: 500; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.alert { font-weight: 700; color: #b3261e; } .watch { font-weight: 600; color: #8a5a00; }
"""


def _table(checks: list[Check]) -> str:
    with_psi = any(c.psi is not None for c in checks)
    head = "<th>Check</th><th>Status</th>" + ('<th class="num">PSI</th>' if with_psi else "")
    rows = ""
    for c in checks:
        shift = f'<td class="num">{c.psi:.3f}</td>' if with_psi else ""
        rows += (
            f'<tr><td>{escape(c.name)}</td><td class="{escape(c.status)}">{escape(c.status)}</td>'
            f"{shift}<td>{escape(c.detail)}</td></tr>"
        )
    return f"<table><tr>{head}<th>Detail</th></tr>{rows}</table>"


def render(
    title: str, summary: str, drift: list[Check], performance: list[Check], simulated: bool
) -> str:
    note = '<p class="note"><b>Simulated traffic.</b> Not real customers.</p>' if simulated else ""
    outcome = _table(performance) if performance else "<p>No outcomes supplied.</p>"
    return (
        f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>{escape(title)}</title>'
        f"<style>{STYLE}</style><h1>{escape(title)}</h1>"
        f'<p class="meta">{escape(summary)}</p>{note}'
        f"<h2>Performance: predictions against outcomes</h2>{outcome}"
        f"<h2>Drift: live data against training data</h2>{_table(drift)}"
        "<p class='meta'>For drift, the detail is the group whose share moved most.</p></html>\n"
    )
