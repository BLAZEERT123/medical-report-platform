"""
Deterministic trend engine (Pandas).

All arithmetic about a patient's history happens here, in code — change,
percent change, direction, status transitions. The LLM is only ever given
these finished numbers to describe; it never calculates them, because
language models are unreliable at arithmetic.

Rules:
  * Series are keyed by the canonical test name, so "Hb" and "Hemoglobin"
    from two different labs become one line.
  * Values are compared in standard units (value_std); rows whose unit could
    not be converted are skipped. A test that never converted is only trended
    if every report used the same printed unit.
  * Values that failed source verification are excluded.
"""
from __future__ import annotations

from typing import List

import pandas as pd

from backend.services.normalize import DESCRIPTIONS, fmt_num

STABLE_PCT = 5.0   # changes within ±5% are reported as "stable"


def _direction(pct: float) -> str:
    if abs(pct) < STABLE_PCT:
        return "stable"
    return "up" if pct > 0 else "down"


def _display_key(name: str) -> str:
    return " ".join(name.split()).title()


def compute_trends(history: List[dict]) -> List[dict]:
    """history: rows from store_service.get_test_history (oldest first)."""
    if not history:
        return []
    df = pd.DataFrame(history)
    df = df[df["verified"].ne(False)]                      # drop values that failed verification
    # Catalog tests group by canonical name; unknown tests by their cleaned printed
    # name, so "FERRITIN" and "Ferritin" from two labs are one series.
    df["test"] = df["canonical_name"].fillna(df["test_name"].map(_display_key))
    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
    df = df.dropna(subset=["report_date"]).sort_values(["report_date", "report_id"])

    trends = []
    for test, g in df.groupby("test", sort=False):
        converted = g[g["value_std"].notna()]
        if len(converted):            # use standard units; skip only the odd unconvertible rows
            g, values, unit = converted, converted["value_std"], converted["unit_std"].iloc[0]
        elif g["unit"].nunique() == 1:   # never converted, but one consistent printed unit
            values, unit = g["value"], g["unit"].iloc[0]
        else:                         # mixed units we cannot convert -> not comparable
            continue
        points = [{"date": d.strftime("%Y-%m-%d"), "value": float(v), "status": s}
                  for d, v, s in zip(g["report_date"], values, g["status"])]
        item = {"test": test, "unit": unit, "points": points,
                "latest_status": points[-1]["status"]}
        if len(points) >= 2:
            first, last = points[0]["value"], points[-1]["value"]
            pct = (last - first) / abs(first) * 100 if first else None   # undefined from zero
            change = last - first
            item.update({
                "first_value": first, "latest_value": last,
                "change": round(change, 6),
                "pct_change": round(pct, 1) if pct is not None else None,
                "direction": _direction(pct) if pct is not None else
                             ("stable" if change == 0 else "up" if change > 0 else "down"),
                "days": (g["report_date"].iloc[-1] - g["report_date"].iloc[0]).days,
                "status_changed": points[0]["status"] != points[-1]["status"],
            })
        trends.append(item)

    flagged = {"CRITICAL": 0, "ABNORMAL": 1, "BORDERLINE": 2}
    trends.sort(key=lambda t: (flagged.get(t["latest_status"], 3), t["test"]))
    return trends


def trend_sentence(t: dict) -> str:
    """Plain-English fact for one trend — used as searchable evidence for Q&A."""
    pts = t["points"]
    about = f" [{DESCRIPTIONS[t['test']]}]" if t["test"] in DESCRIPTIONS else ""
    if len(pts) < 2:
        return (f"{t['test']}{about} trend: only one result so far, {fmt_num(pts[0]['value'])} {t['unit']} "
                f"on {pts[0]['date']} ({pts[0]['status']}).")
    series = ", ".join(f"{fmt_num(p['value'])} on {p['date']}" for p in pts)
    pct = f" ({t['pct_change']:+.1f}%)" if t["pct_change"] is not None else ""
    return (f"{t['test']}{about} trend, change over time across {len(pts)} reports and "
            f"{t['days']} days: {series} ({t['unit']}). "
            f"Change {'+' if t['change'] > 0 else ''}{fmt_num(t['change'])} {t['unit']}{pct}, direction {t['direction']}. "
            f"Status went from {pts[0]['status']} to {pts[-1]['status']}.")
