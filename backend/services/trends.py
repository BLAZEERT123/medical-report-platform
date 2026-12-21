"""
Deterministic trend engine (Pandas).

All arithmetic about a patient's history happens here, in code — change,
percent change, direction, status transitions. The LLM is only ever given
these finished numbers to describe; it never calculates them, because
language models are unreliable at arithmetic.

Rules:
  * Series are keyed by the canonical test name, so "Hb" and "Hemoglobin"
    from two different labs become one line.
  * Values are compared in standard units (value_std). A test without a known
    standard unit is only trended if every report used the same printed unit.
  * Values that failed source verification are excluded.
"""
from __future__ import annotations

from typing import List

import pandas as pd

from backend.services.normalize import DESCRIPTIONS

STABLE_PCT = 5.0   # changes within ±5% are reported as "stable"


def _direction(pct: float) -> str:
    if abs(pct) < STABLE_PCT:
        return "stable"
    return "up" if pct > 0 else "down"


def compute_trends(history: List[dict]) -> List[dict]:
    """history: rows from store_service.get_test_history (oldest first)."""
    if not history:
        return []
    df = pd.DataFrame(history)
    df = df[df["verified"].ne(False)]                      # drop values that failed verification
    df["test"] = df["canonical_name"].fillna(df["test_name"])
    df["v"] = df["value_std"].where(df["value_std"].notna(), df["value"])
    df["u"] = df["unit_std"].where(df["value_std"].notna(), df["unit"])
    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
    df = df.dropna(subset=["report_date", "v"]).sort_values(["report_date", "report_id"])

    trends = []
    for test, g in df.groupby("test", sort=False):
        if g["u"].nunique() > 1:      # mixed units we could not convert -> not comparable
            continue
        points = [{"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 4), "status": s}
                  for d, v, s in zip(g["report_date"], g["v"], g["status"])]
        item = {"test": test, "unit": g["u"].iloc[0], "points": points,
                "latest_status": points[-1]["status"]}
        if len(points) >= 2:
            first, last = points[0]["value"], points[-1]["value"]
            pct = (last - first) / first * 100 if first else 0.0
            item.update({
                "first_value": first, "latest_value": last,
                "change": round(last - first, 4),
                "pct_change": round(pct, 1),
                "direction": _direction(pct),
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
        return (f"{t['test']}{about} trend: only one result so far, {pts[0]['value']:g} {t['unit']} "
                f"on {pts[0]['date']} ({pts[0]['status']}).")
    series = ", ".join(f"{p['value']:g} on {p['date']}" for p in pts)
    return (f"{t['test']}{about} trend, change over time across {len(pts)} reports and "
            f"{t['days']} days: {series} ({t['unit']}). "
            f"Change {t['change']:+g} {t['unit']} ({t['pct_change']:+.1f}%), direction {t['direction']}. "
            f"Status went from {pts[0]['status']} to {pts[-1]['status']}.")
