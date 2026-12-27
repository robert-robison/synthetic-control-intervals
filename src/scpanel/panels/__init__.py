"""Panel registry. Every panel exposes load() -> Panel."""
from __future__ import annotations

from scpanel.panel import Panel
from scpanel.panels import cta, eia930, favorita, m5, rossmann

LOADERS = {
    "favorita": favorita.load, "m5": m5.load, "eia930": eia930.load,
    # Held-out panels, added under PREREGISTRATION.md.
    "cta": cta.load, "rossmann": rossmann.load,
}


def weekly(panel: Panel, min_days: int = 4) -> Panel:
    """Aggregate a daily panel to weekly means (weeks ending Sunday).

    A mean over the days present, not a sum, so a week that lost a day to a
    panel-wide drop (Christmas, Rossmann's Sundays and holidays) stays on the
    same scale as a full week. Weeks with fewer than `min_days` days in the
    index -- partial weeks at either end -- are dropped.
    """
    w = panel.wide
    days = w.index.to_series().resample("W-SUN").count()
    out = w.resample("W-SUN").mean()
    out = out[days.reindex(out.index).fillna(0) >= min_days]
    out.index.name = "week"
    return Panel(name=f"{panel.name}@W", outcome=panel.outcome, wide=out, units=panel.units)


def load_panel(name: str, **kwargs) -> Panel:
    """Headline panels by bare name; alternative aggregations as 'source:level'.

    A trailing '@W' aggregates to weekly means, e.g. 'cta@W'.
    """
    if name.endswith("@W"):
        return weekly(load_panel(name[:-2], **kwargs))
    if ":" in name:
        from scpanel.panels.variants import load_variant

        return load_variant(name)
    try:
        loader = LOADERS[name]
    except KeyError:
        raise KeyError(f"unknown panel {name!r}; have {sorted(LOADERS)}") from None
    return loader(**kwargs)
