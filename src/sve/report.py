"""Build report/report.html and voyages.csv, and refresh the results in README.md and INTERVIEW_NOTES.md."""
import json
import logging
import re
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from sve.calibrate import correction, group_name
from sve.config import OUT, ROOT
from sve.emissions import F, ME, central_inputs, main_engine_load, ship_spec, voyage_fuel
from sve.uncertainty import budget, leverage
from sve.voyages import segments
from sve.whatif import STEPS, change_speed, saving

log = logging.getLogger(__name__)
COLOURS = {"Container ship": "#257de0", "Bulk carrier": "#f47230", "Tanker": "#00b894", "Ro-pax ferry": "#f2a600"}
INK, MUTED, GRID, LAND = "#191919", "#666666", "#e8e8e8", "#ececec"
PER_TYPE = 2  # voyages shown in full detail for each ship type


def group(ship_type):
    return "Tanker" if "tanker" in ship_type else ship_type.replace("Ro-pax ship", "Ro-pax ferry")


def spec_of(v):
    return ship_spec(v.ship_type, v.length, v.beam, v.tonnage, v.built)


def add_rates(v):
    v = v.copy()
    v["group"] = v.ship_type.map(group)
    for end in ["", "_low", "_high"]:
        fuel, co2 = ("fuel_t", "co2_t") if end == "" else ("fuel" + end, "co2" + end)
        v["kg_nm" + end] = v[fuel] * 1000 / v.distance_nm
        v["g_dwt_nm" + end] = v[co2] * 1e6 / v.distance_nm / v.dwt
    return v


def pick_examples(v):
    """The longest complete voyages of each type, one per ship, preferring a known draught."""
    v = v[v.kind == "complete"]
    v = v.assign(known=v.draught_known | (v.ship_type == "Ro-pax ship"))
    v = v.sort_values(["known", "distance_nm"], ascending=False).drop_duplicates("mmsi")
    return v.groupby("ship_type", sort=True).head(PER_TYPE).sort_values(["ship_type", "distance_nm"], ascending=[True, False])


def style(fig, height, x, y, **extra):
    fig.update_layout(
        height=height, margin=dict(l=60, r=20, t=20, b=50), paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="system-ui, sans-serif", size=13, color=INK), hoverlabel=dict(bgcolor="white"),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), **extra)
    fig.update_xaxes(title=x, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title=y, gridcolor=GRID, zeroline=False)
    return fig


def html(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": False, "responsive": True})


# ---------- charts for one voyage ----------

def map_chart(points, land, colour):
    fig = go.Figure()
    lon, lat = points.lon.to_numpy(), points.lat.to_numpy()
    for ring in land:
        fig.add_scatter(x=ring[0], y=ring[1], fill="toself", fillcolor=LAND, mode="lines",
                        line=dict(color="#bdbdbd", width=0.7), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=lon, y=lat, mode="lines", line=dict(color=colour, width=2.5), showlegend=False,
                    text=points.ts.dt.strftime("%d %b %H:%M"), customdata=points.sog,
                    hovertemplate="%{text}<br>%{customdata:.1f} knots<extra></extra>")
    fig.add_scatter(x=[lon[0], lon[-1]], y=[lat[0], lat[-1]], mode="markers+text", text=["start", "end"],
                    textposition="top center", marker=dict(size=9, color=[colour, INK], line=dict(color="white", width=2)),
                    hoverinfo="skip", showlegend=False)
    style(fig, 340, "Longitude (°E)", "Latitude (°N)")
    # one degree of longitude is shorter than one of latitude, so stretch the axis to keep shapes true
    stretch = np.cos(np.radians(lat.mean()))
    half = max(np.ptp(lat), np.ptp(lon) * stretch, 0.3) * 0.62
    fig.update_yaxes(range=[lat.mean() - half, lat.mean() + half], scaleanchor="x", scaleratio=1 / stretch)
    fig.update_xaxes(range=[lon.mean() - half / stretch, lon.mean() + half / stretch])
    return fig


def speed_chart(points, v, colour):
    fig = go.Figure(go.Scatter(x=points.ts, y=points.sog, mode="lines", line=dict(color=colour, width=2),
                               hovertemplate="%{x|%d %b %H:%M}<br>%{y:.1f} knots<extra></extra>", showlegend=False))
    fig.add_hline(y=v.design_speed, line=dict(color=MUTED, width=1, dash="dash"),
                  annotation=dict(text=f"design speed {v.design_speed:.1f} kn", font_color=MUTED))
    style(fig, 340, "Time (UTC)", "Speed (knots)", hovermode="x unified")
    fig.update_yaxes(rangemode="tozero")
    return fig


def range_chart(v, colour):
    fig = go.Figure(go.Scatter(
        x=[v.co2_t], y=["CO2"], mode="markers", marker=dict(size=12, color=colour), showlegend=False,
        error_x=dict(type="data", symmetric=False, array=[v.co2_high - v.co2_t], arrayminus=[v.co2_t - v.co2_low],
                     thickness=6, width=0, color=colour),
        hovertemplate=f"{v.co2_t:.1f} t, likely {v.co2_low:.1f} to {v.co2_high:.1f} t<extra></extra>"))
    style(fig, 110, "Tonnes of CO2: best estimate (dot) and likely range (bar)", None)
    fig.update_xaxes(range=[0, v.co2_high * 1.1])
    fig.update_yaxes(showticklabels=False)
    return fig


# ---------- charts across voyages ----------

def speed_fuel_chart(examples):
    """Fuel per mile of one real ship per group if it sailed the same water at other speeds."""
    fig = go.Figure()
    for name, v in examples.drop_duplicates("group").set_index("group").iterrows():
        spec = spec_of(v)
        speeds = np.arange(8, v.design_speed * 0.93, 0.25)
        # below 7% engine load the study counts no main-engine fuel, so the line starts above it
        load = main_engine_load(speeds, v.voyage_draught_ratio, spec["delta"], central_inputs(spec))
        speeds = speeds[(load >= ME["min_load"]) & (load <= 1)]
        kg = [voyage_fuel([s], [1 / s], v.voyage_draught_ratio, spec)["fuel_t"] * 1000 * v.factor for s in speeds]
        fig.add_scatter(x=speeds, y=kg, name=f"{name}, {v.length:.0f} m", mode="lines",
                        line=dict(color=COLOURS[name], width=2.5),
                        hovertemplate="%{x:.1f} knots: %{y:.0f} kg per mile<extra>" + name + "</extra>")
    fig = style(fig, 400, "Speed (knots)", "Fuel per nautical mile (kg)")
    return fig.update_yaxes(rangemode="tozero")


def fair_chart(v):
    fig = go.Figure()
    for name, g in v[v.dwt.notna()].groupby("group"):
        fig.add_scatter(x=g.dwt, y=g.g_dwt_nm, name=name, mode="markers",
                        marker=dict(size=9, color=COLOURS[name], line=dict(color="white", width=1)),
                        error_y=dict(type="data", symmetric=False, array=g.g_dwt_nm_high - g.g_dwt_nm,
                                     arrayminus=g.g_dwt_nm - g.g_dwt_nm_low, thickness=1, width=0),
                        text=g.name.map(escape), customdata=g[["mean_speed", "g_dwt_nm_low", "g_dwt_nm_high"]],
                        hovertemplate="%{text}<br>%{y:.1f} g (%{customdata[1]:.1f} to %{customdata[2]:.1f})"
                                      "<br>average %{customdata[0]:.1f} knots<extra></extra>")
    style(fig, 440, "Ship size: estimated carrying capacity (tonnes, log scale)", "g CO2 per tonne of capacity per mile (log scale)")
    return fig.update_xaxes(type="log", tickvals=[5e3, 1e4, 2e4, 5e4, 1e5, 2e5], tickformat=",").update_yaxes(
        type="log", tickvals=[1, 2, 5, 10, 20, 50])


def check_chart(held_out):
    """Corrected model against reported fuel, for ships left out of their own correction."""
    types = sorted(held_out.ship_type.unique())
    fig = make_subplots(rows=2, cols=3, subplot_titles=[group(t) if t == "Ro-pax ship" else t for t in types],
                        horizontal_spacing=0.08, vertical_spacing=0.17)
    for i, t in enumerate(types):
        g, at = held_out[held_out.ship_type == t], dict(row=i // 3 + 1, col=i % 3 + 1)
        estimate = g.corrected * g.reported_kg_per_nm
        top = max(g.reported_kg_per_nm.max(), estimate.max()) * 1.05
        fig.add_scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color=MUTED, dash="dash", width=1), hoverinfo="skip", **at)
        fig.add_scatter(x=g.reported_kg_per_nm, y=estimate, mode="markers", text=g.name.map(escape),
                        marker=dict(size=7, color="#257de0", line=dict(color="white", width=1)),
                        hovertemplate="%{text}<br>reported %{x:.0f}, estimated %{y:.0f} kg per mile<extra></extra>", **at)
    style(fig, 620, None, None, showlegend=False)
    fig.update_layout(margin_t=40)
    fig.add_annotation(text="Reported to the EU (kg fuel per mile)", x=0.5, y=-0.09, xref="paper", yref="paper", showarrow=False)
    fig.add_annotation(text="Estimated by the model", x=-0.06, y=0.5, xref="paper", yref="paper", showarrow=False, textangle=-90)
    return fig


def what_if_rows(voyages, tracks):
    """Every complete voyage at each slower pace."""
    rows = []
    for v in voyages.itertuples():
        speed, hours = segments(tracks[v.voyage_id])
        for pace in STEPS:
            r = change_speed(speed, hours, v.voyage_draught_ratio, spec_of(v), pace)
            if r:
                saved, low, high = saving(r["change"], v.co2_t, v.co2_low, v.co2_high)
                rows.append({"group": v.group, "voyage_id": v.voyage_id, "co2_t": v.co2_t, "saved": saved, "low": low, "high": high, **r})
    return pd.DataFrame(rows)


def what_if_chart(w):
    fig = go.Figure()
    for name, g in w.groupby("group"):
        t = g.groupby("pace")[["saved", "co2_t"]].sum().sort_index(ascending=False)
        x, y = [0, *((1 - t.index) * 100)], [0, *(t.saved / t.co2_t * 100)]
        fig.add_scatter(x=x, y=y, name=name, mode="lines+markers", line=dict(color=COLOURS[name], width=2.5), marker=dict(size=8),
                        hovertemplate="%{x:.0f}% slower saves %{y:.0f}% CO2<extra>" + name + "</extra>")
    fig = style(fig, 380, "How much slower (%)", "CO2 saved (%)")
    return fig.update_xaxes(tickvals=[0, 5, 10, 20])


def what_if_table(w):
    rows = []
    for name, g in w.groupby("group"):
        for pace, p in g.groupby("pace", sort=False):
            rows.append([name, f"{(1 - pace) * 100:.0f}% slower", f"{len(p):,}", f"{p.saved.sum() / p.co2_t.sum() * 100:.0f}%",
                         f"{p.saved.median():.1f} t ({p.low.median():.1f}–{p.high.median():.1f})", f"{p.extra_hours.median() * 60:.0f} min"])
    return table(rows, ["Ship type", "Speed", "Voyages", "CO2 saved", "Typical saving per voyage (likely range)", "Typical delay"])


def what_if_sentence(w, voyage_id):
    p = w[(w.voyage_id == voyage_id) & (w.pace == 0.9)]
    if p.empty:
        return ""
    p = p.iloc[0]
    return (f"<p><b>What if it had sailed 10% slower?</b> It would have saved about {p.saved:,.1f} t of CO2 "
            f"(likely {p.low:,.1f} to {p.high:,.1f}), {-p.change * 100:.0f}%, and arrived {duration(p.extra_hours)} later.</p>")


def weather_sentence(v):
    if pd.isna(v.weather_effect):
        return ""
    fuel = v.factor * (v.published_main_t * v.weather_effect + v.published_aux_t + v.published_boiler_t)
    other = v.co2_t * fuel / v.fuel_t
    change = (fuel / v.fuel_t - 1) * 100
    return (f"<p><b>And the weather that day?</b> The number above assumes average weather. With the wind and current of the day it would be "
            f"about {other:,.0f} t, {abs(change):.0f}% {'more' if change > 0 else 'less'}. This figure cannot be checked, so it is not the headline.</p>")


def duration(hours):
    minutes = round(hours * 60)
    return f"{minutes} minutes" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d} min"


def bar_chart(values, title, label):
    values = values.sort_values()
    fig = go.Figure(go.Bar(x=values, y=values.index, orientation="h", width=0.55, marker=dict(color="#257de0", cornerradius=4),
                           text=[label.format(x) for x in values], textposition="outside", cliponaxis=False, hoverinfo="skip"))
    style(fig, 90 + 38 * len(values), title, None)
    return fig.update_layout(margin_l=230, margin_r=60).update_xaxes(showticklabels=False, showgrid=False)


# ---------- text ----------

def table(rows, header):
    cell = lambda tag, r: "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in r) + "</tr>"
    return "<div class=scroll><table>" + cell("th", header) + "".join(cell("td", r) for r in rows) + "</table></div>"




def voyage_section(v, points, land, calibration, w):
    colour = COLOURS[v.group]
    x = central_inputs(spec_of(v))
    ferry = v.ship_type == "Ro-pax ship"
    load = v.published_main_kwh / (v.power * v.hours)
    main_sfc = v.published_main_t * 1e6 / v.published_main_kwh if v.published_main_kwh else 0
    other = v.published_aux_t + v.published_boiler_t
    unit = {"Container ship": "containers (TEU)", "Ro-pax ship": "gross tonnage"}.get(v.ship_type, "tonnes")
    if v.method == "learned":
        n = calibration["learned_from"][v.ship_type]
        source = f"model learned from {n:,} reporting ships"
        why = (f"A model learned from {n:,} reporting ships of this type expects {v.factor:.2f} times the fuel this method gives, "
               "for a ship of this size and age at its usual speed.")
    else:
        source = f"EU MRV register, group '{group_name(v.ship_type, v.capacity)}'"
        why = f"Similar ships reported {v.factor:.2f} times the fuel this method gives."
    draught = f"{v.draught:.1f} m" if v.draught_known else "not used for ferries" if ferry else "not sent; fully loaded assumed"

    inputs = [
        ["Distance sailed", f"{v.distance_nm:,.0f} nautical miles", "AIS positions"],
        ["Time under way", f"{v.hours:.1f} hours", "AIS positions"],
        ["Average speed", f"{v.mean_speed:.1f} knots", "AIS speed over ground"],
        ["Draught (depth in the water)", draught, "typed in by the crew, AIS"],
        ["Size", f"{v.capacity:,.0f} {unit}", "Wikidata" if ferry else "estimated from length and beam, DTU formulas"],
        ["Year built", f"{v.built:.0f}" if pd.notna(v.built) else "unknown; 2001 or later assumed", "Wikidata"],
        ["Engine power", f"{x['power']:,.0f} kW", "average for its size, IMO Table 35"],
        ["Design speed", f"{x['design_speed']:.1f} knots", "average for its size, IMO Table 35"],
        ["Extra power for wind, waves and a dirty hull", f"+{(x['resistance'] - 1) * 100:.0f}%", "IMO Table 44"],
        ["Engine fuel use at best load", f"{x['main_sfc']:.0f} g per kWh", "IMO Table 19"],
        ["Correction from reported fuel", f"× {v.factor:.2f}", source],
        ["CO2 per tonne of fuel", f"{x['co2_factor']:.3f} t", "IMO Table 21"],
    ]
    return f"""
<section class=voyage id="v{v.voyage_id}">
<h3>{escape(str(v['name']))} <small>{group(v.ship_type) if ferry else v.ship_type}, {v.length:.0f} m × {v.beam:.0f} m</small></h3>
<p class=hero><b>{v.co2_t:,.0f} t CO2</b> <span>likely between {v.co2_low:,.0f} and {v.co2_high:,.0f} t</span></p>
<p>From {v.started:%-d %B %H:%M} to {v.ended:%-d %B %H:%M} UTC, from one stop to the next.
That is {v.kg_nm:,.0f} kg of fuel per mile (likely {v.kg_nm_low:,.0f} to {v.kg_nm_high:,.0f}).
About {v.national_share * 100:.0f}% of the CO2 was emitted within 12 nautical miles of a coast.</p>
{html(range_chart(v, colour))}
<div class=pair><div><h4>Where it sailed</h4>{html(map_chart(points, land, colour))}</div>
<div><h4>How fast it sailed</h4>{html(speed_chart(points, v, colour))}</div></div>
<h4>How the number is made</h4>
<ol>
<li><b>How hard did the engine work?</b> It needs power that grows with the cube of speed. At its average speed the ship used
({v.mean_speed:.1f} ÷ {v.design_speed:.1f})³ = {(v.mean_speed / v.design_speed) ** 3 * 100:.0f}% of full power, before corrections for draught, weather and hull.
Calculated minute by minute with those corrections, the average was {load * 100:.0f}%.<br>
<code>{v.power:,.0f} kW × {load * 100:.1f}% × {v.hours:.1f} h = {v.published_main_kwh:,.0f} kWh</code></li>
<li><b>How much fuel is that by the published method?</b> Main engine:
<code>{v.published_main_kwh:,.0f} kWh × {main_sfc:.0f} g = {v.published_main_t:,.1f} t</code>.
Electricity and heating on board add <code>{other:,.1f} t</code>. Together <code>{v.published_fuel_t:,.1f} t</code>.</li>
<li><b>What do real ships like this report?</b> {why}
<code>{v.published_fuel_t:,.1f} t × {v.factor:.2f} = {v.fuel_t:,.1f} t of fuel</code> (likely {v.fuel_low:,.1f} to {v.fuel_high:,.1f}).</li>
<li><b>How much CO2 is that?</b> <code>{v.fuel_t:,.1f} t × {x['co2_factor']} = {v.co2_t:,.1f} t CO2</code></li>
</ol>
{weather_sentence(v)}{what_if_sentence(w, v.voyage_id)}
<details><summary>Inputs and where they come from</summary>{table(inputs, ["Input", "Value used", "Source"])}</details>
</section>"""


CSS = """
:root{color-scheme:light}body{font:16px/1.55 system-ui,sans-serif;color:#191919;background:#fff;max-width:1060px;margin:0 auto;padding:24px 16px}
h1{line-height:1.2;margin-bottom:4px}h2{margin-top:56px}h3{margin:0;font-size:22px}h3 small{color:#666;font-weight:400;font-size:15px}h4{margin:20px 0 0}
.voyage{border-top:1px solid #ddd;padding:28px 0}.hero{margin:8px 0}.hero b{font-size:32px}.hero span,.note{color:#666}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:800px){.pair{grid-template-columns:1fr}}.pair>div{min-width:0}
code{background:#f4f4f4;padding:1px 5px;border-radius:4px;overflow-wrap:anywhere}li{margin:10px 0}.scroll{overflow-x:auto;max-height:520px}
table{border-collapse:collapse;font-size:14px;width:100%}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #e8e8e8}th{background:#fff;position:sticky;top:0}
summary{cursor:pointer;margin:12px 0}
"""


def summarise(v, calibration, lever, spread):
    done, held = v[v.kind == "complete"], calibration["held_out"]["all"]
    return {
        "voyages": len(v), "ships": v.mmsi.nunique(), "kinds": v.kind.value_counts().to_dict(),
        "complete": len(done), "complete_ships": done.mmsi.nunique(), "cargo": int((done.ship_type != "Ro-pax ship").sum()),
        "distance": done.distance_nm.sum(), "co2": done.co2_t.sum(),
        "other_co2": v[v.kind != "complete"].co2_t.sum(),
        "national": (done.national_share * done.co2_t).sum() / done.co2_t.sum() * 100,
        **{f"{name}_range": ((g.co2_high - g.co2_low) / 2 / g.co2_t).median() * 100
           for name, g in done.groupby(done.ship_type.eq("Ro-pax ship").map({True: "ferry", False: "cargo"}))},
        "floor": (v.no_floor_co2_t.sum() / v.co2_t.sum() - 1) * 100,
        "held_ships": int(held["ships"]), "bridged": v.bridged_nm.sum() / v.distance_nm.sum() * 100, "published": held["published"], "corrected": held["corrected"],
        "within30": held["within_30"] * 100, "inside": held["inside"] * 100,
        "lever": lever, "spread": spread,
    }


def land_outlines(con, box):
    rows = con.execute("""
        SELECT ST_AsGeoJSON((ST_Dump(ST_Simplify(ST_Intersection(geom, b), 0.003))).geom, 3)
        FROM countries, ST_MakeEnvelope(%s, %s, %s, %s, 4326) b WHERE geom && b""", box).fetchall()
    shapes = [json.loads(r[0]) for r in rows]
    return [tuple(zip(*s["coordinates"][0])) for s in shapes if s["type"] == "Polygon"]


def by_type(v, calibration):
    rows = []
    for t, h in calibration["held_out"]["by_type"].items():
        g = v[(v.ship_type == t) & (v.kind == "complete")]
        rows.append([group(t) if t == "Ro-pax ship" else t, f"{len(g):,}", f"{g.co2_t.sum():,.0f}", int(h["ships"]), f"{h['published']:.2f}",
                     {"learned": "per ship", "group": "per group"}[calibration["methods"].get(t, {}).get("method", "group")],
                     f"{h['corrected']:.2f}", f"{h['inside'] * 100:.0f}%"])
    return rows


TYPE_HEADER = ["Ship type", "Complete voyages", "CO2, t", "Ships checked", "Published method ÷ reported", "Correction", "Corrected ÷ reported",
               "Reported fuel inside likely range"]
CSV_COLUMNS = ["voyage_id", "name", "imo", "ship_type", "kind", "start_reason", "end_reason", "started", "ended", "distance_nm", "bridged_nm", "hours",
               "mean_speed", "capacity", "factor", "published_fuel_t", "fuel_t", "fuel_low", "fuel_high", "co2_t", "co2_low", "co2_high",
               "national_share", "weather_effect"]


def build(voyages, tracks, calibration, held_out, con):
    v = add_rates(voyages)
    examples = pick_examples(v)
    levers, spreads = [], []
    for r in examples.itertuples():
        spec = spec_of(r)
        levers.append(leverage(r.voyage_draught_ratio, spec))
        spreads.append(budget(r.published_main_t, r.published_aux_t + r.published_boiler_t, spec,
                              correction(r, calibration), calibration["weather_spread"].get(r.ship_type)))
    lever, spread = pd.DataFrame(levers).mean(), pd.DataFrame(spreads).mean()
    s = summarise(v, calibration, lever, spread)
    done = v[v.kind == "complete"]
    w = what_if_rows(done, tracks)

    sections = []
    for _, r in examples.iterrows():
        p = tracks[r.voyage_id]
        land = land_outlines(con, (p.lon.min() - 4, p.lat.min() - 2, p.lon.max() + 4, p.lat.max() + 2))
        sections.append(voyage_section(r, p, land, calibration, w))

    cargo = done[done.ship_type != "Ro-pax ship"]
    rows = [[escape(str(r.ship)), r.ship_type, f"{r.started:%d %b}", f"{r.distance_nm:,.0f}", f"{r.mean_speed:.1f}",
             f"{r.fuel_t:,.1f} ({r.fuel_low:,.1f}–{r.fuel_high:,.1f})", f"{r.co2_t:,.1f} ({r.co2_low:,.1f}–{r.co2_high:,.1f})",
             f"{r.g_dwt_nm:.1f} ({r.g_dwt_nm_low:.1f}–{r.g_dwt_nm_high:.1f})"]
            for r in cargo.rename(columns={"name": "ship"}).sort_values("co2_t", ascending=False).itertuples()]
    lead = examples[examples.group == "Container ship"].iloc[0] if (examples.group == "Container ship").any() else examples.iloc[0]
    spec = spec_of(lead)
    per_mile = lambda kn: voyage_fuel([kn], [1 / kn], lead.voyage_draught_ratio, spec)["fuel_t"]
    top_speed, slower = lead.design_speed * 0.9, lead.design_speed * 0.9 * 0.8
    saving = (1 - per_mile(slower) / per_mile(top_speed)) * 100

    page = f"""<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Ship Voyage Emissions</title><style>{CSS}</style>
<script>{get_plotlyjs()}</script>
<p class=note>Part 1 of 2: ship voyages. <a href="flights.html">Part 2: flights and contrails</a> (made by <code>sve flights</code>)</p>
<h1>How much CO2 did these ship voyages emit?</h1>
<p class=note>Danish waters, {v.started.min():%-d %B} to {v.ended.max():%-d %B %Y}. {s['complete']:,} complete voyages by {s['complete_ships']} ships: {s['complete'] - s['cargo']:,} by ferries and {s['cargo']} by cargo ships.</p>
<p>Ships broadcast their position and speed by radio. This report turns those public signals into an estimate of the fuel each
ship burned and the CO2 it emitted. Nobody measured the fuel of these voyages, so every result comes with a likely range:
in 90 of 100 simulations the answer fell inside it.</p>

<h2>Slowing down saves a lot of fuel</h2>
<p>Pushing a ship through water takes power that rises with the <b>cube</b> of its speed: twice as fast needs eight times the power.
The trip also takes half as long, so the engine does about four times the work over the same distance.
For {escape(str(lead['name']))}, sailing at {slower:.1f} instead of {top_speed:.1f} knots, 20% slower, cuts fuel per mile by about {saving:.0f}%.</p>
{html(speed_fuel_chart(examples))}
<p class=note>Each line is one real ship from this report, with everything except its speed held constant. Each line starts at the lowest speed
the method covers. Best estimates; the likely range is about ±{s['cargo_range']:.0f}% for cargo ships.</p>

<h2>What if every ship had slowed down?</h2>
<p>The same voyages again, on the same route, only slower. Fuel for the engine falls faster than speed does.
Electricity and heating run for longer, which takes part of the saving back.</p>
{html(what_if_chart(w))}
{what_if_table(w)}
<p class=note>The saving in percent is much more certain than the saving in tonnes, because what we do not know about a ship affects both speeds alike.
The method ignores that some engines and propellers run worse outside their usual range. Voyages that would fall below 7% engine load are left out.</p>

<h2>Comparing big and small ships fairly</h2>
<p>A large ship burns more fuel per mile, but it can also carry far more. Dividing CO2 by distance <i>and</i> by carrying capacity
puts cargo ships of all sizes on one scale. Lower is better.</p>
{html(fair_chart(done))}
<p class=note>This uses what a ship <i>can</i> carry, because AIS does not say what it <i>did</i> carry. A half-empty ship looks better here than it was.
Vertical lines show the likely range. Ferries are missing because they carry people and vehicles, not tonnes.</p>

<h2>Can you trust the numbers?</h2>
<p>Large ships calling at EU ports must report their real fuel use. The published method alone gives {s['published']:.2f} times the reported fuel
for the typical ship. So the result is corrected with what real ships report. For most ship types a model learned from {sum(calibration["learned_from"].values()):,} ships
predicts the correction from the ship's size, age and usual speed. Where that did not beat a simple factor per group of similar ships, the simple factor is used.</p>
<p>To test this fairly, {s['held_ships']} ships were each judged with a correction that was learned <b>without them</b>.
The typical ship then comes out at {s['corrected']:.2f} times its reported fuel, {s['within30']:.0f}% of ships are within 30%,
and the reported figure lies inside the likely range for {s['inside']:.0f}% of ships.</p>
{html(check_chart(held_out))}
<p class=note>Each dot is one ship at its own reported average speed. On the dashed line, estimate and report agree.</p>
{table(by_type(v, calibration), TYPE_HEADER)}

<h2>What makes the numbers uncertain?</h2>
<p>How much a real ship differs from similar ships is measured from the reports. The effect of the weather is calculated from the wind and current of each voyage
with a published formula. That formula was made for the open sea, so it probably overstates the effect in sheltered waters.</p>
{html(bar_chart(spread, "Effect on the CO2 figure when only this is uncertain (half of the 5–95% range)", "±{:.0f}%"))}
<h2>Which input matters most?</h2>
<p>This chart raises one input at a time by 10% and shows how CO2 changes, for each ship at 80% of its design speed.
Design speed matters most because it enters as a cube. A higher design speed means the ship is built for faster sailing, so it needs less power at the same speed.
Sailing faster also raises power by the cube, but the trip gets shorter, which takes part of that back.</p>
{html(bar_chart(lever.abs().rename(lambda k: k + (" (lowers CO2)" if lever[k] < 0 else "")), "Change in CO2 when this input is 10% higher", "{:.0f}%"))}
<p class=note>Both charts: average over the {len(examples)} voyages below.</p>

<h2>{len(examples)} voyages in detail</h2>
<p>The longest complete voyages of each ship type, from one stop, in port or at anchor, to the next.</p>
{''.join(sections)}

<h2>All complete cargo voyages</h2>
<p>{len(v) - s['complete']:,} more voyages are not counted above because one or both ends are missing:
{s['kinds'].get('transit', 0):,} ships crossed Danish waters without stopping, and {s['kinds'].get('partial', 0):,} were cut off by radio coverage or the data window.
Together they add {s['other_co2']:,.0f} t CO2. Every voyage, ferries included, is in <code>voyages.csv</code>.</p>
<details><summary>Show the table</summary>
{table(rows, ["Ship", "Type", "Start", "Miles", "Avg. knots", "Fuel, t (likely range)", "CO2, t (likely range)", "g CO2 per tonne capacity per mile"])}</details>

<h2>Sources</h2>
<p>Positions: Danish Maritime Authority. Ship types and reported fuel: EU MRV register (EMSA). Gross tonnage and build year: Wikidata. Wind and currents: Open-Meteo (CC BY 4.0). Coastlines: Natural Earth.<br>
Method and factors: {F['sources']['IMO4']}<br>Ship dimensions: {F['sources']['DTU2']} {F['sources']['DTU1']}</p></html>"""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.html").write_text(page)
    v[CSV_COLUMNS].round(3).to_csv(OUT / "voyages.csv", index=False)
    save_example(examples, tracks)
    write_results(v, s, calibration, w)
    log.info("report written to %s", OUT / "report.html")


def save_example(examples, tracks):
    """One tanker voyage for the notebook."""
    tanker = examples[examples.ship_type == "Oil tanker"]
    if tanker.empty:
        return
    r, folder = tanker.iloc[0], ROOT / "notebooks"
    folder.mkdir(exist_ok=True)
    tracks[r.voyage_id][["ts", "lat", "lon", "sog"]].round({"lat": 5, "lon": 5, "sog": 1}).to_csv(folder / "one_voyage.csv", index=False)
    number = lambda x: None if pd.isna(x) else float(x)
    (folder / "one_voyage.json").write_text(json.dumps(
        {"name": r["name"], "ship_type": r.ship_type, "length": number(r.length), "beam": number(r.beam), "draught": number(r.draught),
         "built": number(r.built), "factor": number(r.factor), "co2_t": number(r.co2_t), "low": number(r.co2_low), "high": number(r.co2_high),
         "reported_kg_per_nm": number(r.reported_kg_per_nm)}, indent=1))


def write_results(v, s, calibration, w):
    ten = w[w.pace == 0.9]
    top = s["spread"].idxmax()
    lines = [
        f"Traffic in Danish waters, {v.started.min():%-d} to {v.ended.max():%-d %B %Y}.", "",
        f"- **{s['complete']:,} complete voyages** ({s['complete'] - s['cargo']:,} by ferries, {s['cargo']} by cargo ships) by {s['complete_ships']} ships: {s['distance']:,.0f} nautical miles, {s['co2']:,.0f} t CO2.",
        f"- {s['kinds'].get('transit', 0):,} transits and {s['kinds'].get('partial', 0):,} partial voyages are reported separately ({s['other_co2']:,.0f} t CO2).",
        f"- **Check on {s['held_ships']} ships that had no part in their own correction:** typical estimate {s['corrected']:.2f} times the reported fuel "
        f"(published method alone: {s['published']:.2f}). {s['within30']:.0f}% of ships are within 30%, and the reported fuel lies inside the likely range for {s['inside']:.0f}%.",
        f"- {s['bridged']:.1f}% of all distance was sailed out of radio range and filled in with a straight line.",
        f"- Typical likely range of one voyage: about ±{s['cargo_range']:.0f}% for cargo ships and ±{s['ferry_range']:.0f}% for ferries. Largest source: {top[0].lower() + top[1:]} (±{s['spread'].max():.0f}% on its own).",
        f"- A 10% higher sailing speed over the same distance changes CO2 by {s['lever']['Sailing speed, same distance']:+.0f}%; "
        f"a 10% higher design speed by {s['lever']['Design speed']:+.0f}%; 10% more engine power by {s['lever']['Installed engine power']:+.0f}%.",
        f"- What if every complete voyage had been 10% slower? {ten.saved.sum() / ten.co2_t.sum() * 100:.0f}% less CO2, and a typical delay of {duration(ten.extra_hours.median())}.",
        f"- {s['national']:.0f}% of the CO2 of complete voyages was emitted within 12 nautical miles of a coast.",
        f"- The study's rule of no main-engine fuel below 7% load leaves out {s['floor']:.1f}% of all CO2.", "",
        "| " + " | ".join(TYPE_HEADER) + " |", "|" + " --- |" * len(TYPE_HEADER),
        *["| " + " | ".join(map(str, r)) + " |" for r in by_type(v, calibration)],
    ]
    for name in ["README.md", "INTERVIEW_NOTES.md"]:
        path = ROOT / name
        if not path.exists():  # the interview notes are private and not in the repo
            continue
        block = "<!-- results: written by the pipeline -->\n" + "\n".join(lines) + "\n<!-- end results -->"
        path.write_text(re.sub(r"<!-- results.*?<!-- end results -->", lambda _: block, path.read_text(), flags=re.S))
