"""Build report/flights.html and flights.csv, and refresh the results in README.md and INTERVIEW_NOTES.md."""
import logging
import re
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from openap import nav
from plotly.offline import get_plotlyjs

from sve.flights.config import OUT, ROOT, factors
from sve.flights.contrails import co2_equivalent, moist_enough

log = logging.getLogger(__name__)
F = factors()
YEARS = (20, 100, 500)
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e8e8e8"
PLACES = {"LFPG": "Paris Charles de Gaulle", "LFPO": "Paris Orly"}


def place(icao):
    """Readable airport name for an ICAO code."""
    if icao in PLACES:
        return PLACES[icao]
    a = nav.airport(icao) if icao else None
    return str(a["location"]).split("/")[0].strip() if a else "unknown"


def style(fig, height, x, y, **extra):
    fig.update_layout(height=height, margin=dict(l=60, r=20, t=20, b=50), paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family="system-ui, sans-serif", size=13, color=INK), hoverlabel=dict(bgcolor="white"),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), **extra)
    fig.update_xaxes(title=x, gridcolor=GRID, zeroline=False)
    return fig.update_yaxes(title=y, gridcolor=GRID, zeroline=False)


def html(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displayModeBar": False, "responsive": True})


def tonnes(ef, years):
    return co2_equivalent(ef, years) / 1000


def horizon_chart(co2, co2_range, ef, ef_range):
    names = [f"over {y} years" for y in YEARS]
    contrail, low, high = ([tonnes(e, y) for y in YEARS] for e in (ef, *ef_range))
    fig = go.Figure()
    fig.add_bar(x=names, y=[co2] * 3, name="CO2 from fuel", marker=dict(color=BLUE, cornerradius=4), text=[f"{co2:,.0f}"] * 3, textposition="inside", insidetextanchor="start",
                error_y=dict(type="data", symmetric=False, array=[co2_range[1] - co2] * 3, arrayminus=[co2 - co2_range[0]] * 3, thickness=1.5, width=5, color=INK),
                hovertemplate="CO2: %{y:,.0f} t<extra></extra>")
    fig.add_bar(x=names, y=contrail, name="Contrails, as tonnes of CO2", marker=dict(color=ORANGE, cornerradius=4),
                text=[f"{c:,.0f}" for c in contrail], textposition="inside", insidetextanchor="start",
                error_y=dict(type="data", symmetric=False, array=np.subtract(high, contrail), arrayminus=np.subtract(contrail, low), thickness=1.5, width=5, color=INK),
                hovertemplate="Contrails: %{y:,.0f} t CO2 equivalent<extra></extra>")
    return style(fig, 420, "Warming added up", "Tonnes of CO2 (or equivalent)", bargap=0.35, bargroupgap=0.08)


def share_chart(t):
    warm = t.ef.clip(lower=0).sort_values(ascending=False)
    share = warm.cumsum() / warm.sum() * 100
    fig = go.Figure(go.Scatter(x=np.arange(1, len(t) + 1), y=share, mode="lines", line=dict(color=ORANGE, width=2.5),
                               hovertemplate="The top %{x} flights cause %{y:.0f}%<extra></extra>"))
    n = int((share < 80).sum()) + 1
    fig.add_scatter(x=[n], y=[share.iloc[n - 1]], mode="markers+text", marker=dict(size=10, color=INK), text=[f"  {n} flights: {share.iloc[n - 1]:.0f}%"],
                    textposition="middle right", hoverinfo="skip")
    return style(fig, 340, "Flights, strongest contrail warming first", "Share of all contrail warming (%)", showlegend=False), n


def height_chart(w):
    g = w.groupby("feet").agg(ef=("ef", "sum"), before=("ef_before", "sum"), co2=("co2_change_t", "sum"))
    x = [f"{f:+,} ft" for f in g.index]
    contrail = [tonnes(a - b, 100) for a, b in zip(g.ef, g.before)]
    fig = go.Figure()
    fig.add_bar(x=x, y=g.co2, name="Change in CO2 from fuel", marker=dict(color=BLUE, cornerradius=4), text=[f"{v:+,.0f}" for v in g.co2], textposition="outside")
    fig.add_bar(x=x, y=contrail, name="Change in contrail warming (100 years)", marker=dict(color=ORANGE, cornerradius=4),
                text=[f"{v:+,.0f}" for v in contrail], textposition="outside")
    fig = style(fig, 380, "Cruise height of the flights that left lasting contrails", "Tonnes of CO2 (or equivalent)", bargap=0.35, bargroupgap=0.08)
    fig.add_hline(y=0, line=dict(color=INK, width=1))
    return fig.update_traces(cliponaxis=False, hovertemplate="%{x}: %{y:+,.1f} t<extra></extra>")


def paris_map(good, points):
    fig = go.Figure()
    for i, f in enumerate(good):
        fig.add_scattergeo(lon=f["track"].lon, lat=f["track"].lat, mode="lines", line=dict(color="#b9c6d6", width=1), hoverinfo="skip",
                           name="Flights", legendgroup="f", showlegend=i == 0)
    first = True
    for name, p in points[points.ef != 0].groupby("flight_id"):
        fig.add_scattergeo(lon=p.longitude, lat=p.latitude, mode="markers", marker=dict(size=4, color=ORANGE), name="Lasting contrail",
                           legendgroup="c", showlegend=first, hoverinfo="skip")
        first = False
    fig.update_geos(resolution=50, showcountries=True, countrycolor="#cccccc", landcolor="#f4f4f4", showocean=False, coastlinecolor="#bdbdbd",
                    lonaxis_range=[-12, 28], lataxis_range=[35, 61], projection_type="mercator")
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=30, b=0), legend=dict(orientation="h", y=1.02, yanchor="bottom"), font=dict(family="system-ui, sans-serif"))
    return fig


def profile_chart(f, points, met):
    t, p = f["track"], points[(points.flight_id == f["flight_id"]) & (points.ef != 0)]
    moist = np.asarray(moist_enough(f["flight"], met)) > 0
    fig = go.Figure(go.Scatter(x=t.time, y=t.alt_ft, mode="lines", line=dict(color=BLUE, width=2.5), name="Height of the flight",
                               hovertemplate="%{x|%H:%M}: %{y:,.0f} ft<extra></extra>"))
    fig.add_scatter(x=t.time[moist[:len(t)]], y=t.alt_ft[moist[:len(t)]], mode="markers", marker=dict(size=7, color="#9ec5f3"), name="Air moist enough for lasting contrails", hoverinfo="skip")
    fig.add_scatter(x=p.time, y=p.altitude / 0.3048, mode="markers", marker=dict(size=7, color=ORANGE), name="Contrail that lasted",
                    hovertemplate="%{x|%H:%M}<extra>lasting contrail</extra>")
    return style(fig, 320, "Time (UTC)", "Height (feet)").update_yaxes(rangemode="tozero")


def table(rows, header):
    line = lambda tag, r: "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in r) + "</tr>"
    return "<div class=scroll><table>" + line("th", header) + "".join(line("td", r) for r in rows) + "</table></div>"


def span(low, high, digits=0):
    return f"{low:,.{digits}f} to {high:,.{digits}f}"


def flight_section(r, f, points, met):
    kg = F["co2_per_kg_fuel"]["value"]
    c = [tonnes(x, 100) for x in (r.ef, r.ef_low, r.ef_high)]
    if r.contrail_km > 0:
        effect = "cooled the climate a little, because they reflected more sunlight than they trapped heat" if r.ef < 0 else "warmed the climate"
        text = (f"It left contrails that lasted on about {r.contrail_km:,.0f} km of its way. On balance they {effect}. Over 100 years that equals "
                f"<b>{c[0]:,.1f} t of CO2</b> (likely {span(c[1], c[2], 1)}).")
    else:
        text = "It left no lasting contrail in the best estimate: the air on its way was too dry or not cold enough."
    return f"""<section class=item><h3>{escape(r.callsign)} <small>{r.type}, {place(r['from'])} to {place(r.to)}, {r.distance_km:,.0f} km</small></h3>
<p class=hero><b>{r.co2_t:,.1f} t CO2</b> <span>likely between {r.co2_low:,.1f} and {r.co2_high:,.1f} t</span></p>
<p>{text}</p>{html(profile_chart(f, points, met))}
<h4>How the CO2 number is made</h4>
<ol><li>Two aircraft models follow the flight minute by minute, with the wind of the day and {r.load_factor * 100:.0f}% of the seats filled.
OpenAP gives <code>{r.openap_kg:,.0f} kg</code> of fuel, Poll-Schumann <code>{r.ps_kg:,.0f} kg</code>. The estimate is the middle: <code>{r.fuel_kg:,.0f} kg</code>.</li>
<li>Burning one kilogram of jet fuel gives {kg} kg of CO2: <code>{r.fuel_kg:,.0f} kg × {kg} = {r.co2_t * 1000:,.0f} kg CO2</code>.</li></ol></section>"""


CSS = """:root{color-scheme:light}body{font:16px/1.55 system-ui,sans-serif;color:#191919;background:#fff;max-width:1060px;margin:0 auto;padding:24px 16px}
h1{line-height:1.2;margin-bottom:4px}h2{margin-top:56px}h3{margin:0;font-size:22px}h3 small{color:#666;font-weight:400;font-size:15px}h4{margin:16px 0 0}
.item{border-top:1px solid #ddd;padding:28px 0}.hero{margin:8px 0}.hero b{font-size:32px}.hero span,.note{color:#666}
code{background:#f4f4f4;padding:1px 5px;border-radius:4px;overflow-wrap:anywhere}li{margin:8px 0}.scroll{overflow-x:auto;max-height:520px}
table{border-collapse:collapse;font-size:14px;width:100%}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #e8e8e8}th{background:#fff;position:sticky;top:0}summary{cursor:pointer;margin:12px 0}"""


def build(day, t, good, points, totals, draws, w, skipped, met):
    by_id = {f["flight_id"]: f for f in good}
    co2, ef = t.co2_t.sum(), t.ef.sum()
    lasting, cooling = int((t.contrail_km > 0).sum()), int((t.ef < 0).sum())
    chart, n80 = share_chart(t)
    ratio = t.openap_kg / t.ps_kg
    best = w.assign(total=[c + tonnes(e - b, 100) for c, e, b in zip(w.co2_change_t, w.ef, w.ef_before)])
    chosen = best.sort_values("total").groupby("flight_id").first()
    chosen = chosen[chosen.total < 0]
    top = t.sort_values("ef", ascending=False)
    examples = [top.iloc[0]]
    if cooling:
        examples.append(top.iloc[-1])
    plain = t[(t.contrail_km == 0) & (t.ef_high <= 0)]
    if len(plain):
        examples.append(plain.iloc[(plain.co2_t - t.co2_t.median()).abs().argmin()])
    height = w.groupby("feet").agg(ef=("ef", "sum"), before=("ef_before", "sum"), co2=("co2_change_t", "sum"), flights=("ef", "size"))
    facts = {"flights": len(t), "co2": co2, "co2_range": totals["co2"], "lasting": lasting, "cooling": cooling, "n80": n80,
             "eq": {y: (tonnes(ef, y), *(tonnes(e, y) for e in totals["ef"])) for y in YEARS}, "height": height,
             "chosen": (len(chosen), chosen.total.sum(), chosen.co2_change_t.sum()), "ratio": ratio, "skipped": skipped, "km": t.distance_km.sum()}

    rows = [[escape(r["callsign"]), r["type"], place(r["from"]), place(r["to"]), f"{r['start']:%H:%M}",
             f"{r['co2_t']:,.1f} ({r['co2_low']:,.1f}–{r['co2_high']:,.1f})", f"{r['contrail_km']:,.0f}",
             f"{tonnes(r['ef'], 100):,.1f} ({tonnes(r['ef_low'], 100):,.1f}–{tonnes(r['ef_high'], 100):,.1f})"] for _, r in top.iterrows()]
    check_rows = [[k, len(g), f"{(g.openap_kg / g.ps_kg).median():.2f}"] for k, g in t.groupby("type")]
    page = f"""<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Voyage Emissions: flights</title><style>{CSS}</style>
<script>{get_plotlyjs()}</script>
<p class=note>Part 2 of 2: flights. <a href="report.html">Part 1: ship voyages</a> (made by <code>sve run</code>)</p>
<h1>What did these flights do to the climate?</h1>
<p class=note>{len(t)} flights from Paris on {pd.Timestamp(day):%-d %B %Y}, about {t.distance_km.sum():,.0f} km in total.</p>
<p>A flight warms the climate in more than one way. Burning fuel gives <b>CO2</b>, which stays in the air for centuries. In cold, moist air the exhaust also
leaves <b>contrails</b>, thin ice clouds that can last for hours and trap heat. This report estimates both from public flight tracks and weather data.
Nobody measured the fuel or the warming directly, so each result comes with a likely range.</p>

<h2>CO2 and contrails side by side</h2>
<p>These flights emitted about <b>{co2:,.0f} t of CO2</b> (likely {span(*totals['co2'])}). To compare contrails with CO2 you must choose how many years to look ahead.
Contrails are gone within hours, while CO2 keeps warming. So contrails look large over 20 years and small over 500.</p>
{html(horizon_chart(co2, totals['co2'], ef, totals['ef']))}
<p class=note>Neither view is wrong. They answer different questions: how fast is it warming now, and how much will it warm in the long run?
Thin black lines show the likely range. For contrails the true uncertainty is larger, see the last section.</p>

<h2>A few flights cause most of the contrail warming</h2>
<p>{lasting} of {len(t)} flights left contrails that lasted. Just <b>{n80} flights cause 80%</b> of all contrail warming.
On {cooling} flights the contrails cooled slightly, because by day they also reflect sunlight. Every flight causes CO2, but not every flight causes contrail warming.</p>
{html(chart)}
<h2>Where it happened</h2>
<p>Lasting contrails form only where the air is cold enough and full of moisture. These regions are patches that move with the weather.</p>
{html(paris_map(good, points))}

<h2>What if they had flown higher or lower?</h2>
<p>We moved the high part of the flights that left warming contrails, up or down, and calculated everything again.</p>
{html(height_chart(w))}
<p><b>There is no height that always works.</b> On another day the best direction can be the opposite. What helps is choosing for each flight.
If {len(chosen)} flights had each taken the best of these heights, warming over 100 years would have been {abs(chosen.total.sum()):,.0f} t of CO2 equivalent lower,
for {chosen.co2_change_t.sum():+,.1f} t of CO2 from fuel.</p>
<p class=note>Best estimates only: these changes have no likely range, and the moisture of the air makes them uncertain. The test also assumes a perfect weather forecast, free airspace and the same speed over ground. Real avoidance would achieve less. Flights that cannot reach a height are left out.</p>

<h2>Can you trust the fuel numbers?</h2>
<p>Airlines do not publish the fuel of single flights. As a check, two independent aircraft models calculate every flight. OpenAP gives {ratio.median():.2f} times the fuel of
Poll-Schumann for the typical flight, and nine in ten flights lie between {ratio.quantile(.05):.2f} and {ratio.quantile(.95):.2f}. The estimate is the middle of both.
The likely range treats their disagreement (up to ±{totals['model_error'] * 100:.0f}%) as an error that all flights share. If both are wrong in the same direction, this check cannot show it.</p>
{table(check_rows, ["Aircraft", "Flights", "OpenAP ÷ Poll-Schumann (median)"])}

<h2>{len(examples)} flights in detail</h2>
{''.join(flight_section(r, by_id[r.flight_id], points, met) for r in examples)}

<h2>What we do not know</h2>
<ul><li><b>Moisture at cruise height</b> is hard to measure, and the weather data often gets it wrong. We ran the contrail model {F['iterations']} times with different moisture corrections and model settings. The likely range covers that.</li>
<li><b>From contrail to climate:</b> how strongly a contrail's heat warms the ground is itself uncertain. One published value ({F['contrail_efficacy']['value']}) is used, and that uncertainty is <b>not</b> in the ranges.</li>
<li><b>Aircraft weight</b> is unknown. We vary the share of filled seats from {F['load_factor_range']['value'][0] * 100:.0f}% to {F['load_factor_range']['value'][1] * 100:.0f}%. Cargo is not included.</li>
<li><b>One day, one city.</b> Contrails depend on the weather of the day, so these numbers do not describe a typical day. Long-haul flights are missing, because the weather data covers Europe only.</li>
<li>Contrails are followed for up to {F['contrail_max_hours']['value']} hours. Nitrogen oxides and other effects are not included.</li></ul>

<h2>All flights</h2><details><summary>Show the table</summary>
{table(rows, ["Flight", "Aircraft", "From", "To", "Start (UTC)", "CO2, t (likely range)", "Lasting contrail, km", "Contrails over 100 years, t CO2 equivalent (likely range)"])}</details>
<h2>Sources</h2><p>Flight tracks: adsb.lol (ODbL 1.0). Weather: ERA5, modified Copernicus Climate Change Service information. Fuel: OpenAP and Poll-Schumann. Contrails: CoCiP in pycontrails.
Constants and references: <code>factors_flights.yaml</code>.</p></html>"""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "flights.html").write_text(page)
    t.round(3).to_csv(OUT / "flights.csv", index=False)
    write_results(day, facts)
    log.info("report written to %s", OUT / "flights.html")
    return facts


def write_results(day, s):
    r = s["ratio"]
    eq = lambda y: f"{s['eq'][y][0]:,.0f} t over {y} years (likely {span(*s['eq'][y][1:])})"
    lines = [f"{s['flights']} flights from Paris on {pd.Timestamp(day):%-d %B %Y}, {s['km']:,.0f} km.", "",
             f"- **CO2 from fuel: {s['co2']:,.0f} t** (likely {span(*s['co2_range'])}).",
             f"- **Contrail warming, as CO2:** {'; '.join(eq(y) for y in YEARS)}.",
             f"- {s['lasting']} flights left lasting contrails. {s['n80']} flights cause 80% of the contrail warming. On {s['cooling']} flights contrails cooled slightly.",
             "- Moving the cruise of the flights with warming contrails: " + "; ".join(
                 f"{f:+,} ft changes contrail warming by {(g.ef / g.before - 1) * 100:+.0f}% and CO2 by {g.co2:+,.1f} t" for f, g in s["height"].iterrows()) + ".",
             f"- Two independent fuel models: OpenAP / Poll-Schumann is {r.median():.2f} at the median, {r.quantile(.05):.2f} to {r.quantile(.95):.2f} for nine in ten flights.",
             f"- Left out because a fuel model does not cover the aircraft: {', '.join(f'{k} ({n})' for k, n in s['skipped'].items()) or 'none'}."]
    for name in ("README.md", "INTERVIEW_NOTES.md"):
        path = ROOT / name
        if path.exists():
            block = "<!-- flight results: written by the pipeline -->\n" + "\n".join(lines) + "\n<!-- end flight results -->"
            path.write_text(re.sub(r"<!-- flight results.*?<!-- end flight results -->", lambda _: block, path.read_text(), flags=re.S))
