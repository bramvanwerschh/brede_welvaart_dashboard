# ------------------------------------------------------------
# dashboard_ecorys.py
#   Radar (NL=100) + losse trendlijnen per indicator
#   Render.com-ready (PORT + relatieve paden)
# ------------------------------------------------------------
import os
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output

# ───────── 0. PADEN & BASIS ─────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
CSV_PAD  = BASE_DIR / "rmbw2024_data_python.csv"    # <== relatieve CSV
MAX_JAAR = 2023

COLORS       = ["#CAD4DA", "#3FA8DF", "#006EB8"]    # grijs, licht- & donkerblauw
FONT_FAMILY  = "Segoe UI, Arial, sans-serif"
REG          = {"NL": "NL01", "MA": "GM0935", "GR": "GM0014"}
REG_LABELS   = {REG["NL"]: "Nederland", REG["MA"]: "Maastricht", REG["GR"]: "Groningen"}

def hex_rgba(hexclr, a=0.35):
    hexclr = hexclr.lstrip("#")
    r,g,b = (int(hexclr[i:i+2],16) for i in (0,2,4))
    return f"rgba({r},{g},{b},{a})"

# ───────── 1. INDICATOR → THEMA (volledige mapping) ─────────
IND_THEME = {
    "Mediaan vermogen van huishoudens":                 "Materiële welvaart",
    "Overgewicht":                                      "Gezondheid",
    "Levensverwachting bevolking":                      "Gezondheid",
    "Tevredenheid met het leven":                       "Subjectief welzijn",
    "Mediaan besteedbaar inkomen":                      "Materiële welvaart",
    "Contact met familie":                              "Samenleving",
    "Vrijwilligerswerk":                                "Samenleving",
    "Vertrouwen in instituties":                        "Samenleving",
    "Natuur- en bosgebieden":                           "Milieu",
    "Emissies van fijnstof naar lucht":                 "Milieu",
    "Vaak onveilig voelen in de buurt":                 "Veiligheid",
    "Ervaren gezondheid":                               "Gezondheid",
    "Tevredenheid met woning":                          "Wonen",
    "Tevredenheid met vrije tijd":                      "Subjectief welzijn",
    "Vertrouwen in anderen":                            "Samenleving",
    "Tevredenheid met woonomgeving":                    "Wonen",
    "Geregistreerde misdrijven":                        "Veiligheid",
    "Bruto binnenlands product":                        "Materiële welvaart",
    "Nettoarbeidsparticipatie":                         "Arbeid en vrije tijd",
    "Werkloosheid":                                     "Arbeid en vrije tijd",
    "Gemiddelde schuld per huishouden":                 "Materiële welvaart",
    "Personen met één of meer langdurige ziekten of aandoeningen": "Gezondheid",
    "Afstand tot ov":                                   "Arbeid en vrije tijd",
    "Afstand tot openbaar groen":                       "Milieu",
    "Natuurgebied per inwoner":                         "Milieu",
    "Afstand tot sportterrein":                         "Wonen",
    "Afstand tot basisschool":                          "Wonen",
    "Afstand tot café e.d.":                            "Wonen",
    "Aantal ondervonden delicten":                      "Veiligheid",
    "Stikstofuitscheiding landbouw":                    "Natuurlijk kapitaal",
    "Fosfaatuitscheiding landbouw":                     "Natuurlijk kapitaal",
    "Bebouwd terrein":                                  "Natuurlijk kapitaal",
    "Particuliere zonne-energie":                       "Natuurlijk kapitaal",
    "Sociale cohesie":                                  "Sociaal kapitaal",
}

# ───────── 2. RICHTING (+1 hoger beter, −1 lager beter) ─────
NEG = ["werkloos","onveilig","fijnstof","overgewicht","schuld",
       "ziekten","afstand","stikstof","fosfaat","bebouwd",
       "misdrijven","delicten"]
richting = lambda t: -1 if any(w in str(t).lower() for w in NEG) else +1

# ───────── 3. DATA inlezen ─────────────────────────────────
df = (pd.read_csv(CSV_PAD, decimal=".")
        .rename(columns={"Indicator":"indicator"}))
df = df[df["statcode"].isin(REG.values()) & (df["jaar"]<=MAX_JAAR)]
df["waarde"]   = pd.to_numeric(df["waarde"], errors="coerce")
df["Thema"]    = df["Uitleg"].map(IND_THEME)
df["richting"] = df["Uitleg"].apply(richting)

latest = (df[df["waarde"].notna()]
            .sort_values("jaar",ascending=False)
            .groupby(["indicator","statcode"],as_index=False)
            .first())

nl_ref = latest[latest["statcode"]==REG["NL"]].set_index("indicator")
latest["index"] = latest.apply(
    lambda r: np.nan if r["indicator"] not in nl_ref.index
              else (r["waarde"]/nl_ref.at[r["indicator"],"waarde"]*100
                    if r["richting"]==1
                    else nl_ref.at[r["indicator"],"waarde"]/r["waarde"]*100),
    axis=1)

# ───────── 4. THEMA-RADAR ------------------------------------------------------
rad = (latest.assign(Thema=lambda x:x["Thema"])
       .groupby(["Thema","statcode"])["index"]
       .mean()
       .unstack("statcode")
       .reindex(columns=list(REG.values())))
themes = rad.index.tolist()
cmap   = {REG["NL"]:COLORS[0], REG["MA"]:COLORS[1], REG["GR"]:COLORS[2]}

def radar_trace(code,label):
    vals = rad[code]
    if vals.isna().all(): return None
    return go.Scatterpolar(
        r=vals.fillna(0), theta=themes, name=label,
        line=dict(color=cmap[code],width=2),
        fill="toself", fillcolor=hex_rgba(cmap[code]))

fig_radar = go.Figure([t for t in (
    radar_trace(REG["NL"],"Nederland"),
    radar_trace(REG["MA"],"Maastricht"),
    radar_trace(REG["GR"],"Groningen")) if t])

rad_max=np.nanmax(rad.values) if np.isfinite(rad.values).any() else 120
fig_radar.update_layout(
    title=dict(text="Thema-overzicht (NL = 100)", font=dict(size=20,family=FONT_FAMILY)),
    polar=dict(radialaxis=dict(range=[0,rad_max*1.1],gridcolor="#E5E5E5"),
               angularaxis=dict(gridcolor="#E5E5E5")),
    legend=dict(orientation="h",yanchor="top",y=-0.15),
    margin=dict(l=40,r=40,t=80,b=50),
    template="plotly_white",
    font=dict(family=FONT_FAMILY,size=12),
    clickmode="event+select")

# ───────── 5. HELPER: lijnfiguur per indicator -------------------------------
def fig_indicator(indicator:str, uitleg:str):
    fig = go.Figure()
    for code in REG.values():
        serie = (df[(df["indicator"]==indicator)&(df["statcode"]==code)]
                   .sort_values("jaar"))
        if serie["waarde"].notna().any():
            fig.add_trace(go.Scatter(
                x=serie["jaar"], y=serie["waarde"],
                mode="lines+markers",
                name=REG_LABELS[code],
                line=dict(color=cmap[code],width=3),
                marker=dict(size=6)))
    if not fig.data:
        fig.add_annotation(text="Geen data",x=.5,y=.5,xref="paper",yref="paper",showarrow=False)
    fig.update_layout(
        title=dict(text=uitleg, font=dict(size=16)),
        yaxis=dict(title="Waarde", gridcolor="#F0F0F0"),
        xaxis=dict(title="Jaar", dtick=2, gridcolor="#F0F0F0"),
        margin=dict(l=40,r=40,t=40,b=50),
        template="plotly_white",
        font=dict(family=FONT_FAMILY,size=11),
        height=250)
    return fig

def make_graph_list(thema:str):
    sel = df[(df["Thema"]==thema)]
    graphs=[]
    for ind,uitleg in sel[["indicator","Uitleg"]].drop_duplicates().itertuples(index=False):
        graphs.append(dcc.Graph(figure=fig_indicator(ind,uitleg)))
    if not graphs:
        graphs.append(html.P("Geen data in dit thema."))
    return graphs

# ───────── 6. DASH-LAYOUT ------------------------------------------------------
app = Dash(__name__)
app.title="Brede welvaart – Ecorys"
app.layout = html.Div([
    html.Div("Brede welvaart dashboard",className="ec-header"),
    html.Div([
        dcc.Graph(id="radar",figure=fig_radar),
        html.Div("Klik op een thema in de radar om alle indicatoren te zien.",
                 id="helper", className="helper"),
        html.Div(id="trend-container")
    ],className="ec-container")
],className="ec-body")

# ───────── 7. CALLBACK ---------------------------------------------------------
@app.callback(
    Output("trend-container","children"),
    Output("helper","children"),
    Input("radar","clickData"),
    prevent_initial_call=True
)
def update_trends(click):
    if not click:
        return [], "Klik op een thema in de radar om alle indicatoren te zien."
    th = click["points"][0]["theta"]
    return make_graph_list(th), ""

# ───────── 8. INLINE CSS -------------------------------------------------------
app.index_string=f"""
<!DOCTYPE html><html><head>{{%metas%}}<title>{{%title%}}</title>{{%favicon%}}{{%css%}}
<style>
 body.ec-body{{font-family:{FONT_FAMILY};margin:0;background:#FFF}}
 .ec-header{{background:{COLORS[2]};color:#FFF;padding:12px 20px;font-size:22px;font-weight:600}}
 .ec-container{{max-width:1100px;margin:0 auto;padding:20px}}
 .helper{{margin-top:0;color:#555;font-style:italic}}
</style></head><body class="ec-body">{{%app_entry%}}
<footer>{{%config%}}{{%scripts%}}{{%renderer%}}</footer></body></html>"""

# ───────── 9. START (Works local + Render) -------------------------------------
if __name__=="__main__":
    PORT = int(os.getenv("PORT", 8050))          # Render geeft eigen poort
    app.run(host="0.0.0.0", port=PORT, debug=False)
