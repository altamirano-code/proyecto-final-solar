"""Gráficas Plotly con el estilo oscuro del dashboard (tarjetas sobre fondo azul noche)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from analisis import UMBRAL_LIMPIEZA, economia

# ---- Paleta (inspirada en el diseño de referencia) ----
FONDO = "#1c1e2b"
TARJETA = "#262a3b"
REJILLA = "#353a50"
TEXTO = "#c9cde0"
TENUE = "#8a90a8"
CIAN, AZUL, INDIGO, MORADO = "#22d3ee", "#3b82f6", "#6366f1", "#a855f7"
VERDE, ROSA, AMBAR = "#34d399", "#f472b6", "#fbbf24"

COLOR_TIPO = {"Estándar": INDIGO, "Recubrimiento": CIAN}
COLOR_ZONA = {"Urbana": AZUL, "Carretera": AMBAR, "Rural": VERDE}
COLOR_SEG = [CIAN, MORADO, AMBAR, ROSA, VERDE, AZUL, INDIGO, "#94a3b8"]
COLOR_ANOMALIA = {"Inversor apagado o en falla": ROSA, "Lectura imposible (> 100 %)": AMBAR,
                  "Rendimiento real muy bajo": MORADO, "Rendimiento real muy alto": VERDE}


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def estilo(fig: go.Figure, alto: int = 300, leyenda: bool = True) -> go.Figure:
    fig.update_layout(
        height=alto, margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXTO, family="Inter, Segoe UI, sans-serif", size=12),
        showlegend=leyenda,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=11)),
        hoverlabel=dict(bgcolor=FONDO, bordercolor=REJILLA, font=dict(color="#ffffff")),
    )
    fig.update_xaxes(gridcolor=REJILLA, zerolinecolor=REJILLA, linecolor=REJILLA,
                     tickfont=dict(color=TENUE))
    fig.update_yaxes(gridcolor=REJILLA, zerolinecolor=REJILLA, linecolor=REJILLA,
                     tickfont=dict(color=TENUE))
    return fig


# =============================================================================
# U2 · Descriptiva y anomalías
# =============================================================================
def fig_lecturas(seguras: pd.DataFrame, alto=330):
    """Las 200 lecturas generadas (los NULL se dibujan abajo, como en la práctica 3.2)."""
    d = seguras.reset_index(drop=True).copy()
    d["n"] = np.arange(1, len(d) + 1)
    ef = d["eficiencia_pct"]
    alto_err, bajo_err = ef > 100, ef <= 5
    ok = d[ef.notna() & ~alto_err & ~bajo_err]
    grupos = [
        (ok, f"Normales ({len(ok)})", dict(size=7, color=CIAN)),
        (d[alto_err], f"Imposibles > 100 % ({int(alto_err.sum())})", dict(size=10, color=ROSA)),
        (d[bajo_err], f"Inversor apagado ≈ 0 % ({int(bajo_err.sum())})",
         dict(size=10, color=MORADO)),
    ]
    fig = go.Figure()
    for g, nombre, marcador in grupos:
        fig.add_trace(go.Scatter(x=g["n"], y=g["eficiencia_pct"], mode="markers", name=nombre,
                                 marker=marcador,
                                 hovertemplate="Lectura %{x}: %{y:.2f} %<extra></extra>"))
    nulos = d[ef.isna()]
    fig.add_trace(go.Scatter(x=nulos["n"], y=[-8] * len(nulos), mode="markers",
                             name=f"NULL, sin dato ({len(nulos)})",
                             marker=dict(size=11, color=AMBAR, symbol="x"),
                             hovertemplate="Lectura %{x}: NULL (sin dato)<extra></extra>"))
    fig.add_hline(y=100, line=dict(color=TENUE, dash="dash", width=1),
                  annotation_text="100 % (máximo posible)", annotation_font_color=TENUE)
    fig.update_xaxes(title="Lectura (instalación)")
    fig.update_yaxes(title="Eficiencia (%)")
    return estilo(fig, alto)


def fig_histograma(seguras: pd.DataFrame, lim_inf: float, lim_sup: float, alto=300):
    y = seguras["eficiencia_pct"].dropna()
    fig = go.Figure(go.Histogram(x=y, nbinsx=35, marker=dict(color=INDIGO, line=dict(width=0)),
                                 opacity=0.9, name="Instalaciones",
                                 hovertemplate="%{x} %%<br>%{y} instalaciones<extra></extra>"))
    for v, txt in ((lim_inf, "Límite inf."), (lim_sup, "Límite sup.")):
        fig.add_vline(x=v, line=dict(color=ROSA, dash="dash", width=2),
                      annotation_text=f"{txt} {v:.1f}", annotation_font_color=ROSA)
    fig.update_xaxes(title="Eficiencia registrada (% de la energía nominal)")
    fig.update_yaxes(title="Instalaciones")
    fig.update_layout(bargap=0.08)
    return estilo(fig, alto, leyenda=False)


def fig_tukey(seguras: pd.DataFrame, anomalias: pd.DataFrame, lim_inf, lim_sup, alto=320):
    d = seguras.dropna(subset=["eficiencia_pct"]).reset_index(drop=True)
    d["n"] = np.arange(1, len(d) + 1)
    normales = d[~d["id_anonimo"].isin(anomalias["id_anonimo"])]
    fig = go.Figure(go.Scatter(x=normales["n"], y=normales["eficiencia_pct"], mode="markers",
                               name="Normal", marker=dict(size=7, color=rgba(CIAN, .55)),
                               hovertemplate="%{y:.1f} %<extra></extra>"))
    for tipo, g in anomalias.groupby("tipo_anomalia"):
        g = g.merge(d[["id_anonimo", "n"]], on="id_anonimo")
        fig.add_trace(go.Scatter(x=g["n"], y=g["eficiencia_pct"], mode="markers", name=tipo,
                                 marker=dict(size=12, color=COLOR_ANOMALIA.get(tipo, ROSA),
                                             symbol="diamond", line=dict(width=1, color="#fff")),
                                 hovertemplate=f"{tipo}<br>%{{y:.1f}} %<extra></extra>"))
    fig.add_hrect(y0=lim_inf, y1=lim_sup, fillcolor=rgba(VERDE, .07), line_width=0)
    for v in (lim_inf, lim_sup):
        fig.add_hline(y=v, line=dict(color=TENUE, dash="dash", width=1))
    fig.update_xaxes(title="Lectura")
    fig.update_yaxes(title="Eficiencia (%)")
    return estilo(fig, alto)


def fig_box_zona(limpios: pd.DataFrame, alto=320):
    fig = go.Figure()
    orden = limpios.groupby("zona")["eficiencia_limpia"].median().sort_values().index
    for z in orden:
        g = limpios[limpios["zona"] == z]
        fig.add_trace(go.Box(y=g["eficiencia_limpia"], name=z, boxmean=True,
                             marker=dict(color=COLOR_ZONA.get(z, CIAN), size=4),
                             line=dict(width=2), fillcolor=rgba(COLOR_ZONA.get(z, CIAN), .25),
                             boxpoints="all", jitter=0.4, pointpos=0))
    fig.update_yaxes(title="Eficiencia (%)")
    return estilo(fig, alto, leyenda=False)


# =============================================================================
# U3 · Antes y después
# =============================================================================
def fig_antes_despues(seguras: pd.DataFrame, limpios: pd.DataFrame, alto=320):
    fig = go.Figure()
    fig.add_trace(go.Box(y=seguras["eficiencia_pct"].dropna(), name="Antes (crudo)",
                         marker=dict(color=ROSA, size=5), fillcolor=rgba(ROSA, .2),
                         boxpoints="all", jitter=0.45, pointpos=0, boxmean=True))
    fig.add_trace(go.Box(y=limpios["eficiencia_limpia"], name="Después (limpio)",
                         marker=dict(color=CIAN, size=5), fillcolor=rgba(CIAN, .2),
                         boxpoints="all", jitter=0.45, pointpos=0, boxmean=True))
    fig.update_yaxes(title="Eficiencia (%)")
    return estilo(fig, alto, leyenda=False)


def fig_diagnostico(conteo: pd.DataFrame, alto=260):
    c = conteo.sort_values("registros")
    colores = [VERDE if d == "Sin cambio" else (AMBAR if d.startswith("Imputado") else ROSA)
               for d in c["diagnostico"]]
    fig = go.Figure(go.Bar(x=c["registros"], y=c["diagnostico"], orientation="h",
                           marker=dict(color=colores, cornerradius=6), text=c["registros"],
                           textposition="outside", hovertemplate="%{y}: %{x}<extra></extra>"))
    fig.update_xaxes(showgrid=False, visible=False)
    return estilo(fig, alto, leyenda=False)


# =============================================================================
# U4 · Prueba t y regresión simple
# =============================================================================
def fig_box_tipo(limpios: pd.DataFrame, t: dict, alto=330):
    fig = go.Figure()
    for tipo in ("Estándar", "Recubrimiento"):
        g = limpios.loc[limpios["tipo_panel"] == tipo, "eficiencia_limpia"]
        c = COLOR_TIPO[tipo]
        fig.add_trace(go.Box(y=g, name=tipo, marker=dict(color=c, size=4), fillcolor=rgba(c, .25),
                             boxpoints="all", jitter=0.4, pointpos=0))
        margen = 1.96 * g.std(ddof=1) / np.sqrt(len(g))
        fig.add_trace(go.Scatter(x=[tipo], y=[g.mean()], mode="markers", showlegend=False,
                                 marker=dict(symbol="diamond", size=14, color="#ffffff"),
                                 error_y=dict(type="constant", value=margen, color="#ffffff",
                                              thickness=2, width=10),
                                 hovertemplate="Media %{y:.2f} % ± " + f"{margen:.2f}<extra></extra>"))
    fig.update_yaxes(title="Eficiencia (%)")
    return estilo(fig, alto, leyenda=False)


def fig_regresion(limpios: pd.DataFrame, reg: dict, por_tipo: bool = True, alto=340):
    fig = go.Figure()
    if por_tipo:
        for tipo, g in limpios.groupby("tipo_panel"):
            fig.add_trace(go.Scatter(x=g["dias_sin_limpieza"], y=g["eficiencia_limpia"],
                                     mode="markers", name=tipo,
                                     marker=dict(size=8, color=rgba(COLOR_TIPO.get(tipo, CIAN), .75)),
                                     hovertemplate="%{x} día(s) sin limpiar · %{y:.1f} %<extra>" + tipo + "</extra>"))
    else:
        fig.add_trace(go.Scatter(x=limpios["dias_sin_limpieza"], y=limpios["eficiencia_limpia"],
                                 mode="markers", name="Instalaciones",
                                 marker=dict(size=8, color=rgba(CIAN, .7))))
    x = np.array([0, 60])
    fig.add_trace(go.Scatter(x=x, y=reg["b0"] + reg["b1"] * x, mode="lines",
                             name=f"Recta: ŷ = {reg['b0']:.1f} − {abs(reg['b1']):.3f} × días",
                             line=dict(color=ROSA, width=3)))
    fig.add_hline(y=UMBRAL_LIMPIEZA, line=dict(color=AMBAR, dash="dot", width=1.5),
                  annotation_text=f"Umbral de limpieza {UMBRAL_LIMPIEZA:.0f} %",
                  annotation_font_color=AMBAR, annotation_position="bottom left")
    fig.update_xaxes(title="Días sin limpieza", range=[-1, 62])
    fig.update_yaxes(title="Eficiencia (%)")
    return estilo(fig, alto)


def fig_correlacion(corr: pd.DataFrame, alto=300):
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                               colorscale=[[0, ROSA], [0.5, TARJETA], [1, CIAN]],
                               text=np.round(corr.values, 2), texttemplate="%{text}",
                               textfont=dict(size=13, color="#ffffff"), showscale=False,
                               hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return estilo(fig, alto, leyenda=False)


# =============================================================================
# U5 · K-means
# =============================================================================
def fig_silueta(sil: pd.DataFrame, k_opt: int, alto=250):
    colores = [CIAN if k == k_opt else (INDIGO if i % 2 else MORADO)
               for i, k in enumerate(sil["k"])]
    fig = go.Figure(go.Bar(x=sil["k"].astype(str), y=sil["silueta"],
                           marker=dict(color=colores, cornerradius=8),
                           text=sil["silueta"].round(3), textposition="outside",
                           hovertemplate="k = %{x}<br>silueta = %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title="Número de grupos (k)")
    fig.update_yaxes(title="Coeficiente de silueta", range=[0, max(sil["silueta"]) * 1.2])
    fig.update_layout(bargap=0.45)
    return estilo(fig, alto, leyenda=False)


def fig_clusters(datos: pd.DataFrame, seg: pd.DataFrame, alto=340):
    fig = go.Figure()
    for i, fila in seg.iterrows():
        g = datos[datos["segmento"] == fila["segmento"]]
        c = COLOR_SEG[i % len(COLOR_SEG)]
        fig.add_trace(go.Scatter(x=g["dias_sin_limpieza"], y=g["temperatura_c"], mode="markers",
                                 name=f"{fila['emoji']} {fila['segmento']}",
                                 marker=dict(size=9, color=rgba(c, .8)),
                                 customdata=g[["eficiencia_limpia"]].to_numpy(),
                                 hovertemplate="%{x} días · %{y:.1f} °C<br>Eficiencia %{customdata[0]:.1f} %"
                                               "<extra></extra>"))
        fig.add_trace(go.Scatter(x=[fila["dias"]], y=[fila["temperatura"]], mode="markers",
                                 showlegend=False, hoverinfo="skip",
                                 marker=dict(symbol="x", size=18, color="#ffffff",
                                             line=dict(width=2, color=c))))
    fig.update_xaxes(title="Días sin limpieza")
    fig.update_yaxes(title="Temperatura del panel (°C)")
    return estilo(fig, alto)


# =============================================================================
# Recomendación económica
# =============================================================================
def fig_costo_vs_intervalo(reg_tipo: dict, costo_limpieza, kwh_dia, tarifa, alto=320):
    T = np.arange(5, 181)
    fig = go.Figure()
    for tipo in ("Estándar", "Recubrimiento"):
        a = max(-reg_tipo[tipo]["b1"], 1e-4) / 100
        k = a * kwh_dia * tarifa
        costo = 365 / T * (costo_limpieza + k * T ** 2 / 2)
        opt = economia(-reg_tipo[tipo]["b1"], costo_limpieza, kwh_dia, tarifa)
        c = COLOR_TIPO[tipo]
        fig.add_trace(go.Scatter(x=T, y=costo, mode="lines", name=tipo,
                                 line=dict(color=c, width=3, shape="spline"),
                                 hovertemplate="Limpiar cada %{x} días → $%{y:,.0f}/año<extra>" + tipo + "</extra>"))
        fig.add_trace(go.Scatter(x=[opt["t_opt"]], y=[opt["costo_anual"]], mode="markers+text",
                                 showlegend=False, marker=dict(size=13, color=c, line=dict(width=2, color="#fff")),
                                 text=[f"{opt['t_opt']:.0f} días"], textposition="top center",
                                 textfont=dict(color=c), hoverinfo="skip"))
    fig.update_xaxes(title="Limpiar cada … días")
    fig.update_yaxes(title="Costo anual (limpiezas + energía perdida, MXN)", tickprefix="$",
                     tickformat=",.0f")
    return estilo(fig, alto)
