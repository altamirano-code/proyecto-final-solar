"""
Proyecto final · Análisis y Exploración de Datos (INC-2505)
"Limpieza inteligente de paneles solares en negocios de Morelos"

Una sola app con dos modos:
  Presentación  -> diapositivas paso a paso (U1…U6) con código, resultado y explicación
  Dashboard     -> tablero oscuro e interactivo con la historia y la recomendación final

Ejecutar:  streamlit run app.py
"""
import itertools
from contextlib import contextmanager

import pandas as pd
import streamlit as st

st.set_page_config(page_title="SolarClean Morelos · Proyecto final", page_icon="☀️",
                   layout="wide", initial_sidebar_state="expanded")

import analisis as A   # noqa: E402
import graficas as G   # noqa: E402

# ---- Datos de portada (edítalos) ----
AUTOR = "Altamirano Gómez Jesús Emanuel"
NUM_CONTROL = "23680025"
DOCENTE = "Arístides Caballero Alfaro"
URL_APP = "https://solar-clean-morelos.streamlit.app/"

# ---- Supuestos económicos por omisión (editables en el dashboard) ----
SUPUESTOS = {"costo_limpieza": 450, "kwh_dia": 50, "tarifa": 3.2, "costo_recubrimiento": 3000}

ENCABEZADO = "#1f4e9c"            # azul sólido de la barra de título (como en la práctica 3.2)
SUBTITULO = "#7fb2ff"
_clave = itertools.count()        # claves únicas para cada gráfica en cada ejecución

# =============================================================================
# ESTILO
# =============================================================================
st.markdown(f"""
<style>
.stApp {{ background: {G.FONDO}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: #161824; border-right: 1px solid #262938; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px; }}

/* Tarjetas del dashboard: fondo y esquinas redondeadas, sin borde */
div[class*="st-key-card_"] {{
    background: {G.TARJETA}; border-radius: 18px; padding: 16px 18px 10px 18px;
    box-shadow: 0 10px 28px rgba(0,0,0,.28);
}}
.card-title {{ font-weight: 700; font-size: 1.02rem; color: #eef0f7; margin: 0; }}
.card-sub   {{ font-size: .76rem; color: {G.TENUE}; margin: 0 0 6px 0; }}
.big {{ font-size: 2.0rem; font-weight: 800; color: #ffffff; line-height: 1.15; }}
.kpi-label {{ font-size: .8rem; color: {G.TENUE}; margin: 0; }}

/* Presentación */
.slide-head {{ background: {ENCABEZADO}; border-radius: 10px; padding: 12px 22px; margin-bottom: 4px; }}
.slide-head h1 {{ font-size: 1.65rem; margin: 0; padding: 0; color: #ffffff; }}
.pregunta {{ font-size: 1.15rem; font-weight: 600; color: {G.CIAN}; margin: 6px 0 14px 2px; }}
.sub {{ font-size: 1.12rem; font-weight: 700; color: {SUBTITULO}; margin: 8px 0 6px 0; }}
.formula {{ background: {G.TARJETA}; border-radius: 10px; padding: 9px 14px; margin-bottom: 8px;
            font-family: Consolas, 'Courier New', monospace; font-size: 1.0rem; color: #e6e8f0; }}
.formula .t {{ font-family: 'Segoe UI', sans-serif; font-weight: 700; color: {SUBTITULO}; }}
.formula .r {{ font-weight: 800; font-size: 1.15rem; color: #ffffff; }}
.zona-normal {{ background: #2a9d8f; color: #fff; font-weight: 800; font-size: 1.35rem;
               border-radius: 10px; padding: 10px 16px; text-align: center; margin-bottom: 10px; }}
.ruta {{ background: {G.TARJETA}; border-radius: 8px; padding: 9px 14px; margin: 6px 0;
         font-size: 1.02rem; color: #e6e8f0; }}
.ruta b {{ color: {G.CIAN}; }}
.contador {{ text-align: center; color: {G.TENUE}; padding-top: 8px; }}

/* Texto y código más legibles */
.stMarkdown p, .stMarkdown li {{ font-size: 1.02rem; line-height: 1.6; }}
[data-testid="stCode"] pre, [data-testid="stCode"] code, pre code {{
    font-size: 13.5px !important; line-height: 1.5 !important; }}

/* Marca en la barra lateral */
.marca {{ display:flex; align-items:center; gap:12px; margin-bottom: 8px; }}
.marca .logo {{ width:44px; height:44px; border-radius:50%; display:flex; align-items:center;
               justify-content:center; font-size:1.4rem; background:{ENCABEZADO}; }}
.marca b {{ color:#fff; font-size:1.0rem; }} .marca small {{ color:{G.TENUE}; }}

/* Tabla del plan de acción */
table.seg {{ width:100%; border-collapse: collapse; font-size:.95rem; }}
table.seg th {{ text-align:left; color:{G.TENUE}; font-weight:600; padding:6px 8px;
               border-bottom:1px solid #353a50; }}
table.seg td {{ padding:9px 8px; border-bottom:1px solid #2f3346; color:#e2e5f0; vertical-align:top; }}
.punto {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# DATOS (se calculan una sola vez y quedan en caché)
# =============================================================================
@st.cache_data(show_spinner="Simulando 200 instalaciones en DuckDB…")
def cargar():
    return A.cargar_todo()


R = cargar()
LIMPIOS = R["km"]["datos"]          # datos limpios + segmento de K-means
SEG = R["km"]["segmentos"]
LIM = R["limites_u2"].iloc[0]
Q1, Q3 = float(LIM["q1"]), float(LIM["q3"])
IQR = Q3 - Q1
LI, LS = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR


# =============================================================================
# UTILIDADES
# =============================================================================
@contextmanager
def tarjeta(titulo: str, sub: str = "", clave: str = ""):
    with st.container(key=f"card_{clave or next(_clave)}"):
        st.markdown(f"<p class='card-title'>{titulo}</p><p class='card-sub'>{sub}</p>",
                    unsafe_allow_html=True)
        yield


def grafica(fig):
    st.plotly_chart(fig, config={"displayModeBar": False}, key=f"g{next(_clave)}")


def sub(texto: str):
    st.markdown(f"<div class='sub'>{texto}</div>", unsafe_allow_html=True)


def codigo(texto: str, lenguaje: str = "sql"):
    """Fragmento clave del código (corto, para explicarlo en la exposición)."""
    st.code(texto.strip("\n"), language=lenguaje)


def completo(*partes):
    """Código completo en un desplegable, por si el profesor lo pide."""
    with st.expander("Ver código completo"):
        for p in partes:
            if callable(p):
                st.code(A.codigo(p), language="python")
            else:
                st.code(p.strip("\n"), language="sql")


def fp(p: float) -> str:
    return f"{p:.2e}" if p < 0.001 else f"{p:.3f}"


def nulo(df: pd.DataFrame) -> pd.DataFrame:
    """Muestra los valores vacíos como NULL (igual que en SQL)."""
    return df.astype(object).where(df.notna(), "NULL")


def supuesto(nombre: str):
    return st.session_state.get(nombre, SUPUESTOS[nombre])


def economia_actual():
    return A.comparar_recubrimiento(R["reg_tipo"], supuesto("costo_limpieza"), supuesto("kwh_dia"),
                                    supuesto("tarifa"), supuesto("costo_recubrimiento"))


def tabla_segmentos(seg: pd.DataFrame, t_est: float) -> str:
    filas = []
    for i, s in seg.iterrows():
        c = G.COLOR_SEG[i % len(G.COLOR_SEG)]
        filas.append(
            f"<tr><td><span class='punto' style='background:{c}'></span>{s['emoji']} <b>{s['segmento']}</b></td>"
            f"<td>{s['n']} ({s['pct']:.0f} %)</td><td>{s['dias']:.0f}</td><td>{s['temperatura']:.1f} °C</td>"
            f"<td>{s['eficiencia']:.1f} %</td><td>{s['zona_principal']}</td>"
            f"<td>{s['accion'].format(T=f'{t_est:.0f}')}</td></tr>")
    return ("<table class='seg'><tr><th>Segmento</th><th>Instalaciones</th><th>Días sin limpiar</th>"
            "<th>Temperatura</th><th>Eficiencia</th><th>Zona principal</th><th>Acción</th></tr>"
            + "".join(filas) + "</table>")


def cambiar_modo(modo: str):
    st.session_state.modo = modo


def mover(delta: int):
    st.session_state.slide = min(max(st.session_state.slide + delta, 0), len(DIAPOSITIVAS) - 1)


# =============================================================================
# 🎤 PRESENTACIÓN · una función por diapositiva
# =============================================================================
def d_portada():
    st.markdown("<div style='height:5vh'></div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='text-align:center'>
      <div style='font-size:4rem'>☀️</div>
      <h1 style='font-size:2.8rem;margin-bottom:0'>Limpieza inteligente de paneles solares</h1>
      <p style='font-size:1.3rem;color:{G.TENUE};margin-top:8px'>
        ¿Cada cuánto conviene limpiarlos y vale la pena un recubrimiento antipolvo?</p>
      <p style='margin-top:34px;font-size:1.1rem'>Análisis y Exploración de Datos (INC-2505)<br>
        Proyecto final · Unidades 1 a 6<br>Docente: {DOCENTE}</p>
      <p style='margin-top:30px;font-size:1.2rem'><b>{AUTOR}</b><br>
        <span style='color:{G.TENUE}'>No. de control {NUM_CONTROL} · TecNM Campus Cuautla</span></p>
      <p style='color:{G.TENUE};margin-top:24px'>Herramientas: DuckDB / SQL · Python · Streamlit</p>
    </div>""", unsafe_allow_html=True)


def d_contexto():
    c1, c2 = st.columns(2, gap="large")
    with c1:
        sub("Objetivo")
        st.markdown("Decidir **cada cuánto conviene limpiar** los paneles solares de los negocios "
                    "y si **vale la pena un recubrimiento antipolvo**, aplicando las técnicas de "
                    "las unidades 1 a 6.")
        sub("Contexto")
        st.markdown("SolarClean Morelos (empresa ficticia) instala paneles en techos de negocios "
                    "de Cuautla, Cuernavaca, Yautepec y otros municipios.\n\n"
                    "- **El polvo** tapa los paneles y baja la energía que producen.\n"
                    "- **Cada limpieza cuesta dinero**, así que limpiar diario tampoco conviene.\n"
                    "- Un proveedor ofrece un **recubrimiento antipolvo**, pero no sabemos si funciona.")
        sub("Los datos")
        st.markdown("**200 instalaciones** simuladas en DuckDB: días sin limpieza, temperatura, "
                    "sol, zona (urbana, carretera, rural), tipo de panel (estándar o recubrimiento) "
                    "y **eficiencia**.")
        sub("Dos conceptos que se usan en toda la presentación")
        st.markdown("- **Eficiencia (%)**: cuánta energía produce el panel comparada con la que "
                    "produciría **limpio y en condiciones ideales** (100 %). Un panel al 85 % "
                    "produce el 85 % de lo que podría.\n"
                    "- **pp (puntos porcentuales)**: la diferencia entre dos porcentajes. Si la "
                    "eficiencia baja de 90 % a 85 %, bajó **5 pp**.")
    with c2:
        sub("Ruta del proyecto")
        for u, txt in [("U1", "Generar los datos y protegerlos (ética)"),
                       ("U2", "Describir la eficiencia y detectar anomalías"),
                       ("U3", "Limpiar: imputar, acotar y estandarizar"),
                       ("U4", "Probar el recubrimiento y medir la pérdida por día"),
                       ("U5", "Segmentar las instalaciones con K-means"),
                       ("U6", "Dashboard con la recomendación final")]:
            st.markdown(f"<div class='ruta'><b>{u}</b> · {txt}</div>", unsafe_allow_html=True)


def tabla_lecturas(seguras: pd.DataFrame):
    """Las 200 lecturas con los NULL y los errores resaltados (como en la práctica 3.2)."""
    d = seguras[["zona", "tipo_panel", "dias_sin_limpieza", "temperatura_panel_c",
                 "eficiencia_pct"]].reset_index(drop=True)
    vista = d.astype(object)
    for c in ("temperatura_panel_c", "eficiencia_pct"):
        vista[c] = ["NULL" if pd.isna(v) else f"{v:.2f}" for v in d[c]]
    vista.index = range(1, len(d) + 1)
    vista.index.name = "lectura"

    def color(fila):
        ef, tp = d.at[fila.name - 1, "eficiencia_pct"], d.at[fila.name - 1, "temperatura_panel_c"]
        if pd.isna(ef) or pd.isna(tp):
            fondo = "background-color: rgba(251,191,36,.25)"      # NULL
        elif ef <= 5 or ef > 100:
            fondo = "background-color: rgba(244,114,182,.28)"     # error
        else:
            fondo = ""
        return [fondo] * len(fila)

    return vista.style.apply(color, axis=1)


def d_generar():
    s = R["seguras"]
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        sub("Script SQL (fragmentos clave)")
        codigo("""
-- 1) Semilla fija: siempre salen los mismos datos
SELECT setseed(0.42);

-- 2) 200 instalaciones con sus números aleatorios
CREATE TABLE sim_base AS
SELECT i AS instalacion_id, random() AS u_dias, ...
FROM generate_series(1, 200) AS t(i);

-- 3) Eficiencia = base − polvo − calor + sol + ruido
97.0 - tasa_polvo * factor_tipo * dias
     - 0.20 * (temp - 25)
     + 0.006 * (irr - 800)
     + (u_ruido * 4 - 2)                  AS ef_real

-- 4) Errores insertados a propósito
CASE WHEN u_nulo  < 0.06 THEN NULL          -- sin señal
     WHEN u_falla < 0.03 THEN 0 a 4 %       -- inversor apagado
     WHEN u_falla > 0.97 THEN 105 a 140 %   -- lectura imposible
     ELSE ROUND(ef_real, 2)
END AS eficiencia_pct
""")
        completo(A.SQL_BASE, A.SQL_INSTALACIONES)
        sub("¿Cómo funciona?")
        st.markdown("- La **semilla** hace que `random()` repita siempre la misma secuencia.\n"
                    "- La eficiencia baja con los **días sin limpiar** (más en carretera y menos "
                    "con recubrimiento) y con el **calor**.\n"
                    "- Se insertan **NULL** y **errores** a propósito, como en los datos reales.")
    with c2:
        sub("Resultado: las 200 lecturas generadas")
        grafica(G.fig_lecturas(s, alto=300))
        ef = s["eficiencia_pct"]
        normales = int((ef.notna() & (ef > 5) & (ef <= 100)).sum())
        st.markdown(f"**{len(s)} lecturas** = **{normales}** normales + **{int((ef > 100).sum())}** "
                    f"imposibles (> 100 %) + **{int((ef <= 5).sum())}** con el inversor apagado "
                    f"(≈ 0 %) + **{int(ef.isna().sum())}** NULL (sin dato).")
        st.dataframe(tabla_lecturas(s), height=250)
        st.caption("🟨 fila con NULL (falta la eficiencia o la temperatura) · "
                   "🟥 error del inversor o del sensor")


def d_etica():
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        sub("Script SQL (vista segura)")
        codigo("""
CREATE VIEW instalaciones_seguras AS
SELECT
    -- seudónimo: hash MD5 del id + una "sal" secreta
    substr(md5(id || 'sal-secreta'), 1, 10) AS id_anonimo,
    municipio, zona, tipo_panel, dias_sin_limpieza,
    temperatura_panel_c, eficiencia_pct
    -- sin nombre, propietario, teléfono ni dirección
FROM instalaciones_raw;
""")
        completo(A.SQL_VISTA_SEGURA, A.SQL_ENMASCARADO)
        sub("Protocolo de manejo ético")
        st.markdown("1. **Minimización:** solo las columnas necesarias para la pregunta.\n"
                    "2. **Seudonimización:** el ID se cambia por un hash con sal.\n"
                    "3. **Enmascaramiento:** el teléfono se ve como `***-***-1234`.\n"
                    "4. **Acceso:** todo el análisis lee la vista, nunca la tabla original.")
    with c2:
        sub("Antes: tabla interna (datos ficticios)")
        st.dataframe(R["pii_muestra"], hide_index=True)
        sub("Después: lo que ve el análisis")
        st.dataframe(R["enmascarado"], hide_index=True)


def d_descriptiva():
    d = R["desc_cruda"].iloc[0]
    ef = R["seguras"]["eficiencia_pct"]
    validas = ef[(ef > 5) & (ef <= 100)]
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        sub("Query de diagnóstico")
        codigo("""
SELECT COUNT(*) - COUNT(eficiencia_pct)   AS nulos,
       AVG(eficiencia_pct)                AS media,
       MEDIAN(eficiencia_pct)             AS mediana,
       STDDEV_SAMP(eficiencia_pct)        AS desv_est,
       MAX(eficiencia_pct)
         - MIN(eficiencia_pct)            AS rango
FROM instalaciones_seguras;
""")
        completo(A.SQL_DESC_CRUDA)
        m = st.columns(4)
        m[0].metric("Media", f"{d['media']:.2f} %")
        m[1].metric("Mediana", f"{d['mediana']:.2f} %")
        m[2].metric("Desv. estándar", f"{d['desv_est']:.2f}")
        m[3].metric("Rango", f"{d['rango']:.1f}")
        sub("¿Qué dice cada medida?")
        st.markdown(f"- **Media {d['media']:.1f} %**: el promedio de todas las lecturas.\n"
                    f"- **Mediana {d['mediana']:.1f} %**: la mitad de los paneles rinde más que esto "
                    f"y la otra mitad menos.\n"
                    f"- **Desviación estándar {d['desv_est']:.1f}**: cuánto se alejan, en promedio, "
                    f"las lecturas del promedio. Es alta porque hay errores; sin ellos sería "
                    f"**{validas.std():.1f}**.\n"
                    f"- **Rango {d['rango']:.1f}**: distancia entre la lectura más baja "
                    f"({d['minimo']:.1f} %) y la más alta ({d['maximo']:.1f} %).")
    with c2:
        sub("Histograma de la eficiencia (datos crudos)")
        grafica(G.fig_histograma(R["seguras"], LI, LS, alto=270))
        st.caption("Cada barra cuenta cuántas instalaciones tienen esa eficiencia.")
        sub("¿Cómo se comporta la eficiencia?")
        st.markdown(f"- **La mayoría** de los paneles rinde entre **{validas.quantile(.1):.0f} % y "
                    f"{validas.quantile(.9):.0f} %**: pierden algo de energía, pero funcionan.\n"
                    f"- **Hay lecturas imposibles**: algunas pasan de 100 % y otras están cerca "
                    f"de 0 %, lejos del grupo principal (se ven sueltas en el histograma).\n"
                    f"- **Faltan datos**: **{int(d['nulos_eficiencia'])}** instalaciones no enviaron su "
                    f"eficiencia (el inversor perdió la comunicación) y **{int(d['nulos_temperatura'])}** "
                    f"no enviaron su temperatura (sensor desconectado). Vacío (NULL) **no es cero**: "
                    f"significa que no sabemos el valor.\n"
                    f"- La media ({d['media']:.1f}) queda **debajo** de la mediana ({d['mediana']:.1f}) "
                    f"porque las lecturas cercanas a 0 la jalan hacia abajo.")


def d_tukey():
    an = R["anomalias"]
    margen = 1.5 * IQR

    def bloque(titulo, linea, resultado):
        st.markdown(f"<div class='formula'><div class='t'>{titulo}</div>{linea}<br>"
                    f"<span class='r'>{resultado}</span></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1.25], gap="large")
    with c1:
        sub("Cálculo con nuestros datos")
        bloque("1) Cuartiles (quantile_cont)", "Q1 = 25 % de las lecturas · Q3 = 75 %",
               f"Q1 = {Q1:.2f}   Q3 = {Q3:.2f}")
        bloque("2) Rango intercuartílico", f"IQR = Q3 − Q1 = {Q3:.2f} − {Q1:.2f}", f"IQR = {IQR:.2f}")
        bloque("3) Margen", f"1.5 × IQR = 1.5 × {IQR:.2f}", f"Margen = {margen:.2f}")
        bloque("4) Límites", f"Q1 − Margen  y  Q3 + Margen",
               f"{LI:.2f} %  a  {LS:.2f} %")
        completo(A.SQL_TUKEY)
    with c2:
        st.markdown(f"<div class='zona-normal'>Zona normal: {LI:.2f} % – {LS:.2f} %</div>",
                    unsafe_allow_html=True)
        grafica(G.fig_tukey(R["seguras"], an, LI, LS, alto=290))
        conteo = an["tipo_anomalia"].value_counts()
        reales = sum(v for k, v in conteo.items() if k.startswith("Rendimiento real"))
        errores = len(an) - reales
        st.markdown(f"Tukey marcó **{len(an)} lecturas** fuera de la zona normal:\n\n" +
                    "\n".join(f"- **{v}** · {k}" for k, v in conteo.items()))
        texto = (f"- **{errores}** son **fallas del equipo** (valores imposibles o inversor apagado).\n")
        if reales:
            texto += (f"- **{reales}** tienen un valor posible pero muy bajo: no son errores, son los "
                      "paneles **más sucios**.\n")
        texto += ("- Los **NULL no aparecen aquí**: no tienen número, así que Tukey no puede "
                  "medirlos. Se tratan aparte en la limpieza (Paso 6).")
        st.markdown(texto)


def d_zonas():
    dz = R["desc_zona"]
    peor, mejor = dz.iloc[0], dz.iloc[-1]
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        sub("Query por subgrupo")
        codigo("""
SELECT zona,
       MEDIAN(eficiencia_limpia)       AS mediana,
       STDDEV_SAMP(eficiencia_limpia)  AS desv_est,
       AVG(dias_sin_limpieza)          AS dias_promedio
FROM datos_limpios
GROUP BY zona
ORDER BY mediana;
""")
        completo(A.SQL_DESC_ZONA)
        st.dataframe(dz[["zona", "n", "media", "mediana", "desv_est", "rango", "dias_promedio"]],
                     hide_index=True)
    with c2:
        sub("Diagrama de caja por zona")
        grafica(G.fig_box_zona(R["limpios"], alto=310))
        sub("Conclusión accionable")
        st.markdown(f"**{peor['zona']}** tiene la mediana más baja (**{peor['mediana']:.1f} %**) y "
                    f"**{mejor['zona']}** la más alta (**{mejor['mediana']:.1f} %**). "
                    f"La ruta de limpieza debe **empezar por {peor['zona']}**.")


def d_limpieza():
    lp = R["limpios"]
    s = R["seguras"]
    n_imp = int((lp["diagnostico"] == "Imputado: eficiencia").sum())
    n_imp_t = int((lp["diagnostico"] == "Imputado: temperatura").sum())
    n_techo = int((lp["diagnostico"] == "Ajustado (outlier superior)").sum())
    n_piso = int((lp["diagnostico"] == "Ajustado (outlier inferior)").sum())
    techo, piso = lp["lim_sup"].iat[0], lp["lim_inf"].iat[0]
    mediana = s["eficiencia_pct"].median()
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        sub("Script SQL (imputación y capping)")
        codigo("""
-- 1) Imputación: si es NULL, usar la mediana
COALESCE(eficiencia_pct,
         (SELECT MEDIAN(eficiencia_pct)
          FROM instalaciones_seguras))   AS ef_imputada

-- 2) Capping: acotar a los límites de Tukey
--    (el superior nunca pasa de 100 %)
CASE WHEN ef_imputada > lim_sup THEN lim_sup
     WHEN ef_imputada < lim_inf THEN lim_inf
     ELSE ef_imputada
END                                      AS ef_limpia
""")
        completo(A.SQL_LIMPIEZA)
        sub("1) Imputar = rellenar los huecos")
        st.markdown(f"Las **{n_imp} lecturas NULL** (el inversor no mandó el dato) se rellenan con la "
                    f"**mediana: {mediana:.2f} %**. `COALESCE(a, b)` toma `a`; si `a` está vacío, toma `b`. "
                    f"Se usa la mediana y no la media ({s['eficiencia_pct'].mean():.2f} %) porque los "
                    f"errores jalan la media.")
        if n_imp_t:
            st.caption(f"Además se rellenaron {n_imp_t} temperaturas vacías con su propia mediana.")
        sub("2) Acotar (capping) = recortar al límite")
        st.markdown(f"Las **{n_techo + n_piso} lecturas que marcó Tukey** no se borran: se recortan "
                    f"al límite más cercano, como un **techo** y un **piso**:\n"
                    f"- **{n_techo}** estaban arriba → **bajan al techo** ({techo:.2f} %).\n"
                    f"- **{n_piso}** estaban abajo → **suben al piso** ({piso:.2f} %).")
    with c2:
        sub("Antes y después")
        grafica(G.fig_antes_despues(s, lp, alto=300))
        st.markdown("**Cómo leer la gráfica:** en *Antes* (rosa) hay puntos arriba de 100 % y cerca "
                    "de 0 %. En *Después* (azul) desaparecen: quedan **aplastados en dos líneas**, "
                    "una en el techo y otra en el piso. Esas son las lecturas acotadas.")
        m = st.columns(2)
        m[0].metric("Vacías rellenadas (imputadas)", n_imp, help="Eran NULL; se les puso la mediana")
        m[1].metric("Recortadas al límite (acotadas)", n_techo + n_piso,
                    help=f"{n_techo} bajaron al techo y {n_piso} subieron al piso")
        st.markdown(f"**¿Por qué no borrarlas?** Su zona, días y temperatura sí son válidos. "
                    f"Con este método siguen siendo **{len(lp)} instalaciones**.")
        st.caption("Limitación: el capping también sube a los paneles reales muy sucios; no distingue "
                   "un error de un caso extremo.")

def d_efecto():
    lp = R["limpios"]
    ad = R["antes_despues"].copy()
    ad = ad[ad["Medida"].isin(["Media (%)", "Desv. estándar", "Máximo (%)",
                               "Diferencia recubrimiento − estándar (pp)",
                               "r de Pearson (días vs. eficiencia)"])]
    for col in ("Antes (datos crudos)", "Después (datos limpios)"):
        ad[col] = ad[col].map(lambda v: f"{v:.2f}")
    c1, c2 = st.columns([1, 1.1], gap="large")
    with c1:
        sub("Estandarización z-score (para K-means)")
        codigo("""
(dias_sin_limpieza - AVG(dias_sin_limpieza) OVER ())
    / STDDEV_SAMP(dias_sin_limpieza) OVER ()   AS z_dias
""")
        st.markdown("Los días (1 a 60) y la temperatura (32 a 65 °C) están en escalas distintas. "
                    "El z-score deja ambas con **media 0 y desviación 1** para que pesen igual en "
                    "K-means.")
        media, desv = lp["dias_sin_limpieza"].mean(), lp["dias_sin_limpieza"].std()
        x0 = lp["dias_sin_limpieza"].iat[0]
        st.markdown(f"**Ejemplo:** una instalación con {x0} días. La media es {media:.1f} días y la "
                    f"desviación {desv:.1f}, así que z = ({x0} − {media:.1f}) / {desv:.1f} = "
                    f"**{(x0 - media) / desv:.2f}**. Un z negativo significa *menos días que el "
                    f"promedio*; uno positivo, *más*.")
        st.dataframe(lp[["dias_sin_limpieza", "z_dias", "temperatura_c", "z_temp"]].head(5).round(2),
                     hide_index=True)
    with c2:
        sub("¿La limpieza cambió el resultado?")
        st.dataframe(ad, hide_index=True)
        st.markdown(f"- La desviación estándar baja mucho: los errores inflaban la variación.\n"
                    f"- La correlación días–eficiencia pasa de **r = {R['reg_cruda']['r']:.2f}** a "
                    f"**r = {R['reg']['r']:.2f}**: los errores **escondían** la relación real.\n"
                    "- Con datos sucios, la conclusión del análisis habría sido otra.")


def d_prueba_t():
    t = R["t"]
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        sub("Hipótesis (α = 0.05)")
        st.latex(r"H_0:\ \mu_{rec} - \mu_{est} \le 0 \qquad H_1:\ \mu_{rec} - \mu_{est} > 0")
        sub("Código (Python · SciPy)")
        codigo("""
rec = df[df.tipo_panel == "Recubrimiento"].eficiencia_limpia
est = df[df.tipo_panel == "Estándar"].eficiencia_limpia

# Welch: no exige varianzas iguales; cola derecha
t, p = stats.ttest_ind(rec, est, equal_var=False,
                       alternative="greater")
""", "python")
        completo(A.prueba_t)
        m = st.columns(3)
        m[0].metric("Diferencia", f"{t['diff']:+.2f} pp")
        m[1].metric("p-valor", fp(t["p"]))
        m[2].metric("IC 95 %", f"[{t['ic_inf']:.1f}, {t['ic_sup']:.1f}]")
    with c2:
        sub("Eficiencia por tipo de panel")
        grafica(G.fig_box_tipo(R["limpios"], t, alto=300))
        sub("Veredicto")
        if t["rechaza_h0"]:
            st.markdown(f"p = {fp(t['p'])} < 0.05 → **se rechaza H₀**. El recubrimiento **sí** rinde "
                        f"más: **{t['diff']:.2f} puntos** en promedio, y el intervalo no incluye el cero.")
        else:
            st.markdown(f"p = {fp(t['p'])} ≥ 0.05 → **no se rechaza H₀**: no hay evidencia "
                        "suficiente de que el recubrimiento rinda más.")
        sub("En palabras simples")
        st.markdown("- **H₀** dice «el recubrimiento no sirve»; **H₁**, «sí rinde más».\n"
                    "- **p-valor:** qué tan probable sería ver una diferencia así *si el "
                    "recubrimiento no sirviera*. Si es menor que 0.05, es demasiado raro para ser "
                    "casualidad.\n"
                    "- **IC 95 %:** el rango donde, con 95 % de confianza, está la ventaja real.")
        st.caption(f"Supuestos: Levene p = {t['levene']:.3f} (varianzas distintas → Welch). "
                   f"Con {t['n_rec']} y {t['n_est']} datos por grupo, el teorema del límite central "
                   "respalda la prueba.")


def d_regresion():
    r = R["reg"]
    b0, b1 = r["b0"], r["b1"]
    c1, c2 = st.columns([1, 1.2], gap="large")
    with c1:
        sub("Código (Python · SciPy)")
        codigo("""
r = stats.linregress(df.dias_sin_limpieza,
                     df.eficiencia_limpia)
r.intercept  # eficiencia con 0 días (recién limpio)
r.slope      # pérdida por cada día sin limpiar
r.rvalue     # correlación de Pearson
""", "python")
        completo(A.regresion_simple, A.correlaciones)
        sub("La ecuación, término por término")
        st.latex(rf"\widehat{{Ef}} = \underbrace{{{b0:.2f}}}_{{b_0}} \; {b1:+.3f}"
                 rf"\cdot \underbrace{{d\acute{{\imath}}as}}_{{x}}")
        st.markdown(f"- **ŷ (Ef con gorrito):** la eficiencia que *predice* la recta.\n"
                    f"- **b₀ = {b0:.2f} %:** cuánto rinde un panel **recién limpio** (0 días).\n"
                    f"- **b₁ = {b1:.3f}:** la **pendiente**. Cada día sin limpiar se pierden "
                    f"**{abs(b1):.3f} puntos** de eficiencia.")
        ejemplo = pd.DataFrame({"Días sin limpiar": [0, 15, 30, 60]})
        ejemplo["Cálculo"] = [f"{b0:.2f} {b1:+.3f} × {d}" for d in ejemplo["Días sin limpiar"]]
        ejemplo["Eficiencia esperada"] = [f"{b0 + b1 * d:.1f} %" for d in ejemplo["Días sin limpiar"]]
        st.dataframe(ejemplo, hide_index=True)
    with c2:
        sub("Días sin limpieza vs. eficiencia")
        grafica(G.fig_regresion(R["limpios"], r, alto=350))
        m = st.columns(3)
        m[0].metric("r de Pearson", f"{r['r']:.2f}", help="Fuerza de la relación, de −1 a 1")
        m[1].metric("R²", f"{r['r2']:.2f}", help="Parte de la variación que explican los días")
        m[2].metric("p-valor", fp(r["p"]))
        texto = (f"- **r = {r['r']:.2f}:** relación negativa (más días → menos eficiencia).\n"
                 f"- **R² = {r['r2']:.2f}:** los días explican el **{r['r2'] * 100:.0f} %** de las "
                 f"diferencias de eficiencia; el resto se debe al calor, la zona y el sol.\n")
        if b1 < 0 and b0 > A.UMBRAL_LIMPIEZA:
            dias_umbral = (b0 - A.UMBRAL_LIMPIEZA) / abs(b1)
            texto += (f"- La recta cruza el **umbral de {A.UMBRAL_LIMPIEZA:.0f} %** (línea amarilla) "
                      f"a los **{dias_umbral:.0f} días**: después de eso, el panel típico ya rinde mal.\n")
        texto += ("- **Correlación no implica causalidad:** los paneles más descuidados también son "
                  "los más calientes, y el calor también baja la eficiencia.")
        st.markdown(texto)
        st.caption("Los puntos alineados en el techo y en el piso son las lecturas acotadas en la limpieza.")

def d_kmeans():
    km = R["km"]
    c1, c2 = st.columns([1, 1.25], gap="large")
    with c1:
        sub("Código (Python · scikit-learn)")
        codigo("""
X = df[["z_dias", "z_temp"]]        # ya estandarizados

for k in range(2, 9):
    etiquetas = KMeans(n_clusters=k).fit_predict(X)
    silueta = silhouette_score(X, etiquetas)

# se elige el k con la silueta más alta
""", "python")
        completo(A.elegir_k, A.kmeans_segmentos, A.nombrar_segmentos)
        grafica(G.fig_silueta(km["silueta"], km["k"], alto=220))
        st.markdown(f"La silueta más alta es con **k = {km['k']}** ({km['silueta_k']:.2f}).\n\n"
                    "**Silueta, en palabras simples:** compara qué tan cerca está cada instalación de "
                    "su propio grupo contra el grupo vecino. Va de −1 a 1: cerca de **1**, grupos "
                    "bien separados; cerca de **0**, grupos encimados.")
    with c2:
        sub(f"Los {km['k']} segmentos encontrados")
        grafica(G.fig_clusters(LIMPIOS, SEG, alto=400))
        st.caption("✕ = centroide (instalación típica) de cada grupo. Un grupo es «sucio» o "
                   "«caliente» si su centroide está arriba del promedio.")


def d_plan():
    econ = economia_actual()
    t = R["t"]
    sub("Plan de acción por segmento")
    st.markdown(tabla_segmentos(SEG, econ["est"]["t_opt"]), unsafe_allow_html=True)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.25], gap="large")
    with c1:
        sub("¿Cada cuánto limpiar?")
        st.latex(r"T^{*}=\sqrt{\frac{2\,C}{a\cdot E\cdot p}}")
        a_est = -R["reg_tipo"]["Estándar"]["b1"] / 100
        st.markdown("Limpiar muy seguido gasta en limpiezas; limpiar poco pierde energía. **T\\*** es "
                    "el punto de equilibrio:\n"
                    f"- **C** = costo de una limpieza (${supuesto('costo_limpieza'):,.0f})\n"
                    f"- **a** = pérdida por día (pendiente de la regresión: {a_est:.5f})\n"
                    f"- **E** = energía al 100 % ({supuesto('kwh_dia')} kWh/día)\n"
                    f"- **p** = tarifa (${supuesto('tarifa')}/kWh)")
        st.latex(rf"T^{{*}}_{{est}} = \sqrt{{\frac{{2 \cdot {supuesto('costo_limpieza'):.0f}}}"
                 rf"{{{a_est:.5f} \cdot {supuesto('kwh_dia')} \cdot {supuesto('tarifa')}}}}}"
                 rf" = {econ['est']['t_opt']:.0f}\ d\acute{{\imath}}as")
        st.markdown(f"- Paneles **estándar**: cada **{econ['est']['t_opt']:.0f} días**\n"
                    f"- **Con recubrimiento** (pierden menos por día): cada "
                    f"**{econ['rec']['t_opt']:.0f} días**")
        retorno = (f"se paga en **{econ['anios_retorno']:.1f} años**"
                   if econ["anios_retorno"] < 50 else "no se paga con estos costos")
        st.markdown(f"El recubrimiento rinde **{t['diff']:.1f} pp más**, ahorra "
                    f"**${econ['ahorro_anual']:,.0f} al año** y {retorno}.")
    with c2:
        grafica(G.fig_costo_vs_intervalo(R["reg_tipo"], supuesto("costo_limpieza"),
                                         supuesto("kwh_dia"), supuesto("tarifa"), alto=330))


def d_dashboard():
    c1, c2 = st.columns(2, gap="large")
    with c1:
        sub("¿Cómo está construida la app?")
        st.markdown("- `analisis.py`: toda la lógica (SQL en DuckDB, prueba t, regresión, K-means). "
                    "La presentación y el dashboard usan **los mismos resultados**.\n"
                    "- `graficas.py`: gráficas interactivas de Plotly.\n"
                    "- `app.py`: interfaz de Streamlit con dos modos.")
        sub("¿Qué muestra el dashboard?")
        st.markdown("1. La **historia**: problema → hallazgo → recomendación.\n"
                    "2. **Filtros** por zona, tipo de panel y días sin limpiar.\n"
                    "3. Las gráficas de cada análisis (U2 a U5).\n"
                    "4. Una **calculadora** para cambiar costos y tarifa.")
    with c2:
        st.markdown(f"<div style='text-align:center;margin-top:6vh'><div style='font-size:4rem'>📊</div>"
                    f"<p>Publicado en línea:</p><p style='font-size:1.15rem'><b>{URL_APP}</b></p></div>",
                    unsafe_allow_html=True)
        st.button("Abrir el dashboard en vivo →", type="primary", width="stretch",
                  on_click=cambiar_modo, args=("Dashboard",))


def d_conclusiones():
    t, r, km = R["t"], R["reg"], R["km"]
    econ = economia_actual()
    for u, txt in [
        ("U1", "El análisis se hizo sobre una vista seudonimizada: ningún dato personal salió de la tabla interna."),
        ("U2", f"La zona {R['desc_zona'].iloc[0]['zona']} rinde menos, y Tukey separó {len(R['anomalias'])} lecturas anómalas."),
        ("U3", f"Limpiar cambió la correlación de {R['reg_cruda']['r']:.2f} a {r['r']:.2f}: los datos sucios escondían la relación."),
        ("U4", f"Cada día sin limpiar cuesta {abs(r['b1']):.2f} pp, y el recubrimiento rinde {t['diff']:.1f} pp más (p = {fp(t['p'])})."),
        ("U5", f"K-means encontró {km['k']} segmentos, cada uno con una acción distinta."),
        ("U6", f"Recomendación: limpiar cada {econ['est']['t_opt']:.0f} días (estándar) y cada {econ['rec']['t_opt']:.0f} (recubrimiento)."),
    ]:
        st.markdown(f"<div class='ruta'><b>{u}</b> · {txt}</div>", unsafe_allow_html=True)
    st.markdown("**Limitaciones:** datos simulados, correlación no implica causalidad y los costos "
                "son supuestos editables.")
    st.markdown("<h2 style='text-align:center;margin-top:20px'>¡Gracias! ¿Preguntas?</h2>",
                unsafe_allow_html=True)


# (nombre corto, título de la barra, unidad · pregunta guía, función, ¿es un paso numerado?)
DIAPOSITIVAS = [
    ("Portada", "", "", d_portada, False),
    ("Contexto", "Contexto del proyecto", "¿Qué problema queremos resolver?", d_contexto, False),
    ("Generar los datos", "Generar los datos (simulación en DuckDB)",
     "U1 · ¿De dónde salen los datos y qué problemas traen?", d_generar, True),
    ("Ética", "Vista anonimizada (manejo ético de los datos)",
     "U1 · ¿Cómo protegemos a los clientes?", d_etica, True),
    ("Descriptiva", "Medidas descriptivas (medimos el problema)",
     "U2 · ¿Cómo se comporta la eficiencia?", d_descriptiva, True),
    ("Regla de Tukey", "Regla de Tukey (detectar anomalías)",
     "U2 · ¿Qué lecturas son anómalas?", d_tukey, True),
    ("Comparar zonas", "Comparación por zona (subgrupos)",
     "U2 · ¿Qué zona rinde peor?", d_zonas, True),
    ("Limpieza", "Imputación por mediana y capping (limpiar los datos)",
     "U3 · ¿Cómo corregimos los datos faltantes y los errores?", d_limpieza, True),
    ("Efecto de la limpieza", "Z-score y efecto de la limpieza",
     "U3 · ¿La limpieza cambió el resultado?", d_efecto, True),
    ("Prueba t", "Prueba t de Welch (recubrimiento vs. estándar)",
     "U4 · ¿El recubrimiento realmente rinde más?", d_prueba_t, True),
    ("Regresión", "Regresión lineal simple y correlación de Pearson",
     "U4 · ¿Cuánto se pierde por cada día sin limpiar?", d_regresion, True),
    ("K-means", "K-means con coeficiente de silueta (segmentar)",
     "U5 · ¿Qué tipos de instalación hay?", d_kmeans, True),
    ("Recomendación", "Plan de acción y recomendación",
     "¿Qué debe hacer la empresa?", d_plan, True),
    ("Dashboard", "El dashboard", "U6 · ¿Cómo se ve todo junto?", d_dashboard, True),
    ("Conclusiones", "Conclusiones", "¿Qué aprendimos?", d_conclusiones, False),
]


def titulo_barra(i: int) -> str:
    _, titulo, _, _, es_paso = DIAPOSITIVAS[i]
    if not es_paso:
        return titulo
    n = sum(1 for d in DIAPOSITIVAS[:i + 1] if d[4])
    return f"Paso {n} · {titulo}"


def modo_presentacion():
    if "slide" not in st.session_state:
        st.session_state.slide = 0
    with st.sidebar:
        st.markdown("##### Diapositivas")
        st.radio("Diapositivas", range(len(DIAPOSITIVAS)), key="slide",
                 format_func=lambda i: f"{i + 1}. {DIAPOSITIVAS[i][0]}", label_visibility="collapsed")
    i = st.session_state.slide
    _, _, pregunta, funcion, _ = DIAPOSITIVAS[i]
    if i > 0:
        st.markdown(f"<div class='slide-head'><h1>{titulo_barra(i)}</h1></div>"
                    f"<div class='pregunta'>{pregunta}</div>", unsafe_allow_html=True)
    funcion()
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    n1, n2, n3 = st.columns([1, 4, 1])
    n1.button("◀ Anterior", on_click=mover, args=(-1,), width="stretch", disabled=i == 0)
    n2.markdown(f"<div class='contador'>{i + 1} / {len(DIAPOSITIVAS)}</div>", unsafe_allow_html=True)
    n3.button("Siguiente ▶", on_click=mover, args=(1,), width="stretch", type="primary",
              disabled=i == len(DIAPOSITIVAS) - 1)


# =============================================================================
# 📊 DASHBOARD
# =============================================================================
def kpi(titulo: str, valor: str, nota: str, clave: str):
    with st.container(key=f"card_{clave}"):
        st.markdown(f"<p class='kpi-label'>{titulo}</p><div class='big'>{valor}</div>"
                    f"<p class='card-sub'>{nota}</p>", unsafe_allow_html=True)


def modo_dashboard():
    with st.sidebar:
        st.markdown("##### Filtros")
        zonas = st.multiselect("Zona", ["Urbana", "Carretera", "Rural"],
                               default=["Urbana", "Carretera", "Rural"])
        tipos = st.multiselect("Tipo de panel", ["Estándar", "Recubrimiento"],
                               default=["Estándar", "Recubrimiento"])
        dmin, dmax = st.slider("Días sin limpieza", 0, 60, (0, 60))
        st.caption("Los filtros cambian las gráficas. Los modelos (prueba t, regresión y K-means) "
                   "se calculan con las 200 instalaciones.")

    def filtrar(df):
        return df[df["zona"].isin(zonas) & df["tipo_panel"].isin(tipos)
                  & df["dias_sin_limpieza"].between(dmin, dmax)]

    f = filtrar(LIMPIOS)
    t, r = R["t"], R["reg"]
    econ = economia_actual()

    st.markdown(f"<p class='kpi-label'>SolarClean Morelos · monitoreo de {len(LIMPIOS)} "
                f"instalaciones</p><h1 style='margin-top:0'>Panel de rendimiento solar</h1>",
                unsafe_allow_html=True)
    if len(f) < 5:
        st.warning("Con estos filtros quedan menos de 5 instalaciones. Amplía los filtros.")
        return

    # ---- Indicadores
    bajo = 100 * (f["eficiencia_limpia"] < A.UMBRAL_LIMPIEZA).mean()
    k = st.columns(4, gap="medium")
    with k[0]:
        kpi("Eficiencia promedio", f"{f['eficiencia_limpia'].mean():.1f} %",
            f"{len(f)} instalaciones filtradas", "k1")
    with k[1]:
        kpi(f"Bajo el umbral de {A.UMBRAL_LIMPIEZA:.0f} %", f"{bajo:.0f} %", "necesitan limpieza ya", "k2")
    with k[2]:
        kpi("Pérdida por día sin limpiar", f"{abs(r['b1']):.2f} pp", f"regresión simple · r = {r['r']:.2f}", "k3")
    with k[3]:
        kpi("Ventaja del recubrimiento", f"{t['diff']:+.2f} pp", f"prueba t · p = {fp(t['p'])}", "k4")

    # ---- Historia: problema → hallazgo → recomendación
    h = st.columns(3, gap="medium")
    with h[0]:
        with tarjeta("① El problema", "Lo que está pasando", "h1"):
            st.markdown(f"El **{bajo:.0f} %** de las instalaciones rinde por debajo del "
                        f"{A.UMBRAL_LIMPIEZA:.0f} % de su energía nominal, y la zona "
                        f"**{R['desc_zona'].iloc[0]['zona']}** es la más afectada.")
    with h[1]:
        with tarjeta("② El hallazgo", "Lo que dicen los datos", "h2"):
            st.markdown(f"Cada día sin limpiar se pierden **{abs(r['b1']):.2f} pp** de eficiencia, y "
                        f"el recubrimiento rinde **{t['diff']:.1f} pp más** con diferencia "
                        f"significativa.")
    with h[2]:
        with tarjeta("③ La recomendación", "Qué hacer", "h3"):
            st.markdown(f"Limpiar cada **{econ['est']['t_opt']:.0f} días** los paneles estándar "
                        f"(**{econ['rec']['t_opt']:.0f}** con recubrimiento) y empezar por el segmento "
                        f"**{R['km']['prioritario']}**.")

    # ---- U4: regresión y prueba t
    c1, c2 = st.columns([1.5, 1], gap="medium")
    with c1:
        with tarjeta("Pérdida por suciedad", "U4 · Regresión lineal simple: días sin limpieza → eficiencia", "d1"):
            grafica(G.fig_regresion(f, r, alto=360))
    with c2:
        with tarjeta("¿El recubrimiento rinde más?", f"U4 · Prueba t de Welch · p = {fp(t['p'])}", "d2"):
            grafica(G.fig_box_tipo(f, t, alto=360))

    # ---- U2: zonas y anomalías
    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with tarjeta("Eficiencia por zona", "U2 · Diagrama de caja (datos limpios)", "d3"):
            grafica(G.fig_box_zona(f, alto=320))
    with c4:
        seg_f = filtrar(R["seguras"])
        an_f = R["anomalias"][R["anomalias"]["id_anonimo"].isin(seg_f["id_anonimo"])]
        with tarjeta("Anomalías detectadas", f"U2 · Regla de Tukey · zona normal {LI:.1f} – {LS:.1f} %", "d4"):
            grafica(G.fig_tukey(seg_f, an_f, LI, LS, alto=320))

    # ---- U5: K-means
    c5, c6 = st.columns([1.5, 1], gap="medium")
    with c5:
        with tarjeta("Segmentos de instalaciones", "U5 · K-means sobre días sin limpiar y temperatura", "d5"):
            grafica(G.fig_clusters(f, SEG, alto=360))
    with c6:
        with tarjeta("Selección de k", f"U5 · Silueta máxima con k = {R['km']['k']}", "d6"):
            grafica(G.fig_silueta(R["km"]["silueta"], R["km"]["k"], alto=360))

    with tarjeta("Plan de acción por segmento", "Una acción distinta para cada grupo", "d7"):
        st.markdown(tabla_segmentos(SEG, econ["est"]["t_opt"]), unsafe_allow_html=True)

    # ---- Recomendación: calculadora + curva de costo
    c7, c8 = st.columns([1, 1.5], gap="medium")
    with c7:
        with tarjeta("Calculadora de limpieza", "Mueve los supuestos y observa el resultado", "d8"):
            st.slider("Costo de una limpieza (MXN)", 150, 1500, SUPUESTOS["costo_limpieza"], 50,
                      key="costo_limpieza")
            st.slider("Energía del sistema al 100 % (kWh/día)", 10, 200, SUPUESTOS["kwh_dia"], 5,
                      key="kwh_dia")
            st.slider("Tarifa eléctrica (MXN/kWh)", 1.0, 6.0, SUPUESTOS["tarifa"], 0.1, key="tarifa")
            st.slider("Costo del recubrimiento (MXN)", 500, 10000, SUPUESTOS["costo_recubrimiento"],
                      250, key="costo_recubrimiento")
            econ = economia_actual()
            m = st.columns(2)
            m[0].metric("Estándar: limpiar cada", f"{econ['est']['t_opt']:.0f} días")
            m[1].metric("Recubrimiento: cada", f"{econ['rec']['t_opt']:.0f} días")
            m = st.columns(2)
            m[0].metric("Ahorro anual", f"${econ['ahorro_anual']:,.0f}")
            m[1].metric("Recuperación", f"{econ['anios_retorno']:.1f} años"
                        if econ["anios_retorno"] < 50 else "No se recupera")
    with c8:
        with tarjeta("Costo anual según la frecuencia de limpieza",
                     "Limpiezas + energía perdida · ● intervalo óptimo", "d9"):
            grafica(G.fig_costo_vs_intervalo(R["reg_tipo"], supuesto("costo_limpieza"),
                                             supuesto("kwh_dia"), supuesto("tarifa"), alto=420))

    # ---- Conclusión (texto simple, en lista)
    retorno = (f"se paga en {econ['anios_retorno']:.1f} años"
               if econ["anios_retorno"] < 50 else "no se recupera con estos costos")
    st.markdown("### Conclusión")
    st.markdown(f"- **Paneles estándar:** limpiar cada **{econ['est']['t_opt']:.0f} días**.\n"
                f"- **Con recubrimiento:** cada **{econ['rec']['t_opt']:.0f} días**.\n"
                f"- **El recubrimiento** rinde {t['diff']:.1f} pp más (p = {fp(t['p'])}), ahorra "
                f"**${econ['ahorro_anual']:,.0f} al año** por instalación y {retorno}.\n"
                f"- **Prioridad de atención:** segmento **{R['km']['prioritario']}**.")

    with st.expander("📑 Detalle estadístico y datos"):
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Descriptiva por zona (datos limpios)**")
            st.dataframe(R["desc_zona"], hide_index=True)
            st.markdown("**Descriptiva por tipo de panel**")
            st.dataframe(R["desc_tipo"], hide_index=True)
        with d2:
            st.markdown("**Matriz de correlación de Pearson**")
            grafica(G.fig_correlacion(R["corr"], alto=280))
        st.markdown("**Datos limpios y segmentados (vista anonimizada)**")
        st.dataframe(f, hide_index=True)
        st.download_button("⬇️ Descargar CSV", f.to_csv(index=False).encode("utf-8"),
                           file_name="instalaciones_limpias.csv", mime="text/csv")


# =============================================================================
# NAVEGACIÓN PRINCIPAL
# =============================================================================
with st.sidebar:
    st.markdown("<div class='marca'><div class='logo'>☀️</div><div><b>SolarClean Morelos</b><br>"
                "<small>Proyecto final · INC-2505</small></div></div>", unsafe_allow_html=True)
    st.radio("Modo", ["Presentación", "Dashboard"], key="modo", label_visibility="collapsed")
    st.divider()

if st.session_state.modo == "Presentación":
    modo_presentacion()
else:
    modo_dashboard()

with st.sidebar:
    st.divider()
    st.caption(f"DuckDB {R['version_duckdb']} · setseed({A.SEMILLA}) · {A.N_INSTALACIONES} "
               "instalaciones\n\nDatos simulados con fines académicos.")
