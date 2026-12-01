"""
Proyecto final INC-2505 · Limpieza inteligente de paneles solares
Módulo de análisis: toda la lógica de datos vive aquí y la usan tanto el
modo Presentación como el Dashboard (una sola fuente de verdad).

U1  Situación, datos y ética       -> simulación en DuckDB + vista anonimizada
U2  Estadística descriptiva         -> medidas por zona/tipo + regla de Tukey
U3  Preparación y limpieza          -> imputación por mediana, capping, z-score
U4  Análisis inferencial            -> prueba t (Welch) con IC 95 % + regresión simple
U5  Técnica de exploración          -> K-means con k elegido por coeficiente de silueta
"""
import inspect

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

SEMILLA = 0.42
N_INSTALACIONES = 200
UMBRAL_LIMPIEZA = 85.0      # % de rendimiento por debajo del cual conviene limpiar ya
ALPHA = 0.05

# =============================================================================
# U1 · SIMULACIÓN DE LOS DATOS (DuckDB)
# =============================================================================
# Paso 1: todos los números aleatorios se generan UNA vez y se guardan.
# Así cada columna posterior se calcula con valores fijos y reproducibles.
SQL_BASE = f"""
CREATE OR REPLACE TABLE sim_base AS
SELECT
    i        AS instalacion_id,
    random() AS u_perfil,  random() AS u_dias,
    random() AS u_temp,    random() AS u_irr,
    random() AS u_tipo,    random() AS u_zona,
    random() AS u_ruido,   random() AS u_nulo,
    random() AS u_falla,   random() AS u_giro,
    random() AS u_nom,     random() AS u_ape,
    random() AS u_mun,     random() AS u_tel,
    random() AS u_calle
FROM generate_series(1, {N_INSTALACIONES}) AS t(i);
"""

# Paso 2: la tabla instalaciones_raw se arma en una sola consulta con varias CTE.
# Se guarda en partes para poder explicarla por diapositiva.
SQL_I1_PERFILES = """
CREATE OR REPLACE TABLE instalaciones_raw AS
WITH perfiles AS (
    -- 4 perfiles de operación (para que existan grupos reales):
    -- A limpios, B sucios por polvo, C techos calientes, D sucios y calientes
    SELECT *,
        CASE WHEN u_perfil < 0.30 THEN 'A'
             WHEN u_perfil < 0.55 THEN 'B'
             WHEN u_perfil < 0.80 THEN 'C'
             ELSE 'D' END AS perfil
    FROM sim_base
),
ubicacion AS (
    SELECT *,
        CASE perfil
            -- el polvo de carretera domina en B
            WHEN 'B' THEN CASE WHEN u_zona < 0.8
                               THEN 'Carretera' ELSE 'Rural' END
            -- los techos urbanos calientan en C
            WHEN 'C' THEN CASE WHEN u_zona < 0.8
                               THEN 'Urbana' ELSE 'Carretera' END
            ELSE list_extract(['Urbana', 'Carretera', 'Rural'],
                     CAST(floor(u_zona * 3) AS INTEGER) + 1)
        END AS zona,
        list_extract(['Cuautla', 'Cuernavaca', 'Yautepec', 'Jiutepec',
                      'Ayala', 'Temixco', 'Jojutla', 'Yecapixtla'],
            CAST(floor(u_mun * 8) AS INTEGER) + 1) AS municipio
    FROM perfiles
),"""

SQL_I2_MEDIDAS = """
medidas AS (
    SELECT *,
        ROUND(CASE perfil                      -- días sin limpieza
            WHEN 'A' THEN  1 + u_dias * 14     --  1 a 15
            WHEN 'B' THEN 35 + u_dias * 25     -- 35 a 60
            WHEN 'C' THEN  5 + u_dias * 20     --  5 a 25
            ELSE          40 + u_dias * 20     -- 40 a 60
        END) AS dias,
        ROUND(CASE perfil                      -- temperatura del panel (°C)
            WHEN 'A' THEN 32 + u_temp * 10     -- 32 a 42
            WHEN 'B' THEN 38 + u_temp * 10     -- 38 a 48
            WHEN 'C' THEN 54 + u_temp * 11     -- 54 a 65
            ELSE          52 + u_temp * 13     -- 52 a 65
        END, 1) AS temp,
        ROUND(600 + u_irr * 400) AS irr,       -- 600 a 1000 W/m²
        CASE WHEN u_tipo < 0.5 THEN 'Recubrimiento'
             ELSE 'Estándar' END AS tipo        -- 50 % de cada tipo
    FROM ubicacion
),"""

SQL_I3_RENDIMIENTO = """
rendimiento AS (
    -- Eficiencia = base − polvo − calor + sol + ruido
    SELECT *,
        97.0
        - (CASE zona WHEN 'Urbana'    THEN 0.22
                     WHEN 'Carretera' THEN 0.35
                     ELSE 0.16 END)            -- polvo por día según la zona
          * (CASE WHEN tipo = 'Recubrimiento'
                  THEN 0.45 ELSE 1.0 END)      -- el recubrimiento frena el polvo
          * dias
        - 0.20 * (temp - 25)                   -- el calor resta eficiencia
        + 0.006 * (irr - 800)                  -- más sol, un poco más
        + (u_ruido * 4 - 2)                    -- ruido de ±2 puntos
        AS ef_real
    FROM medidas
),"""

SQL_I4_CLIENTES = """
clientes AS (
    -- Datos personales FICTICIOS del negocio
    SELECT *,
        list_extract(['Farmacia', 'Abarrotes', 'Tortillería',
                      'Ferretería', 'Papelería', 'Cafetería', 'Taller',
                      'Hotel', 'Panadería', 'Lavandería'],
            CAST(floor(u_giro * 10) AS INTEGER) + 1) AS giro,
        list_extract(['López', 'Hernández', 'Martínez', 'García',
                      'Ramírez', 'Flores', 'Sánchez', 'Torres',
                      'Morales', 'Ortiz'],
            CAST(floor(u_ape * 10) AS INTEGER) + 1)  AS apellido,
        list_extract(['María', 'José', 'Guadalupe', 'Juan', 'Rosa',
                      'Luis', 'Ana', 'Carlos', 'Elena', 'Miguel'],
            CAST(floor(u_nom * 10) AS INTEGER) + 1)  AS nombre,
        list_extract(['Morelos', 'Hidalgo', 'Juárez', 'Zapata',
                      'Galeana', 'Reforma', 'Allende', 'Guerrero'],
            CAST(floor(u_calle * 8) AS INTEGER) + 1) AS calle
    FROM rendimiento
)
SELECT
    instalacion_id,
    giro || ' ' || apellido                  AS nombre_negocio,
    nombre || ' ' || apellido                AS propietario,
    '7' || lpad(CAST(CAST(floor(u_tel * 1e9) AS BIGINT)
                     AS VARCHAR), 9, '0')    AS telefono,
    'Calle ' || calle || ' #'
        || CAST(CAST(floor(u_calle * 300) AS INTEGER) + 1 AS VARCHAR)
        || ', ' || municipio                 AS direccion,"""

SQL_I5_ERRORES = """
    -- Variables de operación (lo que mide el monitoreo)
    municipio,
    zona,
    tipo                                     AS tipo_panel,
    CAST(dias AS INTEGER)                    AS dias_sin_limpieza,
    CAST(irr AS INTEGER)                     AS irradiancia_wm2,
    -- Errores insertados A PROPÓSITO
    CASE WHEN u_nulo >= 0.06 AND u_nulo < 0.10
         THEN NULL                           -- 4 %: sensor de temperatura
         ELSE temp END                       AS temperatura_panel_c,
    CASE
        WHEN u_nulo < 0.06 THEN NULL         -- 6 %: inversor sin comunicación
        WHEN u_falla < 0.03                  -- 3 %: inversor apagado (0–4 %)
             THEN ROUND(u_falla / 0.03 * 4, 2)
        WHEN u_falla > 0.97                  -- 3 %: lectura imposible (105–140 %)
             THEN ROUND(105 + (u_falla - 0.97) / 0.03 * 35, 2)
        ELSE ROUND(ef_real, 2)
    END                                      AS eficiencia_pct
FROM clientes
ORDER BY instalacion_id;
"""

SQL_INSTALACIONES = (SQL_I1_PERFILES + SQL_I2_MEDIDAS + SQL_I3_RENDIMIENTO
                     + SQL_I4_CLIENTES + SQL_I5_ERRORES)

# Paso 3 (ética): el análisis NUNCA lee la tabla con PII, solo esta vista.
SQL_VISTA_SEGURA = """
CREATE OR REPLACE VIEW instalaciones_seguras AS
SELECT
    -- Seudónimo: hash MD5 del id + una "sal" secreta
    substr(md5(CAST(instalacion_id AS VARCHAR)
               || 'sal-PI-final-2026'), 1, 10) AS id_anonimo,
    municipio,              -- solo el municipio, no la dirección
    zona, tipo_panel, dias_sin_limpieza, irradiancia_wm2,
    temperatura_panel_c, eficiencia_pct
    -- nombre_negocio, propietario, telefono y direccion
    -- NO se incluyen
FROM instalaciones_raw;
"""

# Demostración del enmascaramiento (para mostrar en la presentación)
SQL_ENMASCARADO = """
SELECT
    substr(md5(CAST(instalacion_id AS VARCHAR)
               || 'sal-PI-final-2026'), 1, 10) AS id_anonimo,
    left(nombre_negocio, 1) || '*******'           AS negocio,
    '***-***-' || right(telefono, 4)               AS telefono,
    municipio
FROM instalaciones_raw
ORDER BY instalacion_id
LIMIT 5;
"""

# =============================================================================
# U2 · ESTADÍSTICA DESCRIPTIVA Y ANOMALÍAS (regla de Tukey)
# =============================================================================
SQL_DESC_CRUDA = """
SELECT
    COUNT(*)                                        AS registros,
    COUNT(eficiencia_pct)                           AS con_valor,
    COUNT(*) - COUNT(eficiencia_pct)                AS nulos_eficiencia,
    COUNT(*) - COUNT(temperatura_panel_c)           AS nulos_temperatura,
    ROUND(AVG(eficiencia_pct), 2)                   AS media,
    ROUND(MEDIAN(eficiencia_pct), 2)                AS mediana,
    ROUND(STDDEV_SAMP(eficiencia_pct), 2)           AS desv_est,
    ROUND(MIN(eficiencia_pct), 2)                   AS minimo,
    ROUND(MAX(eficiencia_pct), 2)                   AS maximo,
    ROUND(MAX(eficiencia_pct) - MIN(eficiencia_pct), 2) AS rango
FROM instalaciones_seguras;
"""

SQL_TUKEY = """
WITH cuartiles AS (
    SELECT quantile_cont(eficiencia_pct, 0.25) AS q1,
           quantile_cont(eficiencia_pct, 0.75) AS q3
    FROM instalaciones_seguras
),
limites AS (
    SELECT q1, q3, q3 - q1 AS iqr,
           q1 - 1.5 * (q3 - q1) AS lim_inf,
           q3 + 1.5 * (q3 - q1) AS lim_sup
    FROM cuartiles
)
SELECT s.id_anonimo, s.zona, s.tipo_panel, s.dias_sin_limpieza, s.eficiencia_pct,
       l.lim_inf, l.lim_sup,
       CASE
           WHEN s.eficiencia_pct <= 5  THEN 'Inversor apagado o en falla'
           WHEN s.eficiencia_pct > 100 THEN 'Lectura imposible (> 100 %)'
           WHEN s.eficiencia_pct < l.lim_inf THEN 'Rendimiento real muy bajo'
           ELSE 'Rendimiento real muy alto'
       END AS tipo_anomalia
FROM instalaciones_seguras s, limites l
WHERE s.eficiencia_pct < l.lim_inf OR s.eficiencia_pct > l.lim_sup
ORDER BY s.eficiencia_pct;
"""

SQL_LIMITES_U2 = """
SELECT quantile_cont(eficiencia_pct, 0.25) AS q1,
       quantile_cont(eficiencia_pct, 0.75) AS q3
FROM instalaciones_seguras;
"""


def sql_descriptiva_por(grupo: str) -> str:
    """Medidas de tendencia central y dispersión por subgrupo (datos ya limpios)."""
    return f"""
SELECT {grupo},
       COUNT(*)                                          AS n,
       ROUND(AVG(eficiencia_limpia), 2)                  AS media,
       ROUND(MEDIAN(eficiencia_limpia), 2)               AS mediana,
       ROUND(STDDEV_SAMP(eficiencia_limpia), 2)          AS desv_est,
       ROUND(MIN(eficiencia_limpia), 2)                  AS minimo,
       ROUND(MAX(eficiencia_limpia), 2)                  AS maximo,
       ROUND(MAX(eficiencia_limpia) - MIN(eficiencia_limpia), 2) AS rango,
       ROUND(AVG(dias_sin_limpieza), 1)                  AS dias_promedio
FROM datos_limpios
GROUP BY {grupo}
ORDER BY mediana;
"""


SQL_DESC_ZONA = sql_descriptiva_por("zona")
SQL_DESC_TIPO = sql_descriptiva_por("tipo_panel")

# =============================================================================
# U3 · PREPARACIÓN Y LIMPIEZA (imputación por mediana -> capping -> z-score)
# =============================================================================
SQL_L1_IMPUTACION = """
CREATE OR REPLACE TABLE datos_limpios AS
WITH paso1_imputacion AS (
    -- Si el valor es NULL, COALESCE toma la mediana
    SELECT *,
        COALESCE(eficiencia_pct,
            (SELECT MEDIAN(eficiencia_pct)
             FROM instalaciones_seguras))      AS ef_imputada,
        COALESCE(temperatura_panel_c,
            (SELECT MEDIAN(temperatura_panel_c)
             FROM instalaciones_seguras))      AS temp_imputada
    FROM instalaciones_seguras
),"""

SQL_L2_CAPPING = """
paso2_limites AS (
    -- Límites de Tukey, acotados al rango físico (0 % a 100 %)
    SELECT
        GREATEST(quantile_cont(ef_imputada, 0.25) - 1.5 *
                 (quantile_cont(ef_imputada, 0.75)
                  - quantile_cont(ef_imputada, 0.25)), 0)   AS lim_inf,
        LEAST(quantile_cont(ef_imputada, 0.75) + 1.5 *
              (quantile_cont(ef_imputada, 0.75)
               - quantile_cont(ef_imputada, 0.25)), 100)    AS lim_sup
    FROM paso1_imputacion
),
paso3_capping AS (
    SELECT i.*, l.lim_inf, l.lim_sup,
        CASE WHEN i.ef_imputada > l.lim_sup THEN ROUND(l.lim_sup, 2)
             WHEN i.ef_imputada < l.lim_inf THEN ROUND(l.lim_inf, 2)
             ELSE i.ef_imputada END                         AS ef_limpia,
        CASE WHEN i.eficiencia_pct IS NULL
                  THEN 'Imputado: eficiencia'
             WHEN i.ef_imputada > l.lim_sup
                  THEN 'Ajustado (outlier superior)'
             WHEN i.ef_imputada < l.lim_inf
                  THEN 'Ajustado (outlier inferior)'
             WHEN i.temperatura_panel_c IS NULL
                  THEN 'Imputado: temperatura'
             ELSE 'Sin cambio' END                          AS diagnostico
    FROM paso1_imputacion i, paso2_limites l
)"""

SQL_L3_ZSCORE = """
SELECT
    id_anonimo, municipio, zona, tipo_panel,
    dias_sin_limpieza, irradiancia_wm2,
    temp_imputada   AS temperatura_c,
    eficiencia_pct  AS eficiencia_original,
    ef_limpia       AS eficiencia_limpia,
    diagnostico, lim_inf, lim_sup,
    -- Z-score: (valor − media) / desviación estándar
    (dias_sin_limpieza - AVG(dias_sin_limpieza) OVER ())
        / STDDEV_SAMP(dias_sin_limpieza) OVER ()      AS z_dias,
    (temp_imputada - AVG(temp_imputada) OVER ())
        / STDDEV_SAMP(temp_imputada) OVER ()          AS z_temp
FROM paso3_capping;
"""

SQL_LIMPIEZA = SQL_L1_IMPUTACION + SQL_L2_CAPPING + SQL_L3_ZSCORE


# =============================================================================
# EJECUCIÓN SQL
# =============================================================================
def generar_base() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    con.execute(f"SELECT setseed({SEMILLA});")
    con.execute(SQL_BASE)
    con.execute(SQL_INSTALACIONES)
    con.execute(SQL_VISTA_SEGURA)
    con.execute(SQL_LIMPIEZA)
    return con


def consultas(con) -> dict:
    """Todas las tablas que salen de DuckDB hacia pandas."""
    q = lambda sql: con.execute(sql).df()
    t = {
        "pii_muestra": q("SELECT instalacion_id, nombre_negocio, propietario, telefono, direccion, "
                         "municipio FROM instalaciones_raw ORDER BY instalacion_id LIMIT 5"),
        "enmascarado": q(SQL_ENMASCARADO),
        "seguras": q("SELECT * FROM instalaciones_seguras"),
        "desc_cruda": q(SQL_DESC_CRUDA),
        "anomalias": q(SQL_TUKEY),
        "limites_u2": q(SQL_LIMITES_U2),
        "limpios": q("SELECT * FROM datos_limpios"),
        "desc_zona": q(SQL_DESC_ZONA),
        "desc_tipo": q(SQL_DESC_TIPO),
        "version_duckdb": duckdb.__version__,
    }
    return t


# =============================================================================
# U4 · ANÁLISIS INFERENCIAL
# =============================================================================
def prueba_t(df: pd.DataFrame, col: str = "eficiencia_limpia") -> dict:
    """H0: mu_rec - mu_est <= 0   vs   H1: mu_rec - mu_est > 0  (Welch, cola derecha)."""
    rec = df.loc[df["tipo_panel"] == "Recubrimiento", col].dropna()
    est = df.loc[df["tipo_panel"] == "Estándar", col].dropna()
    t_stat, p = stats.ttest_ind(rec, est, equal_var=False, alternative="greater")
    diff = rec.mean() - est.mean()
    v1, v2 = rec.var(ddof=1) / len(rec), est.var(ddof=1) / len(est)
    se = np.sqrt(v1 + v2)
    gl = (v1 + v2) ** 2 / (v1 ** 2 / (len(rec) - 1) + v2 ** 2 / (len(est) - 1))
    t_crit = stats.t.ppf(1 - ALPHA / 2, gl)
    # Verificación de supuestos
    sh_rec = stats.shapiro(rec).pvalue
    sh_est = stats.shapiro(est).pvalue
    lev = stats.levene(rec, est).pvalue
    return {
        "n_rec": len(rec), "n_est": len(est),
        "media_rec": rec.mean(), "media_est": est.mean(),
        "sd_rec": rec.std(ddof=1), "sd_est": est.std(ddof=1),
        "diff": diff, "t": float(t_stat), "p": float(p), "gl": float(gl),
        "ic_inf": diff - t_crit * se, "ic_sup": diff + t_crit * se,
        "shapiro_rec": float(sh_rec), "shapiro_est": float(sh_est), "levene": float(lev),
        "rechaza_h0": bool(p < ALPHA),
    }


def regresion_simple(df: pd.DataFrame, x: str = "dias_sin_limpieza",
                     y: str = "eficiencia_limpia") -> dict:
    """Eficiencia = b0 + b1 * días sin limpieza  (mínimos cuadrados)."""
    d = df[[x, y]].dropna()
    r = stats.linregress(d[x], d[y])
    t_crit = stats.t.ppf(1 - ALPHA / 2, len(d) - 2)       # para el IC 95 %
    residuos = d[y] - (r.intercept + r.slope * d[x])
    return {
        "n": len(d), "b0": r.intercept, "b1": r.slope,
        "r": r.rvalue, "r2": r.rvalue ** 2, "p": r.pvalue,
        "b1_inf": r.slope - t_crit * r.stderr,
        "b1_sup": r.slope + t_crit * r.stderr,
        "shapiro_residuos": float(stats.shapiro(residuos).pvalue),
        "rmse": float(np.sqrt(np.mean(residuos ** 2))),
    }


def correlaciones(df: pd.DataFrame) -> pd.DataFrame:
    cols = {"dias_sin_limpieza": "Días sin limpieza", "temperatura_c": "Temperatura",
            "irradiancia_wm2": "Irradiancia", "eficiencia_limpia": "Eficiencia"}
    return df[list(cols)].corr(method="pearson").rename(index=cols, columns=cols)


# =============================================================================
# U5 · K-MEANS CON SELECCIÓN DE k POR COEFICIENTE DE SILUETA
# =============================================================================
SEGMENTOS = {
    # (sucio, caliente): (nombre, emoji, acción)  -> {T} se llena con el intervalo óptimo
    (False, False): ("Limpios y frescos",
                     "Mantener el calendario actual y solo monitorear cada mes."),
    (True, False): ("Sucios por polvo",
                    "Limpiar esta semana y repetir cada {T} días; prioridad para el recubrimiento."),
    (False, True): ("Calientes con baja producción",
                    "Limpiar no basta: revisar ventilación y separación del panel con el techo."),
    (True, True): ("Críticos: sucios y calientes",
                   "Prioridad 1: limpieza inmediata e inspección térmica del montaje."),
}


def elegir_k(X: np.ndarray, k_min: int = 2, k_max: int = 8) -> pd.DataFrame:
    """Prueba varios k y calcula el coeficiente de silueta de cada uno."""
    filas = []
    for k in range(k_min, k_max + 1):
        modelo = KMeans(n_clusters=k, n_init=10, random_state=42)
        etiquetas = modelo.fit_predict(X)
        filas.append({"k": k, "silueta": silhouette_score(X, etiquetas)})
    return pd.DataFrame(filas)


def nombrar_segmentos(datos: pd.DataFrame) -> pd.DataFrame:
    """Nombra cada grupo comparando su centroide con el promedio general."""
    prom_dias = datos["dias_sin_limpieza"].mean()
    prom_temp = datos["temperatura_c"].mean()
    filas, usados = [], {}
    for c, g in datos.groupby("cluster"):
        sucio = g["dias_sin_limpieza"].mean() > prom_dias
        caliente = g["temperatura_c"].mean() > prom_temp
        nombre, accion = SEGMENTOS[(sucio, caliente)]
        usados[nombre] = usados.get(nombre, 0) + 1
        if usados[nombre] > 1:
            nombre = f"{nombre} ({usados[nombre]})"
        filas.append({
                        "cluster": c, "segmento": nombre, "emoji": "", "accion": accion,
            "n": len(g), "pct": 100 * len(g) / len(datos),
            "dias": g["dias_sin_limpieza"].mean(),
            "temperatura": g["temperatura_c"].mean(),
            "eficiencia": g["eficiencia_limpia"].mean(),
            "pct_recubrimiento": 100 * (g["tipo_panel"] == "Recubrimiento").mean(),
            "zona_principal": g["zona"].mode().iat[0],
            "silueta": g["silueta_ind"].mean(),
        })
    seg = pd.DataFrame(filas)
    return seg.sort_values("eficiencia", ascending=False).reset_index(drop=True)


def kmeans_segmentos(df: pd.DataFrame) -> dict:
    """Agrupa por condiciones de operación: días sin limpiar y temperatura (z-score)."""
    X = df[["z_dias", "z_temp"]].to_numpy()
    sil = elegir_k(X)
    k_opt = int(sil.loc[sil["silueta"].idxmax(), "k"])

    modelo = KMeans(n_clusters=k_opt, n_init=10, random_state=42).fit(X)
    datos = df.copy()
    datos["cluster"] = modelo.labels_
    datos["silueta_ind"] = silhouette_samples(X, modelo.labels_)

    seg = nombrar_segmentos(datos)
    datos = datos.merge(seg[["cluster", "segmento"]], on="cluster")
    criticos = seg[seg["segmento"].str.startswith("Críticos")]
    prioritario = criticos.iloc[0] if len(criticos) else seg.iloc[-1]
    
    return {"silueta": sil, "k": k_opt, "silueta_k": float(sil["silueta"].max()),
        "datos": datos, "segmentos": seg,
        "prioritario": prioritario["segmento"],
        "negativos": int((datos["silueta_ind"] < 0).sum())}


# =============================================================================
# RECOMENDACIÓN ECONÓMICA (¿cada cuánto limpiar? ¿conviene el recubrimiento?)
# =============================================================================
def economia(perdida_pp_dia: float, costo_limpieza: float, kwh_dia: float, tarifa: float) -> dict:
    """
    Si la eficiencia cae 'a' puntos porcentuales por día, el dinero perdido en un ciclo
    de T días es a/100 * E * p * T^2 / 2. Costo anual = 365/T * (C + a/100*E*p*T^2/2).
    El mínimo está en T* = sqrt(2C / (a/100 * E * p)).
    """
    a = max(perdida_pp_dia, 1e-4) / 100
    k = a * kwh_dia * tarifa                       # pesos perdidos por día, por cada día sucio
    t_opt = np.sqrt(2 * costo_limpieza / k)
    costo_anual = 365 * np.sqrt(2 * costo_limpieza * k)
    return {"t_opt": float(t_opt), "costo_anual": float(costo_anual),
            "limpiezas_anio": float(365 / t_opt)}


def comparar_recubrimiento(reg_tipo: dict, costo_limpieza: float, kwh_dia: float,
                           tarifa: float, costo_recubrimiento: float) -> dict:
    est = economia(-reg_tipo["Estándar"]["b1"], costo_limpieza, kwh_dia, tarifa)
    rec = economia(-reg_tipo["Recubrimiento"]["b1"], costo_limpieza, kwh_dia, tarifa)
    ahorro = est["costo_anual"] - rec["costo_anual"]
    retorno = costo_recubrimiento / ahorro if ahorro > 0 else float("inf")
    return {"est": est, "rec": rec, "ahorro_anual": ahorro, "anios_retorno": retorno}


# =============================================================================
# PIPELINE COMPLETO
# =============================================================================
def analizar(t: dict) -> dict:
    seguras, limpios = t["seguras"], t["limpios"]
    cruda = seguras.dropna(subset=["eficiencia_pct"]).rename(columns={"eficiencia_pct": "ef"})
    cruda_ok = cruda.dropna(subset=["temperatura_panel_c"])

    res = dict(t)
    res["t"] = prueba_t(limpios)
    res["t_cruda"] = prueba_t(cruda, col="ef")
    res["reg"] = regresion_simple(limpios)
    res["reg_cruda"] = regresion_simple(cruda, y="ef")
    res["reg_tipo"] = {tp: regresion_simple(g) for tp, g in limpios.groupby("tipo_panel")}
    res["corr"] = correlaciones(limpios)
    res["km"] = kmeans_segmentos(limpios)

    # U3 · Antes y después de la limpieza
    antes, despues = cruda["ef"], limpios["eficiencia_limpia"]
    res["antes_despues"] = pd.DataFrame({
        "Medida": ["Registros usados", "Media (%)", "Mediana (%)", "Desv. estándar",
                   "Mínimo (%)", "Máximo (%)", "Diferencia recubrimiento − estándar (pp)",
                   "p-valor de la prueba t", "r de Pearson (días vs. eficiencia)"],
        "Antes (datos crudos)": [len(antes), antes.mean(), antes.median(), antes.std(),
                                 antes.min(), antes.max(), res["t_cruda"]["diff"],
                                 res["t_cruda"]["p"], res["reg_cruda"]["r"]],
        "Después (datos limpios)": [len(despues), despues.mean(), despues.median(), despues.std(),
                                    despues.min(), despues.max(), res["t"]["diff"],
                                    res["t"]["p"], res["reg"]["r"]],
    })
    res["conteo_diagnostico"] = limpios["diagnostico"].value_counts().rename_axis("diagnostico") \
        .reset_index(name="registros")
    res["n_cruda_completa"] = len(cruda_ok)
    return res


def cargar_todo() -> dict:
    return analizar(consultas(generar_base()))


def codigo(funcion) -> str:
    """Código fuente real de una función, para mostrarlo en la presentación."""
    return inspect.getsource(funcion)
