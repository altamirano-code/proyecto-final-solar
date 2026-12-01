# ☀️ SolarClean Morelos · Proyecto final INC-2505

Limpieza inteligente de paneles solares: ¿cada cuánto conviene limpiarlos y vale la pena un recubrimiento antipolvo?

Una sola app de Streamlit con dos modos:
- **🎤 Presentación:** 12 diapositivas (U1 a U6) con el código real, gráficas y explicación.
- **📊 Dashboard:** tablero oscuro e interactivo con historia, filtros, calculadora y plan de acción.

| Archivo | Contenido |
|---|---|
| `analisis.py` | SQL en DuckDB (simulación, vista anonimizada, Tukey, limpieza), prueba t, regresión simple, K-means y economía |
| `graficas.py` | Gráficas interactivas de Plotly con tema oscuro |
| `app.py` | Interfaz (presentación + dashboard) |

## Ejecutar
```bash
pip install -r requirements.txt
streamlit run app.py
```
Antes de presentar, edita `AUTOR`, `NUM_CONTROL` y `URL_APP` al inicio de `app.py`.
