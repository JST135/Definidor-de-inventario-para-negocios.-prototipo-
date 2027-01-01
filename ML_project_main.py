from pathlib import Path
import sqlite3
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

try:
    from keras.callbacks import EarlyStopping
    from keras.layers import Dense, LSTM
    from keras.models import Sequential
    LSTM_DISPONIBLE = True
except Exception:
    LSTM_DISPONIBLE = False

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DB_FILE = str(BASE_DIR / "users_data.db")

COLUMNAS_PLANTILLA = ["Fecha", "Producto", "Ventas", "Stock", "Demora", "Precio"]


def ruta_recurso(nombre: str) -> str | None:
    candidatos = [
        BASE_DIR / nombre,
        BASE_DIR / "assets" / nombre,
        BASE_DIR / "images" / nombre,
        Path.cwd() / nombre,
    ]
    for ruta in candidatos:
        if ruta.exists():
            return str(ruta)
    return None


POSIBLES_VENTAS = [
    "ventas", "sales", "ventas_ultimos_7d", "salesquantity", "quantity_sold",
    "totalsales", "totalquantity", "quantity", "demand", "demanda",
    "expected_sales", "historical_sales", "units_sold", "unitssold",
    "revenue", "amount", "order_quantity", "orderquantity",
]

POSIBLES_FECHAS = [
    "fecha", "date", "datetime", "timestamp", "time", "order_date",
    "purchase_date", "sale_date", "transaction_date", "ship_date",
    "invoice_date", "delivery_date", "sales_date", "report_date",
]

POSIBLES_STOCK = [
    "stock_actual", "stock", "stock_inicial", "inventory_level",
    "stock_level", "stockquantity", "inventario",
]

POSIBLES_DEMORA = [
    "lead_time_dias", "lead_time", "demora_dias", "tiempo_entrega",
]

POSIBLES_PRECIO = [
    "precio_usd", "precio", "price", "unit_price", "costo_unitario",
]

POSIBLES_PRODUCTO = [
    "producto", "product", "item", "articulo", "nombre", "sku",
]

MODELOS_IA = [
    "Random Forest",
    "Regresión Lineal",
    "ARIMA",
    "LSTM",
]

OPCIONES_PRIORIDAD = [
    "Urgente",
    "Vigilar",
    "No pedir",
]

icono_app = ruta_recurso("icon2.png") or ruta_recurso("logo1.png") or "📦"

st.set_page_config(
    page_title="Definidor de Inventario",
    page_icon=icono_app,
    layout="wide",
    initial_sidebar_state="expanded",
)

if "show_data" not in st.session_state:
    st.session_state.show_data = False
if "evaluated" not in st.session_state:
    st.session_state.evaluated = False


def normalizar_nombre(col: str) -> str:
    return col.strip().lower().replace(" ", "_").replace("-", "_")


def detectar_columna(columnas: list[str], candidatos: list[str]) -> str | None:
    mapa = {normalizar_nombre(c): c for c in columnas}
    for cand in candidatos:
        clave = normalizar_nombre(cand)
        if clave in mapa:
            return mapa[clave]
    return None


def parsear_fechas_seguro(serie: pd.Series) -> tuple[pd.Series, int]:
    texto = serie.astype(str).str.strip()
    fechas_iso = pd.to_datetime(texto, format="%Y-%m-%d", errors="coerce")
    faltan = fechas_iso.isna()
    if faltan.any():
        fechas_iso.loc[faltan] = pd.to_datetime(
            texto.loc[faltan], dayfirst=True, errors="coerce"
        )
    descartadas = int(fechas_iso.isna().sum())
    return fechas_iso, descartadas


def limpiar_y_validar_dataset(df_origen: pd.DataFrame) -> tuple[pd.DataFrame, dict, bool, int]:
    df = df_origen.copy()
    col_ventas = detectar_columna(list(df.columns), POSIBLES_VENTAS)
    col_fecha = detectar_columna(list(df.columns), POSIBLES_FECHAS)
    col_stock = detectar_columna(list(df.columns), POSIBLES_STOCK)
    col_demora = detectar_columna(list(df.columns), POSIBLES_DEMORA)
    col_precio = detectar_columna(list(df.columns), POSIBLES_PRECIO)
    col_prod = detectar_columna(list(df.columns), POSIBLES_PRODUCTO)

    renombres = {}
    if col_ventas and col_ventas != "Ventas":
        renombres[col_ventas] = "Ventas"
    if col_fecha and col_fecha != "Fecha":
        renombres[col_fecha] = "Fecha"
    if col_stock and col_stock != "Stock":
        renombres[col_stock] = "Stock"
    if col_demora and col_demora != "Demora":
        renombres[col_demora] = "Demora"
    if col_precio and col_precio != "Precio":
        renombres[col_precio] = "Precio"
    if col_prod and col_prod != "Producto":
        renombres[col_prod] = "Producto"
    if renombres:
        df.rename(columns=renombres, inplace=True)

    hay_negativos = False
    fechas_descartadas = 0

    if "Ventas" in df.columns:
        ventas_num = pd.to_numeric(df["Ventas"], errors="coerce")
        if (ventas_num.dropna() < 0).any():
            hay_negativos = True
        df["Ventas"] = ventas_num.fillna(0).clip(lower=0)

    if "Fecha" in df.columns:
        df["Fecha"], fechas_descartadas = parsear_fechas_seguro(df["Fecha"])
        df = df.dropna(subset=["Fecha"]).sort_values("Fecha").reset_index(drop=True)

    if "Stock" in df.columns:
        stock_num = pd.to_numeric(df["Stock"], errors="coerce")
        if (stock_num.dropna() < 0).any():
            hay_negativos = True
        df["Stock"] = stock_num.fillna(0).clip(lower=0)

    if "Demora" in df.columns:
        demora_num = pd.to_numeric(df["Demora"], errors="coerce")
        if (demora_num.dropna() < 0).any():
            hay_negativos = True
        df["Demora"] = demora_num.fillna(7).clip(lower=0)

    if "Precio" in df.columns:
        precio_num = pd.to_numeric(df["Precio"], errors="coerce")
        if (precio_num.dropna() < 0).any():
            hay_negativos = True
        df["Precio"] = precio_num.fillna(0).clip(lower=0)

    info = {
        "tiene_ventas": "Ventas" in df.columns,
        "tiene_fecha": "Fecha" in df.columns,
        "tiene_stock": "Stock" in df.columns,
        "tiene_demora": "Demora" in df.columns,
        "tiene_precio": "Precio" in df.columns,
        "tiene_producto": "Producto" in df.columns,
    }
    return df, info, hay_negativos, fechas_descartadas


def construir_serie_diaria(df_prod: pd.DataFrame) -> pd.Series:
    diaria = df_prod.groupby("Fecha", as_index=True)["Ventas"].sum().sort_index()
    if len(diaria) >= 2:
        rango_completo = pd.date_range(diaria.index.min(), diaria.index.max(), freq="D")
        diaria = diaria.reindex(rango_completo, fill_value=0.0)
    return diaria.astype(float)


def _features_calendario(fechas: pd.DatetimeIndex, inicio_t: int) -> pd.DataFrame:
    t = np.arange(inicio_t, inicio_t + len(fechas), dtype=float)
    dow = fechas.dayofweek.to_numpy(dtype=float)
    return pd.DataFrame({
        "t": t,
        "dow_sin": np.sin(2 * np.pi * dow / 7.0),
        "dow_cos": np.cos(2 * np.pi * dow / 7.0),
        "es_finde": (dow >= 4).astype(float),
    })


def pronosticar_serie_ia(
    serie_diaria: pd.Series,
    fechas_futuras: pd.DatetimeIndex,
    modelo_elegido: str,
) -> tuple[np.ndarray, str | None]:
    n = len(serie_diaria)
    dias_futuros = len(fechas_futuras)
    valores = serie_diaria.to_numpy(dtype=float)
    prom_reciente = float(np.mean(valores[-min(7, n):])) if n else 0.0

    if n < 3 or np.unique(valores).size <= 1:
        return np.full(dias_futuros, max(prom_reciente, 0.0)), "Pocos datos variados; se usó el promedio reciente."

    if modelo_elegido == "Regresión Lineal":
        X_hist = _features_calendario(serie_diaria.index, 0)
        X_fut = _features_calendario(fechas_futuras, n)
        modelo = LinearRegression()
        modelo.fit(X_hist, valores)
        return np.clip(modelo.predict(X_fut), 0, None), None

    if modelo_elegido == "Random Forest":
        X_hist = _features_calendario(serie_diaria.index, 0)
        X_fut = _features_calendario(fechas_futuras, n)
        modelo = RandomForestRegressor(n_estimators=150, random_state=42)
        modelo.fit(X_hist, valores)
        return np.clip(modelo.predict(X_fut), 0, None), None

    if modelo_elegido == "ARIMA":
        try:
            orden = (2, 1, 1) if n >= 14 else (1, 1, 0)
            ajuste = ARIMA(serie_diaria, order=orden).fit()
            pron = ajuste.forecast(steps=dias_futuros)
            return np.clip(np.asarray(pron, dtype=float), 0, None), None
        except Exception as e:
            return np.full(dias_futuros, max(prom_reciente, 0.0)), f"ARIMA usó respaldo ({e})."

    if modelo_elegido == "LSTM":
        if not LSTM_DISPONIBLE:
            return np.full(dias_futuros, max(prom_reciente, 0.0)), "Keras no disponible; se usó promedio reciente."
        pasos = min(7, max(n - 2, 1))
        if n <= pasos + 1:
            return np.full(dias_futuros, max(prom_reciente, 0.0)), "Pocos datos para LSTM; se usó promedio reciente."
        try:
            scaler = MinMaxScaler(feature_range=(0, 1))
            esc = scaler.fit_transform(valores.reshape(-1, 1))
            X_seq, y_seq = [], []
            for i in range(len(esc) - pasos):
                X_seq.append(esc[i : i + pasos, 0])
                y_seq.append(esc[i + pasos, 0])
            X_arr = np.array(X_seq).reshape((-1, pasos, 1))
            y_arr = np.array(y_seq)

            modelo_lstm = Sequential([
                LSTM(24, return_sequences=False, input_shape=(pasos, 1)),
                Dense(1),
            ])
            modelo_lstm.compile(optimizer="adam", loss="mse")
            es = EarlyStopping(monitor="loss", patience=2, restore_best_weights=True)
            modelo_lstm.fit(X_arr, y_arr, epochs=12, batch_size=min(16, len(X_arr)), verbose=0, callbacks=[es])

            ventana = esc[-pasos:].copy()
            fut_esc = []
            for _ in range(dias_futuros):
                sig = float(modelo_lstm.predict(ventana.reshape((1, pasos, 1)), verbose=0)[0, 0])
                fut_esc.append(sig)
                ventana = np.roll(ventana, -1)
                ventana[-1] = sig
            pred = scaler.inverse_transform(np.array(fut_esc).reshape(-1, 1)).flatten()
            return np.clip(pred, 0, None), None
        except Exception as e:
            return np.full(dias_futuros, max(prom_reciente, 0.0)), f"LSTM usó respaldo ({e})."

    return np.full(dias_futuros, max(prom_reciente, 0.0)), None


def clasificar_estado_y_prioridad(
    stock_disp: float,
    aviso_minimo: float,
    pedir_sugerido: float,
    demanda_horizonte: float,
    demanda_semanal_ia: float,
    limite_exceso: float,
) -> tuple[str, str]:
    es_exceso = (demanda_semanal_ia > 0 and stock_disp > demanda_semanal_ia * limite_exceso) or (
        demanda_semanal_ia == 0 and stock_disp > 0
    )
    if es_exceso and pedir_sugerido <= 0:
        return "Exceso", "No pedir"
    if stock_disp <= aviso_minimo or pedir_sugerido >= max(demanda_horizonte * 0.5, 1):
        return "Falta", "Urgente"
    if pedir_sugerido > 0:
        return "Falta", "Urgente"
    return "Normal", "Vigilar"


def evaluar_dataset_con_ia(
    df: pd.DataFrame,
    info: dict,
    modelo_elegido: str,
    dias_futuros: int,
    colchon_pct: float,
    limite_exceso: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.Series], list[str]]:
    fecha_max = df["Fecha"].max()
    fechas_futuras = pd.date_range(start=fecha_max + pd.Timedelta(days=1), periods=dias_futuros, freq="D")

    if info["tiene_producto"]:
        productos = sorted(df["Producto"].astype(str).unique().tolist())
        grupos = [(prod, df[df["Producto"].astype(str) == prod]) for prod in productos]
    else:
        grupos = [("Total", df)]

    filas_decision = []
    pronosticos_por_item: dict[str, pd.Series] = {}
    avisos = []

    for nombre_item, sub_df in grupos:
        serie_diaria = construir_serie_diaria(sub_df)
        pred_fut, aviso = pronosticar_serie_ia(serie_diaria, fechas_futuras, modelo_elegido)
        if aviso:
            avisos.append(f"{nombre_item}: {aviso}")

        serie_fut = pd.Series(pred_fut, index=fechas_futuras, name=nombre_item)
        pronosticos_por_item[nombre_item] = serie_fut

        demanda_horizonte = float(np.sum(pred_fut))
        demanda_diaria_ia = demanda_horizonte / max(dias_futuros, 1)

        stock_disp = float(sub_df["Stock"].iloc[-1]) if info["tiene_stock"] else 0.0
        demora = float(sub_df["Demora"].mean()) if info["tiene_demora"] else 7.0
        precio = float(sub_df["Precio"].iloc[-1]) if info["tiene_precio"] else 0.0

        extra_demora = demanda_diaria_ia * demora * colchon_pct
        aviso_minimo = (demanda_diaria_ia * demora) + extra_demora
        pedir = int(max(round(demanda_horizonte + extra_demora - stock_disp), 0))

        demanda_semanal_ia = demanda_diaria_ia * 7.0
        estado, prioridad = clasificar_estado_y_prioridad(
            stock_disp=stock_disp,
            aviso_minimo=aviso_minimo,
            pedir_sugerido=pedir,
            demanda_horizonte=demanda_horizonte,
            demanda_semanal_ia=demanda_semanal_ia,
            limite_exceso=limite_exceso,
        )

        unidades_vendidas_estimadas = int(round(demanda_horizonte))
        dinero_ganado = round(unidades_vendidas_estimadas * precio, 2) if info["tiene_precio"] else 0.0

        fila = {
            "Producto": nombre_item,
            "Tienes hoy": int(round(stock_disp)),
            "Tarda en llegar (días)": int(round(demora)),
            "Unidades/día (IA)": int(round(demanda_diaria_ia)),
            f"Vas a vender en {dias_futuros}d": unidades_vendidas_estimadas,
            "Pedir hoy": pedir,
            "Estado": estado,
            "Prioridad": prioridad,
        }
        if info["tiene_precio"]:
            fila["Dinero ganado (USD)"] = dinero_ganado
            fila["Costo pedido (USD)"] = round(pedir * precio, 2)
        filas_decision.append(fila)

    tabla_decisiones = pd.DataFrame(filas_decision)

    df_pronostico = pd.DataFrame({"Fecha futura": fechas_futuras.strftime("%Y-%m-%d")})
    for nombre_item, serie_fut in pronosticos_por_item.items():
        df_pronostico[nombre_item] = np.round(serie_fut.to_numpy(), 0).astype(int)
    if len(pronosticos_por_item) > 1:
        df_pronostico["Total"] = np.round(
            sum(s.to_numpy() for s in pronosticos_por_item.values()), 0
        ).astype(int)

    return tabla_decisiones, df_pronostico, pronosticos_por_item, avisos


def mostrar_preguntas():
    st.title("Consultas")
    categoria = st.selectbox(
        "Tema",
        ["Consulta general", "Modelos de IA", "Inventario y alertas", "Soporte técnico"],
    )
    pregunta = st.text_area("Consulta")
    correo = st.text_input("Correo")

    if st.button("Guardar consulta"):
        if pregunta.strip():
            conn = sqlite3.connect(DB_FILE)
            cur = conn.cursor()
            cur.execute(
                "CREATE TABLE IF NOT EXISTS questions (id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT, question TEXT, email TEXT)"
            )
            cur.execute(
                "INSERT INTO questions (category, question, email) VALUES (?, ?, ?)",
                (categoria, pregunta.strip(), correo.strip()),
            )
            conn.commit()
            conn.close()
            st.success("Consulta registrada.")
        else:
            st.error("Escribe una consulta antes de guardar.")


def mostrar_acerca_de():
    st.title("Metodología")
    video_idea = ruta_recurso("animation-of-brainstorming-idea-business.mp4")
    if video_idea:
        st.video(video_idea, start_time=0, autoplay=True, loop=True, muted=True)

    video_estrategia = ruta_recurso("an animation of a business strategy.mp4")
    if video_estrategia:
        st.subheader("Reposición")
        st.video(video_estrategia, start_time=0, autoplay=True, loop=True, muted=True)


def app_principal():
    logo_path = ruta_recurso("logo2.png") or ruta_recurso("logo1.png")
    banner_path = ruta_recurso("banner3.jpeg")

    col_logo, col_titulo = st.columns([1, 8])
    with col_logo:
        if logo_path:
            st.image(logo_path, width=90)
    with col_titulo:
        st.title("Definidor de Inventario")

    if banner_path:
        st.image(banner_path, use_column_width=True)  # type: ignore[call-overload]

    csv_plantilla = (",".join(COLUMNAS_PLANTILLA) + "\n").encode("utf-8")
    col_tpl, col_ref = st.columns([1, 1])
    with col_tpl:
        st.download_button(
            "Descargar plantilla CSV",
            data=csv_plantilla,
            file_name="plantilla_inventario.csv",
            mime="text/csv",
        )
    with col_ref:
        if st.button("Ver ejemplo" if not st.session_state.show_data else "Ocultar ejemplo"):
            st.session_state.show_data = not st.session_state.show_data

    if st.session_state.show_data:
        st.dataframe(
            pd.DataFrame({
                "Fecha": ["2026-10-01", "2026-10-02", "2026-10-03", "2026-10-04"],
                "Producto": ["Arroz 1kg", "Arroz 1kg", "Leche 1L", "Leche 1L"],
                "Ventas": [12, 15, 20, 18],
                "Stock": [25, 10, 8, 5],
                "Demora": [3, 3, 2, 2],
                "Precio": [1.40, 1.40, 1.05, 1.05],
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Archivos")
    archivos = st.file_uploader(
        "Selecciona CSV o XLSX",
        type=["csv", "xlsx"],
        accept_multiple_files=True,
    )

    if not archivos:
        return

    if len(archivos) > 5:
        st.error("Solo puedes subir hasta 5 archivos.")
        return

    datasets = {}
    for archivo in archivos:
        try:
            if archivo.name.lower().endswith(".csv"):
                datasets[archivo.name] = pd.read_csv(archivo)
            else:
                datasets[archivo.name] = pd.read_excel(archivo)
        except Exception as e:
            st.error(f"No se pudo leer {archivo.name}: {e}")

    if not datasets:
        return

    if st.button("Calcular"):
        st.session_state.evaluated = True

    if not st.session_state.evaluated:
        return

    pestanas = st.tabs(list(datasets.keys()))
    for pestana, (nombre_archivo, df_crudo) in zip(pestanas, datasets.items()):
        with pestana:
            df, info, hay_negativos, fechas_descartadas = limpiar_y_validar_dataset(df_crudo)

            if hay_negativos:
                st.warning("Había números negativos; se cambiaron a 0 para no dañar el cálculo.")
            if fechas_descartadas > 0:
                st.warning(f"Se descartaron {fechas_descartadas} filas con fechas inválidas.")

            if not info["tiene_ventas"]:
                st.error(f"Falta una columna de ventas en {nombre_archivo}.")
                continue
            if not info["tiene_fecha"]:
                st.error(f"Falta una columna de fecha en {nombre_archivo}.")
                continue
            if len(df) == 0:
                st.error("No hay fechas válidas en el archivo.")
                continue

            fecha_min = df["Fecha"].min().strftime("%Y-%m-%d")
            fecha_max_dt = df["Fecha"].max()
            fecha_max = fecha_max_dt.strftime("%Y-%m-%d")

            st.subheader("Ajustes")
            c1, c2, c3, c4 = st.columns(4)
            modelo_elegido = c1.selectbox("Modelo de IA", MODELOS_IA, index=0, key=f"mod_{nombre_archivo}")
            dias_futuros = c2.slider("Días a proyectar", 1, 30, 7, key=f"dias_{nombre_archivo}")
            colchon_pct = c3.slider("Extra por demora (%)", 0, 100, 20, key=f"col_{nombre_archivo}") / 100.0
            limite_exceso = c4.slider("Exceso (semanas)", 1.0, 5.0, 2.0, 0.5, key=f"exc_{nombre_archivo}")

            tabla_dec, df_pron, pron_por_item, avisos = evaluar_dataset_con_ia(
                df=df,
                info=info,
                modelo_elegido=modelo_elegido,
                dias_futuros=dias_futuros,
                colchon_pct=colchon_pct,
                limite_exceso=limite_exceso,
            )

            if avisos:
                st.warning("Avisos: " + " | ".join(avisos))

            col_pron_key = f"Vas a vender en {dias_futuros}d"
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"Unidades estimadas ({dias_futuros}d)", int(tabla_dec[col_pron_key].sum()))
            m2.metric("Total a pedir hoy", int(tabla_dec["Pedir hoy"].sum()))
            m3.metric("Urgentes", int((tabla_dec["Prioridad"] == "Urgente").sum()))
            if "Dinero ganado (USD)" in tabla_dec.columns:
                m4.metric("Dinero ganado estimado", f"${tabla_dec['Dinero ganado (USD)'].sum():,.2f}")
            else:
                m4.metric("Modelo", modelo_elegido)

            filtro_imp = st.multiselect(
                "Filtrar por prioridad",
                OPCIONES_PRIORIDAD,
                default=OPCIONES_PRIORIDAD,
                key=f"imp_{nombre_archivo}",
            )
            tabla_filtrada = tabla_dec[tabla_dec["Prioridad"].isin(filtro_imp)] if filtro_imp else tabla_dec

            st.subheader("Decisiones")
            st.dataframe(tabla_filtrada, use_container_width=True, hide_index=True)
            st.subheader("Pronóstico diario")
            st.dataframe(df_pron, use_container_width=True, hide_index=True)

            opciones_grafico = list(pron_por_item.keys())
            item_sel = st.selectbox("Historial y proyección", opciones_grafico, key=f"item_graf_{nombre_archivo}")

            if info["tiene_producto"] and item_sel != "Total":
                serie_hist = construir_serie_diaria(df[df["Producto"].astype(str) == item_sel])
            else:
                serie_hist = construir_serie_diaria(df)
            serie_fut = pron_por_item[item_sel]

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=serie_hist.index,
                    y=serie_hist.values,
                    mode="lines+markers",
                    name="Real",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=serie_fut.index,
                    y=serie_fut.values,
                    mode="lines+markers",
                    name=modelo_elegido,
                )
            )
            fig.add_vline(
                x=fecha_max_dt.timestamp() * 1000,
                line_dash="dash",
                line_color="gray",
                annotation_text="Corte",
                annotation_position="top left",
            )
            fig.update_layout(
                title=f"{item_sel}: Real ({fecha_min} a {fecha_max}) vs. Futuro ({dias_futuros} días)",
                xaxis_title="Fecha",
                yaxis_title="Unidades vendidas",
            )
            st.plotly_chart(fig, use_container_width=True)

            nombre_limpio = nombre_archivo.rsplit(".", 1)[0]
            modelo_slug = modelo_elegido.lower().replace(" ", "_")
            st.download_button(
                "Descargar decisiones",
                data=tabla_filtrada.to_csv(index=False).encode("utf-8"),
                file_name=f"decisiones_{nombre_limpio}.csv",
                mime="text/csv",
                key=f"dl_dec_{nombre_archivo}",
            )
            st.download_button(
                "Descargar pronóstico",
                data=df_pron.to_csv(index=False).encode("utf-8"),
                file_name=f"pronostico_{modelo_slug}_{nombre_limpio}.csv",
                mime="text/csv",
                key=f"dl_fc_{nombre_archivo}",
            )


def main():
    logo_sidebar = ruta_recurso("logo1.png") or ruta_recurso("logo2.png")
    if logo_sidebar:
        st.sidebar.image(logo_sidebar, width=70)

    seccion = st.sidebar.selectbox("Navegación", ["Inventario", "Metodología", "Consultas"])
    if seccion == "Inventario":
        app_principal()
    elif seccion == "Metodología":
        mostrar_acerca_de()
    else:
        mostrar_preguntas()


if __name__ == "__main__":
    main()