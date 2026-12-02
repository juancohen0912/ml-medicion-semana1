[ml_medicion_semana1 (1).ipynb](https://github.com/user-attachments/files/35768364/ml_medicion_semana1.1.ipynb)
# ml-medicion-semana1
Toma datos generado aleatoriamente para la determinación del comportamiento de un proceso de transferencia de crudo con datos de proceso y laboratorio en un periodo de 14 díasy se incluyen métodos de limpieza, transformación y diagramación. Incluye datos de CTL simplificados.
Es un ejercicio académico no un reporte para certificar los volumenes de una transacción de crudo
# Datos: genera tú mismo, con np.random, 14 días de caudal horario de dos LACT (LACT-1 y LACT-2),
# con temperatura por hora. Agrega una tabla de laboratorio diaria (BSW y API) por punto y borra algunos análisis a propósito, 
# incluido el primero de uno de los puntos.
#El cuaderno debe:
# Calcular el CTL simplificado por hora, de forma vectorizada, y el volumen corregido.
# Convertirlo a volumen diario por punto con resample y groupby.
# Unir con el laboratorio usando how="left" y llaves explícitas.
# Marcar los BSW faltantes, rellenarlos por punto con ffill y resolver el caso del primer ticket con un criterio que justifiques.
# Calcular el NSV y armar una tabla dinámica con las fechas por los puntos.
# Graficar el NSV diario de cada punto con su promedio móvil de 3 días.
# Cerrar con 3 líneas de conclusiones, con las unidades bien puestas.


# Datos: genera tú mismo, con np.random, 14 días de caudal horario de dos LACT (LACT-1 y LACT-2)
import pandas as pd
import numpy as np

np.random.seed(42)

# 14 días de datos horarios (14 * 24 = 336 marcas de tiempo)
fechas = pd.date_range("2026-11-01", periods=14 * 24, freq="h")
puntos = ["LACT-1", "LACT-2"]

# Tabla base de fechas por puntos (336 * 2 = 672 filas)
tickets = pd.DataFrame(
    [(f, p) for f in fechas for p in puntos],
    columns=["fecha", "punto"]
)

# Agregar temp_F y caudal usando len(tickets) (672)
tickets["temp_F"] = np.random.normal(95, 5, len(tickets)).round(1)
tickets["caudal"] = np.random.normal(2, 0.3, len(tickets)).round(2)

print("Total filas en tickets:", len(tickets))  # 672

# Tabla de laboratorio (ejemplo a nivel de fecha/hora y punto, eliminando análisis incluido el primero de LACT-1)
lab = pd.DataFrame(
    [
        (
            f,
            p,
            round(np.random.uniform(0.2, 0.5), 3),
            round(np.random.normal(10.5, 0.5), 1),
        )
        for f in fechas
        for p in puntos
    ],
    columns=["fecha", "punto", "bsw_pct", "api"]
)

# Borrar algunos análisis a propósito, incluyendo el primero de LACT-1 (índice 0)
lab = lab.drop(index=[0, 5, 7])

tickets_lab=tickets.merge(lab, on=["fecha", "punto"], how="left") # Unir con el laboratorio usando how="left" y llaves explícitas.

tickets_lab.head()

# Calcular el CTL simplificado por hora, de forma vectorizada, y el volumen corregido.
# 1. Calcular CTL
tickets_lab["ctl"] = 1 - 0.00045 * (tickets_lab["temp_F"] - 60)

# 2. Calcular Volumen Corregido 
tickets_lab["vol_gsv"] = tickets_lab["caudal"]*tickets_lab["ctl"]


# Convertirlo a volumen diario por punto con resample y groupby.

total_volumen_diario = (
    tickets_lab.groupby("punto")
    .resample("D", on="fecha")["vol_gsv"]
    .sum()
)

print(f"El volumen total del día en cada punto es: \n {total_volumen_diario}")

# Asegurar orden cronológico por punto antes de aplicar ffill
tickets_lab = tickets_lab.sort_values(["punto", "fecha"]).reset_index(drop=True)

# 1. Marcar con un flag booleano los BSW faltantes originales (para trazabilidad)
tickets_lab["bsw_faltante"] = tickets_lab["bsw_pct"].isna()
print("Total BSW faltantes:", tickets_lab["bsw_faltante"].sum())

# 2. Rellenar hacia adelante (ffill) agrupando por punto (sin mirar al futuro ni mezclar LACTs)
tickets_lab["BSW_Estimado"] = tickets_lab.groupby("punto")["bsw_pct"].ffill()

# 3. Resolver únicamente el caso del primer ticket si quedó en NaN
# Criterio: se imputa con la mediana histórica de ese mismo punto (robusta ante valores atípicos)
tickets_lab["BSW_Estimado"] = tickets_lab["BSW_Estimado"].fillna(
    tickets_lab.groupby("punto")["bsw_pct"].transform("median")
)

tickets_lab["BSW_Estimado"]

# Calcular el NSV y armar una tabla dinámica con las fechas por los puntos.

tickets_lab["NSV"]=tickets_lab["vol_gsv"]*(1-tickets_lab["BSW_Estimado"]/100)
total_volumen_diario = (
    tickets_lab.groupby("punto")
    .resample("D", on="fecha")["NSV"]
    .sum()
)
print(f"El volumen total del día en cada punto es: \n {total_volumen_diario}")

tabla_nsv_diario = pd.pivot_table(
    tickets_lab,
    values="NSV",
    index=pd.Grouper(key="fecha", freq="D"),
    columns="punto",
    aggfunc="sum"
)

tabla_nsv_diario


# Graficar el NSV diario de cada punto con su promedio móvil de 3 días.
import matplotlib.pyplot as plt


# 1. Asegurar que 'fecha' sea datetime y esté ordenada
df_plot = tickets_lab.copy()
df_plot["fecha"] = pd.to_datetime(df_plot["fecha"])
df_plot = df_plot.sort_values("fecha").set_index("fecha")

# 2. NSV diario por punto (suma diaria de NSV por cada LACT)
nsv_diario = (
    df_plot.groupby("punto")["NSV"]
    .resample("D")
    .sum()
    .unstack("punto")
)

# 3. Promedio móvil de 3 días por punto
pm_3d = nsv_diario.rolling(3).mean()

# 4. Graficar
plt.figure(figsize=(12, 6))

for col in nsv_diario.columns:
    plt.plot(nsv_diario.index, nsv_diario[col], marker="o", linewidth=2, label=f"NSV Diario ({col})")
    plt.plot(pm_3d.index, pm_3d[col], linestyle="--", alpha=0.85, label=f"Prom. Móvil 3d ({col})")

plt.title("NSV Diario y Promedio Móvil de 3 Días por Punto")
plt.xlabel("Fecha")
plt.ylabel("NSV Diario (bbl)")
plt.legend()
plt.grid(True, linestyle=":")
plt.tight_layout()
plt.show()

#Cerrar con 3 líneas de conclusiones, con las unidades bien puestas.
#Comportamiento del volumen neto estándar (NSV):Durante los 14 días evaluados (del 1 al 14 de noviembre de 2026), la unidad LACT-1 registró un NSV diario entre 44.51 bbl y 50.24 bbl, mientras que LACT-2 osciló entre 45.06 bbl y 50.68 bbl, manteniendo ambas líneas una entrega estable alrededor de los 47.7 bbl
#Impacto de las correcciones por temperatura (CTL) y agua/sedimentos (BSW): Las temperaturas operativas fluctuaron entre 78.8 °F y 114.3 °F (por encima de la temperatura base de **60 °F**), generando factores de corrección por temperatura (CTL) inferiores a la unidad y reduciendo el volumen bruto observado hacia un volumen estándar corregido (GSV) que posteriormente se ajustó con un contenido de BSW comprendido entre 0.202% y 0.498%.
#Trazabilidad en el manejo de datos faltantes: Se identificaron 3 registros horarios sin análisis de laboratorio, los cuales fueron trazados y resueltos aplicando forward fill (`ffill`) por punto de medición e imputando el registro inicial faltante de *LACT-1 con la mediana histórica de esa misma unidad (0.355% de BSW), evitando sesgos por mezcla de corrientes entre líneas.
