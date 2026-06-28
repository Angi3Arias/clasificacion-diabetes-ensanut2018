"""Genera el mismo analisis descriptivo para datasets balanceados y no balanceados.

Entradas:
    DATASETS/dataset_prediabetes.csv
    DATASETS/dataset_prediabetes_balanceado.csv

Salidas:
    ANALISIS/NO_BALANCEADO/
    ANALISIS/BALANCEADO/
"""

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DATASETS_DIR = os.path.join(BASE_DIR, "DATASETS")
ANALISIS_BASE_DIR = os.path.join(BASE_DIR, "ANALISIS")
ANALISIS_DIR = None
CSV_DIR = None
BARRAS_DIR = None
BARRAS_DATOS_DIR = None
BARRAS_DIABETES_DIR = None
CIRCULARES_DIR = None

DIAG_MAP = {0: "Normal", 1: "Prediabetes", 2: "Diabetes"}
SEXO_MAP = {1.0: "Hombre", 2.0: "Mujer"}
DIAG_ORDER = ["Normal", "Prediabetes", "Diabetes"]
SEXO_ORDER = ["Hombre", "Mujer"]
ANTEC_ORDER = ["Con Antecedentes", "Sin Antecedentes", "No sabe / Vacio"]
EDAD_ORDER = ["18-30", "30-45", "45-60", ">60"]
PESO_ORDER = ["<50 kg", "50-70 kg", "70-90 kg", "90-110 kg", ">=110 kg"]

COLORES_DIAG = {
    "Normal": "#2ecc71",
    "Prediabetes": "#f39c12",
    "Diabetes": "#e74c3c",
}
COLORES_SEXO = {"Hombre": "#3498db", "Mujer": "#e84393"}
COLORES_ANTECEDENTES = {
    "Con Antecedentes": "#d35400",
    "Sin Antecedentes": "#7f8c8d",
    "No sabe / Vacio": "#bdc3c7",
}
PALETA_ESTADOS = ["#9b59b6", "#1abc9c", "#34495e", "#16a085", "#27ae60", "#2980b9"]

COLUMNAS_NUMERICAS = [
    "edad",
    "peso_kg",
    "talla_cm",
    "IMC",
    "pas_promedio",
    "pad_promedio",
    "glucosa_suero_mgdl",
    "colesterol_mgdl",
    "colesterol_hdl_mgdl",
    "colesterol_ldl_mgdl",
    "trigliceridos_mgdl",
    "valor_hb1ac",
    "insulina_serica_miu_ml",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Genera graficas y tablas descriptivas comparables."
    )
    parser.add_argument(
        "--dataset",
        choices=["balanceado", "no_balanceado", "ambos"],
        default="ambos",
        help="Dataset que se analizara. Por defecto genera ambos analisis.",
    )
    return parser.parse_args()


def configurar_salida(nombre_experimento):
    """Define las rutas de salida para mantener separados los analisis."""
    global ANALISIS_DIR, CSV_DIR, BARRAS_DIR, BARRAS_DATOS_DIR
    global BARRAS_DIABETES_DIR, CIRCULARES_DIR

    ANALISIS_DIR = os.path.join(ANALISIS_BASE_DIR, nombre_experimento)
    CSV_DIR = os.path.join(ANALISIS_DIR, "CSV")
    BARRAS_DIR = os.path.join(ANALISIS_DIR, "GRAFICAS_BARRAS")
    BARRAS_DATOS_DIR = os.path.join(BARRAS_DIR, "DATOS")
    BARRAS_DIABETES_DIR = os.path.join(BARRAS_DIR, "DIABETES")
    CIRCULARES_DIR = os.path.join(ANALISIS_DIR, "GRAFICAS_CIRCULARES")


def configurar_matplotlib():
    estilo = "seaborn-v0_8-whitegrid"
    plt.style.use(estilo if estilo in plt.style.available else "default")
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def asegurar_directorios():
    for carpeta in [
        ANALISIS_DIR,
        CSV_DIR,
        BARRAS_DIR,
        BARRAS_DATOS_DIR,
        BARRAS_DIABETES_DIR,
        CIRCULARES_DIR,
    ]:
        os.makedirs(carpeta, exist_ok=True)


def seleccionar_dataset(nombre_experimento):
    """Resuelve el CSV de entrada sin cambiar la metodologia del analisis."""
    archivos = {
        "BALANCEADO": "dataset_prediabetes_balanceado.csv",
        "NO_BALANCEADO": "dataset_prediabetes.csv",
    }
    ruta = os.path.join(DATASETS_DIR, archivos[nombre_experimento])
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No se encontro el dataset requerido: {ruta}")
    return ruta


def combinar_antecedentes(row):
    columnas = [
        "antec_familiar_diabetes_padre",
        "antec_familiar_diabetes_madre",
        "antec_familiar_diabetes_hermano",
    ]
    valores = [row[col] for col in columnas if col in row and not pd.isna(row[col])]
    if any(valor == 1.0 for valor in valores):
        return "Con Antecedentes"
    if valores and all(valor == 0.0 for valor in valores):
        return "Sin Antecedentes"
    return "No sabe / Vacio"


def cargar_y_preparar_datos(ruta_dataset):
    df = pd.read_csv(ruta_dataset, encoding="utf-8-sig", low_memory=False)
    df["diagnostico_txt"] = df["categoria_glucosa"].map(DIAG_MAP)
    df["sexo_txt"] = df["sexo"].map(SEXO_MAP)
    df["antec_familiar_txt"] = df.apply(combinar_antecedentes, axis=1)
    df["edad_grupo"] = pd.cut(
        df["edad"],
        bins=[0, 18, 30, 45, 60, 120],
        labels=["<18", *EDAD_ORDER],
        right=False,
    )
    df["peso_grupo"] = pd.cut(
        df["peso_kg"],
        bins=[0, 50, 70, 90, 110, 500],
        labels=PESO_ORDER,
        right=False,
    )
    return df


def exportar_frecuencia(df, columna, archivo, etiqueta=None):
    frecuencia = df[columna].value_counts(dropna=False).reset_index()
    frecuencia.columns = [etiqueta or columna, "Frecuencia_Absoluta"]
    frecuencia["Porcentaje"] = (
        frecuencia["Frecuencia_Absoluta"] / len(df) * 100
    ).round(2)
    frecuencia.to_csv(os.path.join(CSV_DIR, archivo), index=False, encoding="utf-8-sig")


def exportar_contingencia(df, columna, archivo):
    absoluta = pd.crosstab(
        df[columna], df["diagnostico_txt"], margins=True, margins_name="Total"
    )
    absoluta.to_csv(
        os.path.join(CSV_DIR, f"contingencia_abs_{archivo}.csv"),
        encoding="utf-8-sig",
    )

    porcentual = pd.crosstab(
        df[columna], df["diagnostico_txt"], normalize="index"
    ).round(4) * 100
    porcentual.to_csv(
        os.path.join(CSV_DIR, f"contingencia_pct_{archivo}.csv"),
        encoding="utf-8-sig",
    )


def generar_estadisticas_diabetes(df):
    diabetes = df[df["diagnostico_txt"] == "Diabetes"]
    n_diabetes = len(diabetes)
    conteos = {
        "Con Antecedentes": (diabetes["antec_familiar_txt"] == "Con Antecedentes").sum(),
        "Sin Antecedentes": (diabetes["antec_familiar_txt"] == "Sin Antecedentes").sum(),
        "No sabe / Vacio": (diabetes["antec_familiar_txt"] == "No sabe / Vacio").sum(),
    }
    datos = {
        "Concepto": [
            "Total Pacientes Diabetes",
            "Diabeticos Con Antecedentes Familiares",
            "Diabeticos Sin Antecedentes Familiares",
            "Diabeticos No Sabe/Vacio",
            "Porcentaje Diabeticos Con Antecedentes",
            "Porcentaje Diabeticos Sin Antecedentes",
            "Porcentaje Diabeticos No Sabe/Vacio",
        ],
        "Valor": [
            n_diabetes,
            conteos["Con Antecedentes"],
            conteos["Sin Antecedentes"],
            conteos["No sabe / Vacio"],
            round(conteos["Con Antecedentes"] / n_diabetes * 100, 2) if n_diabetes else 0,
            round(conteos["Sin Antecedentes"] / n_diabetes * 100, 2) if n_diabetes else 0,
            round(conteos["No sabe / Vacio"] / n_diabetes * 100, 2) if n_diabetes else 0,
        ],
    }
    pd.DataFrame(datos).to_csv(
        os.path.join(CSV_DIR, "relacion_diabetes_antecedentes.csv"),
        index=False,
        encoding="utf-8-sig",
    )


def generar_estadisticas_descriptivas(df):
    por_diagnostico = []
    for diagnostico in DIAG_ORDER:
        subset = df[df["diagnostico_txt"] == diagnostico]
        for columna in COLUMNAS_NUMERICAS:
            if columna in df.columns:
                valores = subset[columna].dropna()
                if not valores.empty:
                    por_diagnostico.append(
                        {
                            "Diagnostico": diagnostico,
                            "Variable": columna,
                            "Media": round(valores.mean(), 3),
                            "Mediana": round(valores.median(), 3),
                            "Desviacion_Estandar": round(valores.std(), 3),
                            "Minimo": round(valores.min(), 3),
                            "Maximo": round(valores.max(), 3),
                            "Registros_Validos": len(valores),
                        }
                    )
    pd.DataFrame(por_diagnostico).to_csv(
        os.path.join(CSV_DIR, "estadisticas_por_diagnostico.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    generales = []
    for columna in COLUMNAS_NUMERICAS:
        if columna in df.columns:
            valores = df[columna].dropna()
            generales.append(
                {
                    "Variable": columna,
                    "Media": round(valores.mean(), 3),
                    "Mediana": round(valores.median(), 3),
                    "Desviacion_Estandar": round(valores.std(), 3),
                    "Minimo": round(valores.min(), 3),
                    "Maximo": round(valores.max(), 3),
                    "Total_Registros": len(valores),
                }
            )
    pd.DataFrame(generales).to_csv(
        os.path.join(CSV_DIR, "estadisticas_generales.csv"),
        index=False,
        encoding="utf-8-sig",
    )


def generar_analisis_y_csvs(df):
    frecuencias = [
        ("sexo_txt", "frecuencia_sexo.csv", "Sexo"),
        ("estado_nombre", "frecuencia_estado.csv", "Estado"),
        ("diagnostico_txt", "frecuencia_diagnostico.csv", "Diagnostico"),
        ("antec_familiar_txt", "frecuencia_antecedentes_familiares.csv", "Antecedentes_Familiares"),
        ("edad_grupo", "frecuencia_edad.csv", "Grupo_Edad"),
        ("peso_grupo", "frecuencia_peso.csv", "Rango_Peso"),
    ]
    for columna, archivo, etiqueta in frecuencias:
        exportar_frecuencia(df, columna, archivo, etiqueta)

    for columna in [
        "dx_diabetes",
        "dx_hipertension",
        "antec_familiar_diabetes_padre",
        "antec_familiar_diabetes_madre",
        "antec_familiar_diabetes_hermano",
        "cat_glucosa_ada",
        "cat_hba1c_ada",
        "categoria_glucosa",
    ]:
        if columna in df.columns:
            exportar_frecuencia(df, columna, f"frecuencia_{columna}.csv")

    generar_estadisticas_diabetes(df)
    for columna, archivo in [
        ("sexo_txt", "diabetes_sexo"),
        ("edad_grupo", "diabetes_edad"),
        ("peso_grupo", "diabetes_peso"),
        ("estado_nombre", "diabetes_estado"),
        ("antec_familiar_txt", "diabetes_antecedentes"),
    ]:
        exportar_contingencia(df, columna, archivo)

    generar_estadisticas_descriptivas(df)
    return 29


def agregar_etiquetas_barras(ax, fmt="%d", fontsize=8):
    for container in ax.containers:
        ax.bar_label(container, fmt=fmt, padding=3, fontsize=fontsize, weight="bold")


def guardar_barplot(conteos, colores, titulo, xlabel, ylabel, ruta, rotacion=0):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(
        x=conteos.index,
        y=conteos.values,
        palette=colores,
        hue=conteos.index,
        legend=False,
        ax=ax,
    )
    agregar_etiquetas_barras(ax, fontsize=9)
    ax.set_title(titulo, fontsize=13, pad=15, weight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.xticks(rotation=rotacion)
    plt.tight_layout()
    plt.savefig(ruta, dpi=300)
    plt.close(fig)


def graficar_barras_cruzadas(df, columna, orden, titulo, archivo):
    tabla = (
        pd.crosstab(df[columna], df["diagnostico_txt"])
        .reindex(index=orden, columns=DIAG_ORDER)
        .fillna(0)
    )
    datos = tabla.reset_index().melt(
        id_vars=columna,
        value_vars=DIAG_ORDER,
        var_name="Diagnostico",
        value_name="Frecuencia",
    )

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        data=datos,
        x=columna,
        y="Frecuencia",
        hue="Diagnostico",
        palette=COLORES_DIAG,
        hue_order=DIAG_ORDER,
    )
    agregar_etiquetas_barras(ax)
    plt.title(titulo, fontsize=12, pad=15, weight="bold")
    plt.xlabel(columna.replace("_txt", "").replace("_grupo", "").capitalize())
    plt.ylabel("Cantidad de pacientes")
    plt.legend(title="Diagnostico")
    plt.tight_layout()
    plt.savefig(os.path.join(BARRAS_DIABETES_DIR, archivo), dpi=300)
    plt.close()


def generar_graficas_barras(df):
    colores_diag = [COLORES_DIAG[c] for c in DIAG_ORDER]

    conteos_diag = df["diagnostico_txt"].value_counts().reindex(DIAG_ORDER).fillna(0)
    guardar_barplot(
        conteos_diag,
        colores_diag,
        "Distribucion general del diagnostico",
        "Diagnostico",
        "Cantidad de pacientes",
        os.path.join(BARRAS_DATOS_DIR, "1_distribucion_diagnostico_general.png"),
    )

    conteos_sexo = df["sexo_txt"].value_counts().reindex(SEXO_ORDER).fillna(0)
    guardar_barplot(
        conteos_sexo,
        [COLORES_SEXO[c] for c in SEXO_ORDER],
        "Distribucion general por sexo",
        "Sexo",
        "Cantidad de pacientes",
        os.path.join(BARRAS_DATOS_DIR, "2_distribucion_sexo.png"),
    )

    conteos_estado = df["estado_nombre"].value_counts().fillna(0)
    guardar_barplot(
        conteos_estado,
        PALETA_ESTADOS,
        "Distribucion general por estado",
        "Estado",
        "Cantidad de pacientes",
        os.path.join(BARRAS_DATOS_DIR, "3_distribucion_estado.png"),
        rotacion=15,
    )

    conteos_edad = df["edad_grupo"].value_counts().reindex(EDAD_ORDER).fillna(0)
    guardar_barplot(
        conteos_edad,
        "Blues_r",
        "Distribucion general por edad",
        "Grupo de edad",
        "Cantidad de pacientes",
        os.path.join(BARRAS_DATOS_DIR, "4_distribucion_grupo_edad.png"),
    )

    conteos_peso = df["peso_grupo"].value_counts().reindex(PESO_ORDER).fillna(0)
    guardar_barplot(
        conteos_peso,
        "Purples_r",
        "Distribucion general por peso",
        "Rango de peso",
        "Cantidad de pacientes",
        os.path.join(BARRAS_DATOS_DIR, "5_distribucion_rango_peso.png"),
    )

    conteos_antec = df["antec_familiar_txt"].value_counts().reindex(ANTEC_ORDER).fillna(0)
    guardar_barplot(
        conteos_antec,
        [COLORES_ANTECEDENTES[c] for c in ANTEC_ORDER],
        "Distribucion por antecedentes familiares",
        "Antecedentes familiares",
        "Cantidad de pacientes",
        os.path.join(BARRAS_DATOS_DIR, "6_distribucion_antecedentes.png"),
    )

    guardar_barplot(
        conteos_diag,
        colores_diag,
        "Clasificacion de diagnostico general",
        "Diagnostico",
        "Cantidad de pacientes",
        os.path.join(BARRAS_DIABETES_DIR, "1_diagnostico_general.png"),
    )

    graficar_barras_cruzadas(
        df, "sexo_txt", SEXO_ORDER, "Diagnostico de diabetes por sexo", "2_diagnostico_por_sexo.png"
    )
    graficar_barras_cruzadas(
        df,
        "estado_nombre",
        list(df["estado_nombre"].unique()),
        "Diagnostico de diabetes por estado",
        "3_diagnostico_por_estado.png",
    )
    graficar_barras_cruzadas(
        df, "edad_grupo", EDAD_ORDER, "Diagnostico de diabetes por edad", "4_diagnostico_por_grupo_edad.png"
    )
    graficar_barras_cruzadas(
        df, "peso_grupo", PESO_ORDER, "Diagnostico de diabetes por peso", "5_diagnostico_por_rango_peso.png"
    )
    graficar_barras_cruzadas(
        df,
        "antec_familiar_txt",
        ANTEC_ORDER,
        "Diagnostico de diabetes por antecedentes familiares",
        "6_diagnostico_por_antecedentes.png",
    )

    guardar_catplot(df, "estado_nombre", "sexo_txt", None, "7_diagnostico_por_sexo_y_estado.png")
    guardar_catplot(df, "edad_grupo", "sexo_txt", EDAD_ORDER, "8_diagnostico_por_sexo_y_edad.png")
    guardar_catplot(df, "peso_grupo", "sexo_txt", PESO_ORDER, "9_diagnostico_por_sexo_y_peso.png")
    guardar_catplot(df, "peso_grupo", "estado_nombre", PESO_ORDER, "10_diagnostico_por_peso_y_estado.png", col_wrap=3)
    guardar_catplot(df, "edad_grupo", "estado_nombre", EDAD_ORDER, "11_diagnostico_por_edad_y_estado.png", col_wrap=3)
    return 17


def guardar_catplot(df, x_col, col_col, order, archivo, col_wrap=None):
    g = sns.catplot(
        data=df,
        x=x_col,
        hue="diagnostico_txt",
        col=col_col,
        col_wrap=col_wrap,
        kind="count",
        palette=COLORES_DIAG,
        hue_order=DIAG_ORDER,
        order=order,
        height=4.5,
        aspect=1.1,
        legend=False,
    )
    for ax in g.axes.flat:
        agregar_etiquetas_barras(ax, fontsize=7)
        ax.set_xlabel(x_col.replace("_grupo", "").replace("_nombre", "").capitalize())
        ax.set_ylabel("Cantidad de pacientes")
        ax.tick_params(axis="x", rotation=30 if x_col == "estado_nombre" else 0)
        ax.set_title(ax.get_title().replace(f"{col_col} = ", ""), fontsize=10, weight="bold")
    g.add_legend(title="Diagnostico")
    g.fig.subplots_adjust(top=0.88)
    g.savefig(os.path.join(BARRAS_DIABETES_DIR, archivo), dpi=300)
    plt.close()


def graficar_pie(valores, etiquetas, colores, titulo, archivo):
    plt.figure(figsize=(7, 7))
    plt.pie(
        valores,
        labels=etiquetas,
        autopct="%1.1f%%",
        startangle=140,
        colors=colores,
        textprops={"fontsize": 10, "weight": "bold"},
        wedgeprops={"edgecolor": "w", "linewidth": 1.5},
    )
    plt.title(titulo, fontsize=13, pad=15, weight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CIRCULARES_DIR, archivo), dpi=300)
    plt.close()


def generar_graficas_circulares(df):
    conteos_diag = df["diagnostico_txt"].value_counts().reindex(DIAG_ORDER).fillna(0)
    graficar_pie(
        conteos_diag.values,
        conteos_diag.index,
        [COLORES_DIAG[c] for c in conteos_diag.index],
        "Distribucion general del diagnostico",
        "1_circular_diagnostico_general.png",
    )

    conteos_sexo = df["sexo_txt"].value_counts().reindex(SEXO_ORDER).fillna(0)
    graficar_pie(
        conteos_sexo.values,
        conteos_sexo.index,
        [COLORES_SEXO[c] for c in conteos_sexo.index],
        "Distribucion por sexo",
        "2_circular_sexo.png",
    )

    conteos_estado = df["estado_nombre"].value_counts().fillna(0)
    graficar_pie(
        conteos_estado.values,
        conteos_estado.index,
        PALETA_ESTADOS,
        "Distribucion por estado",
        "3_circular_estado.png",
    )

    conteos_antec = df["antec_familiar_txt"].value_counts().reindex(ANTEC_ORDER).fillna(0)
    graficar_pie(
        conteos_antec.values,
        conteos_antec.index,
        [COLORES_ANTECEDENTES[c] for c in conteos_antec.index],
        "Distribucion por antecedentes familiares",
        "4_circular_antecedentes.png",
    )

    subpoblaciones = [
        ("Diabetes", "5a_circular_diabetes_sexo.png", "5b_circular_diabetes_antecedentes.png"),
        ("Prediabetes", "6a_circular_prediabetes_sexo.png", "6b_circular_prediabetes_antecedentes.png"),
        ("Normal", "7a_circular_normales_sexo.png", "7b_circular_normales_antecedentes.png"),
    ]
    for diagnostico, archivo_sexo, archivo_antec in subpoblaciones:
        subset = df[df["diagnostico_txt"] == diagnostico]
        if subset.empty:
            continue

        conteos_sexo = subset["sexo_txt"].value_counts().reindex(SEXO_ORDER).fillna(0)
        graficar_pie(
            conteos_sexo.values,
            conteos_sexo.index,
            [COLORES_SEXO[c] for c in conteos_sexo.index],
            f"{diagnostico} por sexo",
            archivo_sexo,
        )

        conteos_antec = subset["antec_familiar_txt"].value_counts().reindex(ANTEC_ORDER).fillna(0)
        graficar_pie(
            conteos_antec.values,
            conteos_antec.index,
            [COLORES_ANTECEDENTES[c] for c in conteos_antec.index],
            f"{diagnostico} por antecedentes",
            archivo_antec,
        )
    return 10


def ejecutar_analisis(nombre_experimento):
    configurar_matplotlib()
    configurar_salida(nombre_experimento)
    asegurar_directorios()
    ruta_dataset = seleccionar_dataset(nombre_experimento)
    df = cargar_y_preparar_datos(ruta_dataset)

    n_csv = generar_analisis_y_csvs(df)
    n_barras = generar_graficas_barras(df)
    n_circulares = generar_graficas_circulares(df)

    print(
        "Analisis completado: "
        f"{n_csv} CSV, {n_barras} graficas de barras, "
        f"{n_circulares} graficas circulares. Dataset: {nombre_experimento}"
    )


if __name__ == "__main__":
    args = parse_args()
    experimentos = (
        ["NO_BALANCEADO", "BALANCEADO"]
        if args.dataset == "ambos"
        else [args.dataset.upper()]
    )
    for experimento in experimentos:
        ejecutar_analisis(experimento)
