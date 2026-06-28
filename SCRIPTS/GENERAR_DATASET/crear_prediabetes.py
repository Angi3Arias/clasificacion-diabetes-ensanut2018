"""Crea la variable objetivo de glucosa con criterios ADA."""

import os

import numpy as np
import pandas as pd


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DATASETS_DIR = os.path.join(BASE_DIR, "DATASETS")

COLUMNAS_ADA = ["glucosa_suero_mgdl", "valor_hb1ac"]
ETIQUETAS = {0: "Normal", 1: "Prediabetes", 2: "Diabetes"}


def leer_dataset_limpio():
    ruta = os.path.join(DATASETS_DIR, "dataset_limpio_diabetes.csv")
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No se encontro '{ruta}'. Ejecuta limpiar_dataset_glucosa.py."
        )
    return pd.read_csv(ruta, encoding="utf-8-sig", low_memory=False)


def validar_columnas_ada(df):
    faltantes = [col for col in COLUMNAS_ADA if col not in df.columns]
    if faltantes:
        raise ValueError(f"Columnas requeridas ausentes: {faltantes}")

    for col in COLUMNAS_ADA:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def clasificar_por_glucosa(glucosa):
    if pd.isna(glucosa):
        return np.nan
    if glucosa < 100:
        return 0
    if glucosa < 126:
        return 1
    return 2


def clasificar_por_hba1c(hba1c):
    if pd.isna(hba1c):
        return np.nan
    if hba1c < 5.7:
        return 0
    if hba1c < 6.5:
        return 1
    return 2


def calcular_categoria_combinada(row):
    categorias = [row["cat_glucosa_ada"], row["cat_hba1c_ada"]]
    categorias_validas = [cat for cat in categorias if not pd.isna(cat)]
    if not categorias_validas:
        return np.nan
    return max(categorias_validas)


def crear_variable_prediabetes(df):
    df["cat_glucosa_ada"] = df["glucosa_suero_mgdl"].apply(clasificar_por_glucosa)
    df["cat_hba1c_ada"] = df["valor_hb1ac"].apply(clasificar_por_hba1c)
    df["categoria_glucosa"] = df.apply(calcular_categoria_combinada, axis=1)

    if "dx_diabetes" in df.columns:
        diagnostico_previo = df["dx_diabetes"] == 1
        df.loc[diagnostico_previo, "categoria_glucosa"] = 2

    df["categoria_glucosa"] = df["categoria_glucosa"].astype("Int64")
    return df


def ordenar_columnas_finales(df):
    columnas_base = [
        "UPM",
        "VIV_SEL",
        "HOGAR",
        "NUMREN",
        "cod_estado",
        "estado_nombre",
        "edad",
        "sexo",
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
        "creatinina_mgdl",
        "albumina_gdl",
        "dx_diabetes",
        "dx_hipertension",
        "antec_familiar_diabetes_padre",
        "antec_familiar_diabetes_madre",
        "antec_familiar_diabetes_hermano",
    ]
    columnas_calculadas = ["cat_glucosa_ada", "cat_hba1c_ada", "categoria_glucosa"]
    columnas_finales = [
        col for col in columnas_base + columnas_calculadas if col in df.columns
    ]
    return df[columnas_finales]


def mostrar_resumen(df):
    total = len(df)
    distribucion = df["categoria_glucosa"].value_counts(dropna=False).sort_index()

    print("Distribucion de categoria_glucosa:")
    for codigo, n in distribucion.items():
        etiqueta = ETIQUETAS.get(codigo, "Sin dato")
        print(f"{etiqueta}: {n} ({n / total * 100:.1f}%)")


def crear_prediabetes():
    df = leer_dataset_limpio()
    df = validar_columnas_ada(df)
    df = crear_variable_prediabetes(df)
    df = ordenar_columnas_finales(df)

    ruta_salida = os.path.join(DATASETS_DIR, "dataset_prediabetes.csv")
    df.to_csv(ruta_salida, index=False, encoding="utf-8-sig")

    mostrar_resumen(df)
    print(f"Dataset final guardado: {ruta_salida} ({df.shape[0]} filas)")


if __name__ == "__main__":
    crear_prediabetes()
