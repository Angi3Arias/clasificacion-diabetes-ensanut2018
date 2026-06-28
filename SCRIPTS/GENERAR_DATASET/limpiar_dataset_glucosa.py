"""Limpia el dataset base y valida rangos fisiologicos."""

import os

import numpy as np
import pandas as pd


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DATASETS_DIR = os.path.join(BASE_DIR, "DATASETS")

COLUMNAS_NUMERICAS = [
    "edad",
    "sexo",
    "cod_estado",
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
    "dx_diabetes",
    "dx_hipertension",
    "antec_familiar_diabetes_padre",
    "antec_familiar_diabetes_madre",
    "antec_familiar_diabetes_hermano",
]

RANGOS_FISIOLOGICOS = {
    "edad": (18, 120),
    "peso_kg": (25, 300),
    "talla_cm": (120, 230),
    "glucosa_suero_mgdl": (20, 700),
    "valor_hb1ac": (3.0, 20.0),
    "colesterol_mgdl": (50, 600),
    "colesterol_hdl_mgdl": (5, 150),
    "colesterol_ldl_mgdl": (10, 400),
    "trigliceridos_mgdl": (20, 3000),
    "insulina_serica_miu_ml": (0, 500),
    "pas_promedio": (50, 250),
    "pad_promedio": (20, 150),
}


def leer_dataset_base():
    ruta = os.path.join(DATASETS_DIR, "dataset_base_diabetes.csv")
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No se encontro '{ruta}'. Ejecuta construir_dataset_diabetes.py."
        )
    return pd.read_csv(ruta, encoding="utf-8-sig", low_memory=False)


def eliminar_duplicados(df):
    n_antes = len(df)
    return df.drop_duplicates(), n_antes - len(df.drop_duplicates())


def eliminar_filas_completamente_vacias(df):
    n_antes = len(df)
    df_limpio = df.dropna(how="all")
    return df_limpio, n_antes - len(df_limpio)


def filtrar_mediciones_requeridas(df):
    n_antes = len(df)
    df = df[df["glucosa_suero_mgdl"].notna()].copy()
    sin_glucosa = n_antes - len(df)

    n_antes = len(df)
    df = df[df["valor_hb1ac"].notna()].copy()
    sin_hba1c = n_antes - len(df)
    return df, {"Sin glucosa serica": sin_glucosa, "Sin HbA1c": sin_hba1c}


def convertir_variables_numericas(df):
    for col in COLUMNAS_NUMERICAS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def limpiar_datos_invalidos(df):
    for col, (minimo, maximo) in RANGOS_FISIOLOGICOS.items():
        if col in df.columns:
            fuera_de_rango = (df[col] < minimo) | (df[col] > maximo)
            df.loc[fuera_de_rango, col] = np.nan
    return df


def recalcular_imc(df):
    df["talla_m"] = df["talla_cm"] / 100
    df["IMC"] = df["peso_kg"] / (df["talla_m"] ** 2)

    imc_invalido = (df["IMC"] < 10) | (df["IMC"] > 80)
    df.loc[imc_invalido, "IMC"] = np.nan
    return df.drop(columns=["talla_m"], errors="ignore")


def limpiar_dataset():
    df = leer_dataset_base()
    conteos = {"Registros iniciales": len(df)}

    df, n_duplicados = eliminar_duplicados(df)
    conteos["Duplicados eliminados"] = n_duplicados

    df, n_vacias = eliminar_filas_completamente_vacias(df)
    conteos["Filas vacias eliminadas"] = n_vacias

    df, conteos_mediciones = filtrar_mediciones_requeridas(df)
    conteos.update(conteos_mediciones)

    df = convertir_variables_numericas(df)
    df = limpiar_datos_invalidos(df)
    df = recalcular_imc(df)

    ruta_salida = os.path.join(DATASETS_DIR, "dataset_limpio_diabetes.csv")
    df.to_csv(ruta_salida, index=False, encoding="utf-8-sig")

    print("Limpieza completada.")
    for concepto, valor in conteos.items():
        print(f"{concepto}: {valor}")
    print(f"Dataset limpio guardado: {ruta_salida} ({df.shape[0]} filas)")


if __name__ == "__main__":
    limpiar_dataset()
