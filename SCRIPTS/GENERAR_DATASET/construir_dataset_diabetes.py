"""Construye el dataset base de diabetes a partir de ENSANUT 2018."""

import os

import numpy as np
import pandas as pd


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
ENSANUT_DIR = os.path.join(BASE_DIR, "ENSANUT", "BASES_DATOS")
DATASETS_DIR = os.path.join(BASE_DIR, "DATASETS")

COLUMNAS_UNION = ["UPM", "VIV_SEL", "HOGAR", "NUMREN"]
CODIGOS_CENTRO_ESTE = [9, 13, 15, 17, 21, 29]
NOMBRE_ESTADO = {
    9: "Ciudad de México",
    13: "Hidalgo",
    15: "Estado de México",
    17: "Morelos",
    21: "Puebla",
    29: "Tlaxcala",
}


def verificar_columnas(df, columnas_requeridas, nombre_dataset):
    faltantes = [col for col in columnas_requeridas if col not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas en {nombre_dataset}: {faltantes}")


def leer_datasets():
    print("Cargando bases ENSANUT 2018...")
    adultos = pd.read_csv(
        os.path.join(ENSANUT_DIR, "CS_ADULTOS.csv"),
        sep=";",
        encoding="utf-8-sig",
        low_memory=False,
    )
    antropometria = pd.read_csv(
        os.path.join(ENSANUT_DIR, "CN_ANTROPOMETRIA.csv"),
        sep=";",
        encoding="utf-8-sig",
        low_memory=False,
    )
    bioquimica = pd.read_csv(
        os.path.join(ENSANUT_DIR, "detBioCronicosAdultos.csv"),
        sep=",",
        encoding="utf-8-sig",
        low_memory=False,
    )
    print(
        "Bases cargadas: "
        f"adultos={adultos.shape}, antropometria={antropometria.shape}, "
        f"bioquimica={bioquimica.shape}"
    )
    return adultos, antropometria, bioquimica


def verificar_columnas_necesarias(adultos, antropometria, bioquimica):
    columnas_adultos = COLUMNAS_UNION + [
        "EDAD",
        "SEXO",
        "ENT",
        "P3_1",
        "P4_1",
        "P7_1_1",
        "P7_1_2",
        "P7_1_3",
    ]
    columnas_antropometria = COLUMNAS_UNION + [
        "ENT",
        "EDAD",
        "SEXO",
        "PESO1_1",
        "PESO12_1",
        "PESO1_2",
        "PESO12_2",
        "TALLA4_1",
        "TALLA15_1",
        "TALLA4_2",
        "TALLA15_2",
        "P27_1_1",
        "P27_1_2",
        "P27_2_1",
        "P27_2_2",
    ]
    columnas_bioquimica = COLUMNAS_UNION + [
        "ENT",
        "EDAD",
        "SEXO",
        "VALOR_GLU_SUERO",
        "VALOR_COLEST",
        "VALOR_TRIG",
        "VALOR_HB1AC",
        "VALOR_INSULINA",
        "VALOR_COL_HDL",
        "VALOR_COL_LDL",
    ]

    verificar_columnas(adultos, columnas_adultos, "CS_ADULTOS.csv")
    verificar_columnas(antropometria, columnas_antropometria, "CN_ANTROPOMETRIA.csv")
    verificar_columnas(bioquimica, columnas_bioquimica, "detBioCronicosAdultos.csv")


def filtrar_region_centro_este(adultos, antropometria, bioquimica):
    for df in (adultos, antropometria, bioquimica):
        df["ENT"] = pd.to_numeric(df["ENT"], errors="coerce")

    adultos_ce = adultos[adultos["ENT"].isin(CODIGOS_CENTRO_ESTE)].copy()
    antropometria_ce = antropometria[
        antropometria["ENT"].isin(CODIGOS_CENTRO_ESTE)
    ].copy()
    bioquimica_ce = bioquimica[bioquimica["ENT"].isin(CODIGOS_CENTRO_ESTE)].copy()

    for df in (adultos_ce, antropometria_ce, bioquimica_ce):
        df["estado_nombre"] = df["ENT"].map(NOMBRE_ESTADO)

    print(
        "Registros Centro-Este: "
        f"adultos={len(adultos_ce)}, antropometria={len(antropometria_ce)}, "
        f"bioquimica={len(bioquimica_ce)}"
    )
    return adultos_ce, antropometria_ce, bioquimica_ce


def preparar_antropometria(antropometria):
    columnas_medidas = [
        "PESO1_1",
        "PESO1_2",
        "PESO12_1",
        "PESO12_2",
        "TALLA4_1",
        "TALLA4_2",
        "TALLA15_1",
        "TALLA15_2",
        "P27_1_1",
        "P27_1_2",
        "P27_2_1",
        "P27_2_2",
    ]
    codigos_no_medidos = [222, 2222, 222.0, 2222.0, 222.2, 222.22, 222.222, 222.200]

    for col in columnas_medidas:
        antropometria[col] = pd.to_numeric(antropometria[col], errors="coerce")
        antropometria[col] = antropometria[col].replace(codigos_no_medidos, np.nan)

    peso_1 = antropometria["PESO1_1"].fillna(antropometria["PESO12_1"])
    peso_2 = antropometria["PESO1_2"].fillna(antropometria["PESO12_2"])
    talla_1 = antropometria["TALLA4_1"].fillna(antropometria["TALLA15_1"])
    talla_2 = antropometria["TALLA4_2"].fillna(antropometria["TALLA15_2"])

    antropometria["peso_kg"] = pd.concat([peso_1, peso_2], axis=1).mean(axis=1)
    antropometria["talla_cm"] = pd.concat([talla_1, talla_2], axis=1).mean(axis=1)
    antropometria["talla_m"] = antropometria["talla_cm"] / 100
    antropometria["IMC"] = antropometria["peso_kg"] / (antropometria["talla_m"] ** 2)
    antropometria.loc[antropometria["IMC"] < 10, "IMC"] = np.nan
    antropometria.loc[antropometria["IMC"] > 80, "IMC"] = np.nan

    antropometria["pas_promedio"] = antropometria[["P27_1_1", "P27_2_1"]].mean(axis=1)
    antropometria["pad_promedio"] = antropometria[["P27_1_2", "P27_2_2"]].mean(axis=1)
    return antropometria


def preparar_bioquimica(bioquimica):
    columnas_bioquimicas = [
        "VALOR_GLU_SUERO",
        "VALOR_COLEST",
        "VALOR_TRIG",
        "VALOR_HB1AC",
        "VALOR_INSULINA",
        "VALOR_COL_HDL",
        "VALOR_COL_LDL",
    ]
    for col in columnas_bioquimicas:
        bioquimica[col] = pd.to_numeric(bioquimica[col], errors="coerce")
    return bioquimica


def preparar_adultos(adultos):
    columnas_antecedentes = ["P7_1_1", "P7_1_2", "P7_1_3"]
    for col in ["P3_1", "P4_1"] + columnas_antecedentes:
        adultos[col] = pd.to_numeric(adultos[col], errors="coerce")

    adultos["P3_1"] = adultos["P3_1"].map({1: 1, 2: 2, 3: 0})
    adultos["P4_1"] = adultos["P4_1"].map({1: 1, 2: 0})
    for col in columnas_antecedentes:
        adultos[col] = adultos[col].map({1: 1, 2: 0})

    return adultos


def unir_datasets(adultos, antropometria, bioquimica):
    columnas_adultos = COLUMNAS_UNION + [
        "ENT",
        "estado_nombre",
        "EDAD",
        "SEXO",
        "P3_1",
        "P4_1",
        "P7_1_1",
        "P7_1_2",
        "P7_1_3",
    ]
    columnas_antropometria = COLUMNAS_UNION + [
        "peso_kg",
        "talla_cm",
        "IMC",
        "pas_promedio",
        "pad_promedio",
    ]
    columnas_bioquimica = COLUMNAS_UNION + [
        "VALOR_GLU_SUERO",
        "VALOR_COLEST",
        "VALOR_TRIG",
        "VALOR_HB1AC",
        "VALOR_INSULINA",
        "VALOR_COL_HDL",
        "VALOR_COL_LDL",
    ]

    for df in (adultos, antropometria, bioquimica):
        for col in COLUMNAS_UNION:
            df[col] = df[col].astype(str).str.strip()

    df_base = pd.merge(
        adultos[columnas_adultos],
        antropometria[columnas_antropometria],
        on=COLUMNAS_UNION,
        how="left",
    )
    df_base = pd.merge(
        df_base,
        bioquimica[columnas_bioquimica],
        on=COLUMNAS_UNION,
        how="left",
    )

    return df_base.rename(
        columns={
            "EDAD": "edad",
            "SEXO": "sexo",
            "ENT": "cod_estado",
            "P3_1": "dx_diabetes",
            "P4_1": "dx_hipertension",
            "P7_1_1": "antec_familiar_diabetes_padre",
            "P7_1_2": "antec_familiar_diabetes_madre",
            "P7_1_3": "antec_familiar_diabetes_hermano",
            "VALOR_GLU_SUERO": "glucosa_suero_mgdl",
            "VALOR_COLEST": "colesterol_mgdl",
            "VALOR_TRIG": "trigliceridos_mgdl",
            "VALOR_HB1AC": "valor_hb1ac",
            "VALOR_INSULINA": "insulina_serica_miu_ml",
            "VALOR_COL_HDL": "colesterol_hdl_mgdl",
            "VALOR_COL_LDL": "colesterol_ldl_mgdl",
        }
    )


def ordenar_columnas(df):
    columnas_finales = [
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
        "dx_diabetes",
        "dx_hipertension",
        "antec_familiar_diabetes_padre",
        "antec_familiar_diabetes_madre",
        "antec_familiar_diabetes_hermano",
    ]
    faltantes = [col for col in columnas_finales if col not in df.columns]
    if faltantes:
        raise ValueError(f"Columnas faltantes en dataset base: {faltantes}")
    return df[columnas_finales]


def construir_dataset_base():
    adultos, antropometria, bioquimica = leer_datasets()
    verificar_columnas_necesarias(adultos, antropometria, bioquimica)

    adultos, antropometria, bioquimica = filtrar_region_centro_este(
        adultos, antropometria, bioquimica
    )
    antropometria = preparar_antropometria(antropometria)
    bioquimica = preparar_bioquimica(bioquimica)
    adultos = preparar_adultos(adultos)

    df_base = unir_datasets(adultos, antropometria, bioquimica)
    df_base = ordenar_columnas(df_base)

    ruta_salida = os.path.join(DATASETS_DIR, "dataset_base_diabetes.csv")
    df_base.to_csv(ruta_salida, index=False, encoding="utf-8-sig")
    print(f"Dataset base guardado: {ruta_salida} ({df_base.shape[0]} filas)")


if __name__ == "__main__":
    construir_dataset_base()
