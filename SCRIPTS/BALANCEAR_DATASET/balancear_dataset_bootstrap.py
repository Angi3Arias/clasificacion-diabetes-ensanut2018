"""Balancea categoria_glucosa mediante bootstrap reproducible."""

import os

import pandas as pd
from sklearn.utils import resample


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DATASETS_DIR = os.path.join(BASE_DIR, "DATASETS")

RANDOM_STATE = 42
ETIQUETAS_DIAGNOSTICO = {0: "Normal", 1: "Prediabetes", 2: "Diabetes"}


def leer_dataset_prediabetes():
    ruta = os.path.join(DATASETS_DIR, "dataset_prediabetes.csv")
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No se encontro '{ruta}'. Ejecuta crear_prediabetes.py."
        )
    return pd.read_csv(ruta, encoding="utf-8-sig", low_memory=False)


def validar_columna_diagnostico(df):
    if "categoria_glucosa" not in df.columns:
        raise ValueError("La columna 'categoria_glucosa' no existe.")

    valores = df["categoria_glucosa"].dropna().unique()
    if len(valores) < 3:
        raise ValueError(
            "La columna 'categoria_glucosa' debe contener las clases 0, 1 y 2."
        )


def mostrar_distribucion(df, titulo):
    total = len(df)
    conteos = df["categoria_glucosa"].value_counts().sort_index()

    print(titulo)
    for codigo, n in conteos.items():
        etiqueta = ETIQUETAS_DIAGNOSTICO.get(codigo, f"Codigo {codigo}")
        print(f"{etiqueta}: {n} ({n / total * 100:.1f}%)")


def detectar_grupos(df):
    conteos = df["categoria_glucosa"].value_counts()
    codigo_mayoria = conteos.idxmax()
    grupos_minoria = [codigo for codigo in conteos.index if codigo != codigo_mayoria]
    return codigo_mayoria, grupos_minoria, conteos[codigo_mayoria]


def aplicar_bootstrap(df, codigo_grupo, n_objetivo):
    df_grupo = df[df["categoria_glucosa"] == codigo_grupo]
    n_adicionales = n_objetivo - len(df_grupo)
    return resample(
        df_grupo,
        replace=True,
        n_samples=n_adicionales,
        random_state=RANDOM_STATE,
    )


def balancear_por_diagnostico(df):
    df_valido = df.dropna(subset=["categoria_glucosa"]).copy()
    codigo_mayoria, grupos_minoria, n_mayoria = detectar_grupos(df_valido)

    adicionales = [
        aplicar_bootstrap(df_valido, codigo_grupo, n_mayoria)
        for codigo_grupo in grupos_minoria
    ]
    df_balanceado = pd.concat([df_valido] + adicionales, ignore_index=True)
    return df_balanceado.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def balancear_dataset():
    df = leer_dataset_prediabetes()
    validar_columna_diagnostico(df)

    mostrar_distribucion(df.dropna(subset=["categoria_glucosa"]), "Distribucion original")
    df_balanceado = balancear_por_diagnostico(df)
    mostrar_distribucion(df_balanceado, "Distribucion balanceada")

    ruta_salida = os.path.join(DATASETS_DIR, "dataset_prediabetes_balanceado.csv")
    df_balanceado.to_csv(ruta_salida, index=False, encoding="utf-8-sig")
    print(f"Dataset balanceado guardado: {ruta_salida} ({df_balanceado.shape[0]} filas)")


if __name__ == "__main__":
    balancear_dataset()
