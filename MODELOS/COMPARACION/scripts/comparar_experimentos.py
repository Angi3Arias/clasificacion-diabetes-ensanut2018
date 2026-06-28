"""Compara los resultados principales de NO_BALANCEADO y BALANCEADO."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


SCRIPT_DIR = Path(__file__).resolve().parent
COMPARACION_DIR = SCRIPT_DIR.parent
MODELOS_DIR = COMPARACION_DIR.parent
BASE_DIR = MODELOS_DIR.parent

RESULTADOS_DIR = COMPARACION_DIR / "resultados"
GRAFICAS_DIR = COMPARACION_DIR / "graficas"
REPORTE_PATH = COMPARACION_DIR / "reporte_comparacion.md"

EXPERIMENTOS = {
    "NO_BALANCEADO": MODELOS_DIR / "NO_BALANCEADO" / "resultados",
    "BALANCEADO": MODELOS_DIR / "BALANCEADO" / "resultados",
}

METRICAS = ["accuracy", "precision", "recall", "f1_macro", "f1_weighted"]
MODELOS = {
    "random_forest": "Random Forest",
    "naive_bayes": "Naive Bayes",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sobrescribir", action="store_true")
    return parser.parse_args()


def preparar_carpetas():
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    GRAFICAS_DIR.mkdir(parents=True, exist_ok=True)


def validar_sobrescritura(sobrescribir):
    salidas = [
        RESULTADOS_DIR / "tabla_comparativa_metricas.csv",
        RESULTADOS_DIR / "comparacion_por_dataset.csv",
        RESULTADOS_DIR / "comparacion_por_modelo.csv",
        RESULTADOS_DIR / "matrices_confusion_comparadas.csv",
        REPORTE_PATH,
    ]
    existentes = [str(ruta) for ruta in salidas if ruta.exists()]
    if existentes and not sobrescribir:
        raise FileExistsError(
            "Ya existen resultados de comparacion. Usa --sobrescribir para reemplazarlos:\n"
            + "\n".join(existentes)
        )


def leer_metricas():
    tablas = []
    for experimento, carpeta in EXPERIMENTOS.items():
        ruta = carpeta / "metricas_modelos.csv"
        if not ruta.exists():
            raise FileNotFoundError(f"No existe {ruta}. Ejecuta primero el entrenamiento.")
        tabla = pd.read_csv(ruta, encoding="utf-8-sig")
        tabla["dataset"] = experimento
        tablas.append(tabla)
    return pd.concat(tablas, ignore_index=True)


def leer_matrices_confusion():
    filas = []
    for experimento, carpeta in EXPERIMENTOS.items():
        for archivo_modelo, nombre_modelo in MODELOS.items():
            ruta = carpeta / f"matriz_confusion_{archivo_modelo}.csv"
            if not ruta.exists():
                raise FileNotFoundError(f"No existe {ruta}. Ejecuta primero el entrenamiento.")

            matriz = pd.read_csv(ruta, index_col=0, encoding="utf-8-sig")
            matriz_larga = matriz.reset_index().melt(
                id_vars="index",
                var_name="clase_predicha",
                value_name="conteo",
            )
            matriz_larga = matriz_larga.rename(columns={"index": "clase_real"})
            matriz_larga["dataset"] = experimento
            matriz_larga["modelo"] = nombre_modelo
            filas.append(matriz_larga)
    return pd.concat(filas, ignore_index=True)


def guardar_tablas(metricas, matrices):
    tabla = metricas[["dataset", "modelo"] + METRICAS]
    tabla.to_csv(RESULTADOS_DIR / "tabla_comparativa_metricas.csv", index=False, encoding="utf-8-sig")

    por_dataset = tabla.groupby("dataset")[METRICAS].mean().reset_index()
    por_dataset.to_csv(RESULTADOS_DIR / "comparacion_por_dataset.csv", index=False, encoding="utf-8-sig")

    por_modelo = tabla.pivot(index="modelo", columns="dataset", values=METRICAS)
    por_modelo.to_csv(RESULTADOS_DIR / "comparacion_por_modelo.csv", encoding="utf-8-sig")

    matrices.to_csv(RESULTADOS_DIR / "matrices_confusion_comparadas.csv", index=False, encoding="utf-8-sig")
    return tabla, por_dataset


def graficar_metricas(tabla):
    datos = tabla.melt(
        id_vars=["dataset", "modelo"],
        value_vars=METRICAS,
        var_name="metrica",
        value_name="valor",
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(data=datos, x="metrica", y="valor", hue="dataset")
    plt.ylim(0, 1)
    plt.title("Comparacion de metricas por experimento")
    plt.xlabel("Metrica")
    plt.ylabel("Valor")
    plt.tight_layout()
    plt.savefig(GRAFICAS_DIR / "comparacion_metricas_por_dataset.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.barplot(data=datos, x="metrica", y="valor", hue="modelo")
    plt.ylim(0, 1)
    plt.title("Comparacion de metricas por modelo")
    plt.xlabel("Metrica")
    plt.ylabel("Valor")
    plt.tight_layout()
    plt.savefig(GRAFICAS_DIR / "comparacion_metricas_por_modelo.png", dpi=300)
    plt.close()


def tabla_markdown(tabla):
    texto = tabla.copy()
    for columna in texto.columns:
        if pd.api.types.is_float_dtype(texto[columna]):
            texto[columna] = texto[columna].map(lambda valor: f"{valor:.4f}")
        else:
            texto[columna] = texto[columna].astype(str)

    encabezado = "| " + " | ".join(texto.columns) + " |"
    separador = "| " + " | ".join(["---"] * len(texto.columns)) + " |"
    filas = ["| " + " | ".join(fila) + " |" for fila in texto.to_numpy()]
    return "\n".join([encabezado, separador] + filas)


def generar_reporte(tabla, por_dataset):
    mejor = tabla.loc[tabla["f1_macro"].idxmax()]
    lineas = [
        "# Reporte de comparacion de modelos",
        "",
        "## Metodologia",
        "",
        "Se comparan Random Forest y Naive Bayes en dos experimentos:",
        "",
        "- `NO_BALANCEADO`: entrenamiento directo con `DATASETS/dataset_prediabetes.csv`.",
        "- `BALANCEADO`: mismo dataset, split estratificado primero y bootstrap solo en entrenamiento.",
        "",
        "El test se mantiene sin balancear en ambos casos.",
        "",
        "## Metricas principales",
        "",
        "`precision` y `recall` son promedios ponderados. `f1_macro` da el mismo peso a cada clase "
        "y `f1_weighted` pondera por cantidad de casos.",
        "",
        tabla_markdown(tabla),
        "",
        "## Promedio por experimento",
        "",
        tabla_markdown(por_dataset),
        "",
        "## Resultado principal",
        "",
        f"La mejor combinacion por F1 macro fue {mejor['modelo']} con {mejor['dataset']} "
        f"({mejor['f1_macro']:.4f}).",
        "",
        "## Archivos de apoyo",
        "",
        "- `resultados/tabla_comparativa_metricas.csv`",
        "- `resultados/comparacion_por_dataset.csv`",
        "- `resultados/comparacion_por_modelo.csv`",
        "- `resultados/matrices_confusion_comparadas.csv`",
        "- `graficas/comparacion_metricas_por_dataset.png`",
        "- `graficas/comparacion_metricas_por_modelo.png`",
        "",
    ]
    REPORTE_PATH.write_text("\n".join(lineas), encoding="utf-8")


def main():
    args = parse_args()
    preparar_carpetas()
    validar_sobrescritura(args.sobrescribir)

    metricas = leer_metricas()
    matrices = leer_matrices_confusion()
    tabla, por_dataset = guardar_tablas(metricas, matrices)
    graficar_metricas(tabla)
    generar_reporte(tabla, por_dataset)

    print(f"Comparacion generada en {COMPARACION_DIR.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
