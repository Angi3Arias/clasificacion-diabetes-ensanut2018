"""Genera predicciones con modelos entrenados de un experimento.

Entradas:
    MODELOS/{NO_BALANCEADO,BALANCEADO}/modelos_entrenados/*.pkl
    CSV con las variables predictoras del modelo

Salida:
    MODELOS/{NO_BALANCEADO,BALANCEADO}/resultados/predicciones_nuevas_*.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
DATASETS_DIR = BASE_DIR / "DATASETS"

DIAG_MAP = {0: "Normal", 1: "Prediabetes", 2: "Diabetes"}
MODELOS = {
    "rf": ("random_forest.pkl", "Random Forest"),
    "nb": ("naive_bayes.pkl", "Naive Bayes"),
}
EXPERIMENTOS = {
    "no_balanceado": "NO_BALANCEADO",
    "balanceado": "BALANCEADO",
}


def cargar_modelo(modelo_key, experimento_key):
    archivo_modelo, nombre = MODELOS[modelo_key]
    experimento_dir = SCRIPT_DIR / EXPERIMENTOS[experimento_key]
    ruta_modelo = experimento_dir / "modelos_entrenados" / archivo_modelo
    if not ruta_modelo.exists():
        raise FileNotFoundError(
            f"No se encontro '{ruta_modelo}'. Ejecuta primero el entrenamiento."
        )
    return joblib.load(ruta_modelo), nombre, experimento_dir


def obtener_columnas_features(pipeline):
    preprocesador = pipeline.named_steps["preprocesador"]
    return preprocesador.transformers_[0][2]


def predecir(modelo_key, experimento_key, ruta_datos=None):
    pipeline, nombre_modelo, experimento_dir = cargar_modelo(modelo_key, experimento_key)
    if ruta_datos is None:
        ruta_datos = DATASETS_DIR / "dataset_prediabetes.csv"
    else:
        ruta_datos = Path(ruta_datos)

    df = pd.read_csv(ruta_datos, encoding="utf-8-sig", low_memory=False)
    columnas_features = obtener_columnas_features(pipeline)
    predicciones = pipeline.predict(df[columnas_features])

    resultado = df.copy()
    resultado["prediccion"] = predicciones
    resultado["prediccion_txt"] = resultado["prediccion"].map(DIAG_MAP)

    resultados_dir = experimento_dir / "resultados"
    resultados_dir.mkdir(parents=True, exist_ok=True)
    ruta_salida = resultados_dir / f"predicciones_nuevas_{modelo_key}.csv"
    resultado.to_csv(ruta_salida, index=False, encoding="utf-8-sig")

    print(f"Experimento: {EXPERIMENTOS[experimento_key]}")
    print(f"Modelo: {nombre_modelo}")
    print(f"Registros procesados: {len(resultado)}")
    print(f"Resultados guardados: {ruta_salida}")


def main():
    parser = argparse.ArgumentParser(
        description="Prediccion de diabetes con modelos entrenados"
    )
    parser.add_argument("--modelo", choices=["rf", "nb"], default="rf")
    parser.add_argument(
        "--experimento",
        choices=sorted(EXPERIMENTOS),
        default="no_balanceado",
    )
    parser.add_argument(
        "--archivo",
        default=None,
        help="Ruta a un CSV con las columnas requeridas por el modelo",
    )
    args = parser.parse_args()
    predecir(args.modelo, args.experimento, args.archivo)


if __name__ == "__main__":
    main()
