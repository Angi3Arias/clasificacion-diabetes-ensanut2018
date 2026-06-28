"""Entrena Random Forest y Naive Bayes en dos experimentos comparables."""

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.utils import resample


SCRIPT_DIR = Path(__file__).resolve().parent
MODELOS_DIR = SCRIPT_DIR.parent
BASE_DIR = MODELOS_DIR.parent

TARGET = "categoria_glucosa"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CLASES = {0: "Normal", 1: "Prediabetes", 2: "Diabetes"}
COLUMNAS_LLAVE = ["UPM", "VIV_SEL", "HOGAR", "NUMREN"]

VARIABLES_PREDICTORAS = [
    "edad",
    "sexo",
    "IMC",
    "pas_promedio",
    "pad_promedio",
    "colesterol_mgdl",
    "colesterol_hdl_mgdl",
    "colesterol_ldl_mgdl",
    "trigliceridos_mgdl",
    "insulina_serica_miu_ml",
    "dx_hipertension",
    "antec_familiar_diabetes_padre",
    "antec_familiar_diabetes_madre",
    "antec_familiar_diabetes_hermano",
]

# Estas variables se excluyen porque revelan directa o indirectamente la clase.
COLUMNAS_EXCLUIDAS = [
    "UPM",
    "VIV_SEL",
    "HOGAR",
    "NUMREN",
    "cod_estado",
    "estado_nombre",
    "peso_kg",
    "talla_cm",
    "glucosa_suero_mgdl",
    "valor_hb1ac",
    "cat_glucosa_ada",
    "cat_hba1c_ada",
    "dx_diabetes",
    TARGET,
]

JUSTIFICACION_EXCLUSIONES = {
    "glucosa_suero_mgdl": "Define directamente cat_glucosa_ada y participa en categoria_glucosa.",
    "valor_hb1ac": "Define directamente cat_hba1c_ada y participa en categoria_glucosa.",
    "cat_glucosa_ada": "Es una transformacion directa de glucosa_suero_mgdl.",
    "cat_hba1c_ada": "Es una transformacion directa de valor_hb1ac.",
    "dx_diabetes": "Fuerza la clase Diabetes cuando vale 1.",
}

EXPERIMENTOS = {
    "no_balanceado": {
        "nombre": "NO_BALANCEADO",
        "dataset": BASE_DIR / "DATASETS" / "dataset_prediabetes.csv",
        "directorio": MODELOS_DIR / "NO_BALANCEADO",
        "balancear_train": False,
    },
    "balanceado": {
        "nombre": "BALANCEADO",
        "dataset": BASE_DIR / "DATASETS" / "dataset_prediabetes.csv",
        "directorio": MODELOS_DIR / "BALANCEADO",
        "balancear_train": True,
    },
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--experimento", choices=sorted(EXPERIMENTOS), required=True)
    parser.add_argument("--sobrescribir", action="store_true")
    return parser.parse_args(argv)


def ruta_resultados(experimento):
    return experimento["directorio"] / "resultados"


def ruta_graficas(experimento):
    return experimento["directorio"] / "graficas"


def ruta_modelos(experimento):
    return experimento["directorio"] / "modelos_entrenados"


def preparar_carpetas(experimento):
    for ruta in [ruta_resultados(experimento), ruta_graficas(experimento), ruta_modelos(experimento)]:
        ruta.mkdir(parents=True, exist_ok=True)


def validar_sobrescritura(experimento, sobrescribir):
    salidas_principales = [
        ruta_resultados(experimento) / "metricas_modelos.csv",
        ruta_modelos(experimento) / "random_forest.pkl",
        ruta_modelos(experimento) / "naive_bayes.pkl",
    ]
    existentes = [str(ruta) for ruta in salidas_principales if ruta.exists()]
    if existentes and not sobrescribir:
        raise FileExistsError(
            "Ya existen resultados. Usa --sobrescribir para reemplazarlos:\n"
            + "\n".join(existentes)
        )


def cargar_dataset(experimento):
    ruta = experimento["dataset"]
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el dataset: {ruta}")

    datos = pd.read_csv(ruta, encoding="utf-8-sig", low_memory=False)
    requeridas = VARIABLES_PREDICTORAS + [TARGET] + COLUMNAS_LLAVE
    faltantes = [columna for columna in requeridas if columna not in datos.columns]
    if faltantes:
        raise ValueError(f"Columnas faltantes: {faltantes}")

    return datos.dropna(subset=[TARGET]).copy()


def separar_train_test(datos):
    # El split estratificado conserva proporciones similares de cada clase en train y test.
    return train_test_split(
        datos,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=datos[TARGET].astype(int),
    )


def balancear_solo_train(train_df):
    # El bootstrap se aplica solo al entrenamiento para no contaminar la evaluacion.
    grupos_balanceados = []
    conteos = train_df[TARGET].value_counts()
    n_objetivo = int(conteos.max())

    for clase in sorted(conteos.index):
        grupo = train_df[train_df[TARGET] == clase]
        if len(grupo) < n_objetivo:
            grupo = resample(
                grupo,
                replace=True,
                n_samples=n_objetivo,
                random_state=RANDOM_STATE + int(clase),
            )
        grupos_balanceados.append(grupo)

    return (
        pd.concat(grupos_balanceados, ignore_index=True)
        .sample(frac=1, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )


def preparar_datos_modelo(experimento, train_df):
    if experimento["balancear_train"]:
        return balancear_solo_train(train_df)
    return train_df.reset_index(drop=True)


def validar_sin_traslape(train_df, test_df):
    train_keys = set(map(tuple, train_df[COLUMNAS_LLAVE].astype(str).to_numpy()))
    test_keys = set(map(tuple, test_df[COLUMNAS_LLAVE].astype(str).to_numpy()))
    traslape = train_keys & test_keys
    test_repetido = test_df[COLUMNAS_LLAVE].astype(str).apply(tuple, axis=1).isin(traslape)

    resultado = {
        "columnas_llave": COLUMNAS_LLAVE,
        "llaves_unicas_train": len(train_keys),
        "llaves_unicas_test": len(test_keys),
        "llaves_traslapadas": len(traslape),
        "registros_test_con_llave_en_train": int(test_repetido.sum()),
        "sin_traslape": len(traslape) == 0 and int(test_repetido.sum()) == 0,
    }
    if not resultado["sin_traslape"]:
        raise ValueError(f"Se detecto traslape entre entrenamiento y prueba: {resultado}")
    return resultado


def crear_pipeline(modelo):
    imputador = ColumnTransformer(
        [("numericas", SimpleImputer(strategy="median"), VARIABLES_PREDICTORAS)],
        remainder="drop",
    )
    return Pipeline([("preprocesador", imputador), ("clasificador", modelo)])


def crear_modelos():
    random_forest = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return {
        "Random Forest": crear_pipeline(random_forest),
        "Naive Bayes": crear_pipeline(GaussianNB()),
    }


def nombre_archivo(nombre_modelo):
    return nombre_modelo.lower().replace(" ", "_")


def etiquetas_clases():
    return [CLASES[i] for i in sorted(CLASES)]


def calcular_metricas(y_test, y_pred):
    precision_weighted = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_weighted,
        "recall": recall_weighted,
        # F1 macro trata todas las clases por igual; F1 weighted pondera por cantidad de casos.
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }


def guardar_matriz_confusion(experimento, nombre_modelo, y_test, y_pred):
    archivo = nombre_archivo(nombre_modelo)
    matriz = confusion_matrix(y_test, y_pred, labels=sorted(CLASES))
    etiquetas = etiquetas_clases()

    matriz_df = pd.DataFrame(
        matriz,
        index=[f"Real_{etiqueta}" for etiqueta in etiquetas],
        columns=[f"Pred_{etiqueta}" for etiqueta in etiquetas],
    )
    matriz_df.to_csv(
        ruta_resultados(experimento) / f"matriz_confusion_{archivo}.csv",
        encoding="utf-8-sig",
    )

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=etiquetas,
        yticklabels=etiquetas,
        cbar_kws={"label": "Conteo"},
    )
    plt.title(f"Matriz de confusion - {nombre_modelo}")
    plt.xlabel("Prediccion")
    plt.ylabel("Valor real")
    plt.tight_layout()
    plt.savefig(ruta_graficas(experimento) / f"matriz_confusion_{archivo}.png", dpi=300)
    plt.close()


def entrenar_y_evaluar(experimento, nombre_modelo, pipeline, train_modelo, test_df):
    x_train = train_modelo[VARIABLES_PREDICTORAS].copy()
    y_train = train_modelo[TARGET].astype(int)
    x_test = test_df[VARIABLES_PREDICTORAS].copy()
    y_test = test_df[TARGET].astype(int)

    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    metricas = {
        "dataset": experimento["nombre"],
        "modelo": nombre_modelo,
        **calcular_metricas(y_test, y_pred),
    }

    guardar_matriz_confusion(experimento, nombre_modelo, y_test, y_pred)
    joblib.dump(pipeline, ruta_modelos(experimento) / f"{nombre_archivo(nombre_modelo)}.pkl")
    return metricas


def guardar_importancia_random_forest(experimento, pipeline):
    clasificador = pipeline.named_steps["clasificador"]
    importancias = pd.DataFrame(
        {"variable": VARIABLES_PREDICTORAS, "importancia": clasificador.feature_importances_}
    ).sort_values("importancia", ascending=False)

    importancias.to_csv(
        ruta_resultados(experimento) / "importancia_variables_random_forest.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plt.figure(figsize=(10, 7))
    top = importancias.head(15)
    sns.barplot(data=top, y="variable", x="importancia", hue="variable", legend=False)
    plt.title("Importancia de variables - Random Forest")
    plt.xlabel("Importancia")
    plt.ylabel("Variable")
    plt.tight_layout()
    plt.savefig(ruta_graficas(experimento) / "importancia_variables_random_forest.png", dpi=300)
    plt.close()


def ejecutar(experimento, sobrescribir=False):
    preparar_carpetas(experimento)
    validar_sobrescritura(experimento, sobrescribir)

    datos = cargar_dataset(experimento)
    train_df, test_df = separar_train_test(datos)
    train_modelo = preparar_datos_modelo(experimento, train_df)
    test_df = test_df.reset_index(drop=True)
    validacion = validar_sin_traslape(train_modelo, test_df)

    modelos_entrenados = crear_modelos()
    metricas = []
    for nombre_modelo, pipeline in modelos_entrenados.items():
        metricas.append(entrenar_y_evaluar(experimento, nombre_modelo, pipeline, train_modelo, test_df))

    guardar_importancia_random_forest(experimento, modelos_entrenados["Random Forest"])
    pd.DataFrame(metricas).to_csv(
        ruta_resultados(experimento) / "metricas_modelos.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Experimento {experimento['nombre']} completado con {experimento['dataset']}")
    print(f"Validacion de llaves: {validacion}")


def main(argv=None):
    args = parse_args(argv)
    ejecutar(EXPERIMENTOS[args.experimento], args.sobrescribir)


if __name__ == "__main__":
    main()
