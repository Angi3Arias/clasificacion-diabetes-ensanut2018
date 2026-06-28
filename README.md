# Proyecto de clasificacion de categoria_glucosa

Este proyecto construye un dataset a partir de ENSANUT 2018, analiza la
distribucion de `categoria_glucosa`, entrena modelos de clasificacion y compara
dos experimentos: entrenamiento sin balanceo y entrenamiento con bootstrap solo
en el conjunto de entrenamiento.

## Estructura principal

```text
ANALISIS/
|-- NO_BALANCEADO/
`-- BALANCEADO/

DATASETS/
|-- dataset_base_diabetes.csv
|-- dataset_limpio_diabetes.csv
|-- dataset_prediabetes.csv
`-- dataset_prediabetes_balanceado.csv

ENSANUT/
|-- BASES_DATOS/
|-- CATALOGOS/
`-- CUESTIONARIOS/

SCRIPTS/
|-- GENERAR_DATASET/
|-- BALANCEAR_DATASET/
`-- ANALIZAR_DATASET/

MODELOS/
|-- scripts/
|   `-- entrenar_modelos.py
|-- NO_BALANCEADO/
|-- BALANCEADO/
|-- COMPARACION/
|-- predecir_diabetes.py
`-- requirements.txt
```

El flujo principal de modelos se ejecuta desde:

```text
MODELOS/scripts/entrenar_modelos.py
```

## Construccion del dataset

Las bases originales estan en `ENSANUT/BASES_DATOS/`:

| Base | Uso |
|---|---|
| `CS_ADULTOS.csv` | Edad, sexo, estado, diagnosticos y antecedentes familiares |
| `CN_ANTROPOMETRIA.csv` | Peso, talla y presion arterial |
| `detBioCronicosAdultos.csv` | Glucosa, HbA1c, colesterol, trigliceridos e insulina |

La union se hace por la llave:

```text
UPM, VIV_SEL, HOGAR, NUMREN
```

La region analizada es Centro-Este: Ciudad de Mexico, Hidalgo, Estado de
Mexico, Morelos, Puebla y Tlaxcala.

## Variable objetivo

La variable objetivo es `categoria_glucosa`:

| Valor | Clase | Criterio |
|---:|---|---|
| 0 | Normal | Glucosa < 100 mg/dL y HbA1c < 5.7% |
| 1 | Prediabetes | Glucosa 100-125 mg/dL o HbA1c 5.7-6.4% |
| 2 | Diabetes | Glucosa >= 126 mg/dL, HbA1c >= 6.5% o `dx_diabetes == 1` |

Si glucosa y HbA1c dan categorias distintas, se conserva la categoria mas
severa. Si `dx_diabetes == 1`, la categoria final es Diabetes.

## Balanceado y no balanceado

`DATASETS/dataset_prediabetes.csv` es el dataset principal. Su distribucion
final es:

| Clase | Registros |
|---|---:|
| Normal | 1427 |
| Prediabetes | 447 |
| Diabetes | 462 |

`DATASETS/dataset_prediabetes_balanceado.csv` es una version descriptiva
balanceada por bootstrap con 1427 registros por clase.

En el modelado, el experimento `BALANCEADO` no entrena directamente con el CSV
balanceado. El script carga `dataset_prediabetes.csv`, hace split estratificado
80/20 y aplica bootstrap solo al conjunto de entrenamiento. El test queda sin
balancear en ambos experimentos.

## Modelos

Se entrenan dos modelos:

| Modelo | Implementacion |
|---|---|
| Random Forest | `sklearn.ensemble.RandomForestClassifier` |
| Naive Bayes | `sklearn.naive_bayes.GaussianNB` |

Variables predictoras:

```text
edad
sexo
IMC
pas_promedio
pad_promedio
colesterol_mgdl
colesterol_hdl_mgdl
colesterol_ldl_mgdl
trigliceridos_mgdl
insulina_serica_miu_ml
dx_hipertension
antec_familiar_diabetes_padre
antec_familiar_diabetes_madre
antec_familiar_diabetes_hermano
```

Variables excluidas por data leakage: `glucosa_suero_mgdl`, `valor_hb1ac`,
`cat_glucosa_ada`, `cat_hba1c_ada` y `dx_diabetes`.

## Resultados

Resultados de modelos:

```text
MODELOS/NO_BALANCEADO/resultados/
MODELOS/NO_BALANCEADO/graficas/
MODELOS/NO_BALANCEADO/modelos_entrenados/
MODELOS/BALANCEADO/resultados/
MODELOS/BALANCEADO/graficas/
MODELOS/BALANCEADO/modelos_entrenados/
```

Comparacion final:

```text
MODELOS/COMPARACION/resultados/tabla_comparativa_metricas.csv
MODELOS/COMPARACION/resultados/comparacion_por_dataset.csv
MODELOS/COMPARACION/resultados/comparacion_por_modelo.csv
MODELOS/COMPARACION/resultados/matrices_confusion_comparadas.csv
MODELOS/COMPARACION/graficas/comparacion_metricas_por_dataset.png
MODELOS/COMPARACION/graficas/comparacion_metricas_por_modelo.png
MODELOS/COMPARACION/reporte_comparacion.md
```

## Reproducir el proyecto

Instalar dependencias:

```powershell
pip install -r MODELOS/requirements.txt
```

Regenerar datasets:

```powershell
python SCRIPTS/GENERAR_DATASET/construir_dataset_diabetes.py
python SCRIPTS/GENERAR_DATASET/limpiar_dataset_glucosa.py
python SCRIPTS/GENERAR_DATASET/crear_prediabetes.py
python SCRIPTS/BALANCEAR_DATASET/balancear_dataset_bootstrap.py
```

Regenerar analisis descriptivos:

```powershell
python SCRIPTS/ANALIZAR_DATASET/analisis_completo_diabetes.py --dataset ambos
```

Entrenar modelos y comparar:

```powershell
python MODELOS/scripts/entrenar_modelos.py --experimento no_balanceado --sobrescribir
python MODELOS/scripts/entrenar_modelos.py --experimento balanceado --sobrescribir
python MODELOS/COMPARACION/scripts/comparar_experimentos.py --sobrescribir
```

La guia para redactar el informe o articulo esta en `INVESTIGACION.md`.
