# Reporte de comparacion de modelos

## Metodologia

Se comparan Random Forest y Naive Bayes en dos experimentos:

- `NO_BALANCEADO`: entrenamiento directo con `DATASETS/dataset_prediabetes.csv`.
- `BALANCEADO`: mismo dataset, split estratificado primero y bootstrap solo en entrenamiento.

El test se mantiene sin balancear en ambos casos.

## Metricas principales

`precision` y `recall` son promedios ponderados. `f1_macro` da el mismo peso a cada clase y `f1_weighted` pondera por cantidad de casos.

| dataset | modelo | accuracy | precision | recall | f1_macro | f1_weighted |
| --- | --- | --- | --- | --- | --- | --- |
| NO_BALANCEADO | Random Forest | 0.6453 | 0.5865 | 0.6453 | 0.4598 | 0.5943 |
| NO_BALANCEADO | Naive Bayes | 0.6517 | 0.6090 | 0.6517 | 0.4916 | 0.6209 |
| BALANCEADO | Random Forest | 0.6197 | 0.6069 | 0.6197 | 0.5058 | 0.6110 |
| BALANCEADO | Naive Bayes | 0.5983 | 0.5987 | 0.5983 | 0.4844 | 0.5985 |

## Promedio por experimento

| dataset | accuracy | precision | recall | f1_macro | f1_weighted |
| --- | --- | --- | --- | --- | --- |
| BALANCEADO | 0.6090 | 0.6028 | 0.6090 | 0.4951 | 0.6047 |
| NO_BALANCEADO | 0.6485 | 0.5977 | 0.6485 | 0.4757 | 0.6076 |

## Resultado principal

La mejor combinacion por F1 macro fue Random Forest con BALANCEADO (0.5058).

## Archivos de apoyo

- `resultados/tabla_comparativa_metricas.csv`
- `resultados/comparacion_por_dataset.csv`
- `resultados/comparacion_por_modelo.csv`
- `resultados/matrices_confusion_comparadas.csv`
- `graficas/comparacion_metricas_por_dataset.png`
- `graficas/comparacion_metricas_por_modelo.png`
