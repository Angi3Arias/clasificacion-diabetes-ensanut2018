# README del dataset

Este documento describe la construccion de los datasets usados para clasificar
`categoria_glucosa` en adultos de la region Centro-Este de Mexico con ENSANUT
2018.

## Archivos de entrada

Los archivos originales se conservan en:

```text
ENSANUT/BASES_DATOS/
ENSANUT/CATALOGOS/
ENSANUT/CUESTIONARIOS/
```

Bases usadas:

| Archivo | Contenido usado |
|---|---|
| `ENSANUT/BASES_DATOS/CS_ADULTOS.csv` | Edad, sexo, entidad, diagnosticos y antecedentes familiares |
| `ENSANUT/BASES_DATOS/CN_ANTROPOMETRIA.csv` | Peso, talla, presion sistolica y presion diastolica |
| `ENSANUT/BASES_DATOS/detBioCronicosAdultos.csv` | Glucosa, HbA1c, colesterol, trigliceridos e insulina |

La llave de union por persona es:

```text
UPM, VIV_SEL, HOGAR, NUMREN
```

## Region de estudio

Se filtran los estados de la region Centro-Este:

| Codigo | Estado |
|---:|---|
| 9 | Ciudad de Mexico |
| 13 | Hidalgo |
| 15 | Estado de Mexico |
| 17 | Morelos |
| 21 | Puebla |
| 29 | Tlaxcala |

## Pipeline de datos

| Paso | Script | Salida |
|---|---|---|
| 1 | `SCRIPTS/GENERAR_DATASET/construir_dataset_diabetes.py` | `DATASETS/dataset_base_diabetes.csv` |
| 2 | `SCRIPTS/GENERAR_DATASET/limpiar_dataset_glucosa.py` | `DATASETS/dataset_limpio_diabetes.csv` |
| 3 | `SCRIPTS/GENERAR_DATASET/crear_prediabetes.py` | `DATASETS/dataset_prediabetes.csv` |
| 4 | `SCRIPTS/BALANCEAR_DATASET/balancear_dataset_bootstrap.py` | `DATASETS/dataset_prediabetes_balanceado.csv` |

## Limpieza

La limpieza elimina duplicados, conserva registros con glucosa y HbA1c
disponibles, convierte variables numericas, reemplaza valores fuera de rangos
fisiologicos por `NaN` y recalcula `IMC`.

Rangos principales:

| Variable | Rango valido |
|---|---|
| `edad` | 18 a 120 |
| `peso_kg` | 25 a 300 |
| `talla_cm` | 120 a 230 |
| `glucosa_suero_mgdl` | 20 a 700 |
| `valor_hb1ac` | 3.0 a 20.0 |
| `colesterol_mgdl` | 50 a 600 |
| `colesterol_hdl_mgdl` | 5 a 150 |
| `colesterol_ldl_mgdl` | 10 a 400 |
| `trigliceridos_mgdl` | 20 a 3000 |
| `insulina_serica_miu_ml` | 0 a 500 |
| `pas_promedio` | 50 a 250 |
| `pad_promedio` | 20 a 150 |

## Categoria_glucosa

`categoria_glucosa` se calcula con criterios ADA:

| Valor | Categoria | Criterio |
|---:|---|---|
| 0 | Normal | Glucosa < 100 mg/dL y HbA1c < 5.7% |
| 1 | Prediabetes | Glucosa 100-125 mg/dL o HbA1c 5.7-6.4% |
| 2 | Diabetes | Glucosa >= 126 mg/dL, HbA1c >= 6.5% o `dx_diabetes == 1` |

Cuando los criterios dan categorias distintas, se conserva la categoria mas
severa.

## Distribucion final

| Dataset | Registros | Distribucion |
|---|---:|---|
| `DATASETS/dataset_prediabetes.csv` | 2336 | Normal: 1427, Prediabetes: 447, Diabetes: 462 |
| `DATASETS/dataset_prediabetes_balanceado.csv` | 4281 | Normal: 1427, Prediabetes: 1427, Diabetes: 1427 |

El dataset no balanceado representa la distribucion observada y es el dataset
principal de entrenamiento. El dataset balanceado se usa para analisis
descriptivo y comparacion visual.

## Analisis descriptivo

El script:

```text
SCRIPTS/ANALIZAR_DATASET/analisis_completo_diabetes.py
```

genera tablas y graficas comparables en:

```text
ANALISIS/NO_BALANCEADO/CSV/
ANALISIS/NO_BALANCEADO/GRAFICAS_BARRAS/
ANALISIS/NO_BALANCEADO/GRAFICAS_CIRCULARES/
ANALISIS/BALANCEADO/CSV/
ANALISIS/BALANCEADO/GRAFICAS_BARRAS/
ANALISIS/BALANCEADO/GRAFICAS_CIRCULARES/
```

## Modelado

Los modelos se entrenan desde:

```text
MODELOS/scripts/entrenar_modelos.py
```

En `NO_BALANCEADO`, el entrenamiento usa el train original. En `BALANCEADO`, el
script primero hace split estratificado 80/20 y despues aplica bootstrap solo al
train. El test permanece sin balancear para evaluar con una distribucion real.

## Ejecucion completa

```powershell
python SCRIPTS/GENERAR_DATASET/construir_dataset_diabetes.py
python SCRIPTS/GENERAR_DATASET/limpiar_dataset_glucosa.py
python SCRIPTS/GENERAR_DATASET/crear_prediabetes.py
python SCRIPTS/BALANCEAR_DATASET/balancear_dataset_bootstrap.py
python SCRIPTS/ANALIZAR_DATASET/analisis_completo_diabetes.py --dataset ambos
python MODELOS/scripts/entrenar_modelos.py --experimento no_balanceado --sobrescribir
python MODELOS/scripts/entrenar_modelos.py --experimento balanceado --sobrescribir
python MODELOS/COMPARACION/scripts/comparar_experimentos.py --sobrescribir
```
