# Predicción del acceso a la educación superior con datos del Censo 2022

Proyecto de titulación de la Maestría (UIDE, Grupo 6): **Aplicación de modelos de aprendizaje automático para predecir el acceso a educación superior utilizando datos del Censo 2022**.

Autores: Henry Pérez, John Plazarte y Diego Vaca.

Con los microdatos del Censo de Población y Vivienda 2022 (INEC), el proyecto estima la probabilidad de que una persona de 18 a 24 años **asista o haya asistido a la educación superior** (variable `ACCESO_ES`). Se comparan tres modelos: regresión logística, Random Forest y LightGBM. Cada uno se entrena dos veces, con los datos transformados y con los datos sin transformar.

## Estructura del repositorio

```
PROYECTO_MAESTRIA/
├── README.md
├── requirements.txt
├── datos/                         datos de entrada
│   ├── LEEME.md                   cómo obtener los archivos del censo
│   ├── DICCIONARIO_BDD_CANTON.xlsx
│   └── cantones_dpa.csv           nombres de provincias y cantones (formulario)
├── codigo/                        scripts numerados en orden de ejecución
│   ├── 01_limpieza_datos.py
│   ├── 02_transformacion_datos.py
│   ├── 03_modelos_datos_transformados.py
│   ├── 04_modelos_datos_sin_transformar.py
│   ├── 05_comparacion_transformado_vs_sin_transformar.py
│   ├── 06_app_formulario.py
│   ├── 07_analisis_complementarios.py
│   ├── utilidades_modelos.py      funciones comunes de 03 y 04 (no se ejecuta)
│   ├── preguntas_censo.py         preguntas y reglas del formulario (no se ejecuta)
│   ├── usar_modelo.py             predicción con los modelos de 03
│   ├── usar_modelo_sin_transformar.py   predicción con los modelos de 04
│   ├── ejemplos/                  personas de ejemplo en JSON
│   └── extra/
│       └── busqueda_hiperparametros_rf.py   verificación: búsqueda de hiperparámetros del RF
├── modelos/                       modelos entrenados (listos para usar)
│   ├── transformador/             reglas de transformación ajustadas
│   ├── datos_transformados/       regresión logística, Random Forest y LightGBM (.joblib)
│   │                              + métricas e importancia de variables (.json)
│   ├── datos_sin_transformar/     los mismos modelos con los datos sin transformar
│   ├── busqueda_hiperparametros_rf/   resultados (JSON) de la búsqueda de verificación
│   ├── analisis_complementarios/  resultados (JSON) de los análisis de robustez
│   └── calibracion/               calibrador isotónico de LightGBM (lo usa el formulario)
└── salidas/                       resultados generados por los scripts (no se versiona)
```

## Instalación

Se requiere Python 3.10 o superior.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (en Linux/Mac: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

## Uso rápido (no requiere los datos del censo)

Los modelos ya entrenados están en `modelos/`, así que se pueden usar de inmediato.

```bash
# Formulario web (se abre en http://localhost:8501)
python -m streamlit run codigo/06_app_formulario.py

# Predicción por línea de comandos con la persona de ejemplo
python codigo/usar_modelo.py
python codigo/usar_modelo_sin_transformar.py
```

## Reproducir todo el proceso

1. Copie en `datos/` los archivos del censo (ver `datos/LEEME.md`).
2. Ejecute los scripts en orden, desde la raíz del repositorio:

| Paso | Script | Qué hace | Salida principal |
|---|---|---|---|
| 1 | `01_limpieza_datos.py` | Diagnóstico de calidad, unión con la tabla Hogar, población de 18 a 24 años y variable objetivo | `salidas/fase1/02_dataset_limpio.csv` |
| 2 | `02_transformacion_datos.py` | Selección de predictores, partición por hogar, codificación *one-hot* y *target encoding* del cantón | `salidas/transformacion/dataset_transformado.csv`, `modelos/transformador/` |
| 3 | `03_modelos_datos_transformados.py` | Entrenamiento conjunto de la regresión logística, el Random Forest y LightGBM con los datos transformados: métricas, tiempos, importancia por permutación y elección del mejor modelo | `modelos/datos_transformados/` |
| 4 | `04_modelos_datos_sin_transformar.py` | Los mismos modelos con los códigos del censo sin transformar, con la misma partición | `modelos/datos_sin_transformar/` |
| 5 | `05_comparacion_transformado_vs_sin_transformar.py` | Compara ambos experimentos: métricas, prueba de DeLong y tiempos de entrenamiento | `salidas/comparacion/` |
| 6 | `06_app_formulario.py` | Prototipo demostrativo: permite elegir el modelo del paso 3 (por defecto, el mejor según `resultados_modelos.json`); con LightGBM muestra la probabilidad calibrada | — |
| 7 | `07_analisis_complementarios.py` | Robustez: modelo solo con bachilleres (ACCESO_ES_BACH), sensibilidad sin estado conyugal, parentesco y NBI, selección con validación, random forest con todos los registros, calibración, desempeño por etnia y SHAP | `salidas/analisis_complementarios/`, `modelos/analisis_complementarios/`, `modelos/calibracion/` |

Todos los procesos aleatorios usan una semilla fija, por lo que los resultados se reproducen. Los datasets generados (unos 700 MB) no se suben al repositorio.

## Análisis de verificación: búsqueda de hiperparámetros

Los modelos de los pasos 3 y 4 usan hiperparámetros fijos (ver el protocolo). Para comprobar que esa decisión no cambia la conclusión, `codigo/extra/busqueda_hiperparametros_rf.py` hace una búsqueda aleatoria de 12 combinaciones para el Random Forest. Usa validación cruzada de 3 particiones agrupada por hogar y semilla 2022. Se ejecuta después del paso 2 y tarda entre 20 y 40 minutos:

```bash
python codigo/extra/busqueda_hiperparametros_rf.py --etapa todo
```

Sus resultados (búsqueda, umbral, métricas e importancia) quedan en `modelos/busqueda_hiperparametros_rf/*.json`.

## Protocolo de comparación

- **Partición:** 80 % de los hogares para entrenamiento y 20 % para prueba (1.676.219 y 418.389 personas). Todos los jóvenes de un mismo hogar quedan en el mismo conjunto.
- **Hiperparámetros iguales** con ambos datasets. La regresión logística usa `class_weight="balanced"`. El Random Forest usa 200 árboles, hojas de al menos 50 personas y una muestra de 500.000 filas de entrenamiento. LightGBM usa 300 árboles, tasa de aprendizaje de 0,05 y 31 hojas.
- **Métrica principal:** AUC en el conjunto de prueba. También se reportan F1, sensibilidad, especificidad, precisión, exactitud, *log-loss*, Brier y tiempo de entrenamiento.

## Resultados principales (conjunto de prueba, 418.389 personas)

| Modelo | AUC (datos transformados) | AUC (sin transformar) | F1 (transformados) | Entrenamiento (s): transformados / sin transformar |
|---|---|---|---|---|
| Regresión logística | 0,787 | 0,751 | 0,662 | 12,0 / 148,0 |
| Random Forest | 0,794 | 0,794 | 0,667 | 46,4 / 24,0 |
| LightGBM (mejor modelo) | 0,801 | 0,800 | 0,673 | 22,7 / 19,7 |

Con los datos transformados, el AUC es igual o mayor en los tres modelos (prueba de DeLong, p < 0,05). El tiempo total de entrenamiento baja de 191,7 s a 81,1 s. Las métricas de cada modelo están en `modelos/*/metricas_*.json` y `modelos/*/resultados_modelos.json`.
