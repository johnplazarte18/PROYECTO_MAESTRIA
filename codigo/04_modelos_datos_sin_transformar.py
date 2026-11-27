# -*- coding: utf-8 -*-
"""
04_modelos_datos_sin_transformar.py
===================================
Entrena los mismos tres modelos que 03_modelos_datos_transformados.py, con los mismos
hiperparámetros, pero a partir del DATASET LIMPIO (salida de 01_limpieza_datos.py),
SIN aplicar la etapa de transformación:
    - sin dummies: cada variable entra con su código del censo (P02 = 1/2, P11 = 1..8 ...)
    - sin target encoding: CANTON entra como número (1701)
    - migración con las dos variables originales (MIGRA_PROV_5A, MIGRA_CANTON_5A)

Para que la comparación sea justa se usa la MISMA partición por hogares que el dataset
transformado (columna CONJUNTO, unida por ID_PER). Así, ambos experimentos se evalúan
exactamente con las mismas 418.389 personas.

Uso (desde la raíz del repositorio):
    python codigo/04_modelos_datos_sin_transformar.py

Genera:
    modelos/datos_sin_transformar/*.joblib     modelos para codigo/usar_modelo_sin_transformar.py
    salidas/modelos_datos_sin_transformar/     métricas, probabilidades y gráfico
"""
import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utilidades_modelos as um  # noqa: E402

DATOS = os.path.join(um.RAIZ, "salidas", "fase1", "02_dataset_limpio.csv")
PARTICION = os.path.join(um.RAIZ, "salidas", "transformacion", "dataset_transformado.csv")
CARPETA_MOD = os.path.join(um.RAIZ, "modelos", "datos_sin_transformar")
CARPETA_RES = os.path.join(um.RAIZ, "salidas", "modelos_datos_sin_transformar")
VARIABLES = ["I01", "CANTON", "AUR", "P01", "P02", "P03", "P11", "P31", "P10R",
             "POB_IG_OS", "DFUNC", "ANALF_DIG", "NBI_HOGAR", "MIGRA_PROV_5A", "MIGRA_CANTON_5A"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", default=DATOS)
    ap.add_argument("--particion", default=PARTICION, help="dataset transformado (columnas ID_PER y CONJUNTO)")
    ap.add_argument("--modelos", default="Regresión logística,Random Forest,LightGBM")
    a = ap.parse_args()
    for f in (a.datos, a.particion):
        if not os.path.exists(f):
            sys.exit(f"No encuentro {f}. Ejecute antes 01_limpieza_datos.py y 02_transformacion_datos.py")

    t0 = time.time()
    um.log(f"Leyendo {a.datos}")
    df = pd.read_csv(a.datos, usecols=VARIABLES + ["ID_PER", "ID_HOG", "ACCESO_ES", "IMP_VOPA"],
                     dtype={"ID_PER": str, "ID_HOG": str})
    df[VARIABLES] = df[VARIABLES].astype("float32")      # los códigos entran como números ('0101' -> 101)
    df["ACCESO_ES"] = df["ACCESO_ES"].astype(int)
    part = pd.read_csv(a.particion, usecols=["ID_PER", "CONJUNTO"], dtype=str)
    df = df.merge(part, on="ID_PER", how="inner", validate="one_to_one")
    tr = df[df["CONJUNTO"] == "entrenamiento"]
    te = df[df["CONJUNTO"] == "prueba"].sort_values("ID_PER").reset_index(drop=True)
    um.log(f"Entrenamiento: {len(tr):,} | Prueba: {len(te):,} | lectura {time.time() - t0:.0f} s")

    # Códigos vistos en el entrenamiento: usar_modelo_sin_transformar.py rechaza valores que no lo son.
    valores_validos = {c: sorted(int(v) for v in tr[c].unique()) for c in VARIABLES if c != "P03"}
    desv = tr[VARIABLES].std().to_numpy()

    modelos = um.crear_modelos()
    for nombre in [m.strip() for m in a.modelos.split(",")]:
        mod = modelos[nombre]
        m, p = um.entrenar_y_evaluar(nombre, mod, tr, te, VARIABLES)
        um.guardar_resultados(CARPETA_RES, nombre, m, p, te)
        imp = um.importancia(nombre, mod, VARIABLES, X_std=desv)
        imp.to_csv(os.path.join(CARPETA_RES, f"importancia_{um.CLAVES[nombre]}.csv"), header=["importancia"])
        um.guardar_paquete(CARPETA_MOD, nombre, {
            "modelo": mod, "variables": VARIABLES, "nombre": nombre + " (sin transformar)",
            "objetivo": "ACCESO_ES", "clases": um.NOMBRES_CLASES, "umbral": um.UMBRAL,
            "valores_validos": valores_validos, "metricas": m})
    um.resumen(CARPETA_RES, CARPETA_MOD, "datos sin transformar")
    um.log(f"Tiempo total: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
