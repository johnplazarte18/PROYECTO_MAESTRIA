# -*- coding: utf-8 -*-
"""
03_modelos_datos_transformados.py
=================================
Entrena y evalúa los tres modelos del proyecto con el DATASET TRANSFORMADO
(salida de 02_transformacion_datos.py): regresión logística (línea base),
Random Forest y LightGBM. Objetivo: ACCESO_ES (1 = asiste o asistió a educación superior).

Partición: la columna CONJUNTO del dataset (80 % / 20 % por hogares). Dos jóvenes del
mismo hogar nunca quedan uno en entrenamiento y otro en prueba.

Columnas de cada modelo:
  - Regresión logística: dummies de las categóricas, de la provincia y de la edad
    (relación no lineal) + CANTON_TE (tasa de acceso del cantón, target encoding).
  - Random Forest y LightGBM: dummies de las categóricas y de la provincia + P03 (edad
    numérica) + CANTON_TE. Son los 67 predictores para árboles definidos en la transformación,
    con la misma información que reciben los modelos sin transformar (que incluyen I01).

Uso (desde la raíz del repositorio):
    python codigo/03_modelos_datos_transformados.py
    python codigo/03_modelos_datos_transformados.py --modelos "LightGBM"      (solo uno)

Genera:
    modelos/datos_transformados/*.joblib                 modelos listos para codigo/usar_modelo.py
    salidas/modelos_datos_transformados/                 métricas, probabilidades y gráfico
"""
import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utilidades_modelos as um  # noqa: E402

DATOS = os.path.join(um.RAIZ, "salidas", "transformacion", "dataset_transformado.csv")
CARPETA_MOD = os.path.join(um.RAIZ, "modelos", "datos_transformados")
CARPETA_RES = os.path.join(um.RAIZ, "salidas", "modelos_datos_transformados")
PREFIJOS_CATEGORICAS = ("AUR_", "P01_", "P02_", "P11_", "P31_", "P10R_",
                        "POB_IG_OS_", "DFUNC_", "ANALF_DIG_", "NBI_HOGAR_", "MIGRA_5A_")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", default=DATOS)
    ap.add_argument("--modelos", default="Regresión logística,Random Forest,LightGBM")
    a = ap.parse_args()
    if not os.path.exists(a.datos):
        sys.exit(f"No encuentro el dataset: {a.datos}. Ejecute antes 02_transformacion_datos.py")

    t0 = time.time()
    cols_csv = list(pd.read_csv(a.datos, nrows=0).columns)
    dummies_otras = [c for c in cols_csv if c.startswith(PREFIJOS_CATEGORICAS)]
    dummies_edad = [c for c in cols_csv if c.startswith("EDAD_")]
    dummies_prov = [c for c in cols_csv if c.startswith("I01_")]
    variables = {
        "Regresión logística": dummies_otras + dummies_prov + dummies_edad + ["CANTON_TE"],
        "Random Forest": dummies_otras + dummies_prov + ["P03", "CANTON_TE"],
        "LightGBM": dummies_otras + dummies_prov + ["P03", "CANTON_TE"],
    }
    usar = sorted(set(sum(variables.values(), [])) | {"ID_PER", "ID_HOG", "CONJUNTO", "ACCESO_ES",
                                                      "IMP_VOPA", "CANTON"})
    tipos = {c: "float32" for c in usar if c not in ("ID_PER", "ID_HOG", "CONJUNTO", "CANTON")}
    tipos.update({"ID_PER": str, "ID_HOG": str, "CONJUNTO": str, "CANTON": str})
    um.log(f"Leyendo {a.datos}")
    df = pd.read_csv(a.datos, usecols=usar, dtype=tipos)
    df["ACCESO_ES"] = df["ACCESO_ES"].astype(int)
    tr = df[df["CONJUNTO"] == "entrenamiento"]
    te = df[df["CONJUNTO"] == "prueba"].sort_values("ID_PER").reset_index(drop=True)
    um.log(f"Entrenamiento: {len(tr):,} | Prueba: {len(te):,} | lectura {time.time() - t0:.0f} s")

    # Tabla cantón -> CANTON_TE (en la prueba es constante por cantón: se ajustó con todo el entrenamiento)
    te_canton = te.groupby("CANTON")["CANTON_TE"].mean().to_dict()
    te_promedio = float(tr["CANTON_TE"].mean())

    modelos = um.crear_modelos()
    for nombre in [m.strip() for m in a.modelos.split(",")]:
        mod = modelos[nombre]
        m, p = um.entrenar_y_evaluar(nombre, mod, tr, te, variables[nombre])
        um.guardar_resultados(CARPETA_RES, nombre, m, p, te)
        imp = um.importancia(nombre, mod, variables[nombre])
        imp.to_csv(os.path.join(CARPETA_RES, f"importancia_{um.CLAVES[nombre]}.csv"), header=["importancia"])
        um.log(f"{nombre}: importancia por permutación (100.000 personas de la prueba, 3 repeticiones)")
        perm = um.importancia_permutacion(mod, te, variables[nombre])
        perm.to_csv(os.path.join(CARPETA_RES, f"importancia_permutacion_{um.CLAVES[nombre]}.csv"), index=False)
        os.makedirs(CARPETA_MOD, exist_ok=True)
        perm.to_json(os.path.join(CARPETA_MOD, f"importancia_permutacion_{um.CLAVES[nombre]}.json"),
                     orient="records", force_ascii=False, indent=1)
        um.guardar_paquete(CARPETA_MOD, nombre, {
            "modelo": mod, "variables": variables[nombre], "nombre": nombre, "objetivo": "ACCESO_ES",
            "clases": um.NOMBRES_CLASES, "umbral": um.UMBRAL, "te_canton": te_canton,
            "te_promedio": te_promedio, "metricas": m})
    um.resumen(CARPETA_RES, CARPETA_MOD, "datos transformados")
    um.log(f"Tiempo total: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
