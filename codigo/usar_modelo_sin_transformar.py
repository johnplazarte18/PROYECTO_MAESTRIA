# =====================================================================
#  USAR UN MODELO ENTRENADO SIN TRANSFORMAR (04_modelos_datos_sin_transformar.py)
#  Estima la probabilidad de que una persona de 18 a 24 años acceda a
#  educación superior (ACCESO_ES), a partir de sus códigos del censo.
#
#  No hay transformación: el modelo recibe las 15 columnas tal como están en el
#  dataset limpio (02_dataset_limpio.csv). Solo se convierten los códigos a número
#  y se valida que sean códigos que el modelo vio en el entrenamiento.
#
#  Uso:
#    python codigo/usar_modelo_sin_transformar.py                                   -> mejor modelo + ejemplo
#    python codigo/usar_modelo_sin_transformar.py random_forest.joblib              -> otro modelo
#    python codigo/usar_modelo_sin_transformar.py mejor_modelo.joblib personas.csv  -> varias personas
#    python codigo/usar_modelo_sin_transformar.py mejor_modelo.joblib persona.json  -> una o varias (JSON)
#
#  Columnas (códigos del censo, ver ejemplo_persona_sin_transformar.json):
#    I01, CANTON, AUR, P01, P02, P03, P11, P31, P10R, POB_IG_OS, DFUNC,
#    ANALF_DIG, NBI_HOGAR, MIGRA_PROV_5A, MIGRA_CANTON_5A
# =====================================================================
import os, sys, json
import joblib
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA = os.path.join(RAIZ, "modelos", "datos_sin_transformar")
EJEMPLO = os.path.join(RAIZ, "codigo", "ejemplos", "ejemplo_persona_sin_transformar.json")


def preparar(personas, variables, valores_validos):
    """Pasa los códigos a número y detiene el script si alguno no es válido."""
    faltan = [c for c in variables if c not in personas.columns]
    if faltan:
        sys.exit(f"Faltan columnas en los datos nuevos: {faltan}")
    X = personas[variables].apply(lambda s: pd.to_numeric(s.astype(str).str.strip(), errors="coerce"))

    errores = []
    for c in variables:
        for fila, v in X[c].items():
            original = personas.at[fila, c]
            if pd.isna(v):
                errores.append(f"  fila {fila}: {c} = '{original}' no es un código numérico")
            elif c in valores_validos and int(v) not in valores_validos[c]:
                if c == "CANTON":
                    print(f"AVISO: fila {fila}: el cantón {original} no estuvo en el entrenamiento.")
                else:
                    errores.append(f"  fila {fila}: {c} = '{original}' no es válido. "
                                   f"Códigos posibles: {valores_validos[c]}")
    if errores:
        sys.exit("Datos con valores no válidos (envíe CÓDIGOS del censo, no texto):\n" + "\n".join(errores))
    if (~X["P03"].between(18, 24)).any():
        print("AVISO: hay edades fuera de 18-24; el modelo se entrenó solo con ese rango.")
    return X.astype("float32")


def cargar_personas(ruta):
    if ruta.lower().endswith(".json"):
        with open(ruta, encoding="utf-8") as f:
            datos = json.load(f)
        return pd.DataFrame(datos if isinstance(datos, list) else [datos])
    with open(ruta, encoding="utf-8-sig", errors="ignore") as f:
        sep = ";" if f.readline().count(";") > 0 else ","
    return pd.read_csv(ruta, sep=sep, dtype=str)


if __name__ == "__main__":
    archivo = sys.argv[1] if len(sys.argv) > 1 else "mejor_modelo.joblib"
    ruta_personas = sys.argv[2] if len(sys.argv) > 2 else EJEMPLO

    paquete = joblib.load(os.path.join(CARPETA, archivo))
    modelo, variables, umbral = paquete["modelo"], paquete["variables"], paquete["umbral"]
    print(f"Modelo cargado: {paquete['nombre']}  (objetivo: {paquete['objetivo']})")
    print("Métricas en la prueba:",
          {k: round(v, 4) for k, v in paquete["metricas"].items() if isinstance(v, float)})

    personas = cargar_personas(ruta_personas)
    X = preparar(personas, variables, paquete["valores_validos"])

    prob = modelo.predict_proba(X)[:, 1]
    pred = (prob >= umbral).astype(int)

    resultado = personas[["CANTON", "P03", "P02", "NBI_HOGAR"]].copy()
    resultado["P(accede)"] = prob.round(3)
    resultado["Predicción"] = [paquete["clases"][int(p)] for p in pred]
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    print(f"\n(umbral = {umbral}: desde esa probabilidad se predice 'Accede')\n")
    print(resultado.to_string(index=False))

    salida = os.path.splitext(ruta_personas)[0] + "_predicciones.csv"
    personas.assign(**{"P(accede)": prob.round(4), "Predicción": pred}).to_csv(
        salida, index=False, encoding="utf-8-sig")
    print(f"\nPredicciones guardadas en: {salida}")
