# =====================================================================
#  USAR UN MODELO YA ENTRENADO por 03_modelos_datos_transformados.py
#  Estima la probabilidad de que una persona de 18 a 24 años acceda a
#  educación superior (ACCESO_ES), a partir de sus datos del censo.
#
#  No vuelve a leer el CSV ni a entrenar: carga el archivo .joblib.
#  Tampoco necesita transformador.joblib ni transformacion_datos.py: aquí se
#  repite la transformación (dummies + tasa de acceso del cantón) usando lo que
#  el modelo guardó dentro de su paquete.
#
#  Uso:
#    python codigo/usar_modelo.py                                  -> mejor modelo, persona de ejemplo
#    python codigo/usar_modelo.py random_forest.joblib             -> otro modelo de la carpeta
#    python codigo/usar_modelo.py mejor_modelo.joblib personas.csv -> varias personas (CSV, ';' o ',')
#    python codigo/usar_modelo.py mejor_modelo.joblib persona.json -> una persona (JSON como ejemplo_persona.json)
#
#  El CSV / JSON debe traer estas 15 columnas (códigos del censo):
#    CANTON (4 dígitos), AUR, P01, P02, P03, P09, P09P, P09C, P11, P31, P10R,
#    POB_IG_OS, DFUNC, ANALF_DIG, NBI_HOGAR
# =====================================================================
import os, sys, json
import joblib
import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA = os.path.join(RAIZ, "modelos", "datos_transformados")

# Las 15 entradas crudas que pide el modelo (ver ejemplo_persona.json)
ENTRADAS = ["CANTON", "AUR", "P01", "P02", "P03", "P09", "P09P", "P09C", "P11", "P31",
            "P10R", "POB_IG_OS", "DFUNC", "ANALF_DIG", "NBI_HOGAR"]

# Persona de ejemplo (igual que ejemplo_persona.json): se usa si no se pasa archivo.
EJEMPLO = {"CANTON": "1701", "AUR": 1, "P01": 3, "P02": 2, "P03": 19, "P09": 2, "P09P": "09",
           "P09C": "0901", "P11": 6, "P31": 6, "P10R": 2, "POB_IG_OS": 2, "DFUNC": 2,
           "ANALF_DIG": 2, "NBI_HOGAR": 2}


def transformar(personas, variables, te_canton, te_promedio):
    """Convierte datos crudos del censo en la matriz que espera el modelo.

    personas : DataFrame con las 15 columnas de ENTRADAS (una fila por persona)
    variables: lista de columnas del modelo, en su orden (viene en el paquete)
    te_canton: dict cantón -> CANTON_TE (tasa de acceso del cantón en entrenamiento)
    """
    d = personas.copy()
    faltan = [c for c in ENTRADAS if c not in d.columns]
    if faltan:
        sys.exit(f"Faltan columnas en los datos nuevos: {faltan}")

    # Los códigos se tratan como TEXTO (conservan ceros a la izquierda: '0901', '09').
    for c in ENTRADAS:
        d[c] = d[c].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    d["CANTON"] = d["CANTON"].str.zfill(4)
    d["P09P"] = d["P09P"].str.zfill(2)
    d["P09C"] = d["P09C"].str.zfill(4)
    d["P03"] = pd.to_numeric(d["P03"], errors="coerce")

    if d["P03"].isna().any():
        sys.exit("P03 (edad) debe ser un número.")
    if (~d["P03"].between(18, 24)).any():
        print("AVISO: hay edades fuera de 18-24; el modelo se entrenó solo con ese rango.")

    # Provincia = 2 primeros dígitos del cantón (en el entrenamiento: I01).
    d["I01"] = d["CANTON"].str[:2]

    # MIGRA_5A: dónde vivía hace 5 años.
    #   0 = mismo cantón | 1 = otro cantón de la misma provincia
    #   2 = otra provincia | 3 = otro país
    # P09: 1 = en esta ciudad/parroquia, 2 = en otro lugar del país, 3 = en otro país.
    migra = pd.Series("0", index=d.index)
    otro_lugar = d["P09"] == "2"
    migra[otro_lugar & (d["P09C"] != d["CANTON"])] = "1"
    migra[otro_lugar & (d["P09P"] != d["I01"])] = "2"
    migra[d["P09"] == "3"] = "3"
    d["MIGRA_5A"] = migra

    # CANTON_TE: tasa de acceso del cantón. Un cantón desconocido recibe el promedio.
    desconocidos = sorted(set(d["CANTON"]) - set(te_canton))
    if desconocidos:
        print(f"AVISO: cantones sin dato en el entrenamiento {desconocidos}; se usa el promedio.")
    d["CANTON_TE"] = d["CANTON"].map(te_canton).fillna(te_promedio)

    # Armar cada columna del modelo con la misma convención del dataset transformado:
    #   'P03' y 'CANTON_TE'      -> numéricas, tal cual
    #   'EDAD_21'                -> 1 si la edad es 21
    #   'P31_3', 'NBI_HOGAR_1'.. -> 1 si esa variable vale ese código (dummy)
    # La categoría de referencia (la que no tiene columna) queda en 0 en todas.
    X = pd.DataFrame(index=d.index)
    for col in variables:
        if col in ("P03", "CANTON_TE"):
            X[col] = d[col]
        elif col.startswith("EDAD_"):
            X[col] = (d["P03"] == int(col.split("_")[1])).astype(int)
        else:
            var, cat = col.rsplit("_", 1)            # 'POB_IG_OS_9' -> ('POB_IG_OS', '9')
            X[col] = (d[var] == cat).astype(int)
    return X[variables].astype("float32")


def cargar_personas(ruta):
    """Lee personas desde CSV o JSON; sin archivo, usa la persona de ejemplo."""
    if ruta is None:
        return pd.DataFrame([EJEMPLO])
    if ruta.lower().endswith(".json"):
        with open(ruta, encoding="utf-8") as f:
            datos = json.load(f)
        return pd.DataFrame(datos if isinstance(datos, list) else [datos])
    with open(ruta, encoding="utf-8-sig", errors="ignore") as f:
        sep = ";" if f.readline().count(";") > 0 else ","
    return pd.read_csv(ruta, sep=sep, dtype=str)       # todo como texto: conserva los ceros


if __name__ == "__main__":
    archivo = sys.argv[1] if len(sys.argv) > 1 else "mejor_modelo.joblib"
    ruta_personas = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RAIZ, "codigo", "ejemplos", "ejemplo_persona.json")

    paquete = joblib.load(os.path.join(CARPETA, archivo))
    modelo, variables = paquete["modelo"], paquete["variables"]
    umbral = paquete["umbral"]

    print(f"Modelo cargado: {paquete['nombre']}  (objetivo: {paquete['objetivo']})")
    print("Métricas en la prueba:",
          {k: round(v, 4) for k, v in paquete["metricas"].items() if isinstance(v, float)})

    personas = cargar_personas(ruta_personas)
    X = transformar(personas, variables, paquete["te_canton"], paquete["te_promedio"])

    prob = modelo.predict_proba(X)[:, 1]          # probabilidad de ACCEDER (clase 1)
    pred = (prob >= umbral).astype(int)

    resultado = personas[["CANTON", "P03", "P02", "NBI_HOGAR"]].copy()
    resultado["P(accede)"] = prob.round(3)
    resultado["Predicción"] = [paquete["clases"][int(p)] for p in pred]
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    print(f"\n(umbral = {umbral}: desde esa probabilidad se predice 'Accede')\n")
    print(resultado.to_string(index=False))

    if ruta_personas:                              # si vino un archivo, guardar el resultado
        salida = os.path.splitext(ruta_personas)[0] + "_predicciones.csv"
        personas.assign(**{"P(accede)": prob.round(4), "Predicción": pred}).to_csv(
            salida, index=False, encoding="utf-8-sig")
        print(f"\nPredicciones guardadas en: {salida}")
