# -*- coding: utf-8 -*-
"""
02_transformacion_datos.py
=======================
Proyecto de titulación (Grupo 6, UIDE) — Transformación de datos para modelado.

Toma el dataset limpio de la Fase 1 (02_dataset_limpio.csv) y lo deja listo
para tres modelos:

  1. Regresión logística  -> variables categóricas en one-hot (matriz dispersa),
                             edad en categorías, cantón con codificación por
                             objetivo (target encoding con validación cruzada).
  2. LightGBM             -> DataFrame con columnas de tipo 'category'
                             (LightGBM las usa de forma nativa) y edad numérica.
  3. Random forest        -> matriz numérica: códigos ordinales para las
                             categóricas, cantón con codificación por objetivo.

Además permite enviar los datos de UNA persona (diccionario o archivo JSON)
y transformarlos exactamente igual que los datos de entrenamiento, para que un
modelo entrenado pueda predecir si accederá a la educación superior.

Etapas (--etapa):
  diagnostico  asociación de cada variable con el objetivo y redundancia
               entre predictores (justifica la selección).
  particion    división entrenamiento / prueba estratificada y agrupada por
               hogar (ID_HOG), para que hermanos no queden en ambos conjuntos.
  ajustar      ajusta los transformadores SOLO con entrenamiento y los guarda.
  exportar     guarda las matrices transformadas de entrenamiento y prueba.
  verificar    prueba rápida de extremo a extremo (no reemplaza a la Fase 2).
  csv          escribe dataset_transformado.csv: todos los predictores en formato
               numérico (columnas 0/1, edad, tasa del cantón), objetivo y
               partición, listo para cualquier modelo; y su diccionario.
  persona      transforma los datos de una persona (--persona archivo.json).
  todo         diagnostico + particion + ajustar + exportar + verificar + csv.

Uso:
  python codigo/02_transformacion_datos.py --etapa todo
  python codigo/02_transformacion_datos.py --salida modelos/transformador --etapa persona \
         --persona codigo/ejemplos/ejemplo_persona.json

Desde otro script (Fase 2):
  import transformacion_datos as td
  T = td.Transformador.cargar("modelos/transformador")
  X = T.transformar(df_personas, modelo="lightgbm")

Requisitos: pandas, numpy, scipy, scikit-learn >= 1.3, joblib (lightgbm solo
para la etapa verificar).
"""

import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
RAIZ_PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # raíz del repositorio
DEFAULT_ENTRADA = os.path.join(RAIZ_PROYECTO, "salidas", "fase1", "02_dataset_limpio.csv")
DEFAULT_SALIDA = os.path.join(RAIZ_PROYECTO, "salidas", "transformacion")
# Archivos que necesitan los modelos y el formulario: se copian a modelos/transformador
CARPETA_ARTEFACTOS = os.path.join(RAIZ_PROYECTO, "modelos", "transformador")
ARTEFACTOS = ["transformador.joblib", "metadatos_transformacion.json", "resumen_transformacion.json"]
SEMILLA = 2022
PROPORCION_PRUEBA = 0.20

# Variable objetivo: ACCESO_ES (definición del anteproyecto, toda la población
# de 18 a 24 años) o ACCESO_ES_BACH (solo quienes terminaron el bachillerato).
OBJETIVO_DEFAULT = "ACCESO_ES"

# Variables que la persona debe enviar (equivalen a preguntas del censo).
# Todas son códigos del diccionario del INEC, salvo CANTON (texto de 4 dígitos)
# y P03 (edad en años).
ENTRADAS = {
    "CANTON": "Cantón de residencia, código de 4 dígitos (provincia + cantón), p. ej. '1701'",
    "AUR": "Área: 1 urbana, 2 rural",
    "P01": "Parentesco con el representante del hogar (1 a 13)",
    "P02": "Sexo al nacer: 1 hombre, 2 mujer",
    "P03": "Edad en años cumplidos (18 a 24)",
    "P09": "Dónde vivía hace 5 años: 1 en esta ciudad/parroquia, 2 en otro lugar del país, 3 en otro país",
    "P09P": "Provincia donde vivía hace 5 años (2 dígitos); obligatorio si P09 = 2",
    "P09C": "Cantón donde vivía hace 5 años (4 dígitos); obligatorio si P09 = 2",
    "P11": "Autoidentificación étnica (1 a 8)",
    "P31": "Estado conyugal (1 a 6)",
    "P10R": "Idiomas en que se comunica (1 a 9)",
    "POB_IG_OS": "Identidad de género y orientación sexual: 1 LGBT+, 2 no LGBT+, 9 no sabe/no responde",
    "DFUNC": "Dificultad funcional: 1 con dificultad, 2 sin dificultad, 9 se ignora",
    "ANALF_DIG": "1 no usa celular, internet, computadora ni tablet; 2 usa al menos uno",
    "NBI_HOGAR": "Pobreza por NBI del hogar: 1 pobre, 2 no pobre, 9 sin dato (vivienda colectiva)",
}

# Predictores finales (después de construir las derivadas)
CATEGORICAS = ["I01", "AUR", "P01", "P02", "P11", "P31", "P10R", "POB_IG_OS", "DFUNC",
               "ANALF_DIG", "NBI_HOGAR", "MIGRA_5A"]
ALTA_CARDINALIDAD = ["CANTON"]          # 221 categorías
NUMERICAS = ["P03"]

# Variables del dataset limpio que NO entran al modelo y por qué
EXCLUIDAS = {
    "ID_PER": "identificador",
    "ID_HOG": "identificador (se usa para agrupar la partición)",
    "I02": "redundante: contenido en CANTON",
    "P15": "fuga de información: asistencia actual",
    "P17": "construye la variable objetivo",
    "P18": "construye la elegibilidad",
    "P20": "fuga de información: título obtenido",
    "COND_BACH": "derivada de P17/P18",
    "COND_EDU": "derivada de P17/P18",
    "ACCESO_ES": "variable objetivo",
    "ACCESO_ES_BACH": "variable objetivo alternativa",
    "P2101": "causalidad inversa probable (uso de TIC por estudiar); fuera de la Tabla 1 del V4; resumida en ANALF_DIG",
    "P2102": "causalidad inversa probable; fuera de la Tabla 1 del V4; resumida en ANALF_DIG",
    "P2103": "causalidad inversa probable (V de Cramér 0,53 con el objetivo); fuera de la Tabla 1 del V4",
    "P2104": "causalidad inversa probable; fuera de la Tabla 1 del V4; resumida en ANALF_DIG",
    "P09": "resumida en MIGRA_5A",
    "P09P": "redundante con CANTON (V = 0,91); resumida en MIGRA_5A",
    "P09C": "redundante con CANTON (V = 0,92); resumida en MIGRA_5A",
    "MIGRA_PROV_5A": "resumida en MIGRA_5A",
    "MIGRA_CANTON_5A": "resumida en MIGRA_5A",
    "P36": "redundante con P02 (V = 0,93); su información adicional está en POB_IG_OS",
    "LGB": "redundante con POB_IG_OS (V = 0,95)",
    "P11R": "agrupación de P11 (el V4 usa P11)",
    "TDFUNC": "detalle de DFUNC",
    "VIV_COLECTIVA": "redundante con P01 (P01 = 12 o 13) y con NBI_HOGAR = 9",
    "P08": "fuera de la Tabla 1 del V4",
    "P08P": "fuera de la Tabla 1 del V4",
    "P13": "fuera de la Tabla 1 del V4",
    "IMP_VOPA": "marca de calidad: se conserva para análisis de sensibilidad, no es predictor",
}

DTYPES_LECTURA = {"ID_PER": str, "ID_HOG": str, "I01": str, "I02": str, "CANTON": str,
                  "P08P": str, "P09P": str, "P09C": str}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Construcción de variables (misma función para entrenamiento y nuevas personas)
# ---------------------------------------------------------------------------
def construir_variables(df):
    """Recibe columnas con los códigos del censo y devuelve los predictores.

    - CANTON se normaliza a 4 dígitos e I01 se deriva de sus 2 primeros.
    - MIGRA_5A resume la migración de los últimos 5 años:
        0 = mismo cantón, 1 = otro cantón de la misma provincia,
        2 = otra provincia, 3 = otro país.
    """
    d = pd.DataFrame(index=df.index)
    canton = df["CANTON"].astype(str).str.strip().str.zfill(4)
    d["CANTON"] = canton
    d["I01"] = canton.str[:2]
    for c in ["AUR", "P01", "P02", "P11", "P31", "P10R", "POB_IG_OS", "DFUNC", "ANALF_DIG",
              "NBI_HOGAR"]:
        d[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64").astype(str)
    d["P03"] = pd.to_numeric(df["P03"], errors="coerce").astype(float)
    p09 = pd.to_numeric(df["P09"], errors="coerce")
    p09p = df["P09P"].astype(str).str.strip().str.zfill(2) if "P09P" in df else pd.Series("", index=df.index)
    p09c = df["P09C"].astype(str).str.strip().str.zfill(4) if "P09C" in df else pd.Series("", index=df.index)
    migra = np.select(
        [p09 == 3,
         (p09 == 2) & (p09p != canton.str[:2]),
         (p09 == 2) & (p09c != canton)],
        [3, 2, 1], default=0)
    d["MIGRA_5A"] = pd.Series(migra, index=df.index).astype(str)
    return d[CATEGORICAS + ALTA_CARDINALIDAD + NUMERICAS]


def _target_encoder():
    """Codificación por objetivo con validación cruzada interna (5 particiones).

    En entrenamiento, cada registro recibe la tasa de su cantón calculada sin
    su propia partición, lo que evita la fuga de información. Compatible con
    scikit-learn 1.3 en adelante.
    """
    import sklearn
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import TargetEncoder
    mayor, menor = (int(x) for x in sklearn.__version__.split(".")[:2])
    if (mayor, menor) >= (1, 9):
        return TargetEncoder(target_type="binary", cv=KFold(5, shuffle=True, random_state=SEMILLA))
    return TargetEncoder(target_type="binary", cv=5, shuffle=True, random_state=SEMILLA)


# ---------------------------------------------------------------------------
# Transformador para los tres modelos
# ---------------------------------------------------------------------------
class Transformador:
    """Ajusta y aplica las transformaciones de cada modelo.

    Todo se ajusta solo con el conjunto de entrenamiento para evitar fuga de
    información hacia el conjunto de prueba.
    """

    def __init__(self, objetivo=OBJETIVO_DEFAULT):
        self.objetivo = objetivo
        self.categorias = {}          # categorías vistas en entrenamiento
        self.ct_logistica = None
        self.ct_arboles = None
        self.nombres_logistica = None
        self.nombres_arboles = None

    # -- ajuste --------------------------------------------------------------
    def ajustar(self, X, y):
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

        for c in CATEGORICAS + ALTA_CARDINALIDAD:
            self.categorias[c] = sorted(X[c].dropna().unique().tolist())
        cats = [self.categorias[c] for c in CATEGORICAS]

        # Regresión logística: one-hot; las categorías con menos de 500 casos se
        # agrupan en una categoría "poco frecuente" para estabilizar los
        # coeficientes. Edad como categoría (la relación con el acceso no es
        # lineal: sube entre 18 y 20 años y luego se estabiliza). Cantón con
        # target encoding con validación cruzada interna (sklearn TargetEncoder).
        self.ct_logistica = ColumnTransformer([
            ("cat", OneHotEncoder(categories=cats, handle_unknown="infrequent_if_exist",
                                  min_frequency=500, sparse_output=True), CATEGORICAS),
            ("edad", OneHotEncoder(categories=[[18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0]],
                                   handle_unknown="ignore", sparse_output=True), NUMERICAS),
            ("canton", _target_encoder(), ALTA_CARDINALIDAD),
        ], sparse_threshold=1.0)

        # Random forest: códigos ordinales (los árboles no necesitan escalar),
        # edad numérica y cantón con target encoding.
        self.ct_arboles = ColumnTransformer([
            ("cat", OrdinalEncoder(categories=cats, handle_unknown="use_encoded_value",
                                   unknown_value=-1, dtype=np.float32), CATEGORICAS),
            ("edad", "passthrough", NUMERICAS),
            ("canton", _target_encoder(), ALTA_CARDINALIDAD),
        ], sparse_threshold=0.0)

        # fit_transform usa cross-fitting en TargetEncoder (sin fuga en entrenamiento)
        Xl = self.ct_logistica.fit_transform(X, y)
        Xa = self.ct_arboles.fit_transform(X, y)
        self.nombres_logistica = list(self.ct_logistica.get_feature_names_out())
        self.nombres_arboles = list(self.ct_arboles.get_feature_names_out())
        return Xl, Xa

    # -- aplicación ----------------------------------------------------------
    def transformar(self, X, modelo):
        """modelo: 'logistica', 'random_forest' o 'lightgbm'."""
        if modelo == "logistica":
            return sparse.csr_matrix(self.ct_logistica.transform(X))
        if modelo == "random_forest":
            return np.asarray(self.ct_arboles.transform(X), dtype=np.float32)
        if modelo == "lightgbm":
            out = X.copy()
            for c in CATEGORICAS + ALTA_CARDINALIDAD:
                out[c] = pd.Categorical(out[c], categories=self.categorias[c])
            return out
        raise ValueError("modelo debe ser 'logistica', 'random_forest' o 'lightgbm'")

    def guardar(self, carpeta):
        os.makedirs(carpeta, exist_ok=True)
        joblib.dump(self, os.path.join(carpeta, "transformador.joblib"))
        meta = {"objetivo": self.objetivo, "entradas": ENTRADAS,
                "categoricas": CATEGORICAS, "alta_cardinalidad": ALTA_CARDINALIDAD,
                "numericas": NUMERICAS, "excluidas": EXCLUIDAS,
                "categorias_entrenamiento": self.categorias,
                "columnas_logistica": self.nombres_logistica,
                "columnas_random_forest": self.nombres_arboles,
                "columnas_lightgbm": CATEGORICAS + ALTA_CARDINALIDAD + NUMERICAS,
                "categoricas_lightgbm": CATEGORICAS + ALTA_CARDINALIDAD}
        with open(os.path.join(carpeta, "metadatos_transformacion.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=1)

    @staticmethod
    def cargar(carpeta):
        return joblib.load(os.path.join(carpeta, "transformador.joblib"))


# ---------------------------------------------------------------------------
# Validación de los datos de una persona
# ---------------------------------------------------------------------------
def validar_persona(p, T):
    """Revisa que los parámetros enviados existan y tengan códigos válidos."""
    errores = []
    faltan = [k for k in ENTRADAS if k not in p and k not in ("P09P", "P09C")]
    if faltan:
        errores.append(f"faltan campos: {', '.join(faltan)}")
    if str(p.get("P09")) == "2" and (not p.get("P09P") or not p.get("P09C")):
        errores.append("si P09 = 2 debe enviar P09P y P09C")
    try:
        edad = float(p.get("P03"))
        if not 18 <= edad <= 24:
            errores.append("P03 (edad) debe estar entre 18 y 24 años: el modelo solo se entrenó con ese rango")
    except (TypeError, ValueError):
        errores.append("P03 debe ser numérica")
    if errores:
        return errores
    X = construir_variables(pd.DataFrame([p]))
    for c in CATEGORICAS + ALTA_CARDINALIDAD:
        v = X[c].iloc[0]
        if v not in T.categorias[c]:
            errores.append(f"{c} = {v} no es un código válido ({ENTRADAS.get(c, c)}). "
                           f"Valores aceptados: {', '.join(T.categorias[c][:30])}"
                           f"{'…' if len(T.categorias[c]) > 30 else ''}")
    return errores


def transformar_persona(p, carpeta, modelo=None):
    """Transforma los datos de una persona para uno o los tres modelos."""
    T = Transformador.cargar(carpeta)
    errores = validar_persona(p, T)
    if errores:
        raise ValueError("Datos inválidos:\n - " + "\n - ".join(errores))
    X = construir_variables(pd.DataFrame([p]))
    modelos = [modelo] if modelo else ["logistica", "random_forest", "lightgbm"]
    return {m: T.transformar(X, m) for m in modelos}


# ---------------------------------------------------------------------------
# Etapas
# ---------------------------------------------------------------------------
def cargar_limpio(ruta, objetivo):
    cache = ruta + ".pkl"
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(ruta):
        d = pd.read_pickle(cache)
    else:
        d = pd.read_csv(ruta, dtype=DTYPES_LECTURA)
        d.to_pickle(cache)
    if objetivo == "ACCESO_ES_BACH":
        d = d[d["ACCESO_ES_BACH"].notna()]
    return d.reset_index(drop=True)


def etapa_diagnostico(args):
    """Asociación con el objetivo y redundancia entre predictores (V de Cramér)."""
    from itertools import combinations
    from scipy.stats.contingency import association
    d = cargar_limpio(args.entrada, args.objetivo)
    y = d[args.objetivo].astype(int)
    X = construir_variables(d)
    candidatas = {**{c: d[c] for c in d.columns if c not in ("ID_PER", "ID_HOG") and
                     not c.startswith("ACCESO") and not c.startswith("COND")},
                  "MIGRA_5A": X["MIGRA_5A"]}
    filas = []
    for c, s in candidatas.items():
        s = s.fillna(-1)
        ct = pd.crosstab(s, y)
        tasas = (ct[1] / ct.sum(1) * 100) if 1 in ct else pd.Series(dtype=float)
        filas.append({"variable": c, "categorias": int(s.nunique()),
                      "v_cramer_objetivo": round(float(association(ct.values, method="cramer")), 4),
                      "categoria_menos_frecuente_n": int(ct.sum(1).min()),
                      "tasa_min_%": round(float(tasas.min()), 1), "tasa_max_%": round(float(tasas.max()), 1),
                      "uso": "predictor" if c in CATEGORICAS + ALTA_CARDINALIDAD + NUMERICAS else
                      "excluida: " + EXCLUIDAS.get(c, "no aplica")})
    a = pd.DataFrame(filas).sort_values("v_cramer_objetivo", ascending=False)
    a.to_csv(os.path.join(args.salida, "diag_asociacion_con_objetivo.csv"), index=False, encoding="utf-8-sig")
    m = d.sample(min(400_000, len(d)), random_state=SEMILLA)
    Xm = construir_variables(m)
    pred = CATEGORICAS + ALTA_CARDINALIDAD + NUMERICAS
    red = []
    for p1, p2 in combinations(pred, 2):
        v = association(pd.crosstab(Xm[p1], Xm[p2]).values, method="cramer")
        red.append({"variable_1": p1, "variable_2": p2, "v_cramer": round(float(v), 4)})
    r = pd.DataFrame(red).sort_values("v_cramer", ascending=False)
    r.to_csv(os.path.join(args.salida, "diag_redundancia_predictores.csv"), index=False, encoding="utf-8-sig")
    hog = d["ID_HOG"].value_counts()
    res = {"objetivo": args.objetivo, "registros": int(len(d)), "tasa_positiva_%": float(100 * y.mean()),
           "hogares": int(len(hog)), "hogares_con_mas_de_un_joven": int((hog > 1).sum()),
           "personas_en_hogares_compartidos": int(hog[hog > 1].sum()),
           "max_v_entre_predictores": r.iloc[0].to_dict()}
    guardar_json(args.salida, "diagnostico", res)
    log(f"diagnóstico: {len(a)} variables evaluadas; mayor redundancia entre predictores "
        f"{r.iloc[0]['variable_1']}–{r.iloc[0]['variable_2']} (V = {r.iloc[0]['v_cramer']})")
    print(a.head(12).to_string(index=False))


def etapa_particion(args):
    """Partición agrupada por hogar y estratificada por la composición del hogar.

    Se sortean hogares, no personas: todos los jóvenes de un hogar quedan en el
    mismo conjunto. Para conservar la proporción de la variable objetivo, los
    hogares se agrupan en estratos según el número de jóvenes (1, 2, 3, 4 o más)
    y el número de ellos con acceso, y dentro de cada estrato se envía a prueba
    el 20 % de los hogares. Es equivalente a StratifiedGroupKFold, pero escala a
    millones de hogares.
    """
    d = cargar_limpio(args.entrada, args.objetivo)
    y = d[args.objetivo].astype(int).values
    h = pd.DataFrame({"ID_HOG": d["ID_HOG"].values, "y": y}).groupby("ID_HOG")["y"].agg(["size", "sum"])
    h["n"] = h["size"].clip(upper=4)
    h["k"] = np.minimum(h["sum"], h["n"])
    h["estrato"] = h["n"].astype(str) + "_" + h["k"].astype(str)
    rng = np.random.default_rng(SEMILLA)
    h["azar"] = rng.random(len(h))
    h["rango"] = h.groupby("estrato")["azar"].rank(pct=True, method="first")
    hog_prueba = set(h.index[h["rango"] <= PROPORCION_PRUEBA])
    conjunto = np.where(d["ID_HOG"].isin(hog_prueba).values, "prueba", "entrenamiento").astype(object)
    part = pd.DataFrame({"ID_PER": d["ID_PER"], "ID_HOG": d["ID_HOG"], "conjunto": conjunto})
    part.to_csv(os.path.join(args.salida, "particion_entrenamiento_prueba.csv"), index=False)
    tr = conjunto == "entrenamiento"
    comun = set(d.loc[tr, "ID_HOG"]) & set(d.loc[~tr, "ID_HOG"])
    res = {"entrenamiento": int(tr.sum()), "prueba": int((~tr).sum()),
           "tasa_entrenamiento_%": float(100 * y[tr].mean()), "tasa_prueba_%": float(100 * y[~tr].mean()),
           "hogares_en_ambos_conjuntos": len(comun),
           "imputados_entrenamiento": int((d.loc[tr, "IMP_VOPA"] == 1).sum()),
           "imputados_prueba": int((d.loc[~tr, "IMP_VOPA"] == 1).sum())}
    guardar_json(args.salida, "particion", res)
    log(f"partición: {res['entrenamiento']:,} entrenamiento / {res['prueba']:,} prueba; "
        f"tasa {res['tasa_entrenamiento_%']:.2f} % / {res['tasa_prueba_%']:.2f} %; "
        f"hogares en ambos conjuntos: {len(comun)}")


def _datos_particion(args):
    d = cargar_limpio(args.entrada, args.objetivo)
    part = pd.read_csv(os.path.join(args.salida, "particion_entrenamiento_prueba.csv"),
                       dtype={"ID_PER": str, "ID_HOG": str})
    if not (part["ID_PER"].values == d["ID_PER"].values).all():
        raise SystemExit("La partición no corresponde al dataset; ejecute de nuevo --etapa particion.")
    tr = (part["conjunto"] == "entrenamiento").values
    return d, tr


def etapa_ajustar(args):
    d, tr = _datos_particion(args)
    X = construir_variables(d)
    y = d[args.objetivo].astype(int).values
    T = Transformador(args.objetivo)
    Xl, Xa = T.ajustar(X[tr], y[tr])
    T.guardar(args.salida)
    sparse.save_npz(os.path.join(args.salida, "X_entrenamiento_logistica.npz"), sparse.csr_matrix(Xl))
    np.save(os.path.join(args.salida, "X_entrenamiento_random_forest.npy"), np.asarray(Xa, dtype=np.float32))
    np.save(os.path.join(args.salida, "y_entrenamiento.npy"), y[tr].astype(np.int8))
    log(f"transformadores ajustados: logística {len(T.nombres_logistica)} columnas; "
        f"random forest {len(T.nombres_arboles)} columnas; LightGBM {len(CATEGORICAS + ALTA_CARDINALIDAD + NUMERICAS)} columnas")


def etapa_exportar(args):
    d, tr = _datos_particion(args)
    X = construir_variables(d)
    y = d[args.objetivo].astype(int).values
    T = Transformador.cargar(args.salida)
    sparse.save_npz(os.path.join(args.salida, "X_prueba_logistica.npz"), T.transformar(X[~tr], "logistica"))
    np.save(os.path.join(args.salida, "X_prueba_random_forest.npy"), T.transformar(X[~tr], "random_forest"))
    np.save(os.path.join(args.salida, "y_prueba.npy"), y[~tr].astype(np.int8))
    # LightGBM: se guarda el DataFrame con tipos 'category' (entrenamiento y prueba)
    T.transformar(X[tr], "lightgbm").to_pickle(os.path.join(args.salida, "X_entrenamiento_lightgbm.pkl"))
    T.transformar(X[~tr], "lightgbm").to_pickle(os.path.join(args.salida, "X_prueba_lightgbm.pkl"))
    # Identificadores e IMP_VOPA alineados con las matrices (análisis de sensibilidad)
    d.loc[tr, ["ID_PER", "ID_HOG", "IMP_VOPA"]].to_csv(os.path.join(args.salida, "ids_entrenamiento.csv"), index=False)
    d.loc[~tr, ["ID_PER", "ID_HOG", "IMP_VOPA"]].to_csv(os.path.join(args.salida, "ids_prueba.csv"), index=False)
    log("matrices de prueba y de LightGBM exportadas")


def etapa_verificar(args):
    """Prueba de extremo a extremo con muestras: confirma que las matrices
    sirven para entrenar y predecir. NO son los resultados de la Fase 2."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(SEMILLA)
    ytr = np.load(os.path.join(args.salida, "y_entrenamiento.npy"))
    yte = np.load(os.path.join(args.salida, "y_prueba.npy"))
    itr = rng.choice(len(ytr), min(200_000, len(ytr)), replace=False)
    ite = rng.choice(len(yte), min(100_000, len(yte)), replace=False)
    res = {}
    Xl = sparse.load_npz(os.path.join(args.salida, "X_entrenamiento_logistica.npz"))[itr]
    Xlt = sparse.load_npz(os.path.join(args.salida, "X_prueba_logistica.npz"))[ite]
    lr = LogisticRegression(max_iter=300, solver="lbfgs").fit(Xl, ytr[itr])
    res["logistica_auc_muestra"] = float(roc_auc_score(yte[ite], lr.predict_proba(Xlt)[:, 1]))
    Xa = np.load(os.path.join(args.salida, "X_entrenamiento_random_forest.npy"), mmap_mode="r")[itr]
    Xat = np.load(os.path.join(args.salida, "X_prueba_random_forest.npy"), mmap_mode="r")[ite]
    rf = RandomForestClassifier(n_estimators=60, min_samples_leaf=50, n_jobs=-1,
                                random_state=SEMILLA).fit(Xa, ytr[itr])
    res["random_forest_auc_muestra"] = float(roc_auc_score(yte[ite], rf.predict_proba(Xat)[:, 1]))
    try:
        import lightgbm as lgb
        Xg = pd.read_pickle(os.path.join(args.salida, "X_entrenamiento_lightgbm.pkl")).iloc[itr]
        Xgt = pd.read_pickle(os.path.join(args.salida, "X_prueba_lightgbm.pkl")).iloc[ite]
        gb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63,
                                random_state=SEMILLA, verbose=-1).fit(Xg, ytr[itr])
        res["lightgbm_auc_muestra"] = float(roc_auc_score(yte[ite], gb.predict_proba(Xgt)[:, 1]))
    except ImportError:
        res["lightgbm_auc_muestra"] = "lightgbm no instalado"
    res["nota"] = ("Modelos sin ajuste de hiperparámetros, entrenados con 200.000 registros y evaluados "
                   "con 100.000 del conjunto de prueba. Solo verifican que la transformación funciona.")
    guardar_json(args.salida, "verificacion", res)
    log("verificación: " + "; ".join(f"{k} = {v:.4f}" for k, v in res.items() if isinstance(v, float)))


# ---------------------------------------------------------------------------
# Etapa csv: dataset transformado único, apto para cualquier modelo
# ---------------------------------------------------------------------------
ETIQUETAS = {
    "I01": {"01": "Azuay", "02": "Bolívar", "03": "Cañar", "04": "Carchi", "05": "Cotopaxi",
            "06": "Chimborazo", "07": "El Oro", "08": "Esmeraldas", "09": "Guayas", "10": "Imbabura",
            "11": "Loja", "12": "Los Ríos", "13": "Manabí", "14": "Morona Santiago", "15": "Napo",
            "16": "Pastaza", "17": "Pichincha", "18": "Tungurahua", "19": "Zamora Chinchipe",
            "20": "Galápagos", "21": "Sucumbíos", "22": "Orellana", "23": "Santo Domingo de los Tsáchilas",
            "24": "Santa Elena", "90": "Zonas no delimitadas"},
    "AUR": {"1": "Urbana", "2": "Rural"},
    "P01": {"1": "Representante del hogar", "2": "Cónyuge o conviviente", "3": "Hija o hijo",
            "4": "Hijastra o hijastro", "5": "Nuera o yerno", "6": "Nieta o nieto", "7": "Madre o padre",
            "8": "Suegra o suegro", "9": "Otro pariente", "10": "Otro no pariente",
            "11": "Empleada/o doméstica/o", "12": "Miembro de hogar colectivo", "13": "Persona sin vivienda"},
    "P02": {"1": "Hombre", "2": "Mujer"},
    "P11": {"1": "Indígena", "2": "Afroecuatoriana/Afrodescendiente", "3": "Negra", "4": "Mulata",
            "5": "Montubia", "6": "Mestiza", "7": "Blanca", "8": "Otra"},
    "P31": {"1": "Unida", "2": "Separada", "3": "Divorciada", "4": "Viuda", "5": "Casada", "6": "Soltera"},
    "P10R": {"1": "Solo idioma indígena", "2": "Solo castellano", "3": "Solo idioma extranjero",
             "4": "Solo lengua de señas", "5": "No habla/no se comunica", "6": "Indígena y castellano",
             "7": "Castellano y extranjero", "8": "Indígena, castellano y extranjero",
             "9": "Otras combinaciones"},
    "POB_IG_OS": {"1": "LGBT+", "2": "No LGBT+", "9": "No sabe/no responde"},
    "DFUNC": {"1": "Con dificultad funcional", "2": "Sin dificultad funcional", "9": "Se ignora"},
    "ANALF_DIG": {"1": "No usa celular, internet, computadora ni tablet", "2": "Usa al menos uno"},
    "NBI_HOGAR": {"1": "Pobre", "2": "No pobre", "9": "Sin dato (vivienda colectiva o sin vivienda)"},
    "MIGRA_5A": {"0": "Mismo cantón hace 5 años", "1": "Otro cantón de la misma provincia",
                 "2": "Otra provincia", "3": "Otro país"},
}


def etapa_csv(args):
    """Escribe un CSV con todos los predictores en formato numérico.

    - Cada variable categórica se convierte en columnas 0/1 (una por categoría),
      omitiendo la categoría de referencia (la más frecuente en entrenamiento)
      para evitar multicolinealidad perfecta en modelos lineales.
    - La edad se entrega numérica (P03) y como columnas 0/1 (referencia 18 años).
    - El cantón se entrega como tasa de acceso del cantón (CANTON_TE): en
      entrenamiento, calculada con validación cruzada (fuera de la partición
      propia); en prueba, con las tasas de todo el entrenamiento. También se
      deja el código del cantón para modelos con categorías nativas.
    - La columna CONJUNTO indica entrenamiento o prueba (partición por hogar).
    """
    d, tr = _datos_particion(args)
    X = construir_variables(d)
    T = Transformador.cargar(args.salida)
    # Tasa del cantón: entrenamiento fuera de partición (la calculada al ajustar)
    xtr = sparse.load_npz(os.path.join(args.salida, "X_entrenamiento_logistica.npz"))
    xte = sparse.load_npz(os.path.join(args.salida, "X_prueba_logistica.npz"))
    k = T.nombres_logistica.index("canton__CANTON")
    te = np.empty(len(d), dtype=np.float64)
    te[tr] = xtr[:, k].toarray().ravel()
    te[~tr] = xte[:, k].toarray().ravel()

    out = pd.DataFrame({
        "ID_PER": d["ID_PER"].values,
        "ID_HOG": d["ID_HOG"].values,
        "CONJUNTO": np.where(tr, "entrenamiento", "prueba"),
        "IMP_VOPA": d["IMP_VOPA"].values,
        "ACCESO_ES": d["ACCESO_ES"].astype("Int8").values,
        "ACCESO_ES_BACH": d["ACCESO_ES_BACH"].astype("Int8").values,
        "CANTON": X["CANTON"].values,
        "CANTON_TE": np.round(te, 6),
        "P03": X["P03"].astype(int).values,
    })
    dicc = [
        ("ID_PER", "Identificador", "Identificador de la persona (no usar como predictor)", ""),
        ("ID_HOG", "Identificador", "Identificador del hogar (agrupa la partición; no usar como predictor)", ""),
        ("CONJUNTO", "Partición", "entrenamiento (80 % de los hogares) o prueba (20 %)", ""),
        ("IMP_VOPA", "Control", "1 = registro imputado por el INEC; 2 = no imputado. Para análisis de sensibilidad, no es predictor", ""),
        ("ACCESO_ES", "Objetivo", "Variable objetivo del anteproyecto: 1 = asiste o asistió a educación superior (P17 = 10 a 13); 0 = no", ""),
        ("ACCESO_ES_BACH", "Objetivo alternativo", "Igual que ACCESO_ES, pero solo para quienes terminaron el bachillerato; vacío en el resto", ""),
        ("CANTON", "Predictor (categórico)", "Código del cantón de residencia, para modelos con categorías nativas (p. ej. LightGBM)", ""),
        ("CANTON_TE", "Predictor (numérico)", "Tasa de acceso del cantón (target encoding con validación cruzada, ajustada solo con entrenamiento)", ""),
        ("P03", "Predictor (numérico)", "Edad en años cumplidos (18 a 24)", ""),
    ]
    edad_ref = 18
    for e in range(19, 25):
        out[f"EDAD_{e}"] = (X["P03"].values == e).astype(np.int8)
        dicc.append((f"EDAD_{e}", "Predictor (0/1)", f"1 = tiene {e} años", f"Referencia: {edad_ref} años"))
    referencias = {}
    for c in CATEGORICAS:
        cats = sorted(T.categorias[c], key=lambda v: (int(v) if v.isdigit() else 10**6, v))
        ref = X.loc[tr, c].value_counts().idxmax()
        referencias[c] = ref
        for cat in cats:
            if cat == ref:
                continue
            col = f"{c}_{cat}"
            out[col] = (X[c].values == cat).astype(np.int8)
            dicc.append((col, "Predictor (0/1)",
                         f"1 = {ETIQUETAS.get(c, {}).get(cat, cat)} ({c} = {cat})",
                         f"Referencia: {ETIQUETAS.get(c, {}).get(ref, ref)} ({c} = {ref})"))
    # Escritura por bloques (reanudable si se interrumpe)
    destino = os.path.join(args.salida, "dataset_transformado.csv")
    paso = 300_000
    estado = os.path.join(args.salida, ".csv_estado.json")
    ini = 0
    if os.path.exists(estado):
        with open(estado) as fh:
            ini = json.load(fh)["siguiente"]
    t0 = time.time()
    for i in range(ini, len(out), paso):
        out.iloc[i:i + paso].to_csv(destino, mode="w" if i == 0 else "a", header=(i == 0),
                                    index=False, encoding="utf-8")
        with open(estado, "w") as fh:
            json.dump({"siguiente": i + paso}, fh)
        if args.max_segundos and time.time() - t0 > args.max_segundos and i + paso < len(out):
            log(f"escritas {i + paso:,} filas; vuelva a ejecutar --etapa csv para continuar")
            return
    if os.path.exists(estado):
        os.remove(estado)
    pd.DataFrame(dicc, columns=["columna", "tipo", "descripcion", "categoria_de_referencia"]).to_csv(
        os.path.join(args.salida, "diccionario_dataset_transformado.csv"), index=False, encoding="utf-8-sig")
    pred = [c for c in out.columns if c not in ("ID_PER", "ID_HOG", "CONJUNTO", "IMP_VOPA",
                                                 "ACCESO_ES", "ACCESO_ES_BACH")]
    guardar_json(args.salida, "dataset_transformado", {
        "filas": int(len(out)), "columnas": int(out.shape[1]), "predictores": pred,
        "predictores_modelos_lineales": [c for c in pred if c not in ("CANTON", "P03")],
        "predictores_arboles": [c for c in pred if not c.startswith("EDAD_") and c != "CANTON"],
        "referencias": referencias,
        "entrenamiento": int(tr.sum()), "prueba": int((~tr).sum())})
    log(f"dataset_transformado.csv: {len(out):,} filas x {out.shape[1]} columnas")


def etapa_persona(args):
    with open(args.persona, encoding="utf-8") as fh:
        p = json.load(fh)
    out = transformar_persona(p, args.salida)
    T = Transformador.cargar(args.salida)
    print("\n== Regresión logística (columnas con valor distinto de 0) ==")
    v = out["logistica"].toarray()[0]
    for n, x in zip(T.nombres_logistica, v):
        if x != 0:
            print(f"  {n:40s} {x:.4f}")
    print("\n== Random forest ==")
    for n, x in zip(T.nombres_arboles, out["random_forest"][0]):
        print(f"  {n:40s} {x:.4f}")
    print("\n== LightGBM ==")
    print(out["lightgbm"].T.to_string(header=False))


def guardar_json(carpeta, clave, valor):
    ruta = os.path.join(carpeta, "resumen_transformacion.json")
    R = {}
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as fh:
            R = json.load(fh)
    R[clave] = valor
    with open(ruta, "w", encoding="utf-8") as fh:
        json.dump(R, fh, ensure_ascii=False, indent=1, default=str)


def main(argv=None):
    p = argparse.ArgumentParser(description="Transformación de datos para los modelos")
    p.add_argument("--entrada", default=DEFAULT_ENTRADA, help="02_dataset_limpio.csv de la Fase 1")
    p.add_argument("--salida", default=DEFAULT_SALIDA)
    p.add_argument("--objetivo", default=OBJETIVO_DEFAULT, choices=["ACCESO_ES", "ACCESO_ES_BACH"])
    p.add_argument("--etapa", default="todo",
                   choices=["diagnostico", "particion", "ajustar", "exportar", "verificar", "csv", "persona", "todo"])
    p.add_argument("--max-segundos", type=float, default=None,
                   help="límite de tiempo para la etapa csv (se reanuda)")
    p.add_argument("--persona", help="archivo JSON con los datos de una persona")
    a = p.parse_args(argv)
    os.makedirs(a.salida, exist_ok=True)
    etapas = {"diagnostico": [etapa_diagnostico], "particion": [etapa_particion],
              "ajustar": [etapa_ajustar], "exportar": [etapa_exportar],
              "verificar": [etapa_verificar], "csv": [etapa_csv], "persona": [etapa_persona],
              "todo": [etapa_diagnostico, etapa_particion, etapa_ajustar, etapa_exportar, etapa_verificar,
                       etapa_csv]}
    for f in etapas[a.etapa]:
        f(a)
    publicar_artefactos(a.salida)


def publicar_artefactos(salida):
    """Copia el transformador y sus metadatos a modelos/transformador (los usan los modelos y el formulario)."""
    import shutil
    if os.path.abspath(salida) == os.path.abspath(CARPETA_ARTEFACTOS):
        return
    os.makedirs(CARPETA_ARTEFACTOS, exist_ok=True)
    for f in ARTEFACTOS:
        if os.path.exists(os.path.join(salida, f)):
            shutil.copy2(os.path.join(salida, f), os.path.join(CARPETA_ARTEFACTOS, f))


if __name__ == "__main__":
    # Se carga el propio archivo con el nombre "transformacion_datos" para que el
    # transformador guardado con joblib pueda abrirse desde los otros scripts.
    import importlib.util
    _spec = importlib.util.spec_from_file_location("transformacion_datos", os.path.abspath(__file__))
    _td = importlib.util.module_from_spec(_spec)
    sys.modules["transformacion_datos"] = _td
    _spec.loader.exec_module(_td)
    _td.main()
