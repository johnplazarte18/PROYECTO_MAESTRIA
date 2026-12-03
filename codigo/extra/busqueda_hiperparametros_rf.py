# -*- coding: utf-8 -*-
"""
busqueda_hiperparametros_rf.py
==============================
Análisis de verificación (no forma parte del flujo principal 01-06).

Búsqueda aleatoria de hiperparámetros del Random Forest con validación cruzada
de 3 particiones agrupada por hogar, para comprobar si un ajuste específico
cambia la conclusión sobre el mejor modelo. Los modelos del proyecto (03 y 04)
usan hiperparámetros fijos; este script documenta la búsqueda exploratoria que
respalda esa decisión. Semilla: 2022.

Parte del archivo dataset_transformado.csv (salida de 02_transformacion_datos.py).

Etapas (--etapa), todas reanudables con --max-segundos:
  cargar      lee el CSV transformado y guarda matrices de entrenamiento y prueba.
  busqueda    búsqueda aleatoria de hiperparámetros con validación cruzada de 3
              particiones agrupada por hogar, sobre una muestra de hogares del
              conjunto de entrenamiento. Criterio: AUC.
  curva       AUC de validación según el número de árboles (configuración elegida).
  umbral      umbral de clasificación que maximiza F1 en las predicciones fuera
              de partición de la validación cruzada (no usa el conjunto de prueba).
  entrenar    modelo final con todo el conjunto de entrenamiento.
  evaluar     métricas en el conjunto de prueba (AUC, PR-AUC, F1, sensibilidad,
              especificidad, precisión, exactitud, Brier), intervalo bootstrap del
              AUC, contraste con la hipótesis y análisis de sensibilidad.
  importancia importancia por permutación agrupada por variable original y por
              bloque temático (territorio, hogar, etc.), más importancia por impureza.
  graficos    curvas ROC y precisión-sensibilidad, calibración, matriz de
              confusión, importancia, búsqueda y número de árboles.
  persona     probabilidad de acceso de una persona (--persona archivo.json).
  todo        todas las etapas anteriores, excepto persona.

Salidas estándar para la comparación con los demás modelos:
  metricas_random_forest.json            mismas métricas que deben reportar los demás modelos
  predicciones_prueba_random_forest.csv  ID_PER, ID_HOG, IMP_VOPA, y_real, probabilidad

Uso (desde la raíz del repositorio):
  python codigo/extra/busqueda_hiperparametros_rf.py --etapa todo

Los resultados (JSON) se guardan en modelos/busqueda_hiperparametros_rf/.

Requisitos: pandas, numpy, scikit-learn >= 1.3, joblib, matplotlib.
"""

import argparse
import glob
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
AQUI = os.path.dirname(os.path.abspath(__file__))
CODIGO = os.path.dirname(AQUI)                                 # carpeta codigo/
RAIZ = os.path.dirname(CODIGO)                                 # raíz del repositorio
DEFAULT_DATOS = os.path.join(RAIZ, "salidas", "transformacion", "dataset_transformado.csv")
DEFAULT_TRANSF = os.path.join(RAIZ, "modelos", "transformador")
DEFAULT_SALIDA = os.path.join(RAIZ, "modelos", "busqueda_hiperparametros_rf")

def _importar(nombre, archivo):
    """Importa un script numerado (p. ej. 02_transformacion_datos.py) con un nombre de módulo válido."""
    if nombre in sys.modules:
        return sys.modules[nombre]
    import importlib.util
    spec = importlib.util.spec_from_file_location(nombre, os.path.join(CODIGO, archivo))
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


MODELO = "random_forest"
SEMILLA = 2022
OBJETIVO_DEFAULT = "ACCESO_ES"
UMBRAL_HIPOTESIS_AUC = 0.80

# Búsqueda de hiperparámetros
MUESTRA_BUSQUEDA = 300_000      # personas (se muestrean hogares completos)
PARTICIONES_CV = 3
ARBOLES_BUSQUEDA = 100
CONFIGURACIONES = 12
ESPACIO = {
    # min_samples_leaf >= 5: hojas de 1 registro memorizan personas y generan
    # modelos de varios GB con 1,7 millones de filas.
    "min_samples_leaf": [5, 20, 50, 100, 200],
    "max_features": ["sqrt", 0.25, 0.5],
    "max_depth": [None, 20],
    "class_weight": [None, "balanced_subsample"],
    "max_samples": [0.5, None],
}
# Número de árboles del modelo final: el menor de la curva cuyo AUC difiere
# menos de TOLERANCIA_ARBOLES del máximo (mínimo 100).
CURVA_ARBOLES = [10, 25, 50, 100, 150, 200, 300]
TOLERANCIA_ARBOLES = 0.0005
LOTE_ARBOLES = 20

# Interpretación
MUESTRA_IMPORTANCIA = 100_000
REPETICIONES_PERMUTACION = 3
BLOQUES = {
    "Territorio": ["I01", "CANTON", "AUR", "MIGRA_5A"],
    "Hogar": ["NBI_HOGAR", "P01"],
    "Características individuales": ["P02", "P03", "P31", "POB_IG_OS", "DFUNC"],
    "Identidad cultural e idioma": ["P11", "P10R"],
    "Conectividad digital": ["ANALF_DIG"],
}
NOMBRES = {
    "I01": "Provincia", "CANTON": "Cantón (tasa de acceso)", "AUR": "Área urbana/rural",
    "MIGRA_5A": "Migración en 5 años", "NBI_HOGAR": "Pobreza NBI del hogar",
    "P01": "Parentesco con el representante", "P02": "Sexo", "P03": "Edad",
    "P31": "Estado conyugal", "POB_IG_OS": "Identidad de género y orientación sexual",
    "DFUNC": "Dificultad funcional", "P11": "Autoidentificación étnica",
    "P10R": "Idiomas", "ANALF_DIG": "Analfabetismo digital",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def variable_de(col):
    """Variable original a la que pertenece una columna del CSV transformado."""
    if col == "P03" or col.startswith("EDAD_"):
        return "P03"
    if col == "CANTON_TE":
        return "CANTON"
    return col.rsplit("_", 1)[0]


class Reloj:
    def __init__(self, max_segundos):
        self.t0 = time.time()
        self.max = max_segundos

    def agotado(self):
        return bool(self.max) and time.time() - self.t0 > self.max


def leer_json(ruta, defecto=None):
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as fh:
            return json.load(fh)
    return {} if defecto is None else defecto


def escribir_json(ruta, obj):
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=float)
    os.replace(tmp, ruta)


def actualizar_resumen(args, clave, valor):
    ruta = os.path.join(args.salida, "resumen_random_forest.json")
    R = leer_json(ruta)
    R[clave] = valor
    escribir_json(ruta, R)


# ---------------------------------------------------------------------------
# Etapa cargar
# ---------------------------------------------------------------------------
def etapa_cargar(args):
    resumen = leer_json(os.path.join(args.transformacion, "resumen_transformacion.json"))["dataset_transformado"]
    pred = resumen["predictores_arboles"]          # 0/1 + edad numérica + tasa del cantón
    cols = pred + ["ID_PER", "ID_HOG", "CONJUNTO", "IMP_VOPA", "ACCESO_ES", "ACCESO_ES_BACH"]
    dtypes = {c: "float32" for c in pred}
    dtypes.update({"ID_PER": str, "ID_HOG": str, "CONJUNTO": "category", "IMP_VOPA": "int8",
                   "ACCESO_ES": "float32", "ACCESO_ES_BACH": "float32"})
    log("cargar: leyendo el CSV transformado")
    d = pd.read_csv(args.datos, usecols=cols, dtype=dtypes)
    d = d[d[args.objetivo].notna()]
    cache = os.path.join(args.salida, "cache")
    os.makedirs(cache, exist_ok=True)
    for conj, nombre in (("entrenamiento", "tr"), ("prueba", "te")):
        s = d[d["CONJUNTO"] == conj]
        np.save(os.path.join(cache, f"X_{nombre}.npy"), s[pred].to_numpy(np.float32))
        np.save(os.path.join(cache, f"y_{nombre}.npy"), s[args.objetivo].to_numpy(np.int8))
        s[["ID_PER", "ID_HOG", "IMP_VOPA"]].to_pickle(os.path.join(cache, f"ids_{nombre}.pkl"))
    escribir_json(os.path.join(cache, "columnas.json"), {"predictores": pred, "objetivo": args.objetivo})
    n_tr = int((d["CONJUNTO"] == "entrenamiento").sum())
    n_te = int((d["CONJUNTO"] == "prueba").sum())
    actualizar_resumen(args, "datos", {
        "archivo": os.path.basename(args.datos), "objetivo": args.objetivo,
        "predictores": len(pred), "entrenamiento": n_tr, "prueba": n_te,
        "tasa_entrenamiento_%": float(100 * d.loc[d.CONJUNTO == "entrenamiento", args.objetivo].mean()),
        "tasa_prueba_%": float(100 * d.loc[d.CONJUNTO == "prueba", args.objetivo].mean())})
    log(f"cargar: {n_tr:,} entrenamiento / {n_te:,} prueba / {len(pred)} predictores")


def cargar_cache(args, conjunto):
    cache = os.path.join(args.salida, "cache")
    X = np.load(os.path.join(cache, f"X_{conjunto}.npy"), mmap_mode="r")
    y = np.load(os.path.join(cache, f"y_{conjunto}.npy"))
    ids = pd.read_pickle(os.path.join(cache, f"ids_{conjunto}.pkl"))
    cols = leer_json(os.path.join(cache, "columnas.json"))["predictores"]
    return X, y, ids, cols


# ---------------------------------------------------------------------------
# Etapa busqueda
# ---------------------------------------------------------------------------
def configuraciones():
    rng = np.random.default_rng(SEMILLA)
    claves = list(ESPACIO)
    vistas, out = set(), []
    while len(out) < CONFIGURACIONES:
        c = {k: ESPACIO[k][rng.integers(len(ESPACIO[k]))] for k in claves}
        clave = json.dumps(c, sort_keys=True, default=str)
        if clave not in vistas:
            vistas.add(clave)
            out.append(c)
    return out


def muestra_busqueda(args):
    """Muestra de hogares completos del entrenamiento y sus particiones de CV."""
    cache = os.path.join(args.salida, "cache")
    f = os.path.join(cache, "muestra_busqueda.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["idx"], z["fold"]
    _, y, ids, _ = cargar_cache(args, "tr")
    hog = ids["ID_HOG"].to_numpy()
    uh, inv = np.unique(hog, return_inverse=True)
    rng = np.random.default_rng(SEMILLA)
    frac = min(1.0, MUESTRA_BUSQUEDA / len(hog))
    elegido = rng.random(len(uh)) < frac
    fold_h = rng.integers(0, PARTICIONES_CV, len(uh))      # cada hogar en una sola partición
    idx = np.where(elegido[inv])[0]
    fold = fold_h[inv][idx]
    np.savez(f, idx=idx, fold=fold)
    return idx, fold


def crear_rf(params, n_arboles, n_jobs):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=n_arboles, n_jobs=n_jobs, random_state=SEMILLA,
                                  bootstrap=True, **params)


def metricas_basicas(y, p, umbral=0.5):
    from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                                 roc_auc_score)
    return {"auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "f1": float(f1_score(y, p >= umbral)), "brier": float(brier_score_loss(y, p))}


def etapa_busqueda(args):
    reloj = Reloj(args.max_segundos)
    X, y, _, _ = cargar_cache(args, "tr")
    idx, fold = muestra_busqueda(args)
    Xs, ys = np.asarray(X[idx]), y[idx]
    cache = os.path.join(args.salida, "cache")
    reg = os.path.join(args.salida, "busqueda_hiperparametros_detalle.csv")
    hechos = pd.read_csv(reg) if os.path.exists(reg) else pd.DataFrame(columns=["config", "fold"])
    confs = configuraciones()
    for ci, params in enumerate(confs):
        oof_f = os.path.join(cache, f"oof_config_{ci:02d}.npy")
        oof = np.load(oof_f) if os.path.exists(oof_f) else np.full(len(ys), np.nan, dtype=np.float32)
        for k in range(PARTICIONES_CV):
            if ((hechos["config"] == ci) & (hechos["fold"] == k)).any():
                continue
            if reloj.agotado():
                log("busqueda: tiempo máximo alcanzado; vuelva a ejecutar --etapa busqueda")
                return False
            tr, va = fold != k, fold == k
            t0 = time.time()
            rf = crear_rf(params, ARBOLES_BUSQUEDA, args.n_jobs).fit(Xs[tr], ys[tr])
            p = rf.predict_proba(Xs[va])[:, 1]
            oof[va] = p
            np.save(oof_f, oof)
            fila = {"config": ci, "fold": k, **{f"param_{a}": str(b) for a, b in params.items()},
                    **metricas_basicas(ys[va], p), "segundos": round(time.time() - t0, 1),
                    "nodos_promedio": float(np.mean([e.tree_.node_count for e in rf.estimators_])),
                    "n_entrenamiento": int(tr.sum()), "n_validacion": int(va.sum())}
            hechos = pd.concat([hechos, pd.DataFrame([fila])], ignore_index=True)
            hechos.to_csv(reg, index=False)
            log(f"busqueda: config {ci} partición {k}: AUC {fila['auc']:.4f} ({fila['segundos']} s)")
    # Resumen por configuración y elección
    h = hechos.copy()
    pcols = [c for c in h.columns if c.startswith("param_")]
    res = h.groupby(["config"] + pcols, dropna=False).agg(
        auc_media=("auc", "mean"), auc_de=("auc", "std"), pr_auc_media=("pr_auc", "mean"),
        f1_media=("f1", "mean"), brier_media=("brier", "mean"), segundos=("segundos", "mean"),
        nodos=("nodos_promedio", "mean")).reset_index().sort_values("auc_media", ascending=False)
    res.to_csv(os.path.join(args.salida, "busqueda_hiperparametros.csv"), index=False, encoding="utf-8-sig")
    mejor_auc = res["auc_media"].max()
    # Regla de desempate: entre las configuraciones a menos de 0,0005 del mejor AUC
    # (diferencia menor que su variabilidad entre particiones), se elige la de hojas
    # más grandes (modelo más simple y liviano) y, si persiste el empate, la mejor
    # calibrada (menor Brier), porque el modelo se usará para estimar probabilidades.
    cand = res[res["auc_media"] >= mejor_auc - 0.0005].copy()
    cand["leaf"] = cand["param_min_samples_leaf"].astype(int)
    elegido = int(cand.sort_values(["leaf", "brier_media"], ascending=[False, True]).iloc[0]["config"])
    params = confs[elegido]
    actualizar_resumen(args, "busqueda", {
        "muestra_personas": int(len(ys)), "particiones": PARTICIONES_CV,
        "arboles_por_ajuste": ARBOLES_BUSQUEDA, "configuraciones": CONFIGURACIONES,
        "espacio": {k: [str(v) for v in vs] for k, vs in ESPACIO.items()},
        "config_elegida": elegido, "parametros_elegidos": params,
        "auc_elegida": float(res.loc[res.config == elegido, "auc_media"].iloc[0]),
        "auc_de_elegida": float(res.loc[res.config == elegido, "auc_de"].iloc[0]),
        "mejor_auc": float(mejor_auc), "peor_auc": float(res["auc_media"].min()),
        "candidatas_empate": [int(c) for c in cand["config"]],
        "brier_elegida": float(res.loc[res.config == elegido, "brier_media"].iloc[0])})
    log(f"busqueda: elegida config {elegido} {params} (AUC {mejor_auc:.4f} máx.)")
    return True


def parametros_elegidos(args):
    b = leer_json(os.path.join(args.salida, "resumen_random_forest.json")).get("busqueda")
    if not b:
        raise SystemExit("Ejecute primero --etapa busqueda.")
    return b["parametros_elegidos"], b["config_elegida"]


# ---------------------------------------------------------------------------
# Etapa curva (número de árboles)
# ---------------------------------------------------------------------------
def etapa_curva(args):
    from sklearn.metrics import roc_auc_score
    reloj = Reloj(args.max_segundos)
    params, _ = parametros_elegidos(args)
    X, y, _, _ = cargar_cache(args, "tr")
    idx, fold = muestra_busqueda(args)
    Xs, ys = np.asarray(X[idx]), y[idx]
    tr, va = fold != 0, fold == 0
    cache = os.path.join(args.salida, "cache")
    fm = os.path.join(cache, "curva_modelo.joblib")
    fr = os.path.join(args.salida, "curva_numero_arboles.csv")
    filas = pd.read_csv(fr).to_dict("records") if os.path.exists(fr) else []
    hechos = {int(r["arboles"]) for r in filas}
    rf = joblib.load(fm) if os.path.exists(fm) else crear_rf(params, 0, args.n_jobs)
    rf.set_params(warm_start=True)
    for n in CURVA_ARBOLES:
        if n in hechos:
            continue
        if reloj.agotado():
            log("curva: tiempo máximo alcanzado; vuelva a ejecutar --etapa curva")
            return False
        rf.set_params(n_estimators=n).fit(Xs[tr], ys[tr])
        auc = float(roc_auc_score(ys[va], rf.predict_proba(Xs[va])[:, 1]))
        filas.append({"arboles": n, "auc_validacion": auc})
        pd.DataFrame(filas).to_csv(fr, index=False)
        joblib.dump(rf, fm)
        log(f"curva: {n} árboles -> AUC {auc:.4f}")
    c = pd.DataFrame(filas).sort_values("arboles")
    maximo = c["auc_validacion"].max()
    n_final = int(c[(c["auc_validacion"] >= maximo - TOLERANCIA_ARBOLES) & (c["arboles"] >= 100)]["arboles"].min())
    actualizar_resumen(args, "curva", {"tolerancia": TOLERANCIA_ARBOLES, "auc_maximo": float(maximo),
                                       "arboles_elegidos": n_final, "curva": c.to_dict("records")})
    if os.path.exists(fm):
        os.remove(fm)
    log(f"curva: se usarán {n_final} árboles")
    return True


# ---------------------------------------------------------------------------
# Etapa umbral
# ---------------------------------------------------------------------------
def etapa_umbral(args):
    from sklearn.metrics import f1_score, roc_curve
    _, ci = parametros_elegidos(args)
    _, y, _, _ = cargar_cache(args, "tr")
    idx, _ = muestra_busqueda(args)
    ys = y[idx]
    oof = np.load(os.path.join(args.salida, "cache", f"oof_config_{ci:02d}.npy"))
    ok = ~np.isnan(oof)
    ys, oof = ys[ok], oof[ok]
    grilla = np.round(np.arange(0.05, 0.951, 0.005), 3)
    f1s = np.array([f1_score(ys, oof >= u) for u in grilla])
    u_f1 = float(grilla[int(np.argmax(f1s))])
    fpr, tpr, thr = roc_curve(ys, oof)
    u_youden = float(thr[int(np.argmax(tpr - fpr))])
    pd.DataFrame({"umbral": grilla, "f1": f1s}).to_csv(os.path.join(args.salida, "umbral_f1.csv"), index=False)
    actualizar_resumen(args, "umbral", {"criterio": "máximo F1 en predicciones fuera de partición (validación cruzada)",
                                        "umbral_f1": u_f1, "f1_en_validacion": float(f1s.max()),
                                        "f1_con_0_5": float(f1_score(ys, oof >= 0.5)),
                                        "umbral_youden": u_youden})
    log(f"umbral: {u_f1} (F1 validación {f1s.max():.4f}; con 0,5: {f1_score(ys, oof >= 0.5):.4f})")
    return True


# ---------------------------------------------------------------------------
# Etapa entrenar (modelo final)
# ---------------------------------------------------------------------------
def etapa_entrenar(args):
    reloj = Reloj(args.max_segundos)
    params, _ = parametros_elegidos(args)
    R = leer_json(os.path.join(args.salida, "resumen_random_forest.json"))
    n_final = R.get("curva", {}).get("arboles_elegidos", 300)
    X, y, _, cols = cargar_cache(args, "tr")
    X = np.asarray(X)
    fm = os.path.join(args.salida, "modelo_random_forest.joblib")
    fp = os.path.join(args.salida, "cache", "modelo_parcial.joblib")
    if os.path.exists(fm) and len(joblib.load(fm).estimators_) >= n_final:
        log("entrenar: el modelo final ya existe")
        return True
    rf = joblib.load(fp) if os.path.exists(fp) else crear_rf(params, 0, args.n_jobs)
    rf.set_params(warm_start=True, n_jobs=args.n_jobs)
    t0 = time.time()
    while len(getattr(rf, "estimators_", [])) < n_final:
        n = min(n_final, len(getattr(rf, "estimators_", [])) + args.lote_arboles)
        rf.set_params(n_estimators=n).fit(X, y)
        joblib.dump(rf, fp)
        log(f"entrenar: {n} de {n_final} árboles")
        if reloj.agotado() and n < n_final:
            log("entrenar: tiempo máximo alcanzado; vuelva a ejecutar --etapa entrenar")
            return False
    rf.set_params(warm_start=False)
    joblib.dump(rf, fm, compress=3)
    if os.path.exists(fp):
        os.remove(fp)
    u = R.get("umbral", {}).get("umbral_f1", 0.5)
    config = {"modelo": MODELO, "objetivo": leer_json(os.path.join(args.salida, "cache", "columnas.json"))["objetivo"],
              "parametros": {**params, "n_estimators": n_final, "random_state": SEMILLA, "bootstrap": True},
              "umbral": u, "predictores_en_orden": cols,
              "nota": "Las columnas deben construirse igual que en dataset_transformado.csv; "
                      "use la etapa persona o la función predecir_persona()."}
    escribir_json(os.path.join(args.salida, "configuracion_modelo.json"), config)
    actualizar_resumen(args, "entrenamiento", {
        "arboles": n_final, "registros": int(len(y)),
        "nodos_promedio": float(np.mean([e.tree_.node_count for e in rf.estimators_])),
        "profundidad_promedio": float(np.mean([e.tree_.max_depth for e in rf.estimators_])),
        "tamano_archivo_mb": round(os.path.getsize(fm) / 1e6, 1)})
    log(f"entrenar: modelo final guardado ({os.path.getsize(fm) / 1e6:.0f} MB)")
    return True


def cargar_modelo(args):
    return joblib.load(os.path.join(args.salida, "modelo_random_forest.joblib"))


# ---------------------------------------------------------------------------
# Etapa evaluar
# ---------------------------------------------------------------------------
def metricas_completas(y, p, umbral):
    from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                                 confusion_matrix, f1_score, precision_score, recall_score,
                                 roc_auc_score)
    yhat = (p >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"umbral": float(umbral), "auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)), "f1": float(f1_score(y, yhat)),
            "sensibilidad": float(recall_score(y, yhat)), "especificidad": float(tn / (tn + fp)),
            "precision": float(precision_score(y, yhat)), "exactitud": float(accuracy_score(y, yhat)),
            "brier": float(brier_score_loss(y, p)),
            "matriz_confusion": {"VN": int(tn), "FP": int(fp), "FN": int(fn), "VP": int(tp)}}


def predecir_por_bloques(rf, X, destino, reloj, paso=50_000):
    """Predicciones de probabilidad por bloques, reanudable."""
    p = np.load(destino) if os.path.exists(destino) else np.full(len(X), np.nan, dtype=np.float32)
    for i in range(0, len(X), paso):
        if not np.isnan(p[i:i + paso]).any():
            continue
        if reloj.agotado():
            return None
        p[i:i + paso] = rf.predict_proba(np.asarray(X[i:i + paso]))[:, 1]
        np.save(destino, p)
    return p


def etapa_evaluar(args):
    from sklearn.metrics import roc_auc_score
    from sklearn.calibration import calibration_curve
    reloj = Reloj(args.max_segundos)
    rf = cargar_modelo(args)
    X, y, ids, cols = cargar_cache(args, "te")
    p = predecir_por_bloques(rf, X, os.path.join(args.salida, "cache", "prob_prueba.npy"), reloj)
    if p is None:
        log("evaluar: tiempo máximo alcanzado; vuelva a ejecutar --etapa evaluar")
        return False
    R = leer_json(os.path.join(args.salida, "resumen_random_forest.json"))
    u = R.get("umbral", {}).get("umbral_f1", 0.5)
    m_u = metricas_completas(y, p, u)
    m_05 = metricas_completas(y, p, 0.5)
    # Intervalo de confianza bootstrap del AUC (remuestreo de hogares)
    rng = np.random.default_rng(SEMILLA)
    hog = ids["ID_HOG"].to_numpy()
    uh, inv = np.unique(hog, return_inverse=True)
    aucs = []
    for _ in range(100):
        w = np.bincount(rng.integers(0, len(uh), len(uh)), minlength=len(uh))[inv]
        aucs.append(roc_auc_score(y, p, sample_weight=w))
    ic = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
    # Sensibilidad: sin registros imputados por el INEC
    noimp = ids["IMP_VOPA"].to_numpy() != 1
    m_noimp = metricas_completas(y[noimp], p[noimp], u)
    # Desempeño por subgrupo (área y sexo)
    j = {c: i for i, c in enumerate(cols)}
    sub = {}
    for nombre, col, val in [("Urbana", "AUR_2", 0), ("Rural", "AUR_2", 1),
                             ("Mujer", "P02_1", 0), ("Hombre", "P02_1", 1)]:
        msk = np.asarray(X[:, j[col]]) == val
        sub[nombre] = {"n": int(msk.sum()), "tasa_real_%": float(100 * y[msk].mean()),
                       "tasa_predicha_%": float(100 * p[msk].mean()),
                       "auc": float(roc_auc_score(y[msk], p[msk])),
                       "f1": metricas_completas(y[msk], p[msk], u)["f1"]}
    fr, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
    met = {"modelo": MODELO, "objetivo": leer_json(os.path.join(args.salida, "cache", "columnas.json"))["objetivo"],
           "conjunto": "prueba", "n": int(len(y)), "tasa_real_%": float(100 * y.mean()),
           **{k: v for k, v in m_u.items()}, "auc_ic95": ic,
           "metricas_umbral_0_5": m_05, "sin_imputados_INEC": {**m_noimp, "n": int(noimp.sum())},
           "por_subgrupo": sub,
           "calibracion": {"prob_media_predicha": [float(x) for x in mp], "fraccion_real": [float(x) for x in fr]},
           "hipotesis": {"umbral_auc": UMBRAL_HIPOTESIS_AUC, "auc": m_u["auc"],
                         "cumple_umbral": bool(m_u["auc"] >= UMBRAL_HIPOTESIS_AUC),
                         "ic95_supera_umbral": bool(ic[0] >= UMBRAL_HIPOTESIS_AUC)}}
    escribir_json(os.path.join(args.salida, f"metricas_{MODELO}.json"), met)
    out = ids.copy()
    out["y_real"] = y
    out["probabilidad"] = np.round(p, 6)
    out["prediccion"] = (p >= u).astype(int)
    out.to_csv(os.path.join(args.salida, f"predicciones_prueba_{MODELO}.csv"), index=False)
    actualizar_resumen(args, "evaluacion", {"auc": m_u["auc"], "auc_ic95": ic, "f1": m_u["f1"],
                                            "sensibilidad": m_u["sensibilidad"], "umbral": u})
    log(f"evaluar: AUC {m_u['auc']:.4f} [{ic[0]:.4f}; {ic[1]:.4f}] | F1 {m_u['f1']:.4f} | "
        f"sensibilidad {m_u['sensibilidad']:.4f} (umbral {u})")
    return True


# ---------------------------------------------------------------------------
# Etapa importancia
# ---------------------------------------------------------------------------
def etapa_importancia(args):
    from sklearn.metrics import roc_auc_score
    reloj = Reloj(args.max_segundos)
    rf = cargar_modelo(args)
    X, y, _, cols = cargar_cache(args, "te")
    rng = np.random.default_rng(SEMILLA)
    sel = np.sort(rng.choice(len(y), min(MUESTRA_IMPORTANCIA, len(y)), replace=False))
    Xm, ym = np.asarray(X[sel]).copy(), y[sel]
    base = float(roc_auc_score(ym, rf.predict_proba(Xm)[:, 1]))
    grupos = {}
    for i, c in enumerate(cols):
        grupos.setdefault(variable_de(c), []).append(i)
    tareas = [("variable", v, idx) for v, idx in grupos.items()]
    for b, vs in BLOQUES.items():
        tareas.append(("bloque", b, [i for v in vs for i in grupos.get(v, [])]))
    reg = os.path.join(args.salida, "cache", "permutacion.csv")
    hechos = pd.read_csv(reg) if os.path.exists(reg) else pd.DataFrame(columns=["tipo", "nombre", "rep"])
    for tipo, nombre, idx in tareas:
        for r in range(REPETICIONES_PERMUTACION):
            if ((hechos["tipo"] == tipo) & (hechos["nombre"] == nombre) & (hechos["rep"] == r)).any():
                continue
            if reloj.agotado():
                log("importancia: tiempo máximo alcanzado; vuelva a ejecutar --etapa importancia")
                return False
            Xp = Xm.copy()
            perm = np.random.default_rng(SEMILLA + r).permutation(len(ym))
            Xp[:, idx] = Xm[perm][:, idx]          # se permutan juntas las columnas de la variable
            auc = float(roc_auc_score(ym, rf.predict_proba(Xp)[:, 1]))
            hechos = pd.concat([hechos, pd.DataFrame([{"tipo": tipo, "nombre": nombre, "rep": r,
                                                        "auc": auc, "caida_auc": base - auc}])],
                               ignore_index=True)
            hechos.to_csv(reg, index=False)
    res = hechos.groupby(["tipo", "nombre"]).agg(caida_auc_media=("caida_auc", "mean"),
                                                caida_auc_de=("caida_auc", "std")).reset_index()
    var = res[res.tipo == "variable"].sort_values("caida_auc_media", ascending=False).copy()
    var["descripcion"] = var["nombre"].map(NOMBRES)
    imp = pd.Series(rf.feature_importances_, index=cols).groupby(lambda c: variable_de(c)).sum()
    var["importancia_impureza"] = var["nombre"].map(imp)
    var.drop(columns="tipo").to_csv(os.path.join(args.salida, "importancia_variables.csv"), index=False, encoding="utf-8-sig")
    blo = res[res.tipo == "bloque"].sort_values("caida_auc_media", ascending=False).copy()
    blo["variables"] = blo["nombre"].map(lambda b: ", ".join(BLOQUES[b]))
    blo.drop(columns="tipo").to_csv(os.path.join(args.salida, "importancia_bloques.csv"), index=False, encoding="utf-8-sig")
    actualizar_resumen(args, "importancia", {"auc_base_muestra": base, "muestra": int(len(ym)),
                                             "repeticiones": REPETICIONES_PERMUTACION,
                                             "variables": var.drop(columns="tipo").to_dict("records"),
                                             "bloques": blo.drop(columns="tipo").to_dict("records")})
    log("importancia: " + "; ".join(f"{r.nombre} {r.caida_auc_media:.4f}" for r in var.head(5).itertuples()))
    return True


# ---------------------------------------------------------------------------
# Etapa graficos
# ---------------------------------------------------------------------------
def etapa_graficos(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve
    figdir = os.path.join(args.salida, "graficos")
    os.makedirs(figdir, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    azul, naranja, gris = "#2b6cb0", "#dd6b20", "#a0aec0"
    R = leer_json(os.path.join(args.salida, "resumen_random_forest.json"))
    M = leer_json(os.path.join(args.salida, f"metricas_{MODELO}.json"))
    _, y, _, _ = cargar_cache(args, "te")
    p = np.load(os.path.join(args.salida, "cache", "prob_prueba.npy"))

    fpr, tpr, _ = roc_curve(y, p)
    pr, rc, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].plot(fpr, tpr, color=azul, label=f"Random forest (AUC = {M['auc']:.3f})")
    ax[0].plot([0, 1], [0, 1], ls="--", color=gris, lw=1)
    ax[0].set_xlabel("Tasa de falsos positivos (1 − especificidad)"); ax[0].set_ylabel("Sensibilidad")
    ax[0].set_title("Curva ROC (conjunto de prueba)"); ax[0].legend(loc="lower right", frameon=False)
    ax[1].plot(rc, pr, color=azul, label=f"PR-AUC = {M['pr_auc']:.3f}")
    ax[1].axhline(y.mean(), ls="--", color=gris, lw=1, label=f"Tasa base = {y.mean():.3f}")
    ax[1].set_xlabel("Sensibilidad (recall)"); ax[1].set_ylabel("Precisión")
    ax[1].set_title("Curva precisión-sensibilidad"); ax[1].legend(loc="upper right", frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "rf_curvas_roc_pr.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    cal = M["calibracion"]
    ax[0].plot([0, 1], [0, 1], ls="--", color=gris, lw=1)
    ax[0].plot(cal["prob_media_predicha"], cal["fraccion_real"], marker="o", color=azul)
    ax[0].set_xlabel("Probabilidad predicha (promedio por decil)"); ax[0].set_ylabel("Proporción real con acceso")
    ax[0].set_title(f"Calibración (Brier = {M['brier']:.3f})")
    cm = M["matriz_confusion"]
    mat = np.array([[cm["VN"], cm["FP"]], [cm["FN"], cm["VP"]]])
    ax[1].imshow(mat, cmap="Blues")
    for (i, k), v in np.ndenumerate(mat):
        ax[1].text(k, i, f"{v:,}".replace(",", "."), ha="center", va="center",
                   color="white" if v > mat.max() / 2 else "black", fontsize=10)
    ax[1].set_xticks([0, 1], ["Predice: no accede", "Predice: accede"])
    ax[1].set_yticks([0, 1], ["Real: no accede", "Real: accede"])
    ax[1].set_title(f"Matriz de confusión (umbral = {M['umbral']:.3f})")
    for s in ax[1].spines.values():
        s.set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "rf_calibracion_confusion.png"), dpi=200); plt.close(fig)

    var = pd.read_csv(os.path.join(args.salida, "importancia_variables.csv")).sort_values("caida_auc_media")
    blo = pd.read_csv(os.path.join(args.salida, "importancia_bloques.csv")).sort_values("caida_auc_media")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ax[0].barh(var["descripcion"], var["caida_auc_media"], xerr=var["caida_auc_de"], color=azul)
    ax[0].set_xlabel("Caída del AUC al permutar la variable"); ax[0].set_title("Importancia por variable")
    ax[1].barh(blo["nombre"], blo["caida_auc_media"], xerr=blo["caida_auc_de"], color=naranja)
    ax[1].set_xlabel("Caída del AUC al permutar el bloque"); ax[1].set_title("Importancia por bloque")
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "rf_importancia.png"), dpi=200); plt.close(fig)

    b = pd.read_csv(os.path.join(args.salida, "busqueda_hiperparametros.csv")).sort_values("auc_media")
    c = pd.DataFrame(R["curva"]["curva"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    elegido = R["busqueda"]["config_elegida"]
    ax[0].barh([f"Config. {int(k)}" for k in b["config"]], b["auc_media"], xerr=b["auc_de"],
               color=[naranja if int(k) == elegido else azul for k in b["config"]])
    ax[0].set_xlim(b["auc_media"].min() - 0.01, b["auc_media"].max() + 0.005)
    ax[0].set_xlabel("AUC media en validación cruzada"); ax[0].set_title("Búsqueda de hiperparámetros")
    ax[1].plot(c["arboles"], c["auc_validacion"], marker="o", color=azul)
    ax[1].axvline(R["curva"]["arboles_elegidos"], ls="--", color=naranja, lw=1,
                  label=f"Elegido: {R['curva']['arboles_elegidos']} árboles")
    ax[1].set_xlabel("Número de árboles"); ax[1].set_ylabel("AUC en validación")
    ax[1].set_title("AUC según el número de árboles"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "rf_busqueda_arboles.png"), dpi=200); plt.close(fig)
    log("graficos: listos")
    return True


# ---------------------------------------------------------------------------
# Predicción para una persona
# ---------------------------------------------------------------------------
def fila_desde_persona(persona, transformacion, columnas):
    """Construye la fila del modelo (mismas columnas que dataset_transformado.csv)."""
    td = _importar("transformacion_datos", "02_transformacion_datos.py")
    T = td.Transformador.cargar(transformacion)
    errores = td.validar_persona(persona, T)
    if errores:
        raise ValueError("Datos inválidos:\n - " + "\n - ".join(errores))
    X = td.construir_variables(pd.DataFrame([persona]))
    te = T.ct_arboles.named_transformers_["canton"].transform(X[["CANTON"]])
    fila = {}
    for c in columnas:
        if c == "CANTON_TE":
            fila[c] = float(np.asarray(te).ravel()[0])
        elif c == "P03":
            fila[c] = float(X["P03"].iloc[0])
        elif c.startswith("EDAD_"):
            fila[c] = float(X["P03"].iloc[0] == int(c.split("_")[1]))
        else:
            var, cat = c.rsplit("_", 1)
            fila[c] = float(X[var].iloc[0] == cat)
    return np.array([[fila[c] for c in columnas]], dtype=np.float32)


def predecir_persona(persona, salida=DEFAULT_SALIDA, transformacion=DEFAULT_TRANSF):
    config = leer_json(os.path.join(salida, "configuracion_modelo.json"))
    rf = joblib.load(os.path.join(salida, "modelo_random_forest.joblib"))
    x = fila_desde_persona(persona, transformacion, config["predictores_en_orden"])
    prob = float(rf.predict_proba(x)[0, 1])
    return {"probabilidad_acceso": prob, "umbral": config["umbral"],
            "prediccion": "Accede a la educación superior" if prob >= config["umbral"]
            else "No accede a la educación superior"}


def etapa_persona(args):
    with open(args.persona, encoding="utf-8") as fh:
        persona = json.load(fh)
    r = predecir_persona(persona, args.salida, args.transformacion)
    print(f"\nProbabilidad estimada de acceso: {r['probabilidad_acceso']:.1%}")
    print(f"Umbral de decisión: {r['umbral']}")
    print(f"Resultado: {r['prediccion']}\n")
    return True


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Fase 2: Random forest")
    ap.add_argument("--datos", default=DEFAULT_DATOS, help="dataset_transformado.csv")
    ap.add_argument("--transformacion", default=DEFAULT_TRANSF,
                    help="carpeta con resumen_transformacion.json y transformador.joblib")
    ap.add_argument("--salida", default=DEFAULT_SALIDA)
    ap.add_argument("--objetivo", default=OBJETIVO_DEFAULT, choices=["ACCESO_ES", "ACCESO_ES_BACH"])
    ap.add_argument("--etapa", default="todo", choices=["cargar", "busqueda", "curva", "umbral", "entrenar",
                                                        "evaluar", "importancia", "graficos", "persona", "todo"])
    ap.add_argument("--persona", help="archivo JSON con los datos de una persona")
    ap.add_argument("--max-segundos", type=float, default=None,
                    help="límite de tiempo por ejecución; las etapas largas se reanudan")
    ap.add_argument("--n-jobs", type=int, default=-1, help="núcleos de CPU (-1 = todos)")
    ap.add_argument("--lote-arboles", type=int, default=LOTE_ARBOLES,
                    help="árboles que se agregan por iteración en la etapa entrenar")
    a = ap.parse_args(argv)
    os.makedirs(a.salida, exist_ok=True)
    etapas = {"cargar": etapa_cargar, "busqueda": etapa_busqueda, "curva": etapa_curva,
              "umbral": etapa_umbral, "entrenar": etapa_entrenar, "evaluar": etapa_evaluar,
              "importancia": etapa_importancia, "graficos": etapa_graficos, "persona": etapa_persona}
    orden = ["cargar", "busqueda", "curva", "umbral", "entrenar", "evaluar", "importancia", "graficos"]
    for e in (orden if a.etapa == "todo" else [a.etapa]):
        if etapas[e](a) is False:
            sys.exit(3)


if __name__ == "__main__":
    main()
