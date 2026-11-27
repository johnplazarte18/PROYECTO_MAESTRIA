# -*- coding: utf-8 -*-
"""
utilidades_modelos.py
=====================
Funciones comunes a 03_modelos_datos_transformados.py y 04_modelos_datos_sin_transformar.py.
No se ejecuta directamente.

Los dos scripts entrenan los MISMOS tres modelos, con los MISMOS hiperparámetros,
la MISMA semilla y la MISMA partición entrenamiento/prueba por hogares (columna
CONJUNTO del dataset transformado). Lo único que cambia es el formato de los datos,
de modo que la diferencia de desempeño se debe a la transformación.
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score, roc_curve)

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 42
UMBRAL = 0.5
# Random Forest se entrena con una muestra aleatoria del entrenamiento (la prueba nunca se muestrea).
MAX_MUESTRA_RF = 500_000
NOMBRES_CLASES = {0: "No accede a educación superior", 1: "Accede a educación superior"}
ARCHIVOS = {"Regresión logística": "regresion_logistica.joblib",
            "Random Forest": "random_forest.joblib",
            "LightGBM": "lightgbm.joblib"}
CLAVES = {"Regresión logística": "regresion_logistica", "Random Forest": "random_forest",
          "LightGBM": "lightgbm"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def crear_modelos():
    """Los tres modelos del proyecto. class_weight='balanced' compensa que solo el
    38,5 % de las personas accede, para que el modelo no tienda a predecir siempre "no accede"."""
    import lightgbm as lgb
    return {
        "Regresión logística": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=50,
                                                class_weight="balanced", n_jobs=-1, random_state=SEED),
        "LightGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                       min_child_samples=50, class_weight="balanced",
                                       random_state=SEED, n_jobs=-1, verbose=-1),
    }


def metricas(y, p, umbral=UMBRAL):
    pred = (p >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
            "Accuracy": accuracy_score(y, pred), "Accuracy balanceada": balanced_accuracy_score(y, pred),
            "Precisión": precision_score(y, pred), "Sensibilidad": recall_score(y, pred),
            "Especificidad": tn / (tn + fp), "F1": f1_score(y, pred),
            "Log-loss": log_loss(y, p), "Brier": brier_score_loss(y, p),
            "VP": int(tp), "FN": int(fn), "VN": int(tn), "FP": int(fp)}


def entrenar_y_evaluar(nombre, mod, tr, te, cols, y_col="ACCESO_ES"):
    """Entrena un modelo, mide el tiempo de entrenamiento y lo evalúa en la prueba."""
    datos_tr = tr
    if nombre == "Random Forest" and MAX_MUESTRA_RF and len(tr) > MAX_MUESTRA_RF:
        datos_tr = tr.sample(MAX_MUESTRA_RF, random_state=SEED)
        log(f"{nombre}: muestra de {MAX_MUESTRA_RF:,} filas de entrenamiento")
    log(f"{nombre}: entrenando con {len(datos_tr):,} filas y {len(cols)} variables...")
    t0 = time.time()
    mod.fit(datos_tr[cols], datos_tr[y_col])
    t_fit = time.time() - t0
    t1 = time.time()
    p = mod.predict_proba(te[cols])[:, 1]
    t_pred = time.time() - t1
    m = metricas(te[y_col].to_numpy(), p)
    m.update({"Tiempo de entrenamiento (s)": t_fit, "Tiempo de predicción (s)": t_pred,
              "Filas de entrenamiento": len(datos_tr), "Variables": len(cols)})
    log(f"{nombre}: AUC = {m['AUC']:.4f} | F1 = {m['F1']:.4f} | entrenamiento {t_fit:.0f} s")
    return m, p


def importancia(nombre, mod, cols, X_std=None):
    """Importancia relativa de cada variable (suma 1)."""
    if nombre == "LightGBM":
        imp = pd.Series(mod.booster_.feature_importance(importance_type="gain"), index=cols, dtype=float)
    elif hasattr(mod, "feature_importances_"):
        imp = pd.Series(mod.feature_importances_, index=cols, dtype=float)
    else:
        coef = np.abs(mod.coef_[0])
        if X_std is not None:            # variables con escalas distintas: |coef| x desviación estándar
            coef = coef * X_std
        imp = pd.Series(coef, index=cols, dtype=float)
    return (imp / imp.sum()).sort_values(ascending=False)


def guardar_resultados(carpeta_res, nombre, m, p, te, extra_ids=("ID_PER", "ID_HOG", "IMP_VOPA")):
    os.makedirs(carpeta_res, exist_ok=True)
    clave = CLAVES[nombre]
    with open(os.path.join(carpeta_res, f"metricas_{clave}.json"), "w", encoding="utf-8") as fh:
        json.dump({"modelo": nombre, **{k: float(v) for k, v in m.items()}}, fh, ensure_ascii=False, indent=1)
    np.save(os.path.join(carpeta_res, f"probabilidades_{clave}.npy"), p.astype(np.float32))
    ids = os.path.join(carpeta_res, "ids_prueba.csv")
    if not os.path.exists(ids):
        te[list(extra_ids) + ["ACCESO_ES"]].to_csv(ids, index=False)


def guardar_paquete(carpeta_mod, nombre, paquete):
    os.makedirs(carpeta_mod, exist_ok=True)
    # Métricas también en JSON junto al modelo (legibles sin cargar el .joblib)
    with open(os.path.join(carpeta_mod, f"metricas_{CLAVES[nombre]}.json"), "w", encoding="utf-8") as fh:
        json.dump({"modelo": paquete["nombre"], "variables": paquete["variables"], "umbral": paquete["umbral"],
                   "metricas": {k: float(v) for k, v in paquete["metricas"].items()}},
                  fh, ensure_ascii=False, indent=1)
    ruta = os.path.join(carpeta_mod, ARCHIVOS[nombre])
    joblib.dump(paquete, ruta, compress=3)
    log(f"Modelo guardado: {ruta} ({os.path.getsize(ruta) / 1e6:.1f} MB)")


def resumen(carpeta_res, carpeta_mod, titulo):
    """Une las métricas de los tres modelos, elige el mejor y genera el gráfico comparativo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    filas = {}
    for nombre, clave in CLAVES.items():
        f = os.path.join(carpeta_res, f"metricas_{clave}.json")
        if os.path.exists(f):
            filas[nombre] = json.load(open(f, encoding="utf-8"))
    if len(filas) < 3:
        log(f"Faltan modelos por entrenar: {sorted(set(CLAVES) - set(filas))}")
        return None
    res = pd.DataFrame(filas).T.drop(columns="modelo")
    res = res.apply(pd.to_numeric)
    # Criterio: AUC; si varios quedan a menos de 0,002 del mejor (empate técnico), gana el de mayor F1.
    emp = res[res["AUC"] >= res["AUC"].max() - 0.002]
    mejor = emp["F1"].idxmax()
    res["Mejor"] = ["Sí" if i == mejor else "" for i in res.index]
    res.to_csv(os.path.join(carpeta_res, "resultados_modelos.csv"), encoding="utf-8-sig")
    with open(os.path.join(carpeta_mod, "resultados_modelos.json"), "w", encoding="utf-8") as fh:
        json.dump({"mejor_modelo": mejor, "criterio": "AUC; empate técnico (< 0,002) -> F1",
                   "modelos": json.loads(res.drop(columns="Mejor").to_json(orient="index"))},
                  fh, ensure_ascii=False, indent=1)
    log(f"Mejor modelo ({titulo}): {mejor}")
    import shutil
    shutil.copy2(os.path.join(carpeta_mod, ARCHIVOS[mejor]), os.path.join(carpeta_mod, "mejor_modelo.joblib"))

    ids = pd.read_csv(os.path.join(carpeta_res, "ids_prueba.csv"), dtype={"ID_PER": str, "ID_HOG": str})
    y = ids["ACCESO_ES"].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    res[["AUC", "Accuracy balanceada", "Sensibilidad", "F1"]].astype(float).plot.bar(ax=ax[0], rot=0)
    ax[0].set_ylim(0, 1); ax[0].set_title(f"Métricas en la prueba ({titulo})")
    for nombre, clave in CLAVES.items():
        p = np.load(os.path.join(carpeta_res, f"probabilidades_{clave}.npy"))
        fpr, tpr, _ = roc_curve(y, p)
        ax[1].plot(fpr, tpr, label=f"{nombre} (AUC {res.loc[nombre, 'AUC']:.3f})")
    ax[1].plot([0, 1], [0, 1], "k--", lw=0.8, label="Azar")
    ax[1].set_xlabel("1 - Especificidad"); ax[1].set_ylabel("Sensibilidad")
    ax[1].set_title("Curva ROC"); ax[1].legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(carpeta_res, "grafico_comparacion_modelos.png"), dpi=150)
    plt.close(fig)
    print(res.round(4).to_string())
    return res


GRUPOS = ["POB_IG_OS", "ANALF_DIG", "NBI_HOGAR", "MIGRA_5A", "DFUNC", "P10R", "AUR", "P01", "P02",
          "P11", "P31", "I01", "EDAD"]


def variable_original(col):
    """'NBI_HOGAR_1' -> 'NBI_HOGAR'; 'EDAD_21' y 'P03' -> 'P03'; 'CANTON_TE' -> 'CANTON'."""
    for g in GRUPOS:
        if col.startswith(g + "_"):
            return "P03" if g == "EDAD" else g
    return {"CANTON_TE": "CANTON"}.get(col, col)


def importancia_permutacion(mod, te, cols, n=100_000, repeticiones=3, y_col="ACCESO_ES"):
    """Caída del AUC al desordenar todas las columnas de una misma variable original
    (por ejemplo, las dummies de NBI_HOGAR se permutan juntas)."""
    rng = np.random.default_rng(SEED)
    m = te.sample(min(n, len(te)), random_state=SEED)
    X, y = m[cols].copy(), m[y_col].to_numpy()
    base = roc_auc_score(y, mod.predict_proba(X)[:, 1])
    grupos = {}
    for c in cols:
        grupos.setdefault(variable_original(c), []).append(c)
    filas = []
    for g, cs in grupos.items():
        caidas = []
        for _ in range(repeticiones):
            Xp = X.copy()
            idx = rng.permutation(len(Xp))
            Xp[cs] = Xp[cs].to_numpy()[idx]
            caidas.append(base - roc_auc_score(y, mod.predict_proba(Xp)[:, 1]))
        filas.append({"variable": g, "caida_auc": float(np.mean(caidas)), "de": float(np.std(caidas))})
    return pd.DataFrame(filas).sort_values("caida_auc", ascending=False)
