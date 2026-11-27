# -*- coding: utf-8 -*-
"""
05_comparacion_transformado_vs_sin_transformar.py
=================================================
Compara los modelos entrenados con el dataset transformado (03) y con el dataset
sin transformar (04). Ambos se evaluaron con las mismas personas de prueba, por lo
que la diferencia de AUC se contrasta con la prueba de DeLong para curvas ROC
correlacionadas (DeLong et al., 1988), con la implementación rápida de Sun y Xu (2014).

Uso (desde la raíz del repositorio, después de 03 y 04):
    python codigo/05_comparacion_transformado_vs_sin_transformar.py

Genera en salidas/comparacion/:
    comparacion_metricas.csv      métricas de los seis modelos
    prueba_delong.csv             transformado vs sin transformar: diferencia de AUC, IC 95 % y valor p
    prueba_delong_entre_modelos.csv  comparación entre modelos dentro de cada dataset
    tiempos_entrenamiento.csv     tiempo de entrenamiento y de predicción de cada modelo
    grafico_auc_f1.png            AUC y F1 con ambos datasets
    grafico_tiempos.png           tiempo de entrenamiento de cada modelo
    grafico_roc_comparacion.png   curvas ROC de cada modelo con ambos datasets
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utilidades_modelos as um  # noqa: E402

RES = {"Transformado": os.path.join(um.RAIZ, "salidas", "modelos_datos_transformados"),
       "Sin transformar": os.path.join(um.RAIZ, "salidas", "modelos_datos_sin_transformar")}
SALIDA = os.path.join(um.RAIZ, "salidas", "comparacion")


def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong(y, p1, p2):
    """AUC de dos modelos sobre las mismas observaciones, su covarianza y el valor p de la diferencia."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v10, v01 = [], [], []
    for p in (p1, p2):
        x, yy = p[pos], p[neg]
        tx, ty, tz = _midrank(x), _midrank(yy), _midrank(np.concatenate([x, yy]))
        auc = tz[:m].sum() / m / n - (m + 1.0) / 2.0 / n
        aucs.append(auc)
        v10.append((tz[:m] - tx) / n)
        v01.append(1.0 - (tz[m:] - ty) / m)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    s = s10 / m + s01 / n
    dif = aucs[0] - aucs[1]
    se = np.sqrt(s[0, 0] + s[1, 1] - 2 * s[0, 1])
    z = dif / se
    return aucs[0], aucs[1], dif, se, 2 * stats.norm.sf(abs(z))


def _se_auc(y, p):
    """Error estándar del AUC de un modelo según DeLong."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    x, yy = p[pos], p[neg]
    tx, ty, tz = _midrank(x), _midrank(yy), _midrank(np.concatenate([x, yy]))
    v10, v01 = (tz[:m] - tx) / n, 1.0 - (tz[m:] - ty) / m
    return np.sqrt(v10.var(ddof=1) / m + v01.var(ddof=1) / n)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    os.makedirs(SALIDA, exist_ok=True)

    ids = {k: pd.read_csv(os.path.join(v, "ids_prueba.csv"), dtype={"ID_PER": str, "ID_HOG": str}) for k, v in RES.items()}
    assert (ids["Transformado"]["ID_PER"].values == ids["Sin transformar"]["ID_PER"].values).all(), \
        "Las dos pruebas no tienen las mismas personas en el mismo orden"
    y = ids["Transformado"]["ACCESO_ES"].to_numpy()

    filas, delongs, probs = [], [], {}
    for nombre, clave in um.CLAVES.items():
        for ds, carpeta in RES.items():
            m = json.load(open(os.path.join(carpeta, f"metricas_{clave}.json"), encoding="utf-8"))
            filas.append({"Modelo": nombre, "Dataset": ds, **{k: v for k, v in m.items() if k != "modelo"}})
            probs[(nombre, ds)] = np.load(os.path.join(carpeta, f"probabilidades_{clave}.npy")).astype(float)
        a1, a2, dif, se, pval = delong(y, probs[(nombre, "Transformado")], probs[(nombre, "Sin transformar")])
        delongs.append({"Modelo": nombre, "AUC transformado": a1, "AUC sin transformar": a2,
                        "Diferencia (transformado - sin transformar)": dif,
                        "IC95 inferior": dif - 1.96 * se, "IC95 superior": dif + 1.96 * se,
                        "Error estándar": se, "Valor p": pval})
    # Intervalo de confianza del AUC de cada modelo y comparación entre modelos dentro de cada dataset
    entre = []
    for ds in RES:
        for m1, m2 in [("LightGBM", "Regresión logística"), ("LightGBM", "Random Forest"),
                       ("Random Forest", "Regresión logística")]:
            a1, a2, dif, se, pval = delong(y, probs[(m1, ds)], probs[(m2, ds)])
            entre.append({"Dataset": ds, "Modelo A": m1, "Modelo B": m2, "AUC A": a1, "AUC B": a2,
                          "Diferencia (A - B)": dif, "IC95 inferior": dif - 1.96 * se,
                          "IC95 superior": dif + 1.96 * se, "Valor p": pval})
        for mo in um.CLAVES:
            from sklearn.metrics import roc_auc_score
            a1, se1 = roc_auc_score(y, probs[(mo, ds)]), _se_auc(y, probs[(mo, ds)])
            for f in filas:
                if f["Modelo"] == mo and f["Dataset"] == ds:
                    f["AUC IC95 inferior"], f["AUC IC95 superior"] = a1 - 1.96 * se1, a1 + 1.96 * se1
    pd.DataFrame(entre).to_csv(os.path.join(SALIDA, "prueba_delong_entre_modelos.csv"), index=False,
                               encoding="utf-8-sig")
    comp = pd.DataFrame(filas)
    comp.to_csv(os.path.join(SALIDA, "comparacion_metricas.csv"), index=False, encoding="utf-8-sig")
    dl = pd.DataFrame(delongs)
    dl.to_csv(os.path.join(SALIDA, "prueba_delong.csv"), index=False, encoding="utf-8-sig")
    tiempos = comp[["Modelo", "Dataset", "Tiempo de entrenamiento (s)", "Tiempo de predicción (s)",
                    "Filas de entrenamiento", "Variables"]]
    tiempos.to_csv(os.path.join(SALIDA, "tiempos_entrenamiento.csv"), index=False, encoding="utf-8-sig")

    modelos = list(um.CLAVES)
    x = np.arange(len(modelos))
    colores = {"Transformado": "#2a6f97", "Sin transformar": "#e09f3e"}

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for k, met in enumerate(["AUC", "F1"]):
        for i, ds in enumerate(RES):
            v = [comp[(comp.Modelo == mo) & (comp.Dataset == ds)][met].iloc[0] for mo in modelos]
            b = ax[k].bar(x + (i - 0.5) * 0.38, v, 0.38, label=ds, color=colores[ds])
            ax[k].bar_label(b, fmt="%.3f", fontsize=9)
        ax[k].set_xticks(x, modelos); ax[k].set_title(met); ax[k].set_ylim(0.4 if met == "AUC" else 0.3, 0.85)
        ax[k].legend(loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(SALIDA, "grafico_auc_f1.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, ds in enumerate(RES):
        v = [comp[(comp.Modelo == mo) & (comp.Dataset == ds)]["Tiempo de entrenamiento (s)"].iloc[0] for mo in modelos]
        b = ax.bar(x + (i - 0.5) * 0.38, v, 0.38, label=ds, color=colores[ds])
        ax.bar_label(b, fmt="%.1f s", fontsize=9)
    ax.set_xticks(x, modelos); ax.set_ylabel("Segundos"); ax.set_title("Tiempo de entrenamiento")
    ax.legend(); plt.tight_layout(); plt.savefig(os.path.join(SALIDA, "grafico_tiempos.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    for k, mo in enumerate(modelos):
        for ds in RES:
            fpr, tpr, _ = roc_curve(y, probs[(mo, ds)])
            auc = comp[(comp.Modelo == mo) & (comp.Dataset == ds)]["AUC"].iloc[0]
            ax[k].plot(fpr, tpr, color=colores[ds], label=f"{ds} (AUC {auc:.3f})")
        ax[k].plot([0, 1], [0, 1], "k--", lw=0.8)
        ax[k].set_title(mo); ax[k].set_xlabel("1 - Especificidad"); ax[k].set_ylabel("Sensibilidad")
        ax[k].legend(loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(SALIDA, "grafico_roc_comparacion.png"), dpi=150); plt.close(fig)

    pd.set_option("display.width", 200)
    print(comp[["Modelo", "Dataset", "AUC", "F1", "Sensibilidad", "Tiempo de entrenamiento (s)"]].round(4).to_string())
    print(dl.round(5).to_string())


if __name__ == "__main__":
    main()
