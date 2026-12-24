# -*- coding: utf-8 -*-
"""
07_analisis_complementarios.py
==============================
Análisis de robustez y complementarios de los modelos con datos transformados.
Usa la misma partición por hogares (columna CONJUNTO), los mismos hiperparámetros y
la misma semilla que 03_modelos_datos_transformados.py.

Partes (se pueden ejecutar por separado con --partes):
  bach         Modelos con ACCESO_ES_BACH: solo personas que terminaron el bachillerato.
  sensibilidad Modelos sin estado conyugal (P31) y parentesco (P01), sin NBI, y sin las tres.
  seleccion    Elección del mejor modelo con un conjunto de validación (sin usar la prueba)
               y random forest entrenado con todos los registros (sin muestra de 500.000).
  calibracion  Calibración isotónica de LightGBM con predicciones fuera de pliegue (5 pliegues
               agrupados por hogar). Guarda el calibrador para el formulario.
  etnia        AUC, F1 y calibración por autoidentificación étnica.
  shap         Valores SHAP de LightGBM: pobreza (NBI) y territorio.

Uso (desde la raíz del repositorio):
    python codigo/07_analisis_complementarios.py
    python codigo/07_analisis_complementarios.py --partes bach,sensibilidad

Genera:
    salidas/analisis_complementarios/      tablas CSV y gráficos
    modelos/analisis_complementarios/      resumen JSON de cada parte
    modelos/calibracion/                   calibrador isotónico de LightGBM
"""
import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utilidades_modelos as um  # noqa: E402

DATOS = os.path.join(um.RAIZ, "salidas", "transformacion", "dataset_transformado.csv")
SALIDA = os.path.join(um.RAIZ, "salidas", "analisis_complementarios")
RESUMEN = os.path.join(um.RAIZ, "modelos", "analisis_complementarios")
CALIB = os.path.join(um.RAIZ, "modelos", "calibracion")
MOD_T = os.path.join(um.RAIZ, "modelos", "datos_transformados")
SEMILLA_DATOS = 2022
PREFIJOS = ("AUR_", "P01_", "P02_", "P11_", "P31_", "P10R_",
            "POB_IG_OS_", "DFUNC_", "ANALF_DIG_", "NBI_HOGAR_", "MIGRA_5A_")
NOMBRES = {"NBI_HOGAR": "Pobreza por NBI", "P31": "Estado conyugal", "P03": "Edad", "P01": "Parentesco",
           "P02": "Sexo", "CANTON": "Tasa de acceso del cantón", "ANALF_DIG": "Analfabetismo digital",
           "AUR": "Área", "P10R": "Lengua", "I01": "Provincia", "P11": "Autoidentificación étnica",
           "DFUNC": "Dificultad funcional", "MIGRA_5A": "Migración", "POB_IG_OS": "Identidad de género y OS"}
ETNIAS = {1: "Indígena", 2: "Afroecuatoriana", 3: "Negra", 4: "Mulata", 5: "Montubia",
          6: "Mestiza", 7: "Blanca", 8: "Otra"}


# ----------------------------------------------------------------------------- utilidades
def guardar_json(nombre, obj):
    os.makedirs(RESUMEN, exist_ok=True)
    with open(os.path.join(RESUMEN, f"{nombre}.json"), "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=float)


def _comp(y, p):
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    x, yy = p[pos], p[neg]
    tx, ty = stats.rankdata(x), stats.rankdata(yy)
    tz = stats.rankdata(np.concatenate([x, yy]))
    auc = tz[:m].sum() / m / n - (m + 1.0) / 2.0 / n
    return auc, (tz[:m] - tx) / n, 1.0 - (tz[m:] - ty) / m, m, n


def ic_auc(y, p):
    """AUC y su intervalo de confianza al 95 % (DeLong)."""
    auc, v10, v01, m, n = _comp(y, p)
    se = np.sqrt(v10.var(ddof=1) / m + v01.var(ddof=1) / n)
    return auc, auc - 1.96 * se, auc + 1.96 * se


def delong(y, p1, p2):
    """Diferencia de AUC entre dos modelos evaluados en las mismas personas y su valor p."""
    a1, v10a, v01a, m, n = _comp(y, p1)
    a2, v10b, v01b, _, _ = _comp(y, p2)
    s10, s01 = np.cov(np.vstack([v10a, v10b])), np.cov(np.vstack([v01a, v01b]))
    s = s10 / m + s01 / n
    se = np.sqrt(s[0, 0] + s[1, 1] - 2 * s[0, 1])
    dif = a1 - a2
    return dif, 2 * stats.norm.sf(abs(dif / se))


def ece(y, p, bins=10):
    """Error de calibración esperado: diferencia media ponderada entre probabilidad y tasa observada."""
    cortes = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(cortes, p, side="right") - 1, 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        s = idx == b
        if s.any():
            tot += s.mean() * abs(p[s].mean() - y[s].mean())
    return tot


def cargar():
    cols = list(pd.read_csv(DATOS, nrows=0).columns)
    dummies = [c for c in cols if c.startswith(PREFIJOS)]
    prov = [c for c in cols if c.startswith("I01_")]
    edad = [c for c in cols if c.startswith("EDAD_")]
    usar = ["ID_PER", "ID_HOG", "CONJUNTO", "CANTON", "IMP_VOPA", "ACCESO_ES", "ACCESO_ES_BACH",
            "P03", "CANTON_TE"] + dummies + prov + edad
    tipos = {c: "float32" for c in usar}
    tipos.update({"ID_PER": str, "ID_HOG": str, "CONJUNTO": str, "CANTON": str})
    um.log(f"Leyendo {DATOS}")
    df = pd.read_csv(DATOS, usecols=usar, dtype=tipos)
    df["ACCESO_ES"] = df["ACCESO_ES"].astype(int)
    var = {"Regresión logística": dummies + prov + edad + ["CANTON_TE"],
           "Random Forest": dummies + prov + ["P03", "CANTON_TE"],
           "LightGBM": dummies + prov + ["P03", "CANTON_TE"]}
    tr = df[df["CONJUNTO"] == "entrenamiento"].reset_index(drop=True)
    te = df[df["CONJUNTO"] == "prueba"].sort_values("ID_PER").reset_index(drop=True)
    um.log(f"Entrenamiento: {len(tr):,} | Prueba: {len(te):,}")
    return tr, te, var


def ajustar(nombre, tr, cols, y_col="ACCESO_ES", muestra=True):
    mod = um.crear_modelos()[nombre]
    d = tr
    if nombre == "Random Forest" and muestra and len(tr) > um.MAX_MUESTRA_RF:
        d = tr.sample(um.MAX_MUESTRA_RF, random_state=um.SEED)
    t0 = time.time()
    mod.fit(d[cols], d[y_col].astype(int))
    return mod, time.time() - t0


def fila_metricas(y, p, **extra):
    m = um.metricas(y, p)
    auc, li, ls = ic_auc(y, p)
    return {**extra, "n": int(len(y)), "tasa_acceso": float(y.mean()), "AUC": auc, "IC_inf": li,
            "IC_sup": ls, "F1": m["F1"], "Sensibilidad": m["Sensibilidad"],
            "Especificidad": m["Especificidad"], "Precisión": m["Precisión"], "Brier": m["Brier"]}


def particion_validacion(tr, frac=0.2):
    """Separa el 20 % de los hogares del entrenamiento como validación (semilla 2022)."""
    hogares = tr["ID_HOG"].unique()
    rng = np.random.default_rng(SEMILLA_DATOS)
    val = set(rng.choice(hogares, int(len(hogares) * frac), replace=False))
    es_val = tr["ID_HOG"].isin(val).to_numpy()
    return tr[~es_val].reset_index(drop=True), tr[es_val].reset_index(drop=True)


# ----------------------------------------------------------------------------- partes
def parte_bach(tr, te, var):
    """Variable objetivo ACCESO_ES_BACH: acceso entre quienes terminaron el bachillerato."""
    from sklearn.preprocessing import TargetEncoder
    trb = tr[tr["ACCESO_ES_BACH"].notna()].reset_index(drop=True)
    teb = te[te["ACCESO_ES_BACH"].notna()].reset_index(drop=True)
    for d in (trb, teb):
        d["ACCESO_ES_BACH"] = d["ACCESO_ES_BACH"].astype(int)
    # Tasa de acceso del cantón recalculada con la nueva variable objetivo (solo entrenamiento)
    enc = TargetEncoder(target_type="binary", cv=5, shuffle=True, random_state=SEMILLA_DATOS)
    trb["CANTON_TE"] = enc.fit_transform(trb[["CANTON"]], trb["ACCESO_ES_BACH"]).ravel().astype("float32")
    teb["CANTON_TE"] = enc.transform(teb[["CANTON"]]).ravel().astype("float32")
    um.log(f"Bachilleres: entrenamiento {len(trb):,} | prueba {len(teb):,} | "
           f"tasa {trb['ACCESO_ES_BACH'].mean():.3f}")
    y = teb["ACCESO_ES_BACH"].to_numpy()
    filas, probs, mods = [], {}, {}
    for nombre in ["Regresión logística", "Random Forest", "LightGBM"]:
        mod, t = ajustar(nombre, trb, var[nombre], "ACCESO_ES_BACH")
        p = mod.predict_proba(teb[var[nombre]])[:, 1]
        probs[nombre], mods[nombre] = p, mod
        filas.append(fila_metricas(y, p, modelo=nombre, tiempo_s=t))
        um.log(f"BACH {nombre}: AUC {filas[-1]['AUC']:.4f} F1 {filas[-1]['F1']:.4f}")
    # Modelo principal (entrenado con ACCESO_ES) evaluado solo en bachilleres de la prueba
    lgb_pri = joblib.load(os.path.join(MOD_T, "lightgbm.joblib"))["modelo"]
    te_b2 = te[te["ACCESO_ES_BACH"].notna()].reset_index(drop=True)
    p_pri = lgb_pri.predict_proba(te_b2[var["LightGBM"]])[:, 1]
    filas.append(fila_metricas(y, p_pri, modelo="LightGBM principal (ACCESO_ES) en bachilleres"))
    res = pd.DataFrame(filas)
    dl = []
    for a, b in [("LightGBM", "Regresión logística"), ("LightGBM", "Random Forest")]:
        dif, pv = delong(y, probs[a], probs[b])
        dl.append({"comparacion": f"{a} vs {b}", "diferencia": dif, "p": pv})
    imp = um.importancia_permutacion(mods["LightGBM"], teb, var["LightGBM"], y_col="ACCESO_ES_BACH")
    os.makedirs(SALIDA, exist_ok=True)
    res.to_csv(os.path.join(SALIDA, "bach_metricas.csv"), index=False, encoding="utf-8-sig")
    imp.to_csv(os.path.join(SALIDA, "bach_importancia_lightgbm.csv"), index=False, encoding="utf-8-sig")
    guardar_json("bach", {"metricas": res.to_dict("records"), "delong": dl,
                          "importancia_lightgbm": imp.to_dict("records")})
    print(res.round(4).to_string()); print(pd.DataFrame(dl)); print(imp.head(8))


def parte_sensibilidad(tr, te, var):
    """Se retiran variables con riesgo de causalidad inversa o de solapamiento con la escolaridad."""
    escenarios = {"Completo": [],
                  "Sin estado conyugal y parentesco": ["P31_", "P01_"],
                  "Sin NBI": ["NBI_HOGAR_"],
                  "Sin las tres variables": ["P31_", "P01_", "NBI_HOGAR_"]}
    y = te["ACCESO_ES"].to_numpy()
    filas, dl, base, imps = [], [], {}, {}
    for nombre in ["Regresión logística", "LightGBM"]:
        for esc, quitar in escenarios.items():
            cols = [c for c in var[nombre] if not c.startswith(tuple(quitar))] if quitar else var[nombre]
            mod, t = ajustar(nombre, tr, cols)
            p = mod.predict_proba(te[cols])[:, 1]
            filas.append(fila_metricas(y, p, modelo=nombre, escenario=esc, variables=len(cols)))
            if esc == "Completo":
                base[nombre] = p
            else:
                dif, pv = delong(y, p, base[nombre])
                dl.append({"modelo": nombre, "escenario": esc, "diferencia_vs_completo": dif, "p": pv})
            if nombre == "LightGBM" and esc == "Sin las tres variables":
                imps[esc] = um.importancia_permutacion(mod, te, cols)
            um.log(f"{nombre} | {esc}: AUC {filas[-1]['AUC']:.4f}")
    # Mismo análisis para ACCESO_ES_BACH con LightGBM (sin recalcular el cantón para comparar igual)
    trb = tr[tr["ACCESO_ES_BACH"].notna()].reset_index(drop=True)
    teb = te[te["ACCESO_ES_BACH"].notna()].reset_index(drop=True)
    yb = teb["ACCESO_ES_BACH"].astype(int).to_numpy()
    pb = {}
    for esc in ["Completo", "Sin las tres variables"]:
        quitar = escenarios[esc]
        cols = [c for c in var["LightGBM"] if not c.startswith(tuple(quitar))] if quitar else var["LightGBM"]
        mod, _ = ajustar("LightGBM", trb, cols, "ACCESO_ES_BACH")
        pb[esc] = mod.predict_proba(teb[cols])[:, 1]
        filas.append(fila_metricas(yb, pb[esc], modelo="LightGBM (bachilleres)", escenario=esc,
                                   variables=len(cols)))
    dif, pv = delong(yb, pb["Sin las tres variables"], pb["Completo"])
    dl.append({"modelo": "LightGBM (bachilleres)", "escenario": "Sin las tres variables",
               "diferencia_vs_completo": dif, "p": pv})
    res = pd.DataFrame(filas)
    os.makedirs(SALIDA, exist_ok=True)
    res.to_csv(os.path.join(SALIDA, "sensibilidad_metricas.csv"), index=False, encoding="utf-8-sig")
    imp = imps["Sin las tres variables"]
    imp.to_csv(os.path.join(SALIDA, "sensibilidad_importancia_lightgbm.csv"), index=False, encoding="utf-8-sig")
    guardar_json("sensibilidad", {"metricas": res.to_dict("records"), "delong": dl,
                                  "importancia_lightgbm_sin_tres": imp.to_dict("records")})
    print(res.round(4).to_string()); print(pd.DataFrame(dl)); print(imp.head(8))


def parte_seleccion(tr, te, var):
    """Selección del mejor modelo sin usar la prueba, y random forest con todos los registros."""
    trn, val = particion_validacion(tr)
    um.log(f"Entrenamiento interno {len(trn):,} | validación {len(val):,}")
    yv = val["ACCESO_ES"].to_numpy()
    filas = []
    for nombre in ["Regresión logística", "Random Forest", "LightGBM"]:
        mod, _ = ajustar(nombre, trn, var[nombre])
        p = mod.predict_proba(val[var[nombre]])[:, 1]
        filas.append(fila_metricas(yv, p, modelo=nombre))
        um.log(f"Validación {nombre}: AUC {filas[-1]['AUC']:.4f}")
    res = pd.DataFrame(filas).set_index("modelo")
    emp = res[res["AUC"] >= res["AUC"].max() - 0.002]
    mejor = emp["F1"].idxmax()
    um.log(f"Mejor modelo según validación: {mejor}")
    # Random forest con todo el entrenamiento
    mod, t = ajustar("Random Forest", tr, var["Random Forest"], muestra=False)
    y = te["ACCESO_ES"].to_numpy()
    p_full = mod.predict_proba(te[var["Random Forest"]])[:, 1]
    del mod
    salida_t = os.path.join(um.RAIZ, "salidas", "modelos_datos_transformados")
    p_rf = np.load(os.path.join(salida_t, "probabilidades_random_forest.npy")).astype(float)
    p_lgb = np.load(os.path.join(salida_t, "probabilidades_lightgbm.npy")).astype(float)
    rf_full = fila_metricas(y, p_full, modelo="Random Forest (1.676.219 registros)", tiempo_s=t)
    d1, p1 = delong(y, p_full, p_rf)
    d2, p2 = delong(y, p_lgb, p_full)
    out = {"validacion": res.reset_index().to_dict("records"), "mejor_validacion": mejor,
           "rf_completo": rf_full, "rf_completo_vs_muestra": {"diferencia": d1, "p": p1},
           "lightgbm_vs_rf_completo": {"diferencia": d2, "p": p2}}
    res.to_csv(os.path.join(SALIDA, "seleccion_validacion.csv"), encoding="utf-8-sig")
    guardar_json("seleccion", out)
    print(res.round(4).to_string()); print(json.dumps(out["rf_completo"], default=float, indent=1))
    print(d1, p1, d2, p2)


def parte_calibracion(tr, te, var):
    """Isotónica con predicciones fuera de pliegue (GroupKFold por hogar) del LightGBM."""
    from sklearn.model_selection import GroupKFold
    cols = var["LightGBM"]
    oof = np.zeros(len(tr))
    for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(tr, groups=tr["ID_HOG"])):
        mod, _ = ajustar("LightGBM", tr.iloc[a], cols)
        oof[b] = mod.predict_proba(tr.iloc[b][cols])[:, 1]
        um.log(f"Pliegue {k + 1}/5 listo")
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, tr["ACCESO_ES"])
    paquete = joblib.load(os.path.join(MOD_T, "lightgbm.joblib"))
    y = te["ACCESO_ES"].to_numpy()
    p = paquete["modelo"].predict_proba(te[cols])[:, 1]
    pc = iso.predict(p)
    from sklearn.metrics import brier_score_loss, log_loss
    fil = []
    for nom, q in [("Sin calibrar", p), ("Calibrada (isotónica)", pc)]:
        fil.append({"probabilidad": nom, "media_predicha": q.mean(), "tasa_observada": y.mean(),
                    "Brier": brier_score_loss(y, q), "Log-loss": log_loss(y, np.clip(q, 1e-6, 1 - 1e-6)),
                    "ECE": ece(y, q), "AUC": roc_auc_score(y, q)})
    res = pd.DataFrame(fil)
    # Curva de calibración (deciles de la probabilidad)
    curva = []
    for nom, q in [("Sin calibrar", p), ("Calibrada (isotónica)", pc)]:
        dec = pd.qcut(q, 10, labels=False, duplicates="drop")
        g = pd.DataFrame({"q": q, "y": y, "d": dec}).groupby("d").mean()
        for _, r in g.iterrows():
            curva.append({"probabilidad": nom, "predicha": r["q"], "observada": r["y"]})
    curva = pd.DataFrame(curva)
    os.makedirs(CALIB, exist_ok=True)
    joblib.dump({"calibrador": iso, "modelo": "LightGBM", "metodo": "isotónica, predicciones fuera de "
                 "pliegue (5 pliegues por hogar)", "metricas": res.to_dict("records")},
                os.path.join(CALIB, "calibrador_lightgbm.joblib"), compress=3)
    np.save(os.path.join(SALIDA, "probabilidades_lightgbm_calibradas.npy"), pc.astype(np.float32))
    res.to_csv(os.path.join(SALIDA, "calibracion_metricas.csv"), index=False, encoding="utf-8-sig")
    curva.to_csv(os.path.join(SALIDA, "calibracion_curva.csv"), index=False, encoding="utf-8-sig")
    guardar_json("calibracion", {"metricas": res.to_dict("records"), "curva": curva.to_dict("records")})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Calibración perfecta")
    for nom, c in [("Sin calibrar", "#c0504d"), ("Calibrada (isotónica)", "#1f4e79")]:
        s = curva[curva["probabilidad"] == nom]
        ax.plot(s["predicha"], s["observada"], "o-", color=c, label=nom)
    ax.set_xlabel("Probabilidad estimada (promedio por decil)")
    ax.set_ylabel("Proporción observada de acceso")
    ax.legend(loc="upper left"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(SALIDA, "grafico_calibracion.png"), dpi=200); plt.close(fig)
    print(res.round(4).to_string())


def parte_etnia(tr, te, var):
    salida_t = os.path.join(um.RAIZ, "salidas", "modelos_datos_transformados")
    probs = {n: np.load(os.path.join(salida_t, f"probabilidades_{um.CLAVES[n]}.npy")).astype(float)
             for n in um.CLAVES}
    f_cal = os.path.join(SALIDA, "probabilidades_lightgbm_calibradas.npy")
    pc = np.load(f_cal).astype(float) if os.path.exists(f_cal) else None
    y = te["ACCESO_ES"].to_numpy()
    etn = np.full(len(te), 6)
    for k in [1, 2, 3, 4, 5, 7, 8]:
        etn[te[f"P11_{k}"].to_numpy() == 1] = k
    filas = []
    for k, nom in ETNIAS.items():
        s = etn == k
        f = {"grupo": nom, "n": int(s.sum()), "tasa_acceso": float(y[s].mean())}
        for n, p in probs.items():
            m = um.metricas(y[s], p[s])
            f[f"AUC {n}"], f[f"F1 {n}"], f[f"Sens {n}"] = m["AUC"], m["F1"], m["Sensibilidad"]
        if pc is not None:
            f["prob_calibrada_media"] = float(pc[s].mean())
        filas.append(f)
    res = pd.DataFrame(filas)
    res.to_csv(os.path.join(SALIDA, "etnia_metricas.csv"), index=False, encoding="utf-8-sig")
    guardar_json("etnia", {"metricas": res.to_dict("records")})
    print(res.round(3).to_string())


def parte_shap(tr, te, var):
    """SHAP exacto de árboles (TreeSHAP) para LightGBM: contribuciones e interacciones."""
    import shap
    cols = var["LightGBM"]
    mod = joblib.load(os.path.join(MOD_T, "lightgbm.joblib"))["modelo"]
    m = te.sample(50_000, random_state=um.SEED).reset_index(drop=True)
    contrib = mod.predict(m[cols], pred_contrib=True)[:, :-1]          # en escala log-odds
    sv = pd.DataFrame(contrib, columns=cols)
    grupos = {}
    for c in cols:
        grupos.setdefault(um.variable_original(c), []).append(c)
    sg = pd.DataFrame({g: sv[cs].sum(axis=1) for g, cs in grupos.items()})
    rank = sg.abs().mean().sort_values(ascending=False)
    # Efecto de la pobreza (NBI) según el territorio
    pobre = m["NBI_HOGAR_1"].to_numpy() == 1
    rural = m["AUR_2"].to_numpy() == 1
    q = pd.qcut(m["CANTON_TE"], 5, labels=["Q1 (menor acceso)", "Q2", "Q3", "Q4", "Q5 (mayor acceso)"])
    region = np.where(m[[f"I01_{p}" for p in ["14", "15", "16", "19", "21", "22"]]].sum(axis=1) > 0,
                      "Amazonía", np.where(m[[f"I01_{p}" for p in ["01", "02", "03", "04", "05", "06", "10",
                                                                   "11", "17", "18"]]].sum(axis=1) > 0,
                                           "Sierra", np.where(m["I01_20"] == 1, "Galápagos", "Costa")))
    nbi = sg["NBI_HOGAR"].to_numpy()
    tab = []
    for etiqueta, clave in [("Área", np.where(rural, "Rural", "Urbana")), ("Región", region),
                            ("Quintil de acceso del cantón", q.astype(str).to_numpy())]:
        for v in pd.unique(clave):
            s = (clave == v) & pobre
            tab.append({"dimension": etiqueta, "grupo": v, "n_pobres": int(s.sum()),
                        "shap_nbi_pobres": float(nbi[s].mean()),
                        "shap_territorio_pobres": float((sg["I01"] + sg["CANTON"] + sg["AUR"]).to_numpy()[s].mean()),
                        "shap_territorio_no_pobres": float((sg["I01"] + sg["CANTON"] + sg["AUR"]).to_numpy()[(clave == v) & ~pobre].mean())})
    tab = pd.DataFrame(tab)
    # Interacciones SHAP en 1.000 personas
    ms = m.sample(1000, random_state=um.SEED)
    inter = shap.TreeExplainer(mod).shap_interaction_values(ms[cols])
    if isinstance(inter, list):
        inter = inter[1]
    idx = {g: [cols.index(c) for c in cs] for g, cs in grupos.items()}
    def inter_g(a, b):
        return float(np.abs(inter[:, idx[a]][:, :, idx[b]].sum(axis=(1, 2))).mean() * 2)
    pares = []
    for b in ["CANTON", "I01", "AUR", "P11", "P31", "P01", "ANALF_DIG", "P03"]:
        pares.append({"par": f"NBI_HOGAR x {b}", "interaccion_media_abs": inter_g("NBI_HOGAR", b)})
    pares = pd.DataFrame(pares).sort_values("interaccion_media_abs", ascending=False)
    os.makedirs(SALIDA, exist_ok=True)
    rank.to_csv(os.path.join(SALIDA, "shap_importancia.csv"), header=["media_abs_shap"], encoding="utf-8-sig")
    tab.to_csv(os.path.join(SALIDA, "shap_pobreza_territorio.csv"), index=False, encoding="utf-8-sig")
    pares.to_csv(os.path.join(SALIDA, "shap_interacciones_nbi.csv"), index=False, encoding="utf-8-sig")
    guardar_json("shap", {"importancia": rank.to_dict(), "pobreza_territorio": tab.to_dict("records"),
                          "interacciones_nbi": pares.to_dict("records")})
    # Gráfico: contribución de la pobreza según la tasa de acceso del cantón
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    r = rank.head(12)[::-1]
    ax[0].barh([NOMBRES.get(i, i) for i in r.index], r.values, color="#1f4e79")
    ax[0].set_xlabel("Media del valor SHAP absoluto (log-odds)"); ax[0].set_title("a) Importancia SHAP")
    for v, c in [("Urbana", "#1f4e79"), ("Rural", "#c0504d")]:
        s = pobre & (np.where(rural, "Rural", "Urbana") == v)
        ax[1].scatter(m["CANTON_TE"].to_numpy()[s], nbi[s], s=3, alpha=0.25, color=c, label=v)
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_xlabel("Tasa de acceso del cantón")
    ax[1].set_ylabel("Valor SHAP de la pobreza por NBI")
    ax[1].set_title("b) Efecto de ser pobre según el cantón"); ax[1].legend(markerscale=4)
    plt.tight_layout(); plt.savefig(os.path.join(SALIDA, "grafico_shap.png"), dpi=200); plt.close(fig)
    print(rank.round(4).to_string()); print(tab.round(3).to_string()); print(pares.round(4).to_string())


PARTES = {"bach": parte_bach, "sensibilidad": parte_sensibilidad, "seleccion": parte_seleccion,
          "calibracion": parte_calibracion, "etnia": parte_etnia, "shap": parte_shap}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partes", default=",".join(PARTES))
    a = ap.parse_args()
    os.makedirs(SALIDA, exist_ok=True)
    t0 = time.time()
    tr, te, var = cargar()
    for p in [x.strip() for x in a.partes.split(",")]:
        um.log(f"=== {p} ===")
        PARTES[p](tr, te, var)
    um.log(f"Tiempo total: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
