# =====================================================================
#  MODELOS PARA PREDECIR EL ACCESO A EDUCACIÓN SUPERIOR (ACCESO_ES)
#  Censo 2022 - personas de 18 a 24 años - Grupo 6 UIDE
#
#  parte del dataset que dejó la etapa de transformación
#  (dataset_transformado.csv), que ya está limpio, codificado y dividido en
#  entrenamiento / prueba por hogares.
#
#  Qué predice : ACCESO_ES  ->  1 = asiste o asistió a educación superior
#                               0 = no   (definición del anteproyecto V4)
#  Modelos     : (0) Regresión logística = línea base
#                (1) Random Forest
#                (2) LightGBM
#
#  Uso:
#    python modelos_acceso_es.py
#    python modelos_acceso_es.py "C:/ruta/dataset_transformado.csv"
#
#  Genera (en la carpeta de trabajo):
#    modelos_entrenados/*.joblib      modelos listos para usar_modelo.py
#    resultados_modelos.csv           métricas de cada modelo en la prueba
#    grafico_comparacion_modelos.png  comparación, curva ROC, confusión, importancias
#
#  Requisitos: pandas, numpy, scikit-learn, lightgbm, matplotlib, joblib
# =====================================================================
import os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, log_loss,
                             confusion_matrix, roc_curve)
import lightgbm as lgb

# ---------------------------------------------------------------------
# 0. CONFIGURACIÓN (lo único que normalmente hay que tocar)
# ---------------------------------------------------------------------
# Ruta del dataset transformado. Se puede pasar como primer argumento.
RUTA_DATASET = sys.argv[1] if len(sys.argv) > 1 else "salida_transformacion/dataset_transformado.csv"

SEED = 42
UMBRAL = 0.5                  # probabilidad desde la cual se predice "accede" (1)

# Random Forest es el más lento. Con 1,68 millones de filas de entrenamiento puede
# tardar bastante, así que se entrena con una muestra ALEATORIA DEL ENTRENAMIENTO.
# (La prueba nunca se muestrea.) Pon None para usar todas las filas.
MAX_MUESTRA_RF = 500_000

# Solo para depurar: leer únicamente las primeras N filas del CSV (None = todo).
FILAS_PRUEBA = None

CARPETA_MODELOS = "modelos_entrenados"

# Columnas que NO son predictores (identificadores, partición, objetivo, control)
NO_PREDICTORES = ["ID_PER", "ID_HOG", "CONJUNTO", "IMP_VOPA", "ACCESO_ES", "ACCESO_ES_BACH", "CANTON"]

# Prefijos de las columnas dummy (0/1) de cada variable categórica del dataset.
PREFIJOS_CATEGORICAS = ("AUR_", "P01_", "P02_", "P11_", "P31_", "P10R_",
                        "POB_IG_OS_", "DFUNC_", "ANALF_DIG_", "NBI_HOGAR_", "MIGRA_5A_")

NOMBRES_CLASES = {0: "No accede a educación superior", 1: "Accede a educación superior"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------
# 1. LEER EL DATASET TRANSFORMADO
# ---------------------------------------------------------------------
if not os.path.exists(RUTA_DATASET):
    sys.exit(f"No encuentro el dataset: {RUTA_DATASET}\n"
             "Pásalo como argumento: python modelos_acceso_es.py \"ruta/dataset_transformado.csv\"")
t0 = time.time()
log(f"Leyendo {RUTA_DATASET}")

# Primero solo el encabezado, para saber qué columnas hay.
cols_csv = list(pd.read_csv(RUTA_DATASET, nrows=0).columns)

# Grupos de columnas según su nombre:
dummies_otras = [c for c in cols_csv if c.startswith(PREFIJOS_CATEGORICAS)]   # sexo, NBI, estado conyugal...
dummies_edad = [c for c in cols_csv if c.startswith("EDAD_")]                 # EDAD_19 ... EDAD_24 (ref. 18)
dummies_prov = [c for c in cols_csv if c.startswith("I01_")]                  # provincia (ref. Guayas)

# ¿QUÉ COLUMNAS USA CADA MODELO?
#  - 'CANTON_TE' es la tasa de acceso del cantón (target encoding calculado SOLO con
#    entrenamiento): resume los 221 cantones en un solo número, sin 221 dummies.
#  - Regresión logística: necesita edad y provincia como dummies (relación no lineal)
#    y NO usa P03 (sería redundante con las dummies de edad).
#  - Random Forest y LightGBM: usan P03 como número (los árboles encuentran solos los
#    cortes de edad) y no necesitan las dummies de edad ni de provincia.
VARIABLES = {
    "Regresión logística (base)": dummies_otras + dummies_prov + dummies_edad + ["CANTON_TE"],
    "Random Forest":              dummies_otras + ["P03", "CANTON_TE"],
    "LightGBM":                   dummies_otras + ["P03", "CANTON_TE"],
}

# Se leen solo las columnas necesarias (ahorra memoria). CANTON y CONJUNTO como texto
# (CANTON tiene ceros a la izquierda, p. ej. '0101'); el resto como float32.
usar = sorted(set(sum(VARIABLES.values(), [])) | {"CONJUNTO", "ACCESO_ES", "IMP_VOPA", "CANTON"})
tipos = {c: "float32" for c in usar if c not in ("CONJUNTO", "CANTON")}
tipos.update({"CONJUNTO": "str", "CANTON": "str"})
df = pd.read_csv(RUTA_DATASET, usecols=usar, dtype=tipos, nrows=FILAS_PRUEBA)
log(f"Filas: {len(df):,} | columnas leídas: {df.shape[1]} | {time.time()-t0:.0f} s")

if df["ACCESO_ES"].isna().any():
    sys.exit("ACCESO_ES tiene vacíos; revisa el dataset.")
df["ACCESO_ES"] = df["ACCESO_ES"].astype(int)

# ---------------------------------------------------------------------
# 2. PARTICIÓN ENTRENAMIENTO / PRUEBA
# ---------------------------------------------------------------------
# NO se usa train_test_split aleatorio: la etapa de transformación ya separó 80 %/20 %
# por HOGARES (columna CONJUNTO). Así, dos jóvenes del mismo hogar nunca quedan uno en
# entrenamiento y otro en prueba (eso inflaría las métricas).
tr = df[df["CONJUNTO"] == "entrenamiento"]
te = df[df["CONJUNTO"] == "prueba"]
if len(tr) == 0 or len(te) == 0:
    sys.exit("La columna CONJUNTO no trae 'entrenamiento' y 'prueba'.")
y_tr, y_te = tr["ACCESO_ES"].to_numpy(), te["ACCESO_ES"].to_numpy()
print(f"\nEntrenamiento: {len(tr):,} ({y_tr.mean()*100:.1f} % accede) | "
      f"Prueba: {len(te):,} ({y_te.mean()*100:.1f} % accede)")

# ---------------------------------------------------------------------
# 3. ENTRENAR Y EVALUAR LOS TRES MODELOS
# ---------------------------------------------------------------------
# class_weight='balanced': pondera más a la clase menos frecuente (accede = 38,5 %)
# para que el modelo no se incline a decir siempre "no accede". Mejora la sensibilidad.
modelos = {
    "Regresión logística (base)": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=50,
                                            class_weight="balanced", n_jobs=-1, random_state=SEED),
    "LightGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                   min_child_samples=50, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1, verbose=-1),
}

print("\n===== ENTRENAMIENTO =====")
filas, prob_te = [], {}
for nombre, mod in modelos.items():
    cols = VARIABLES[nombre]
    t1 = time.time()
    datos_tr = tr
    if nombre == "Random Forest" and MAX_MUESTRA_RF and len(tr) > MAX_MUESTRA_RF:
        datos_tr = tr.sample(MAX_MUESTRA_RF, random_state=SEED)       # muestra SOLO del entrenamiento
        log(f"{nombre}: muestra de {MAX_MUESTRA_RF:,} filas de entrenamiento")
    log(f"{nombre}: entrenando con {len(datos_tr):,} filas y {len(cols)} variables...")
    mod.fit(datos_tr[cols], datos_tr["ACCESO_ES"])

    # Probabilidad de la clase 1 (accede) en la PRUEBA, que el modelo nunca vio.
    p = mod.predict_proba(te[cols])[:, 1]
    pred = (p >= UMBRAL).astype(int)
    prob_te[nombre] = p
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    filas.append({
        "Modelo": nombre,
        "AUC": roc_auc_score(y_te, p),                   # capacidad de ordenar: 0,5 = azar, 1 = perfecto
        "Accuracy": accuracy_score(y_te, pred),
        "Accuracy balanceada": balanced_accuracy_score(y_te, pred),
        "Precisión": precision_score(y_te, pred),        # de los que predigo "accede", cuántos acceden
        "Sensibilidad": recall_score(y_te, pred),        # de los que acceden, cuántos detecto
        "Especificidad": tn / (tn + fp),                 # de los que NO acceden, cuántos detecto
        "F1": f1_score(y_te, pred),
        "Log-loss": log_loss(y_te, p),
        "Tiempo (s)": time.time() - t1,
    })
    log(f"{nombre}: AUC = {filas[-1]['AUC']:.4f} | F1 = {filas[-1]['F1']:.4f} | {filas[-1]['Tiempo (s)']:.0f} s")

res = pd.DataFrame(filas).set_index("Modelo")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
print("\n===== RESULTADOS EN EL CONJUNTO DE PRUEBA =====")
print(res.round(4).to_string())

# ---------------------------------------------------------------------
# 4. ¿CUÁL ES EL MEJOR?
# ---------------------------------------------------------------------
# Criterio principal: AUC (no depende del umbral). Si varios quedan a menos de 0,002
# del mejor (empate técnico), gana el de mayor F1. La regresión logística es la línea
# base: si RF o LightGBM no la superan claramente, la complejidad extra no aporta.
auc_max = res["AUC"].max()
empatados = res[res["AUC"] >= auc_max - 0.002]
mejor = empatados["F1"].idxmax()
if len(empatados) > 1:
    print(f"\n>> MEJOR MODELO: {mejor} (empate técnico en AUC entre {', '.join(empatados.index)}; desempate por F1)")
else:
    print(f"\n>> MEJOR MODELO (AUC): {mejor}")
base = "Regresión logística (base)"
print(f"   Mejora sobre la línea base: AUC {res.loc[mejor,'AUC']-res.loc[base,'AUC']:+.4f} | "
      f"F1 {res.loc[mejor,'F1']-res.loc[base,'F1']:+.4f}")

# Análisis de sensibilidad: ¿cambia el AUC si se quitan los registros imputados por el INEC?
# (IMP_VOPA = 1 imputado, 2 no imputado). Solo informativo, no entra en la elección.
sin_imp = (te["IMP_VOPA"] == 2).to_numpy()
if sin_imp.sum() > 0 and sin_imp.sum() < len(te):
    auc_s = roc_auc_score(y_te[sin_imp], prob_te[mejor][sin_imp])
    print(f"   Sensibilidad: AUC del mejor solo con registros NO imputados = {auc_s:.4f} "
          f"(n = {sin_imp.sum():,})")

# ---------------------------------------------------------------------
# 5. IMPORTANCIA DE VARIABLES
# ---------------------------------------------------------------------
def importancia(nombre):
    """Importancia relativa de cada variable (suma 1). Cada familia de modelo la mide distinto."""
    mod, cols = modelos[nombre], VARIABLES[nombre]
    if nombre == "LightGBM":
        imp = pd.Series(mod.booster_.feature_importance(importance_type="gain"), index=cols, dtype=float)
    elif hasattr(mod, "feature_importances_"):
        imp = pd.Series(mod.feature_importances_, index=cols, dtype=float)
    else:   # logística: tamaño del coeficiente (las columnas son 0/1, son comparables)
        imp = pd.Series(np.abs(mod.coef_[0]), index=cols, dtype=float)
    return (imp / imp.sum()).sort_values(ascending=False)

imp_mejor = importancia(mejor)
print(f"\nImportancia de variables ({mejor}) - las 15 principales:")
print(imp_mejor.head(15).round(3).to_string())

# ---------------------------------------------------------------------
# 6. GUARDAR MODELOS Y RESULTADOS
# ---------------------------------------------------------------------
# usar_modelo.py necesita convertir a una persona nueva EXACTAMENTE igual que en el
# entrenamiento. La única pieza que depende de los datos es CANTON_TE (tasa de acceso
# por cantón). En las filas de PRUEBA CANTON_TE es constante por cantón (se ajustó con
# todo el entrenamiento), así que de ahí se saca la tabla cantón -> valor.
te_canton = te.groupby("CANTON")["CANTON_TE"].mean().to_dict()
te_promedio = float(tr["CANTON_TE"].mean())      # para un cantón que no estuvo en los datos

os.makedirs(CARPETA_MODELOS, exist_ok=True)
archivos = {"Regresión logística (base)": "regresion_logistica.joblib",
            "Random Forest": "random_forest.joblib",
            "LightGBM": "lightgbm.joblib"}
print(f"\nGuardando modelos en '{CARPETA_MODELOS}':")
for nombre, mod in modelos.items():
    paquete = {"modelo": mod,
               "variables": VARIABLES[nombre],      # columnas, en este orden
               "nombre": nombre,
               "objetivo": "ACCESO_ES",
               "clases": NOMBRES_CLASES,
               "umbral": UMBRAL,
               "te_canton": te_canton,              # cantón ('0101') -> CANTON_TE
               "te_promedio": te_promedio,
               "metricas": res.loc[nombre].to_dict()}
    ruta = os.path.join(CARPETA_MODELOS, archivos[nombre])
    joblib.dump(paquete, ruta, compress=3)
    print(f"  {ruta}  ({os.path.getsize(ruta)/1e6:.1f} MB)")
    if nombre == mejor:
        joblib.dump(paquete, os.path.join(CARPETA_MODELOS, "mejor_modelo.joblib"), compress=3)
modelos["LightGBM"].booster_.save_model(os.path.join(CARPETA_MODELOS, "lightgbm_nativo.txt"))
print(f"  {os.path.join(CARPETA_MODELOS, 'mejor_modelo.joblib')}  <- copia del mejor ({mejor})")
print("  Para usarlos: python usar_modelo.py")

res_out = res.copy()
res_out["Mejor"] = ["Sí" if m == mejor else "" for m in res_out.index]
res_out.to_csv("resultados_modelos.csv", encoding="utf-8-sig")
print("Resultados guardados en: resultados_modelos.csv")

# ---------------------------------------------------------------------
# 7. GRÁFICOS
# ---------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(15, 11))

# (a) métricas por modelo
res[["AUC", "Accuracy balanceada", "Sensibilidad", "F1"]].plot.bar(ax=ax[0, 0], rot=12)
ax[0, 0].set_ylim(0, 1); ax[0, 0].set_title("Comparación de modelos (prueba; más alto = mejor)")

# (b) curva ROC: cuanto más pegada a la esquina superior izquierda, mejor
for nombre, p in prob_te.items():
    fpr, tpr, _ = roc_curve(y_te, p)
    ax[0, 1].plot(fpr, tpr, label=f"{nombre} (AUC {res.loc[nombre,'AUC']:.3f})")
ax[0, 1].plot([0, 1], [0, 1], "k--", lw=0.8, label="Azar")
ax[0, 1].set_xlabel("1 - Especificidad (falsos positivos)"); ax[0, 1].set_ylabel("Sensibilidad")
ax[0, 1].set_title("Curva ROC"); ax[0, 1].legend(loc="lower right")

# (c) matriz de confusión del mejor, normalizada por fila
pred_mejor = (prob_te[mejor] >= UMBRAL).astype(int)
cm = confusion_matrix(y_te, pred_mejor, labels=[0, 1], normalize="true")
ax[1, 0].imshow(cm, cmap="Blues", vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        ax[1, 0].text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                      color="white" if cm[i, j] > 0.5 else "black", fontsize=13)
ax[1, 0].set_xticks([0, 1]); ax[1, 0].set_yticks([0, 1])
ax[1, 0].set_xticklabels(["No accede", "Accede"]); ax[1, 0].set_yticklabels(["No accede", "Accede"])
ax[1, 0].set_xlabel("Predicho"); ax[1, 0].set_ylabel("Real")
ax[1, 0].set_title(f"Matriz de confusión (normalizada) - {mejor}")

# (d) importancia de variables del mejor
imp_mejor.head(15)[::-1].plot.barh(ax=ax[1, 1], color="#4c72b0")
ax[1, 1].set_title(f"Variables más importantes - {mejor}")

plt.tight_layout()
plt.savefig("grafico_comparacion_modelos.png", dpi=120)
print("Gráfico guardado en: grafico_comparacion_modelos.png")
print(f"\nTiempo total: {(time.time()-t0)/60:.1f} min")
plt.show()
