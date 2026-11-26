# =====================================================================
#  MODELOS PARA PREDECIR EL ACCESO A EDUCACIÓN SUPERIOR (ACCESO_ES)
#  *** VERSIÓN SIN TRANSFORMAR ***
#  Censo 2022 - personas de 18 a 24 años - Grupo 6 UIDE
#
#  Igual que modelos_acceso_es.py, pero parte del DATASET LIMPIO
#  (salida_fase1/02_dataset_limpio.csv) y NO aplica la etapa de transformación:
#    - sin dummies (one-hot): cada variable entra con su código del censo tal cual
#      (p. ej. P02 = 1 / 2, P11 = 1..8, CANTON = 1701)
#    - sin target encoding del cantón (CANTON entra como número)
#    - la partición entrenamiento / prueba se hace aquí, 80 % / 20 % POR HOGARES
#
#  Sirve para comparar: ¿cuánto aporta la transformación frente a usar los datos
#  crudos? Ojo: la regresión logística trata los códigos como si fueran cantidades
#  (P11 = 8 "vale más" que P11 = 1), así que se espera que salga peor; los árboles
#  (Random Forest, LightGBM) sí pueden separar códigos con cortes.
#
#  Uso:
#    python modelos_acceso_es_sin_transformar.py
#    python modelos_acceso_es_sin_transformar.py "C:/ruta/02_dataset_limpio.csv"
#
#  Genera:
#    modelos_entrenados_sin_transformar/*.joblib     modelos para usar_modelo_sin_transformar.py
#    resultados_modelos_sin_transformar.csv          métricas en la prueba
#    grafico_comparacion_modelos_sin_transformar.png comparación, ROC, confusión, importancias
# =====================================================================
import os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, log_loss,
                             confusion_matrix, roc_curve)
import lightgbm as lgb

# ---------------------------------------------------------------------
# 0. CONFIGURACIÓN
# ---------------------------------------------------------------------
RUTA_DATASET = sys.argv[1] if len(sys.argv) > 1 else "salida_fase1/02_dataset_limpio.csv"
SEED = 42
UMBRAL = 0.5
PROP_PRUEBA = 0.20
MAX_MUESTRA_RF = 500_000      # Random Forest se entrena con una muestra del entrenamiento
FILAS_PRUEBA = None           # solo para depurar: leer las primeras N filas
CARPETA_MODELOS = "modelos_entrenados_sin_transformar"

# Las 15 variables, tal como vienen en el dataset limpio (códigos del censo).
# Mismos conceptos que el modelo transformado: provincia, cantón, área, parentesco,
# sexo, edad, etnia, estado conyugal, idiomas, identidad de género, dificultad
# funcional, analfabetismo digital, pobreza NBI y migración de los últimos 5 años.
VARIABLES = ["I01", "CANTON", "AUR", "P01", "P02", "P03", "P11", "P31", "P10R",
             "POB_IG_OS", "DFUNC", "ANALF_DIG", "NBI_HOGAR", "MIGRA_PROV_5A", "MIGRA_CANTON_5A"]

NOMBRES_CLASES = {0: "No accede a educación superior", 1: "Accede a educación superior"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------
# 1. LEER EL DATASET LIMPIO
# ---------------------------------------------------------------------
if not os.path.exists(RUTA_DATASET):
    sys.exit(f"No encuentro el dataset: {RUTA_DATASET}")
t0 = time.time()
log(f"Leyendo {RUTA_DATASET}")
df = pd.read_csv(RUTA_DATASET, usecols=VARIABLES + ["ID_HOG", "ACCESO_ES", "IMP_VOPA"],
                 dtype={"ID_HOG": str}, nrows=FILAS_PRUEBA)
# Todos los códigos se leen como números ('0101' -> 101): así entran "sin transformar".
df[VARIABLES] = df[VARIABLES].astype("float32")
log(f"Filas: {len(df):,} | {time.time()-t0:.0f} s")
if df[VARIABLES + ["ACCESO_ES"]].isna().any().any():
    sys.exit("Hay vacíos en las variables o en ACCESO_ES; revisa el dataset.")
df["ACCESO_ES"] = df["ACCESO_ES"].astype(int)

# ---------------------------------------------------------------------
# 2. PARTICIÓN 80 / 20 POR HOGARES
# ---------------------------------------------------------------------
# Dos jóvenes del mismo hogar nunca quedan uno en entrenamiento y otro en prueba.
gss = GroupShuffleSplit(n_splits=1, test_size=PROP_PRUEBA, random_state=SEED)
i_tr, i_te = next(gss.split(df, groups=df["ID_HOG"]))
tr, te = df.iloc[i_tr], df.iloc[i_te]
y_tr, y_te = tr["ACCESO_ES"].to_numpy(), te["ACCESO_ES"].to_numpy()
print(f"\nEntrenamiento: {len(tr):,} ({y_tr.mean()*100:.1f} % accede) | "
      f"Prueba: {len(te):,} ({y_te.mean()*100:.1f} % accede) | "
      f"hogares en ambos: {len(set(tr['ID_HOG']) & set(te['ID_HOG']))}")

# ---------------------------------------------------------------------
# 3. ENTRENAR Y EVALUAR (mismos hiperparámetros que la versión transformada)
# ---------------------------------------------------------------------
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
    t1 = time.time()
    datos_tr = tr
    if nombre == "Random Forest" and MAX_MUESTRA_RF and len(tr) > MAX_MUESTRA_RF:
        datos_tr = tr.sample(MAX_MUESTRA_RF, random_state=SEED)
        log(f"{nombre}: muestra de {MAX_MUESTRA_RF:,} filas de entrenamiento")
    log(f"{nombre}: entrenando con {len(datos_tr):,} filas y {len(VARIABLES)} variables...")
    mod.fit(datos_tr[VARIABLES], datos_tr["ACCESO_ES"])

    p = mod.predict_proba(te[VARIABLES])[:, 1]
    pred = (p >= UMBRAL).astype(int)
    prob_te[nombre] = p
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    filas.append({
        "Modelo": nombre,
        "AUC": roc_auc_score(y_te, p),
        "Accuracy": accuracy_score(y_te, pred),
        "Accuracy balanceada": balanced_accuracy_score(y_te, pred),
        "Precisión": precision_score(y_te, pred),
        "Sensibilidad": recall_score(y_te, pred),
        "Especificidad": tn / (tn + fp),
        "F1": f1_score(y_te, pred),
        "Log-loss": log_loss(y_te, p),
        "Tiempo (s)": time.time() - t1,
    })
    log(f"{nombre}: AUC = {filas[-1]['AUC']:.4f} | F1 = {filas[-1]['F1']:.4f} | {filas[-1]['Tiempo (s)']:.0f} s")

res = pd.DataFrame(filas).set_index("Modelo")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
print("\n===== RESULTADOS EN EL CONJUNTO DE PRUEBA (SIN TRANSFORMAR) =====")
print(res.round(4).to_string())

# ---------------------------------------------------------------------
# 4. MEJOR MODELO (mismo criterio: AUC; empate técnico < 0,002 -> F1)
# ---------------------------------------------------------------------
auc_max = res["AUC"].max()
empatados = res[res["AUC"] >= auc_max - 0.002]
mejor = empatados["F1"].idxmax()
print(f"\n>> MEJOR MODELO (sin transformar): {mejor}")
base = "Regresión logística (base)"
print(f"   Mejora sobre la línea base: AUC {res.loc[mejor,'AUC']-res.loc[base,'AUC']:+.4f} | "
      f"F1 {res.loc[mejor,'F1']-res.loc[base,'F1']:+.4f}")
sin_imp = (te["IMP_VOPA"] == 2).to_numpy()
if 0 < sin_imp.sum() < len(te):
    print(f"   Sensibilidad: AUC solo con registros NO imputados = "
          f"{roc_auc_score(y_te[sin_imp], prob_te[mejor][sin_imp]):.4f} (n = {sin_imp.sum():,})")

# Comparación con la versión transformada, si existe su archivo de resultados
if os.path.exists("resultados_modelos.csv"):
    trans = pd.read_csv("resultados_modelos.csv", index_col=0, encoding="utf-8-sig")
    comp = pd.DataFrame({"AUC transformado": trans["AUC"], "AUC sin transformar": res["AUC"]})
    comp["Diferencia"] = comp["AUC transformado"] - comp["AUC sin transformar"]
    print("\nComparación con el dataset transformado (AUC en cada prueba):")
    print(comp.round(4).to_string())

# ---------------------------------------------------------------------
# 5. IMPORTANCIA DE VARIABLES
# ---------------------------------------------------------------------
def importancia(nombre):
    mod = modelos[nombre]
    if nombre == "LightGBM":
        imp = pd.Series(mod.booster_.feature_importance(importance_type="gain"), index=VARIABLES, dtype=float)
    elif hasattr(mod, "feature_importances_"):
        imp = pd.Series(mod.feature_importances_, index=VARIABLES, dtype=float)
    else:   # logística: |coeficiente| x desviación estándar (las variables tienen escalas distintas)
        imp = pd.Series(np.abs(mod.coef_[0]) * tr[VARIABLES].std().to_numpy(), index=VARIABLES, dtype=float)
    return (imp / imp.sum()).sort_values(ascending=False)

imp_mejor = importancia(mejor)
print(f"\nImportancia de variables ({mejor}):")
print(imp_mejor.round(3).to_string())

# ---------------------------------------------------------------------
# 6. GUARDAR MODELOS Y RESULTADOS
# ---------------------------------------------------------------------
# Códigos vistos en el entrenamiento: usar_modelo_sin_transformar.py los usa para
# rechazar valores que no son códigos del censo (p. ej. "mujer").
valores_validos = {c: sorted(int(v) for v in tr[c].unique()) for c in VARIABLES if c != "P03"}

os.makedirs(CARPETA_MODELOS, exist_ok=True)
archivos = {"Regresión logística (base)": "regresion_logistica.joblib",
            "Random Forest": "random_forest.joblib",
            "LightGBM": "lightgbm.joblib"}
print(f"\nGuardando modelos en '{CARPETA_MODELOS}':")
for nombre, mod in modelos.items():
    paquete = {"modelo": mod,
               "variables": VARIABLES,
               "nombre": nombre + " (sin transformar)",
               "objetivo": "ACCESO_ES",
               "clases": NOMBRES_CLASES,
               "umbral": UMBRAL,
               "valores_validos": valores_validos,
               "metricas": res.loc[nombre].to_dict()}
    ruta = os.path.join(CARPETA_MODELOS, archivos[nombre])
    joblib.dump(paquete, ruta, compress=3)
    print(f"  {ruta}  ({os.path.getsize(ruta)/1e6:.1f} MB)")
    if nombre == mejor:
        joblib.dump(paquete, os.path.join(CARPETA_MODELOS, "mejor_modelo.joblib"), compress=3)
modelos["LightGBM"].booster_.save_model(os.path.join(CARPETA_MODELOS, "lightgbm_nativo.txt"))
print(f"  {os.path.join(CARPETA_MODELOS, 'mejor_modelo.joblib')}  <- copia del mejor ({mejor})")
print("  Para usarlos: python usar_modelo_sin_transformar.py")

res_out = res.copy()
res_out["Mejor"] = ["Sí" if m == mejor else "" for m in res_out.index]
res_out.to_csv("resultados_modelos_sin_transformar.csv", encoding="utf-8-sig")
print("Resultados guardados en: resultados_modelos_sin_transformar.csv")

# ---------------------------------------------------------------------
# 7. GRÁFICOS
# ---------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(15, 11))
res[["AUC", "Accuracy balanceada", "Sensibilidad", "F1"]].plot.bar(ax=ax[0, 0], rot=12)
ax[0, 0].set_ylim(0, 1); ax[0, 0].set_title("Comparación de modelos - SIN TRANSFORMAR (prueba)")

for nombre, p in prob_te.items():
    fpr, tpr, _ = roc_curve(y_te, p)
    ax[0, 1].plot(fpr, tpr, label=f"{nombre} (AUC {res.loc[nombre,'AUC']:.3f})")
ax[0, 1].plot([0, 1], [0, 1], "k--", lw=0.8, label="Azar")
ax[0, 1].set_xlabel("1 - Especificidad (falsos positivos)"); ax[0, 1].set_ylabel("Sensibilidad")
ax[0, 1].set_title("Curva ROC"); ax[0, 1].legend(loc="lower right")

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

imp_mejor[::-1].plot.barh(ax=ax[1, 1], color="#4c72b0")
ax[1, 1].set_title(f"Importancia de variables - {mejor}")

plt.tight_layout()
plt.savefig("grafico_comparacion_modelos_sin_transformar.png", dpi=120)
print("Gráfico guardado en: grafico_comparacion_modelos_sin_transformar.png")
print(f"\nTiempo total: {(time.time()-t0)/60:.1f} min")
plt.show()
