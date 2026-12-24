# -*- coding: utf-8 -*-
"""
06_app_formulario.py
====================
Prototipo demostrativo (no es un sistema en producción) que muestra cómo los modelos
estiman la probabilidad de acceso a la educación superior para un perfil de 18 a 24 años,
con los modelos del entrenamiento conjunto
(modelos/datos_transformados/, generados por 03_modelos_datos_transformados.py).
En la barra lateral se puede elegir el modelo; por defecto se usa el mejor
según resultados_modelos.json (criterio: AUC en el conjunto de prueba).
Con LightGBM se muestra la probabilidad calibrada (modelos/calibracion/, generada por
07_analisis_complementarios.py), que puede leerse como la proporción esperada de acceso
entre personas con el mismo perfil.

Ejecución (desde la raíz del repositorio):
    python -m pip install -r requirements.txt
    python -m streamlit run codigo/06_app_formulario.py

Se abre en el navegador en http://localhost:8501
"""

import json
import os
import sys

import pandas as pd
import streamlit as st

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, AQUI)

import preguntas_censo as pc      # noqa: E402
import usar_modelo as um          # noqa: E402  (misma transformación que en el entrenamiento)

CARPETA_MODELOS = os.path.join(RAIZ, "modelos", "datos_transformados")
CALIBRADOR = os.path.join(RAIZ, "modelos", "calibracion", "calibrador_lightgbm.joblib")
ARCHIVOS = {"LightGBM": "lightgbm.joblib", "Random Forest": "random_forest.joblib",
            "Regresión logística": "regresion_logistica.joblib"}

st.set_page_config(page_title="Acceso a educación superior", page_icon="🎓", layout="centered")


def mejor_modelo():
    """Nombre del mejor modelo según resultados_modelos.json (lo escribe 03_modelos_datos_transformados.py)."""
    try:
        with open(os.path.join(CARPETA_MODELOS, "resultados_modelos.json"), encoding="utf-8") as fh:
            return json.load(fh)["mejor_modelo"]
    except (OSError, KeyError, ValueError):
        return "LightGBM"


@st.cache_resource
def cargar_modelo(nombre):
    """Carga una sola vez cada modelo (queda en memoria al cambiar de opción)."""
    import joblib
    return joblib.load(os.path.join(CARPETA_MODELOS, ARCHIVOS[nombre]))


@st.cache_resource
def cargar_calibrador():
    """Calibrador isotónico de LightGBM; None si no existe o para otros modelos."""
    import joblib
    return joblib.load(CALIBRADOR)["calibrador"] if os.path.exists(CALIBRADOR) else None


@st.cache_resource
def cargar_cantones():
    return pc.cargar_cantones()


def predecir(persona, paquete):
    p = dict(persona)
    p.setdefault("P09P", p["CANTON"][:2])          # solo se usan si vivía en otro lugar del país
    p.setdefault("P09C", p["CANTON"])
    X = um.transformar(pd.DataFrame([p]), paquete["variables"], paquete["te_canton"], paquete["te_promedio"])
    prob = float(paquete["modelo"].predict_proba(X)[0, 1])
    return prob, prob >= paquete["umbral"]


def selector(label, opciones, key, indice=0, ayuda=None):
    claves = list(opciones)
    return st.selectbox(label, claves, index=indice, format_func=lambda k: opciones[k], key=key, help=ayuda)


def selector_canton(label, cantones, key, defecto="1701"):
    provincias = sorted({c["provincia"] for c in cantones})
    prov_def = next(c["provincia"] for c in cantones if c["codigo_canton"] == defecto)
    col1, col2 = st.columns(2)
    prov = col1.selectbox(f"{label}: provincia", provincias, index=provincias.index(prov_def), key=key + "_p")
    opciones = [c for c in cantones if c["provincia"] == prov]
    nombres = [c["canton"] for c in opciones]
    idx = next((i for i, c in enumerate(opciones) if c["codigo_canton"] == defecto), 0)
    # La clave incluye la provincia para que la lista de cantones se reinicie al cambiarla
    nom = col2.selectbox(f"{label}: cantón", nombres, index=idx, key=f"{key}_c_{prov}")
    return opciones[nombres.index(nom)]["codigo_canton"]


def main():
    cantones = cargar_cantones()
    mejor = mejor_modelo()
    nombres = [mejor] + [m for m in ARCHIVOS if m != mejor]

    with st.sidebar:
        st.subheader("Modelo")
        eleccion = st.selectbox("Modelo de predicción", nombres, index=0,
                                format_func=lambda m: f"{m} (mejor modelo)" if m == mejor else m,
                                help="Por defecto se usa el modelo con mayor AUC en el conjunto de prueba.")
    paquete = cargar_modelo(eleccion)
    met = paquete["metricas"]

    st.title("Estimación del acceso a la educación superior")
    st.caption(f"Prototipo demostrativo del trabajo de titulación. Modelo {paquete['nombre']} entrenado con los "
               "microdatos del Censo de Población y Vivienda 2022 (personas de 18 a 24 años). "
               "Responda las preguntas tal como las formula el censo.")
    st.warning("Uso exclusivamente ilustrativo: muestra la probabilidad de acceso de un perfil censal. "
               "No debe usarse para decidir sobre personas concretas (admisión, cupos o becas).")

    with st.sidebar:
        st.subheader("Sobre el modelo")
        st.write(f"AUC en el conjunto de prueba: **{met['AUC']:.3f}**")
        st.write(f"Sensibilidad: **{met['Sensibilidad']:.1%}** · Especificidad: **{met['Especificidad']:.1%}**")
        st.write(f"Umbral de decisión: **{paquete['umbral']}**")
        st.info("La estimación describe a personas con características similares en el censo; "
                "no es un pronóstico sobre una persona en particular.")

    st.header("1. Ubicación de la vivienda")
    canton = selector_canton("Residencia actual", cantones, "res")
    aur = st.radio("Área", list(pc.AREA), format_func=pc.AREA.get, horizontal=True)

    st.header("2. Datos de la persona")
    c1, c2 = st.columns(2)
    edad = c1.number_input("Edad (años cumplidos)", min_value=18, max_value=24, value=19, step=1)
    p02 = c2.radio("Sexo al nacer", list(pc.SEXO), format_func=pc.SEXO.get, horizontal=True, index=1)
    p36 = selector("De acuerdo a su género, ¿cómo se identifica?", pc.IDENTIDAD, "p36", indice=1)
    p37 = selector("¿Siente atracción afectiva, física o sexual por…?", pc.ATRACCION, "p37", indice=0)
    p01 = selector("Parentesco con la/el representante del hogar", pc.PARENTESCO, "p01", indice=2)
    p11 = selector("Según su cultura y costumbres, ¿cómo se identifica?", pc.ETNIA, "p11", indice=5)
    p31 = selector("Estado conyugal", pc.ESTADO_CONYUGAL, "p31", indice=5)
    idiomas = st.multiselect("¿En qué idiomas o lenguas habla o se comunica?", list(pc.IDIOMAS),
                             default=[2], format_func=pc.IDIOMAS.get)

    st.header("3. Dificultades permanentes")
    st.caption("¿Tiene dificultad permanente para…?")
    dif = {}
    cols = st.columns(2)
    for i, (k, txt) in enumerate(pc.DIFICULTADES.items()):
        with cols[i % 2]:
            dif[k] = selector(txt, pc.DIFICULTAD, k)

    st.header("4. Lugar de residencia hace 5 años")
    p09 = st.radio("Hace 5 años (noviembre de 2017), ¿dónde vivía habitualmente?",
                   list(pc.RESIDENCIA_5A), format_func=pc.RESIDENCIA_5A.get)
    p09c = selector_canton("Si vivía en otro lugar del país", cantones, "ant", defecto="0901")
    st.caption("La provincia y el cantón de hace 5 años solo se usan si respondió «En otro lugar del país».")

    st.header("5. Uso de tecnologías (últimos 3 meses)")
    tic = {}
    cols = st.columns(4)
    for i, (k, txt) in enumerate(pc.TIC.items()):
        tic[k] = cols[i].radio(txt, list(pc.SI_NO), format_func=pc.SI_NO.get, key=k)

    st.header("6. Hogar y vivienda (para la pobreza por NBI)")
    st.caption("No se aplica si la persona es miembro de un hogar colectivo o no tiene vivienda.")
    c1, c2, c3 = st.columns(3)
    personas = c1.number_input("Personas en el hogar", 1, 30, 4)
    ocupados = c2.number_input("Personas que trabajan", 0, 30, 1)
    dormitorios = c3.number_input("Cuartos exclusivos para dormir", 0, 20, 2)
    escolaridad = st.number_input("Años de escolaridad aprobados por la/el representante del hogar", 0, 25, 12)
    ninos = st.radio("¿Hay en el hogar niñas o niños de 6 a 12 años que no asisten a clases?",
                     [False, True], format_func=lambda v: "Sí" if v else "No", horizontal=True)
    piso = selector("Material predominante del piso", pc.PISO, "piso", indice=1)
    paredes = selector("Material predominante de las paredes exteriores", pc.PAREDES, "paredes", indice=1)
    agua_recibe = selector("El agua que recibe la vivienda es…", pc.AGUA_RECIBE, "agua1")
    agua_fuente = selector("El agua proviene o es suministrada por…", pc.AGUA_FUENTE, "agua2")
    higienico = selector("El servicio higiénico de la vivienda es…", pc.HIGIENICO, "hig")

    enviado = st.button("Estimar probabilidad de acceso", type="primary")

    if not enviado:
        return
    if not idiomas:
        st.error("Marque al menos una opción en idiomas.")
        return
    respuestas = {"CANTON": canton, "AUR": aur, "P01": p01, "P02": p02, "P03": int(edad), "P36": p36, "P37": p37,
                  "P09": p09, "P09C": p09c, "P11": p11, "P31": p31, "idiomas": set(idiomas),
                  "dificultades": dif, "tic": tic,
                  "hogar": {"escolaridad_representante": escolaridad, "personas": personas, "ocupados": ocupados,
                            "ninos_no_asisten": ninos, "piso": piso, "paredes": paredes,
                            "agua_recibe": agua_recibe, "agua_fuente": agua_fuente, "higienico": higienico,
                            "dormitorios": dormitorios}}
    persona, carencias = pc.construir_persona(respuestas)
    try:
        prob, accede = predecir(persona, paquete)
    except ValueError as e:
        st.error(str(e))
        return

    st.header("Resultado")
    st.caption(f"Estimación con el modelo **{eleccion}**.")
    calibrador = cargar_calibrador() if eleccion == "LightGBM" else None
    c1, c2 = st.columns(2)
    if calibrador is not None:
        prob_cal = float(calibrador.predict([prob])[0])
        c1.metric("Probabilidad calibrada de acceso", f"{prob_cal:.1%}",
                  help="Proporción esperada de acceso entre personas con el mismo perfil en el censo "
                       "(tasa nacional: 38,7 %).")
        prob = prob_cal
    else:
        c1.metric("Puntaje de propensión (sin calibrar)", f"{prob:.1%}",
                  help="Este modelo se entrenó con ponderación balanceada de clases: el valor sirve para "
                       "comparar perfiles, no como tasa esperada. Use LightGBM para la probabilidad calibrada.")
    c2.metric("Clasificación (umbral {:.2f})".format(paquete["umbral"]),
              "Accede" if accede else "No accede")
    st.progress(min(max(prob, 0.0), 1.0))
    if accede:
        st.success("Las personas con características similares en el censo suelen haber accedido a la educación superior.")
    else:
        st.warning("Las personas con características similares en el censo suelen no haber accedido a la educación superior.")

    with st.expander("Cómo se construyeron las variables del modelo"):
        nombres = {"P10R": pc.IDIOMAS, "POB_IG_OS": {1: "LGBT+", 2: "No LGBT+", 9: "No sabe/no responde"},
                   "DFUNC": {1: "Con dificultad funcional", 2: "Sin dificultad funcional", 9: "Se ignora"},
                   "ANALF_DIG": {1: "No usa ninguna TIC", 2: "Usa al menos una TIC"},
                   "NBI_HOGAR": {1: "Pobre", 2: "No pobre", 9: "Sin dato (hogar colectivo)"}}
        st.write(f"- Pobreza por NBI: **{nombres['NBI_HOGAR'][persona['NBI_HOGAR']]}**")
        for k, v in carencias.items():
            st.write(f"    - {k}: {'carencia' if v else 'sin carencia'}")
        st.write(f"- Dificultad funcional: **{nombres['DFUNC'][persona['DFUNC']]}**")
        st.write(f"- Analfabetismo digital: **{nombres['ANALF_DIG'][persona['ANALF_DIG']]}**")
        st.write(f"- Identidad de género y orientación sexual: **{nombres['POB_IG_OS'][persona['POB_IG_OS']]}**")
        st.write(f"- Idiomas (P10R): código **{persona['P10R']}**")
    with st.expander("Datos enviados al modelo (formato JSON)"):
        st.json(persona)


if __name__ == "__main__":
    main()
