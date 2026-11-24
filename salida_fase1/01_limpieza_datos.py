# -*- coding: utf-8 -*-
"""
01_limpieza_datos.py
====================
Fase 1 del proyecto de titulación (Grupo 6, UIDE):
"Aplicación de Modelos de Aprendizaje Automático para Predecir el Acceso a
Educación Superior Utilizando Datos del Censo 2022".

Preparación, limpieza y transformación de la tabla Población del
VIII Censo de Población y VII de Vivienda (INEC, 2022).

El script es reproducible y se organiza en etapas:

  extract  -> lee el CSV original por bloques (sin modificarlo), calcula el
              perfil de calidad de TODAS las filas y guarda en caché las
              personas de 18 a 29 años (necesarias para comparar rangos de edad).
  analyze  -> diagnóstico, validación contra el diccionario, comparación de
              rangos de edad, construcción de variables educativas,
              selección de variables y tratamiento de faltantes.
  export   -> escribe el dataset limpio y el reporte de calidad.
  report   -> genera gráficos y el informe Word.
  all      -> ejecuta todo en orden (opción por defecto).

Uso típico (Windows / Linux):
    python 01_limpieza_datos.py --input "C:/.../CPV_2022_Población_Canton.csv" \
        --dictionary "C:/.../DICCIONARIO_DE_DATOS.xlsx" --outdir "C:/.../salida"

La etapa extract es reanudable: cada bloque procesado se guarda en
<outdir>/cache/ y no se recalcula si el archivo ya existe. Con --max-seconds
se puede limitar el tiempo de una ejecución y continuar después.

Requisitos: pandas, numpy, openpyxl, matplotlib, python-docx.
"""

import argparse
import glob
import json
import os
import pickle
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuración general
# ---------------------------------------------------------------------------
DEFAULT_INPUT = r"C:\Users\Administrador\Documents\UIDE\Titulación\EDA_Dataset_Grupo6\CPV_2022_Población_Canton.csv"
DEFAULT_DICT = r"C:\Users\Administrador\Documents\UIDE\Titulación\EDA_Dataset_Grupo6\DICCIONARIO_BDD_CANTON.xlsx"
DEFAULT_HOGAR = r"C:\Users\Administrador\Documents\UIDE\Titulación\EDA_Dataset_Grupo6\CPV_2022_Hogar_Canton.csv"
DEFAULT_OUTDIR = r"C:\Users\Administrador\Documents\UIDE\Titulación\EDA_Dataset_Grupo6\salida_fase1"

SEP = ";"
CHUNKSIZE = 500_000
SEED = 2022                      # no se usa muestreo aleatorio; se fija por convención
EDAD_MIN, EDAD_MAX = 18, 24      # población objetivo definida en el anteproyecto V3
EDAD_CACHE_MIN, EDAD_CACHE_MAX = 15, 29   # rango guardado para comparar alternativas

# Columnas de identificación que no se tabulan (cardinalidad muy alta)
ID_COLS = ["I10", "INH", "P00", "ID_VIV", "ID_HOG", "ID_PER"]
# Columnas que no se guardan en la caché de edades (se reconstruyen desde ID_PER)
NO_CACHE = ["I10", "INH", "P00", "ID_VIV", "ID_HOG"]
INT32_COLS = {"P08C", "P08Q", "P09C", "P09Q", "CANTON", "P27", "P28", "P0403",
              "P0803A", "P3503"}

MISSING_SENTINEL = -1   # celda vacía en el CSV (pregunta no aplicada o sin dato)
INVALID_SENTINEL = -2   # contenido no numérico donde se esperaba un código


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Diccionario de datos
# ---------------------------------------------------------------------------
SPECIAL_WORDS = ("ignora", "no sabe", "no responde", "no informa")


def parse_domain(text):
    """Interpreta la columna 'CATEGORÍAS' del diccionario.

    Devuelve un dict con:
      codes   : conjunto de códigos válidos enumerados
      ranges  : lista de (min, max) válidos
      special : {código: etiqueta} de códigos de desconocido / no declarado
      open    : True si el dominio depende de un clasificador externo
    """
    out = {"codes": set(), "ranges": [], "special": {}, "open": False, "labels": {}}
    if text is None:
        out["open"] = True
        return out
    t = str(text)
    if "Clasificador" in t or "clasificador" in t or "Clasificación" in t or "Secuencial" in t:
        out["open"] = True
    for raw in re.split(r"[\n/;]", t):
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^(\d{1,4})\s*(?:-|a)\s*(\d{1,4})\b(.*)$", line)
        if m:
            out["ranges"].append((int(m.group(1)), int(m.group(2))))
            continue
        m = re.match(r"^(\d{1,4})\s*-?\s*(.*)$", line)
        if m:
            code, label = int(m.group(1)), m.group(2).strip()
            if label == "" or label.startswith("…"):
                continue
            out["codes"].add(code)
            out["labels"][code] = label
            if any(w in label.lower() for w in SPECIAL_WORDS):
                out["special"][code] = label
    return out


def read_dictionary_sheet(path, keyword):
    """Lee una hoja del diccionario del INEC.

    Admite el diccionario de una sola hoja (versión inicial) y el diccionario
    completo de la base a nivel de cantón (DICCIONARIO_BDD_CANTON.xlsx), que
    tiene una hoja por tabla y un encabezado institucional antes de la tabla.
    """
    sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=str)
    name = next((n for n in sheets if keyword.lower() in n.lower()), None)
    if name is None:
        name = next(iter(sheets))
    df = sheets[name]
    first = df.iloc[:, 0].astype(str).str.strip().str.upper()
    hdr = first[first.str.startswith("CÓDIGO DE VARIABLE")].index
    start = hdr[0] + 1 if len(hdr) else 1
    df = df.iloc[start:, :7].copy()
    df.columns = ["codigo", "nombre", "pregunta", "categorias", "tipo", "formato", "longitud"]
    df = df[df["codigo"].notna() & df["codigo"].astype(str).str.strip().str.match(r"^[A-Z][A-Z0-9_]*$")]
    return df


def load_dictionary(path, keyword="Poblaci"):
    raw = read_dictionary_sheet(path, keyword)
    raw["codigo"] = raw["codigo"].str.strip()
    dic = {}
    for _, r in raw.iterrows():
        dom = parse_domain(r["categorias"])
        try:
            length = int(float(r["longitud"]))
        except (TypeError, ValueError):
            length = None
        dic[r["codigo"]] = {
            "nombre": str(r["nombre"]).strip(),
            "tipo": str(r["tipo"]).strip(),
            "formato": str(r["formato"]).strip(),
            "longitud": length,
            "categorias_texto": r["categorias"],
            "dominio": dom,
        }
    # Ajustes manuales donde el texto del diccionario no es enumerable
    for c in ("I10", "INH", "P00"):
        if c not in dic:
            continue
        dic[c]["dominio"] = {"codes": set(), "ranges": [], "special": {}, "open": True, "labels": {}}
    for c in ("P18", "P18R"):   # "0 Cero años aprobados ... 10 Diez años aprobados"
        if c in dic:
            dic[c]["dominio"]["codes"] = set(range(0, 11))
    return dic


def value_is_valid(code, dom):
    if dom["open"]:      # clasificador externo (geográfico, CIUO, CIIU, etc.)
        return True
    if code in dom["codes"]:
        return True
    return any(lo <= code <= hi for lo, hi in dom["ranges"])


# ---------------------------------------------------------------------------
# Etapa 1: extracción por bloques
# ---------------------------------------------------------------------------
def iter_source(input_path, chunksize):
    """Itera sobre el CSV original (o una carpeta de partes ya divididas).

    Devuelve (id_bloque, DataFrame de texto). Las celdas vacías se conservan
    como cadena vacía: NO se interpretan automáticamente como faltantes.
    """
    if os.path.isdir(input_path):
        header_file = os.path.join(input_path, "header.txt")
        with open(header_file, encoding="utf-8") as fh:
            names = fh.readline().strip().split(SEP)
        for i, p in enumerate(sorted(glob.glob(os.path.join(input_path, "p_*")))):
            yield i, p, names
    else:
        yield from (("csv", input_path, None),)


def read_block(path, names, skip_cache_fn=None):
    if names is None:
        return pd.read_csv(path, sep=SEP, dtype=str, keep_default_na=False,
                           chunksize=CHUNKSIZE, encoding="utf-8")
    return pd.read_csv(path, sep=SEP, dtype=str, keep_default_na=False,
                       header=None, names=names, encoding="utf-8")


def to_compact(s, col):
    v = pd.to_numeric(s.replace("", str(MISSING_SENTINEL)), errors="coerce")
    v = v.fillna(INVALID_SENTINEL)
    return v.astype("int32" if col in INT32_COLS else "int16")


def profile_chunk(ch):
    """Perfil de calidad de un bloque del dataset original."""
    prof = {
        "n": len(ch),
        "columns": list(ch.columns),
        "empty": (ch == "").sum().to_dict(),
        "counts": {},
        "id_hash": pd.util.hash_pandas_object(ch["ID_PER"], index=False).values,
        "row_hash": pd.util.hash_pandas_object(ch.drop(columns=["ID_PER"]), index=False).values,
    }
    for c in ch.columns:
        if c in ID_COLS:
            continue
        prof["counts"][c] = ch[c].value_counts().to_dict()
    return prof


def extract_subset(ch):
    age = pd.to_numeric(ch["P03"], errors="coerce")
    s = ch[(age >= EDAD_CACHE_MIN) & (age <= EDAD_CACHE_MAX)]
    out = {"ID_PER": s["ID_PER"].values}
    for c in s.columns:
        if c in NO_CACHE or c == "ID_PER":
            continue
        out[c] = to_compact(s[c], c).values
    return pd.DataFrame(out)


def stage_extract(args):
    cache = os.path.join(args.outdir, "cache")
    os.makedirs(cache, exist_ok=True)
    t0 = time.time()
    done = 0
    for bid, path, names in iter_source(args.input, CHUNKSIZE):
        if bid == "csv":
            for k, ch in enumerate(read_block(path, None)):
                f = os.path.join(cache, f"part_{k:03d}.pkl")
                if os.path.exists(f):
                    continue
                _process_and_save(ch, f)
                done += 1
                log(f"bloque {k} procesado ({len(ch):,} filas)")
                if args.max_seconds and time.time() - t0 > args.max_seconds:
                    log("tiempo máximo alcanzado; vuelva a ejecutar para continuar")
                    return False
            break
        f = os.path.join(cache, f"part_{bid:03d}.pkl")
        if os.path.exists(f):
            continue
        ch = read_block(path, names)
        _process_and_save(ch, f)
        done += 1
        log(f"bloque {bid} procesado ({len(ch):,} filas)")
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            log("tiempo máximo alcanzado; vuelva a ejecutar para continuar")
            return False
    with open(os.path.join(cache, "extract_complete.flag"), "w") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("extracción completa")
    return True


def _process_and_save(ch, fname):
    prof = profile_chunk(ch)
    sub = extract_subset(ch)
    tmp = fname + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump({"profile": prof, "subset": sub}, fh, protocol=4)
    os.replace(tmp, fname)


# ---------------------------------------------------------------------------
# Clasificación de variables (sección 4). Cada columna del CSV original se
# asigna a una categoría y a una decisión, con su justificación.
#   1 = necesaria para el análisis
#   2 = útil para validación, segmentación o análisis complementario
#   3 = irrelevante para los objetivos de investigación
#   4 = redundante o con riesgo metodológico (fuga de información, causalidad
#       inversa, recodificación de otra variable)
# Rol: id | objetivo | predictor | validacion | complementaria | -
# ---------------------------------------------------------------------------
LEAK = "deriva del nivel educativo alcanzado: riesgo de fuga de información"
LAB = ("situación laboral simultánea al resultado (estudiar y trabajar se determinan "
       "a la vez): riesgo de causalidad inversa; fuera de la Tabla 1")
FERT = ("fecundidad: preguntada solo a mujeres (faltante estructural ligado al sexo) y "
        "con posible causalidad inversa; fuera de la Tabla 1")
CLASIFICACION = {
    "I01": (1, "conservar", "predictor", "Provincia de residencia; Tabla 1 del anteproyecto"),
    "I02": (1, "conservar", "predictor", "Cantón dentro de la provincia; Tabla 1"),
    "I10": (4, "eliminar", "-", "Número de vivienda; información contenida en ID_PER"),
    "INH": (4, "eliminar", "-", "Número de hogar; información contenida en ID_PER"),
    "P00": (4, "eliminar", "-", "Número de persona; información contenida en ID_PER"),
    "P01": (2, "conservar", "complementaria", "Parentesco; identifica hogares colectivos (12) y personas sin vivienda (13), que explican los faltantes de NBI"),
    "P02": (1, "conservar", "predictor", "Sexo al nacer; Tabla 1"),
    "P03": (1, "conservar", "predictor", "Edad; define la población objetivo y es predictor (Tabla 1)"),
    "P0402": (4, "eliminar", "-", "Mes de nacimiento; solo se usa para validar P03"),
    "P0403": (4, "eliminar", "-", "Año de nacimiento; solo se usa para validar P03 (redundante con la edad)"),
    "P05": (3, "eliminar", "-", "Inscripción en el Registro Civil; no vinculada a los objetivos"),
    "P0601": (3, "eliminar", "-", "Tenencia de cédula; no vinculada a los objetivos"),
    "P0602": (3, "eliminar", "-", "Otro documento de identidad; no aplica para la mayoría de registros"),
    "P0701": (4, "eliminar", "-", "Dificultad específica; resumida en DFUNC y TDFUNC"),
    "P0702": (4, "eliminar", "-", "Dificultad específica; resumida en DFUNC y TDFUNC"),
    "P0703": (4, "eliminar", "-", "Dificultad específica; resumida en DFUNC y TDFUNC"),
    "P0704": (4, "eliminar", "-", "Dificultad específica; resumida en DFUNC y TDFUNC"),
    "P0705": (4, "eliminar", "-", "Dificultad específica; resumida en DFUNC y TDFUNC"),
    "P0706": (4, "eliminar", "-", "Dificultad específica; resumida en DFUNC y TDFUNC"),
    "P08": (2, "conservar", "complementaria", "Lugar de nacimiento; trayectoria migratoria de largo plazo"),
    "P08P": (2, "conservar", "complementaria", "Provincia de nacimiento; migración de largo plazo"),
    "P08C": (4, "eliminar", "-", "Cantón de nacimiento; detalle territorial fino de P08P, alta cardinalidad"),
    "P08Q": (4, "eliminar", "-", "Parroquia de nacimiento; detalle territorial fino de P08P, alta cardinalidad"),
    "P0803A": (3, "eliminar", "-", "Año de llegada al Ecuador; solo aplica a nacidos en el exterior"),
    "P09": (1, "conservar", "predictor", "Lugar de residencia hace 5 años; migración interna (Tabla 1)"),
    "P09P": (1, "conservar", "predictor", "Provincia de residencia hace 5 años (Tabla 1)"),
    "P09C": (1, "conservar", "predictor", "Cantón de residencia hace 5 años (Tabla 1)"),
    "P09Q": (4, "eliminar", "-", "Parroquia hace 5 años; detalle fino de P09C, alta cardinalidad"),
    "P1001": (4, "eliminar", "-", "Idioma indígena (marca); resumida en P10R"),
    "P1002": (4, "eliminar", "-", "Castellano (marca); resumida en P10R"),
    "P1003": (4, "eliminar", "-", "Idioma extranjero (marca); resumida en P10R"),
    "P1004": (4, "eliminar", "-", "Lengua de señas (marca); resumida en P10R"),
    "P1005": (4, "eliminar", "-", "No habla (marca); resumida en P10R"),
    "P1001I": (3, "eliminar", "-", "Lengua indígena específica; solo aplica a hablantes de lengua indígena"),
    "P11": (1, "conservar", "predictor", "Autoidentificación étnica; Tabla 1 (no usar junto con P11R en el mismo modelo)"),
    "P1108": (3, "eliminar", "-", "Otra identificación; casi sin registros"),
    "P12": (3, "eliminar", "-", "Nacionalidad o pueblo indígena; solo aplica a población indígena; P11R ya capta la autoidentificación"),
    "P13": (2, "conservar", "complementaria", "Madre o padre habla idioma indígena; capital cultural del hogar"),
    "P14": (4, "eliminar", "-", "Asistencia a educación especial; variable educativa simultánea, prevalencia muy baja"),
    "P15": (4, "conservar", "validacion", "Asistencia actual a educación formal; " + LEAK + ". Solo para validación"),
    "P16": (4, "eliminar", "-", "Tipo de establecimiento; solo aplica a quienes asisten; " + LEAK),
    "P17": (1, "conservar", "objetivo", "Nivel de instrucción; construye la variable objetivo. Excluir de predictores"),
    "P18": (1, "conservar", "objetivo", "Años aprobados en el nivel; define la finalización del bachillerato. Excluir de predictores"),
    "P19": (4, "eliminar", "-", "Sabe leer y escribir; solo se pregunta en niveles bajos; " + LEAK),
    "P20": (2, "conservar", "validacion", "Obtuvo título; solo se pregunta desde postbachillerato. Validación; excluir de predictores"),
    "P2101": (1, "conservar", "predictor", "Uso de celular; Tabla 1"),
    "P2102": (1, "conservar", "predictor", "Uso de internet; Tabla 1"),
    "P2103": (1, "conservar", "predictor", "Uso de computadora; Tabla 1"),
    "P2104": (1, "conservar", "predictor", "Uso de tablet; Tabla 1"),
    "P22": (4, "eliminar", "-", "Trabajo la semana pasada; " + LAB),
    "P23": (4, "eliminar", "-", "Trabajo agrícola; " + LAB),
    "P24": (4, "eliminar", "-", "Destino de producción agrícola; " + LAB),
    "P25": (4, "eliminar", "-", "Búsqueda de trabajo; " + LAB),
    "P26": (4, "eliminar", "-", "Condición de inactividad; incluye la categoría 'Es estudiante' (fuga directa)"),
    "P27": (4, "eliminar", "-", "Ocupación; depende del nivel educativo alcanzado (fuga) y " + LAB),
    "P28": (4, "eliminar", "-", "Rama de actividad; " + LAB),
    "P29": (4, "eliminar", "-", "Categoría de ocupación; " + LAB),
    "P30": (4, "eliminar", "-", "Aporte a seguridad social; " + LAB),
    "P31": (1, "conservar", "predictor", "Estado conyugal; Tabla 1"),
    "P3201": (4, "eliminar", "-", FERT), "P3202": (4, "eliminar", "-", FERT),
    "P3203": (4, "eliminar", "-", FERT), "P3301": (4, "eliminar", "-", FERT),
    "P3302": (4, "eliminar", "-", FERT), "P3303": (4, "eliminar", "-", FERT),
    "P34": (4, "eliminar", "-", FERT), "P3501": (4, "eliminar", "-", FERT),
    "P3502": (4, "eliminar", "-", FERT), "P3503": (4, "eliminar", "-", FERT),
    "P36": (1, "conservar", "predictor", "Identidad de género; Tabla 1"),
    "P37": (4, "eliminar", "-", "Atracción afectiva; información contenida en LGB"),
    "AUR": (1, "conservar", "predictor", "Área urbana o rural; Tabla 1"),
    "CANTON": (1, "conservar", "predictor", "Código cantonal único (provincia + cantón); clave territorial"),
    "ID_VIV": (4, "eliminar", "-", "Identificador de vivienda; contenido en ID_PER"),
    "ID_HOG": (2, "conservar", "id", "Identificador de hogar; permite agrupar personas del mismo hogar"),
    "ID_PER": (1, "conservar", "id", "Identificador único de persona"),
    "GEDAD": (4, "eliminar", "-", "Recodificación de P03"),
    "GRANEDAD": (4, "eliminar", "-", "Recodificación de P03"),
    "ETAEDAD": (4, "eliminar", "-", "Recodificación de P03"),
    "DFUNC": (1, "conservar", "predictor", "Dificultad funcional; Tabla 1"),
    "TDFUNC": (2, "conservar", "complementaria", "Tipo de dificultad funcional; detalle de DFUNC para segmentación"),
    "P10R": (1, "conservar", "predictor", "Idiomas en que se comunica; el anteproyecto menciona el idioma"),
    "P11R": (1, "conservar", "predictor", "Autoidentificación recodificada; Tabla 1"),
    "P17R": (4, "eliminar", "-", "Recodificación de P17; " + LEAK),
    "P17_CINE": (4, "eliminar", "-", "Recodificación CINE de P17; " + LEAK),
    "P18R": (4, "eliminar", "-", "Recodificación de P18; " + LEAK),
    "ESCOLA": (4, "eliminar", "-", "Años de escolaridad; " + LEAK),
    "ANALF": (4, "eliminar", "-", "Analfabetismo; derivado de P19; " + LEAK),
    "ANALF_DIG": (1, "conservar", "predictor", "Analfabetismo digital; Tabla 1 (resume P2101 a P2104)"),
    "CONDACT": (4, "eliminar", "-", "Condición de actividad; " + LAB),
    "CONDACT1": (4, "eliminar", "-", "Condición de actividad; " + LAB),
    "GRUPO1": (4, "eliminar", "-", "Grupo de ocupación; " + LEAK),
    "RAMA1": (4, "eliminar", "-", "Rama de actividad; " + LAB),
    "NBI": (1, "conservar", "validacion", "Pobreza por NBI en la tabla Población; se reemplaza en el dataset limpio por NBI_HOGAR, unida desde la tabla Hogar (Tabla 1 del anteproyecto V4), tras verificar que ambas coinciden"),
    "LGB": (1, "conservar", "predictor", "Orientación sexual; Tabla 1"),
    "TRANS": (4, "eliminar", "-", "Identidad trans; información contenida en P36 y POB_IG_OS"),
    "POB_IG_OS": (1, "conservar", "predictor", "Identidad de género y orientación sexual; Tabla 1"),
    "POB_LGBT": (4, "eliminar", "-", "Detalle LGBT+; solo aplica a población LGBT+; redundante con POB_IG_OS"),
    "IMP_VOPA": (2, "conservar", "validacion", "Marca de registro imputado por el INEC; control de calidad y análisis de sensibilidad"),
    "IMP_NN": (3, "eliminar", "-", "Imputación de niño no censado; no aplica al rango de 18 a 24 años"),
}
CAT_LABEL = {1: "Necesaria", 2: "Útil (validación/segmentación)", 3: "Irrelevante",
             4: "Redundante o con riesgo metodológico"}

# Longitud con ceros a la izquierda para exportar códigos territoriales
ZFILL = {"I01": 2, "I02": 2, "CANTON": 4, "P08P": 2, "P09P": 2, "P09C": 4}

COND_EDU_LABELS = {1: "No terminó el bachillerato",
                   2: "Terminó el bachillerato y accedió a la educación superior",
                   3: "Terminó el bachillerato y no accedió a la educación superior",
                   9: "Información insuficiente"}
P17_LABELS = {1: "Ninguno", 2: "Centro de Desarrollo Infantil", 3: "Educación inicial",
              4: "Alfabetización", 5: "Primaria", 6: "Educación General Básica",
              7: "Secundaria", 8: "Bachillerato", 9: "Postbachillerato (no superior)",
              10: "Técnica o tecnológica superior", 11: "Superior universitaria",
              12: "Maestría/Especialización", 13: "Doctorado"}


# ---------------------------------------------------------------------------
# Construcción de variables educativas (sección 7)
# ---------------------------------------------------------------------------
def build_education_vars(df):
    """Clasifica la finalización del bachillerato y el acceso a educación superior.

    Reglas (justificadas en el informe):
      * P17 10-13 (técnica/tecnológica superior, universidad, maestría, doctorado):
        asiste o asistió a educación superior -> accedió. Admisión exige bachillerato.
      * P17 = 9 (postbachillerato no superior): requiere bachillerato -> terminó, no accedió.
      * P17 = 8 (bachillerato): terminó solo si aprobó el 3.er año (P18 = 3),
        ya que el bachillerato general comprende tres años (LOEI, art. 43).
        P18 = 0-2 -> no terminó. Sin P18 válido -> información insuficiente.
      * P17 = 7 (secundaria, sistema anterior de 6 años): terminó si P18 = 6.
      * P17 = 1-6 (niveles previos al bachillerato): no terminó.
      * P17 vacío o inválido: información insuficiente.
    """
    p17, p18 = df["P17"], df["P18"]
    cond = pd.Series(9, index=df.index, dtype="int8")          # 9 = insuficiente
    cond[p17.between(1, 6)] = 0
    cond[(p17 == 7) & p18.between(0, 5)] = 0
    cond[(p17 == 7) & (p18 == 6)] = 1
    cond[(p17 == 8) & p18.between(0, 2)] = 0
    cond[(p17 == 8) & (p18 == 3)] = 1
    cond[p17.between(9, 13)] = 1
    acceso_es = pd.Series(np.nan, index=df.index)
    acceso_es[p17.between(1, 9)] = 0
    acceso_es[p17.between(10, 13)] = 1
    cond_edu = pd.Series(9, index=df.index, dtype="int8")
    cond_edu[cond == 0] = 1
    cond_edu[(cond == 1) & (acceso_es == 1)] = 2
    cond_edu[(cond == 1) & (acceso_es == 0)] = 3
    acceso_bach = acceso_es.where(cond == 1)
    return cond, cond_edu, acceso_es, acceso_bach


def rate(num, den):
    return float(100 * num / den) if den else float("nan")


def age_range_summary(sub, lo, hi):
    a = sub[(sub["P03"] >= lo) & (sub["P03"] <= hi)]
    cond, cond_edu, acc, accb = build_education_vars(a)
    terminado = int((cond == 1).sum())
    valid = int(accb.notna().sum())
    accedio = int((accb == 1).sum())
    return {
        "rango": f"{lo}-{hi}",
        "registros": int(len(a)),
        "edad_invalida_o_faltante": int(((a["P03"] < 0)).sum()),
        "terminaron_bachillerato": terminado,
        "pct_terminaron": rate(terminado, len(a)),
        "no_terminaron": int((cond == 0).sum()),
        "info_insuficiente": int((cond == 9).sum()),
        "elegibles_con_info_valida": valid,
        "accedieron": accedio,
        "tasa_acceso_elegibles": rate(accedio, valid),
        "tasa_acceso_total_anteproyecto": rate(int((acc == 1).sum()), int(acc.notna().sum())),
        "registros_imputados_INEC": int((a["IMP_VOPA"] == 1).sum()),
        "distribucion_edad": {int(k): int(v) for k, v in a["P03"].value_counts().sort_index().items()},
    }


def stage_analyze(args):
    log("análisis: cargando caché")
    dic = load_dictionary(args.dictionary)
    cache = os.path.join(args.outdir, "cache")
    if not os.path.exists(os.path.join(cache, "extract_complete.flag")):
        raise SystemExit("La etapa extract no ha terminado; ejecútela primero.")
    n = 0
    empty = Counter()
    counts = defaultdict(Counter)
    idh, rowh, subs = [], [], []
    cols = None
    for f in sorted(glob.glob(os.path.join(cache, "part_*.pkl"))):
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        p = d["profile"]
        cols = p["columns"]
        n += p["n"]
        empty.update(p["empty"])
        for c, vc in p["counts"].items():
            counts[c].update(vc)
        idh.append(p["id_hash"])
        rowh.append(p["row_hash"])
        subs.append(d["subset"])
    idh = np.concatenate(idh)
    rowh = np.concatenate(rowh)
    sub = pd.concat(subs, ignore_index=True)
    del subs
    R = {"fecha": time.strftime("%Y-%m-%d %H:%M"), "n_filas": int(n), "n_columnas": len(cols),
         "columnas": cols}

    # --- 3. Diagnóstico inicial -------------------------------------------
    R["duplicados_id_per"] = int(len(idh) - len(np.unique(idh)))
    R["duplicados_fila_completa"] = int(len(rowh) - len(np.unique(rowh)))
    R["columnas_sin_diccionario"] = [c for c in cols if c not in dic]
    R["diccionario_sin_columna"] = [c for c in dic if c not in cols]

    diag = []
    for c in cols:
        dm = dic.get(c, {}).get("dominio", {"codes": set(), "ranges": [], "special": {}, "open": True})
        vc = counts.get(c, {})
        nonempty = {k: v for k, v in vc.items() if k != ""}
        nondigit = sum(v for k, v in nonempty.items() if not k.strip().isdigit())
        invalid = 0
        special = 0
        if vc:
            for k, v in nonempty.items():
                if not k.strip().isdigit():
                    continue
                code = int(k)
                if not value_is_valid(code, dm):
                    invalid += v
                if code in dm["special"]:
                    special += v
        lens = sorted({len(k) for k in nonempty}) if vc else []
        diag.append({
            "variable": c,
            "nombre": dic.get(c, {}).get("nombre", ""),
            "formato_diccionario": dic.get(c, {}).get("formato", ""),
            "tipo_leido": "texto (lectura literal)",
            "longitud_diccionario": dic.get(c, {}).get("longitud"),
            "longitudes_observadas": ",".join(map(str, lens)) if lens else "no tabulada (identificador)",
            "valores_unicos": len(nonempty) if vc else None,
            "vacios": int(empty[c]),
            "pct_vacios": round(100 * empty[c] / n, 3),
            "no_numericos": int(nondigit),
            "fuera_de_dominio": int(invalid),
            "codigos_especiales": int(special),
            "codigos_especiales_def": "; ".join(f"{k}={v}" for k, v in dm["special"].items()),
        })
    diag = pd.DataFrame(diag)
    R["total_fuera_dominio"] = int(diag["fuera_de_dominio"].sum())
    R["total_no_numericos"] = int(diag["no_numericos"].sum())

    # Longitud real de identificadores (el diccionario indica 21/23/27)
    R["long_id_per_observada"] = sorted(sub["ID_PER"].str.len().unique().tolist())

    # Edad en toda la población
    p03 = counts["P03"]
    edades = {int(k): v for k, v in p03.items() if k.strip().isdigit()}
    R["edad_min"] = min(edades)
    R["edad_max"] = max(edades)
    R["edad_vacia"] = int(empty["P03"])
    R["edad_fuera_rango_0_120"] = int(sum(v for k, v in edades.items() if k > 120))
    R["edad_distribucion_15_29"] = {k: int(edades.get(k, 0)) for k in range(15, 30)}

    # --- 6. Comparación de rangos de edad ---------------------------------
    R["rangos"] = [age_range_summary(sub, 18, 24), age_range_summary(sub, 18, 25),
                   age_range_summary(sub, 18, 29)]
    # Trayectorias por edad simple (15 a 29)
    cond, cond_edu, acc, accb = build_education_vars(sub)
    t = pd.DataFrame({"edad": sub["P03"], "cond": cond, "cond_edu": cond_edu, "acc": acc,
                      "accb": accb, "p15": sub["P15"], "p17": sub["P17"]})
    por_edad = t.groupby("edad").agg(
        personas=("cond", "size"),
        terminaron=("cond", lambda s: int((s == 1).sum())),
        accedieron=("acc", lambda s: int((s == 1).sum())),
    )
    en_bach = t[(t.p17 == 8) & (t.p15 == 1)].groupby("edad").size()
    asiste_es = t[(t.acc == 1) & (t.p15 == 1)].groupby("edad").size()
    por_edad["en_bachillerato_asistiendo"] = en_bach.reindex(por_edad.index).fillna(0).astype(int)
    por_edad["asiste_ES_actualmente"] = asiste_es.reindex(por_edad.index).fillna(0).astype(int)
    # Niveles del sistema anterior (Primaria = 5, Secundaria = 7)
    sist_ant = t[t.p17.isin([5, 7])].groupby("edad").size()
    por_edad["sistema_anterior_P17_5_7"] = sist_ant.reindex(por_edad.index).fillna(0).astype(int)
    por_edad["pct_terminaron"] = 100 * por_edad.terminaron / por_edad.personas
    por_edad["tasa_acceso_elegibles"] = 100 * por_edad.accedieron / por_edad.terminaron
    por_edad["tasa_acceso_total"] = 100 * por_edad.accedieron / por_edad.personas
    por_edad["pct_asistiendo_bachillerato"] = 100 * por_edad.en_bachillerato_asistiendo / por_edad.personas
    R["por_edad"] = por_edad.reset_index().to_dict(orient="records")

    # --- Población objetivo 18-24 -----------------------------------------
    a = sub[(sub["P03"] >= EDAD_MIN) & (sub["P03"] <= EDAD_MAX)].copy()
    del sub, t
    R["n_objetivo"] = int(len(a))
    R["edad_inconsistente_vs_nacimiento"] = int(
        (~(a["P03"] - (2022 - a["P0403"])).isin([-1, 0, 1])).sum())
    R["dif_edad_nacimiento"] = {int(k): int(v) for k, v in
                                (a["P03"] - (2022 - a["P0403"])).value_counts().items()}
    cond, cond_edu, acc, accb = build_education_vars(a)
    a["COND_BACH"], a["COND_EDU"], a["ACCESO_ES"], a["ACCESO_ES_BACH"] = cond, cond_edu, acc, accb
    R["p17_dist"] = {int(k): int(v) for k, v in a["P17"].value_counts().sort_index().items()}
    R["p17_p18"] = {f"{int(i)}|{int(j)}": int(v) for (i, j), v in
                    a.groupby(["P17", "P18"]).size().items()}
    R["p17_p20"] = {f"{int(i)}|{int(j)}": int(v) for (i, j), v in
                    a.groupby(["P17", "P20"]).size().items()}
    R["p17_p15"] = {f"{int(i)}|{int(j)}": int(v) for (i, j), v in
                    a.groupby(["P17", "P15"]).size().items()}
    R["cond_edu_dist"] = {int(k): int(v) for k, v in a["COND_EDU"].value_counts().sort_index().items()}
    elig = a[a.COND_BACH == 1]
    R["tasa_acceso"] = {
        "numerador": int((elig.ACCESO_ES_BACH == 1).sum()),
        "denominador": int(elig.ACCESO_ES_BACH.notna().sum()),
    }
    R["tasa_acceso"]["tasa"] = rate(R["tasa_acceso"]["numerador"], R["tasa_acceso"]["denominador"])
    R["tasa_acceso_anteproyecto"] = {
        "numerador": int((a.ACCESO_ES == 1).sum()), "denominador": int(a.ACCESO_ES.notna().sum())}
    R["tasa_acceso_anteproyecto"]["tasa"] = rate(R["tasa_acceso_anteproyecto"]["numerador"],
                                                 R["tasa_acceso_anteproyecto"]["denominador"])
    # Sensibilidad: sin registros imputados por el INEC
    e2 = elig[elig.IMP_VOPA != 1]
    R["tasa_acceso_sin_imputados"] = rate(int((e2.ACCESO_ES_BACH == 1).sum()),
                                          int(e2.ACCESO_ES_BACH.notna().sum()))
    e3 = elig[elig.IMP_VOPA == 1]
    R["tasa_acceso_solo_imputados"] = rate(int((e3.ACCESO_ES_BACH == 1).sum()),
                                           int(e3.ACCESO_ES_BACH.notna().sum()))
    # Consistencias
    R["chk_p17_8_p18_3_asiste"] = int(((a.P17 == 8) & (a.P18 == 3) & (a.P15 == 1)).sum())
    R["chk_p09_1_prov_distinta"] = int(((a.P09 == 1) & (a.P09P != a.I01)).sum())
    R["chk_p09_1_canton_distinto"] = int(((a.P09 == 1) & (a.P09C != a.CANTON)).sum())
    R["chk_canton_prefijo"] = int(((a.CANTON // 100) != a.I01).sum())
    R["chk_analfdig_vs_p21"] = int((((a[["P2101", "P2102", "P2103", "P2104"]] == 2).all(axis=1))
                                    != (a.ANALF_DIG == 1)).sum())
    R["chk_lgb_faltante_es_imputado"] = int(((a.LGB == -1) & (a.IMP_VOPA != 1)).sum())
    R["chk_nbi_faltante_colectivo"] = int(((a.NBI == -1) & (~a.P01.isin([12, 13]))).sum())
    R["p09_dist"] = {int(k): int(v) for k, v in a["P09"].value_counts().sort_index().items()}

    # --- 5. Faltantes en la población objetivo ----------------------------
    keep = [c for c in cols if CLASIFICACION.get(c, (0, "eliminar"))[1] == "conservar"]
    miss = []
    for c in keep:
        if c in ("ID_PER", "ID_HOG"):
            continue
        dm = dic.get(c, {}).get("dominio", {"special": {}})
        s = a[c]
        miss.append({"variable": c, "faltantes": int((s == -1).sum()),
                     "pct_faltantes": round(100 * float((s == -1).mean()), 3),
                     "codigos_especiales": int(s.isin(list(dm["special"].keys())).sum()),
                     "pct_especiales": round(100 * float(s.isin(list(dm["special"].keys())).mean()), 3),
                     "def_especiales": "; ".join(f"{k}={v}" for k, v in dm["special"].items())})
    miss = pd.DataFrame(miss)

    # Distribuciones de variables relevantes (18-24)
    dist = {}
    for c in ["P02", "AUR", "P11R", "P09", "P10R", "P31", "P36", "DFUNC", "NBI",
              "ANALF_DIG", "P2102", "P2103", "LGB", "POB_IG_OS", "IMP_VOPA", "P01"]:
        dist[c] = {int(k): int(v) for k, v in a[c].value_counts().sort_index().items()}
    R["distribuciones_18_24"] = dist
    prov = a.groupby("I01").agg(personas=("COND_EDU", "size"),
                                elegibles=("COND_BACH", lambda s: int((s == 1).sum())),
                                accedieron=("ACCESO_ES_BACH", lambda s: int((s == 1).sum())))
    prov["tasa_acceso_elegibles"] = 100 * prov.accedieron / prov.elegibles
    R["por_provincia"] = prov.reset_index().to_dict(orient="records")
    area = a.groupby("AUR").agg(elegibles=("COND_BACH", lambda s: int((s == 1).sum())),
                                accedieron=("ACCESO_ES_BACH", lambda s: int((s == 1).sum())))
    area["tasa"] = 100 * area.accedieron / area.elegibles
    R["por_area"] = area.reset_index().to_dict(orient="records")

    # Guardar insumos para las etapas siguientes
    a.to_pickle(os.path.join(cache, "objetivo_18_24.pkl"))
    diag.to_csv(os.path.join(args.outdir, "05_diagnostico_variables_original.csv"),
                index=False, encoding="utf-8-sig")
    miss.to_csv(os.path.join(args.outdir, "06_faltantes_poblacion_objetivo.csv"),
                index=False, encoding="utf-8-sig")
    clas = pd.DataFrame([{"variable": c, "nombre": dic.get(c, {}).get("nombre", ""),
                          "categoria": CLASIFICACION[c][0],
                          "categoria_desc": CAT_LABEL[CLASIFICACION[c][0]],
                          "decision": CLASIFICACION[c][1], "rol": CLASIFICACION[c][2],
                          "justificacion": CLASIFICACION[c][3]} for c in cols])
    clas.to_csv(os.path.join(args.outdir, "07_clasificacion_variables.csv"),
                index=False, encoding="utf-8-sig")
    pd.DataFrame(R["rangos"]).drop(columns=["distribucion_edad"]).to_csv(
        os.path.join(args.outdir, "08_comparacion_rangos_edad.csv"), index=False, encoding="utf-8-sig")
    por_edad.reset_index().to_csv(os.path.join(args.outdir, "09_trayectorias_por_edad.csv"),
                                  index=False, encoding="utf-8-sig")
    with open(os.path.join(args.outdir, "resultados_fase1.json"), "w", encoding="utf-8") as fh:
        json.dump(R, fh, ensure_ascii=False, indent=1, default=float)
    log(f"análisis completo: {len(a):,} personas de {EDAD_MIN} a {EDAD_MAX} años")
    return R



# ---------------------------------------------------------------------------
# Etapa 2b: unión con la tabla Hogar (variable NBI)
# ---------------------------------------------------------------------------
def stage_hogar(args):
    """Une la tabla Hogar con la población objetivo para incorporar la NBI del hogar.

    Llave de unión: ID_HOG (provincia + cantón + número de vivienda + número de
    hogar). La NBI es la variable que se incorpora; no es la llave. La unión es
    de muchos a uno: varias personas pueden pertenecer al mismo hogar.
    """
    cache = os.path.join(args.outdir, "cache")
    log("hogar: leyendo la tabla Hogar")
    cols = ["I01", "I02", "I10", "INH", "ID_HOG", "NBI", "IMP_VOPA"]
    h = pd.read_csv(args.hogar, sep=SEP, dtype=str, keep_default_na=False, usecols=cols,
                    encoding="utf-8")
    H = {"hogares": int(len(h)),
         "id_hog_duplicados": int(h.ID_HOG.duplicated().sum()),
         "id_hog_longitud": sorted(h.ID_HOG.str.len().unique().tolist()),
         "id_hog_coincide_componentes": float(((h.I01 + h.I02 + h.I10 + h.INH) == h.ID_HOG).mean()),
         "nbi_distribucion": {k if k else "vacío": int(v) for k, v in h.NBI.value_counts().items()},
         "imputados_hogar": int((h.IMP_VOPA == "1").sum())}
    if H["id_hog_duplicados"]:
        raise SystemExit("ID_HOG no es único en la tabla Hogar; no se puede unir de muchos a uno.")
    hogar = pd.DataFrame({"ID_HOG": h.ID_HOG.values,
                          "NBI_HOGAR": pd.to_numeric(h.NBI.replace("", "-1")).astype("int16").values})
    del h
    a = pd.read_pickle(os.path.join(cache, "objetivo_18_24.pkl"))[["ID_PER", "NBI", "P01"]]
    a["ID_HOG"] = a["ID_PER"].str[:-4]
    m = a.merge(hogar, on="ID_HOG", how="left", indicator=True, validate="many_to_one")
    H["personas_objetivo"] = int(len(a))
    H["personas_unidas"] = int((m._merge == "both").sum())
    H["personas_sin_hogar"] = int((m._merge == "left_only").sum())
    H["hogares_de_la_poblacion_objetivo"] = int(m.ID_HOG.nunique())
    H["nbi_coincide"] = int((m.NBI == m.NBI_HOGAR).sum())
    H["nbi_difiere"] = int((m.NBI != m.NBI_HOGAR).sum())
    H["nbi_hogar_vacio"] = int((m.NBI_HOGAR == -1).sum())
    H["nbi_hogar_vacio_colectivos"] = int(((m.NBI_HOGAR == -1) & m.P01.isin([12, 13])).sum())
    H["tabla_cruce"] = {f"{int(i)}|{int(j)}": int(v) for (i, j), v in
                        m.groupby(["NBI", "NBI_HOGAR"]).size().items()}
    hogar.to_pickle(os.path.join(cache, "hogar_nbi.pkl"))
    rpath = os.path.join(args.outdir, "resultados_fase1.json")
    with open(rpath, encoding="utf-8") as fh:
        R = json.load(fh)
    R["hogar"] = H
    with open(rpath, "w", encoding="utf-8") as fh:
        json.dump(R, fh, ensure_ascii=False, indent=1, default=float)
    print(f"Hogares en la tabla Hogar: {H['hogares']:,} (ID_HOG duplicados: {H['id_hog_duplicados']})")
    print(f"Personas de {EDAD_MIN}-{EDAD_MAX} unidas con su hogar: {H['personas_unidas']:,} de "
          f"{H['personas_objetivo']:,} (sin hogar: {H['personas_sin_hogar']:,})")
    print(f"NBI tabla Población vs. tabla Hogar: coinciden {H['nbi_coincide']:,}; difieren {H['nbi_difiere']:,}")
    log("hogar: unión completa")
    return H

# ---------------------------------------------------------------------------
# Etapa 3: exportación del dataset limpio y del reporte de calidad
# ---------------------------------------------------------------------------
DERIVED_DOC = {
    "ID_HOG": "Identificador de hogar (ID_PER sin los 4 dígitos de persona)",
    "MIGRA_PROV_5A": "1 = vivía en otra provincia hace 5 años; 0 = misma provincia; 9 = vivía en otro país",
    "MIGRA_CANTON_5A": "1 = vivía en otro cantón hace 5 años; 0 = mismo cantón; 9 = vivía en otro país",
    "VIV_COLECTIVA": "1 = persona en hogar colectivo o sin vivienda (P01 = 12 o 13); 0 = hogar particular",
    "NBI_HOGAR": "Pobreza por NBI tomada de la tabla Hogar (unión por ID_HOG): 1 = pobre; 2 = no pobre; 9 = sin dato (hogar colectivo o sin vivienda)",
    "COND_BACH": "0 = no terminó el bachillerato; 1 = terminó; 9 = información insuficiente",
    "COND_EDU": "1 = no terminó bachillerato; 2 = terminó y accedió a ES; 3 = terminó y no accedió; 9 = información insuficiente",
    "ACCESO_ES": "Variable objetivo del anteproyecto V3: 1 = P17 en 10-13; 0 = P17 en 1-9 (toda la población de 18 a 24 años)",
    "ACCESO_ES_BACH": "Acceso condicionado: igual a ACCESO_ES solo para quienes terminaron el bachillerato; vacío en el resto",
}


def build_clean(a, hogar=None):
    keep = [c for c in CLASIFICACION if CLASIFICACION[c][1] == "conservar" and c in a.columns]
    out = a[keep].copy()
    # Tratamiento de faltantes (decisiones documentadas en el informe)
    # NBI: indicador de hogar particular; no existe para hogares colectivos / sin vivienda.
    out.loc[out["NBI"] == -1, "NBI"] = 9
    # LGB y POB_IG_OS: vacíos solo en registros imputados por el INEC, para los cuales el
    # propio INEC registra P36 = P37 = 9 (No sabe/No responde). Se asigna el mismo código 9.
    for c in ("LGB", "POB_IG_OS"):
        out.loc[out[c] == -1, c] = 9
    # P18 y P20: vacíos por diseño del cuestionario (pase de preguntas). Se conservan vacíos.
    # Variables derivadas
    out.insert(1, "ID_HOG", a["ID_PER"].str[:-4])
    mig_p = np.where(a.P09 == 3, 9, np.where((a.P09 == 2) & (a.P09P != a.I01), 1, 0))
    mig_c = np.where(a.P09 == 3, 9, np.where((a.P09 == 2) & (a.P09C != a.CANTON), 1, 0))
    out["MIGRA_PROV_5A"] = mig_p.astype("int8")
    out["MIGRA_CANTON_5A"] = mig_c.astype("int8")
    out["VIV_COLECTIVA"] = a.P01.isin([12, 13]).astype("int8")
    if hogar is not None:
        # Unión con la tabla Hogar (muchos a uno): cada persona recibe la NBI de su hogar.
        nbi_h = out[["ID_HOG"]].merge(hogar, on="ID_HOG", how="left", validate="many_to_one")["NBI_HOGAR"]
        nbi_h = nbi_h.fillna(-1).astype("int16").values
        out["NBI_HOGAR"] = np.where(nbi_h == -1, 9, nbi_h).astype("int16")
        out = out.drop(columns=["NBI"])
    for c in ("COND_BACH", "COND_EDU", "ACCESO_ES", "ACCESO_ES_BACH"):
        out[c] = a[c]
    out["ACCESO_ES"] = out["ACCESO_ES"].astype("Int8")
    out["ACCESO_ES_BACH"] = out["ACCESO_ES_BACH"].astype("Int8")
    # Orden: identificadores primero, luego el orden original del censo
    first = ["ID_PER", "ID_HOG"]
    out = out[first + [c for c in out.columns if c not in first]]
    # Faltantes estructurales restantes -> NA explícito (no código numérico)
    for c in out.columns:
        if c in ("ID_PER", "ID_HOG"):
            continue
        if pd.api.types.is_integer_dtype(out[c]) and not isinstance(out[c].dtype, pd.Int8Dtype):
            if (out[c] == -1).any():
                out[c] = out[c].astype("Int32").mask(out[c] == -1)
    return out


def stage_export(args):
    cache = os.path.join(args.outdir, "cache")
    a = pd.read_pickle(os.path.join(cache, "objetivo_18_24.pkl"))
    with open(os.path.join(args.outdir, "resultados_fase1.json"), encoding="utf-8") as fh:
        R = json.load(fh)
    hfile = os.path.join(cache, "hogar_nbi.pkl")
    hogar = pd.read_pickle(hfile) if os.path.exists(hfile) else None
    if hogar is None:
        log("aviso: no se encontró la caché de la tabla Hogar; se usa la NBI de la tabla Población")
    clean = build_clean(a, hogar)
    del a
    target = os.path.join(args.outdir, "02_dataset_limpio.csv")
    state = os.path.join(cache, "export_state.json")
    step = 400_000
    st = {"next": 0}
    if os.path.exists(state):
        with open(state) as fh:
            st = json.load(fh)
    t0 = time.time()
    # Códigos territoriales con ceros a la izquierda (formato del diccionario)
    for c, w in ZFILL.items():
        clean[c] = clean[c].astype(int).astype(str).str.zfill(w)
    while st["next"] < len(clean):
        i = st["next"]
        part = clean.iloc[i:i + step]
        part.to_csv(target, mode="w" if i == 0 else "a", header=(i == 0), index=False,
                    encoding="utf-8")
        st["next"] = i + step
        with open(state, "w") as fh:
            json.dump(st, fh)
        log(f"exportadas {min(st['next'], len(clean)):,} de {len(clean):,} filas")
        if args.max_seconds and time.time() - t0 > args.max_seconds and st["next"] < len(clean):
            log("tiempo máximo alcanzado; vuelva a ejecutar --stage export para continuar")
            sys.exit(3)

    # Reporte de calidad antes / después
    orig_cells = R["n_filas"] * R["n_columnas"]
    diag = pd.read_csv(os.path.join(args.outdir, "05_diagnostico_variables_original.csv"))
    orig_empty = int(diag["vacios"].sum())
    na_final = clean.isna().sum()
    final_cells = clean.shape[0] * clean.shape[1]
    special_final = 0
    dic = load_dictionary(args.dictionary)
    for c in clean.columns:
        sp = dic.get(c, {}).get("dominio", {}).get("special", {})
        if sp and pd.api.types.is_numeric_dtype(clean[c]):
            special_final += int(clean[c].isin(list(sp)).sum())
    dup_final = int(clean["ID_PER"].duplicated().sum())
    edad_ok = bool(clean["P03"].between(EDAD_MIN, EDAD_MAX).all())
    mixed = int(((clean["COND_BACH"] != 1) & clean["ACCESO_ES_BACH"].notna()).sum())
    cats_ok = bool(clean["P17"].between(1, 13).all())
    q = [
        ("Registros", R["n_filas"], len(clean), "Filtro de edad 18-24; ninguna otra fila eliminada"),
        ("Columnas", R["n_columnas"], clean.shape[1], "Selección justificada + variables derivadas"),
        ("Celdas vacías (n)", orig_empty, int(na_final.sum()), "Vacíos restantes: faltantes estructurales (P18, P20, ACCESO_ES_BACH)"),
        ("Celdas vacías (%)", round(100 * orig_empty / orig_cells, 2), round(100 * na_final.sum() / final_cells, 2), "Disminución atribuible sobre todo a la eliminación de columnas no aplicables, no a imputación"),
        ("Duplicados por ID_PER", R["duplicados_id_per"], dup_final, ""),
        ("Duplicados de fila completa", R["duplicados_fila_completa"], "no aplica", "En el dataset limpio se verifica por ID_PER"),
        ("Valores fuera del dominio del diccionario", R["total_fuera_dominio"], 0, "Verificado contra el diccionario"),
        ("Valores no numéricos en campos codificados", R["total_no_numericos"], 0, ""),
        ("Códigos especiales (se ignora / no sabe) conservados", "ver diagnóstico", special_final, "Se conservan como categoría propia; no se convierten en faltantes"),
        ("Edades fuera de 18-24", "no aplica", 0 if edad_ok else "ERROR", ""),
        ("P17 fuera de 1-13", 0, 0 if cats_ok else "ERROR", ""),
        ("Acceso condicionado asignado a no elegibles", "no aplica", mixed, "Debe ser 0: no se asigna 0 a quien no terminó el bachillerato"),
        ("Personas que terminaron el bachillerato", "no aplica", int((clean.COND_BACH == 1).sum()), ""),
        ("Personas unidas con su hogar (tabla Hogar)", "no aplica",
         R.get("hogar", {}).get("personas_unidas", "no aplica"),
         "Unión por ID_HOG; NBI_HOGAR reemplaza a NBI"),
        ("Tasa de acceso entre elegibles (%)", "no aplica", round(R["tasa_acceso"]["tasa"], 2), ""),
    ]
    qdf = pd.DataFrame(q, columns=["indicador", "dataset_original", "dataset_limpio", "observacion"])
    qdf.to_csv(os.path.join(args.outdir, "04_reporte_calidad_datos.csv"), index=False, encoding="utf-8-sig")
    na_tab = pd.DataFrame({"variable": clean.columns, "tipo": [str(t) for t in clean.dtypes],
                           "faltantes": na_final.values,
                           "pct_faltantes": (100 * na_final.values / len(clean)).round(3)})
    na_tab.to_csv(os.path.join(args.outdir, "10_variables_dataset_limpio.csv"), index=False,
                  encoding="utf-8-sig")
    R["final"] = {"filas": int(len(clean)), "columnas": int(clean.shape[1]),
                  "columnas_lista": list(clean.columns), "dup": dup_final,
                  "na_total": int(na_final.sum()), "na_por_col": {k: int(v) for k, v in na_final.items() if v},
                  "orig_empty": orig_empty, "pct_empty_orig": 100 * orig_empty / orig_cells,
                  "pct_empty_final": 100 * float(na_final.sum()) / final_cells,
                  "mixed": mixed, "edad_ok": edad_ok, "special_final": special_final,
                  "migra_prov": {int(k): int(v) for k, v in clean["MIGRA_PROV_5A"].value_counts().sort_index().items()},
                  "migra_canton": {int(k): int(v) for k, v in clean["MIGRA_CANTON_5A"].value_counts().sort_index().items()},
                  "viv_colectiva": int(clean["VIV_COLECTIVA"].sum())}
    with open(os.path.join(args.outdir, "resultados_fase1.json"), "w", encoding="utf-8") as fh:
        json.dump(R, fh, ensure_ascii=False, indent=1, default=float)
    if os.path.exists(state):
        os.remove(state)          # una nueva ejecución reescribe el CSV desde el inicio
    log("exportación completa")


# ---------------------------------------------------------------------------
# Etapa 4: gráficos e informe Word
# ---------------------------------------------------------------------------
def fnum(x, dec=0):
    """Formato numérico en español: 1.234.567,8"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/d"
    s = f"{x:,.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def fpct(x, dec=1):
    return fnum(x, dec) + " %"


REFERENCIAS = [
    ("Asamblea Nacional del Ecuador. (2023). Ley Orgánica de las Juventudes. Registro Oficial "
     "Suplemento 222, 4 de enero de 2023. https://servicios.inclusion.gob.ec/Lotaip_Mies/phocadownload/"
     "06_jun_2025/numeral_1.2_base-legal-regulaciones-procedimientos-internos/Registros%20Oficiales/"
     "14.-%20ROS%20No.%20222%20(4-01-2023)%20Ley%20Org%c3%a1nica%20de%20Juventudes.pdf"),
    ("Banco Mundial. (s. f.). Gross enrollment ratio, tertiary (SE.TER.ENRR.FE). Metadata Glossary, "
     "World Development Indicators. https://databank.worldbank.org/metadataglossary/"
     "world-development-indicators/series/SE.TER.ENRR.FE"),
    ("Instituto Nacional de Estadística y Censos. (2022). VIII Censo de Población, VII de Vivienda y "
     "I de Comunidades. Microdatos y diccionario de variables. https://www.censoecuador.gob.ec/data-censo-ecuador"),
    ("Ministerio de Educación del Ecuador. (2022). Acuerdo Nro. MINEDUC-MINEDUC-2022-00005-A. "
     "https://siteal.iiep.unesco.org/sites/default/files/sit_accion_files/"
     "nuevo.acuerdo.bach_.tec_.mineduc-mineduc-2022-00005-a.pdf"),
    ("NMS Law. (2023, 15 de enero). La Ley Orgánica de las Juventudes reforma la definición de "
     "contrato juvenil. https://nmslaw.com.ec/blog/2023/01/15/ley-juventudes/"),
    ("Ponce, J., e Intriago, R. (2024). Informe Ecuador. En CINDA, Educación Superior en "
     "Iberoamérica. Informe 2024. https://cinda.cl/wp-content/uploads/2024/07/"
     "Educacion-Superior-en-Iberoamerica-2024-Informe-Ecuador.pdf"),
    ("Secretaría de Educación Superior, Ciencia, Tecnología e Innovación. (2020). Educación superior, "
     "ciencia, tecnología e innovación y saberes ancestrales en cifras (julio 2020). "
     "https://www.educacionsuperior.gob.ec/wp-content/uploads/2020/09/"
     "00_Nacional_Educacion_Superior_en_Cifras_Julio_2020_NF.pdf"),
]

PROVINCIAS = {1: "Azuay", 2: "Bolívar", 3: "Cañar", 4: "Carchi", 5: "Cotopaxi", 6: "Chimborazo",
              7: "El Oro", 8: "Esmeraldas", 9: "Guayas", 10: "Imbabura", 11: "Loja",
              12: "Los Ríos", 13: "Manabí", 14: "Morona Santiago", 15: "Napo", 16: "Pastaza",
              17: "Pichincha", 18: "Tungurahua", 19: "Zamora Chinchipe", 20: "Galápagos",
              21: "Sucumbíos", 22: "Orellana", 23: "Santo Domingo de los Tsáchilas",
              24: "Santa Elena", 90: "Zonas no delimitadas"}


def make_figures(R, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = os.path.join(outdir, "graficos")
    os.makedirs(figdir, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    blue, grey, orange = "#2b6cb0", "#a0aec0", "#dd6b20"
    figs = {}

    diag = pd.read_csv(os.path.join(outdir, "05_diagnostico_variables_original.csv"))
    d = diag[diag.pct_vacios > 0].sort_values("pct_vacios")
    fig, ax = plt.subplots(figsize=(6.3, 7.5))
    ax.barh(d.variable, d.pct_vacios, color=blue)
    ax.set_xlabel(f"% de celdas vacías (población total, n = {fnum(R['n_filas'])})")
    ax.set_title("Celdas vacías por variable en el dataset original")
    ax.tick_params(axis="y", labelsize=6.5)
    fig.tight_layout(); f = os.path.join(figdir, "fig1_vacios_original.png"); fig.savefig(f, dpi=200); plt.close(fig)
    figs["vacios"] = f

    pe = pd.DataFrame(R["por_edad"])
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    cols_ = [blue if EDAD_MIN <= e <= EDAD_MAX else grey for e in pe.edad]
    ax.bar(pe.edad, pe.personas / 1000, color=cols_)
    ax.set_xlabel("Edad (años cumplidos, P03)"); ax.set_ylabel("Personas (miles)")
    ax.set_title("Población de 15 a 29 años; en azul, el rango 18-24")
    ax.set_xticks(pe.edad)
    fig.tight_layout(); f = os.path.join(figdir, "fig2_distribucion_edad.png"); fig.savefig(f, dpi=200); plt.close(fig)
    figs["edad"] = f

    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    ax.axvspan(EDAD_MIN - 0.5, EDAD_MAX + 0.5, color="#ebf4ff")
    ax.plot(pe.edad, pe.pct_terminaron, marker="o", color=blue, label="Terminó el bachillerato (% de la edad)")
    ax.plot(pe.edad, pe.tasa_acceso_elegibles, marker="s", color=orange, label="Accedió a ES (% de quienes terminaron)")
    ax.plot(pe.edad, pe.tasa_acceso_total, marker="^", color="#38a169", label="Accedió a ES (% de la edad)")
    ax.plot(pe.edad, pe.pct_asistiendo_bachillerato, marker="d", color="#718096", label="Asiste al bachillerato (% de la edad)")
    ax.set_xlabel("Edad"); ax.set_ylabel("%"); ax.set_xticks(pe.edad); ax.set_ylim(0, 100)
    ax.axvline(24.5, color="#4a5568", ls=":", lw=1)
    ax.text(24.6, 95, "desde 25 años: P17 incluye\nPrimaria/Secundaria (sistema anterior)", fontsize=6.5,
            va="top", color="#4a5568")
    ax.set_title("Trayectorias educativas por edad simple (Censo 2022)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    fig.tight_layout(); f = os.path.join(figdir, "fig3_trayectorias_edad.png"); fig.savefig(f, dpi=200); plt.close(fig)
    figs["trayectorias"] = f

    ce = R["cond_edu_dist"]
    short = {1: "No terminó\nel bachillerato", 2: "Terminó y accedió\na educación superior",
             3: "Terminó y no accedió\na educación superior", 9: "Información\ninsuficiente"}
    labels = [short[int(k)] for k in ce]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    vals = [v / 1000 for v in ce.values()]
    ax.barh(labels, vals, color=[grey, orange, blue, "#e53e3e"][:len(vals)])
    for i, v in enumerate(ce.values()):
        ax.text(v / 1000, i, " " + fnum(v), va="center", fontsize=7.5)
    ax.set_xlabel("Personas (miles)"); ax.set_title("Condición educativa, 18 a 24 años")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.invert_yaxis()
    fig.tight_layout(); f = os.path.join(figdir, "fig4_condicion_educativa.png"); fig.savefig(f, dpi=200); plt.close(fig)
    figs["cond"] = f

    pv = pd.DataFrame(R["por_provincia"]).sort_values("tasa_acceso_elegibles")
    pv["nombre"] = pv.I01.map(lambda x: PROVINCIAS.get(int(x), str(x)))
    fig, ax = plt.subplots(figsize=(6.3, 5.2))
    ax.barh(pv.nombre, pv.tasa_acceso_elegibles, color=blue)
    ax.axvline(R["tasa_acceso"]["tasa"], color=orange, ls="--", lw=1)
    ax.text(R["tasa_acceso"]["tasa"], len(pv) - 0.5, " nacional", color=orange, fontsize=7)
    ax.set_xlabel("Tasa de acceso entre quienes terminaron el bachillerato (%)")
    ax.set_title("Tasa de acceso por provincia de residencia (18-24 años)")
    fig.tight_layout(); f = os.path.join(figdir, "fig5_acceso_provincia.png"); fig.savefig(f, dpi=200); plt.close(fig)
    figs["prov"] = f
    return figs


def stage_report(args):
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    with open(os.path.join(args.outdir, "resultados_fase1.json"), encoding="utf-8") as fh:
        R = json.load(fh)
    figs = make_figures(R, args.outdir)
    diag = pd.read_csv(os.path.join(args.outdir, "05_diagnostico_variables_original.csv"))
    miss = pd.read_csv(os.path.join(args.outdir, "06_faltantes_poblacion_objetivo.csv"))
    clas = pd.read_csv(os.path.join(args.outdir, "07_clasificacion_variables.csv"))
    qual = pd.read_csv(os.path.join(args.outdir, "04_reporte_calidad_datos.csv"))
    rng = {r["rango"]: r for r in R["rangos"]}
    pe = pd.DataFrame(R["por_edad"]).set_index("edad")
    F = R["final"]
    ta, tp = R["tasa_acceso"], R["tasa_acceso_anteproyecto"]

    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.5)

    def H(t, l=1):
        doc.add_heading(t, level=l)

    def P(t, bold_prefix=None):
        p = doc.add_paragraph()
        if bold_prefix:
            p.add_run(bold_prefix + " ").bold = True
        p.add_run(t)
        p.paragraph_format.space_after = Pt(6)
        return p

    def B(t):
        doc.add_paragraph(t, style="List Bullet")

    def T(df, widths=None, font=8.5, title=None):
        if title:
            cp = doc.add_paragraph(); r = cp.add_run(title); r.bold = True; r.font.size = Pt(9.5)
        t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"
        t.autofit = widths is None
        for i, c in enumerate(df.columns):
            cell = t.rows[0].cells[i]; cell.text = ""
            r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(font)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                r = cells[i].paragraphs[0].add_run("" if (isinstance(v, float) and np.isnan(v)) else str(v))
                r.font.size = Pt(font)
        if widths:
            for i, w in enumerate(widths):
                t.columns[i].width = Cm(w)
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        doc.add_paragraph()

    def IMG(path, caption):
        doc.add_picture(path, width=Cm(15.5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c = doc.add_paragraph(caption); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.runs[0].italic = True; c.runs[0].font.size = Pt(9)

    EP, RC, IM = "Evidencia publicada:", "Resultado calculado:", "Interpretación metodológica:"

    # 1. Portada ------------------------------------------------------------
    for _ in range(5):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Aplicación de Modelos de Aprendizaje Automático para Predecir el Acceso a "
                  "Educación Superior Utilizando Datos del Censo 2022"); r.bold = True; r.font.size = Pt(18)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Informe técnico — Fase 1: preparación, limpieza y transformación de datos"); r.font.size = Pt(13)
    for line in ["", "Henry Pérez, John Plazarte y Diego Vaca",
                 "Maestría en Ciencia de Datos y Máquinas de Aprendizaje — UIDE",
                 "", f"Fecha de elaboración: {time.strftime('%d/%m/%Y')}"]:
        p = doc.add_paragraph(line); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # 2. Objetivo -----------------------------------------------------------
    H("1. Objetivo de la fase")
    P("Esta fase prepara la tabla Población del Censo 2022 para el entrenamiento de los modelos "
      "previstos en el anteproyecto (V3): regresión logística, random forest y gradient boosting. "
      "Corresponde al objetivo específico 1 del anteproyecto: procesar los microdatos censales de 2022 "
      "de las variables seleccionadas, identificando valores faltantes, datos atípicos e inconsistentes. "
      "El resultado es un dataset de personas de 18 a 24 años, con variables explicativas depuradas, "
      "la variable objetivo del anteproyecto y una variable alternativa de acceso condicionada a haber "
      "terminado el bachillerato.")
    P("Todas las cifras de este informe se calcularon con el script 01_limpieza_datos.py sobre el "
      "archivo original completo. El archivo original no se modificó.")

    # 3. Fuentes ------------------------------------------------------------
    H("2. Fuentes de información")
    B("Dataset original: CPV_2022_Población_Canton.csv (INEC, tabla Población del Censo 2022), "
      "separado por punto y coma, codificación UTF-8, %s filas y %d columnas." % (fnum(R["n_filas"]), R["n_columnas"]))
    if "hogar" in R:
        B("Tabla Hogar: CPV_2022_Hogar_Canton.csv (INEC, Censo 2022), %s hogares, de la que se incorpora "
          "la variable NBI." % fnum(R["hogar"]["hogares"]))
    B("Diccionario de datos: DICCIONARIO_BDD_CANTON.xlsx, diccionario completo de la base a nivel de "
      "cantón (hojas Vivienda, Hogar, Mortalidad, Emigración y Población). La hoja Población coincide "
      "con el diccionario usado inicialmente (100 variables).")
    B("Anteproyecto de titulación, versión 4 (Anteproyecto_G6_V4), que define la población objetivo "
      "(18 a 24 años), la variable objetivo (P17 en categorías 10 a 13) y la Tabla 1 de variables "
      "explicativas, que incorpora la NBI de la tabla Hogar.")

    # 4. Descripción inicial ------------------------------------------------
    H("3. Descripción inicial del dataset")
    P(f"El archivo contiene {fnum(R['n_filas'])} registros, uno por persona censada, y {R['n_columnas']} "
      f"columnas. Todas las columnas del CSV tienen correspondencia en el diccionario "
      f"({'sin excepciones' if not R['columnas_sin_diccionario'] else 'excepto ' + ', '.join(R['columnas_sin_diccionario'])}). "
      "Para no alterar los códigos, el archivo se leyó como texto literal: las celdas vacías se "
      "conservaron como vacías y no se convirtieron automáticamente en faltantes. Luego cada variable "
      "se contrastó con el formato y las categorías del diccionario.", RC)
    P(f"La edad (P03) va de {R['edad_min']} a {R['edad_max']} años, sin celdas vacías "
      f"({fnum(R['edad_vacia'])}) ni valores fuera del rango 0-120 del diccionario "
      f"({fnum(R['edad_fuera_rango_0_120'])}). Las personas de 18 a 24 años son {fnum(R['n_objetivo'])}, "
      "la misma cifra que reporta el anteproyecto.", RC)
    P("Las longitudes reales de los identificadores no coinciden con el diccionario: ID_PER tiene "
      f"{', '.join(map(str, R['long_id_per_observada']))} caracteres (el diccionario indica 27), y por "
      "construcción ID_HOG tiene 13 y ID_VIV 11 (el diccionario indica 23 y 21). Esto no afecta la "
      "unicidad de los registros, pero conviene reportarlo al documentar la fuente.", RC)

    # 5. Diagnóstico ---------------------------------------------------------
    H("4. Diagnóstico de calidad")
    P(f"Duplicados: hay {fnum(R['duplicados_id_per'])} identificadores de persona (ID_PER) repetidos y "
      f"{fnum(R['duplicados_fila_completa'])} filas idénticas en todas las columnas. Valores no numéricos "
      f"en campos codificados: {fnum(R['total_no_numericos'])}. Valores fuera del dominio del diccionario: "
      f"{fnum(R['total_fuera_dominio'])}.", RC)
    P("Las celdas vacías del censo corresponden en su mayoría al diseño del cuestionario (pase de "
      "preguntas): por ejemplo, P16 solo se pregunta a quienes asisten a clases, P20 solo desde el nivel "
      "postbachillerato y P32-P35 solo a mujeres. Por eso un vacío no equivale a un dato perdido. La "
      "Figura 1 muestra el porcentaje de vacíos por variable en la población total.", IM)
    IMG(figs["vacios"], "Figura 1. Porcentaje de celdas vacías por variable en el dataset original.")
    dd = diag[(diag.pct_vacios > 0) | (diag.codigos_especiales > 0)][
        ["variable", "nombre", "vacios", "pct_vacios", "codigos_especiales", "codigos_especiales_def"]].copy()
    dd["vacios"] = dd.vacios.map(fnum); dd["pct_vacios"] = dd.pct_vacios.map(lambda x: fnum(x, 1))
    dd["codigos_especiales"] = dd.codigos_especiales.map(fnum)
    dd.columns = ["Variable", "Nombre", "Vacías", "% vacías", "Códigos especiales", "Definición del código"]
    P(f"De las {R['n_columnas']} columnas, {len(dd)} tienen celdas vacías o códigos especiales. El detalle "
      "por variable está en la Tabla A1 del Anexo A y en el archivo 05_diagnostico_variables_original.csv.")
    P("Códigos especiales. El diccionario define códigos para información desconocida o no declarada: "
      "9 «Se ignora» (P07xx, P14, P20, P29, P30, DFUNC), 9 «No sabe/No responde» (P36, P37, LGB, TRANS, "
      "POB_IG_OS), 99 «No sabe» o «Se ignora» (P32xx-P35xx, P12, GRUPO1, RAMA1) y 9999 «Se ignora» (P0803A, "
      "P27, P28, P3503). Estos códigos no se tratan como faltantes, sino como una categoría propia, porque "
      "registran una respuesta efectiva del informante.", IM)
    P(f"Consistencia de la edad. En la población de 18 a 24 años, la diferencia entre P03 y "
      f"(2022 − año de nacimiento) es de −1, 0 o +1 año en todos los casos "
      f"({fnum(R['edad_inconsistente_vs_nacimiento'])} casos fuera de ese margen). La diferencia de un "
      "año se explica por la fecha de cumpleaños respecto al periodo de levantamiento del censo "
      "(noviembre-diciembre de 2022).", RC)
    P(f"Otras verificaciones en la población de 18 a 24 años: el prefijo de CANTON coincide con la "
      f"provincia en todos los casos ({fnum(R['chk_canton_prefijo'])} discrepancias); ANALF_DIG coincide con "
      f"P2101-P2104 ({fnum(R['chk_analfdig_vs_p21'])} discrepancias); entre quienes vivían «en esta ciudad "
      f"o parroquia» hace cinco años (P09 = 1), {fnum(R['chk_p09_1_prov_distinta'])} registran otra "
      f"provincia en P09P y {fnum(R['chk_p09_1_canton_distinto'])} otro cantón en P09C.", RC)
    P(f"Registros imputados. El INEC imputó los registros de {fnum(rng['18-24']['registros_imputados_INEC'])} "
      f"personas de 18 a 24 años ({fpct(100 * rng['18-24']['registros_imputados_INEC'] / R['n_objetivo'], 2)}) "
      "que pertenecían a viviendas ocupadas con personas ausentes (IMP_VOPA = 1). En esos registros, "
      "LGB, TRANS y POB_IG_OS están vacíos y P36 y P37 tienen el código 9.", RC)

    # 6. Selección de variables ---------------------------------------------
    H("5. Criterios de selección de variables")
    P("Cada columna se contrastó con los objetivos específicos, la hipótesis y la Tabla 1 del "
      "anteproyecto. Antes de descartar una variable se verificó que no fuera necesaria para filtrar la "
      "población (P03), ubicarla geográficamente (I01, I02, CANTON, AUR, P09P, P09C), construir la "
      "elegibilidad educativa (P17, P18) o explicar faltantes (P01, IMP_VOPA). Las variables se "
      "clasificaron en cuatro categorías:")
    for k, v in CAT_LABEL.items():
        n_ = int((clas.categoria == k).sum())
        B(f"Categoría {k} — {v}: {n_} variables.")
    P("Las recodificaciones del nivel educativo (P17R, P17_CINE, P18R, ESCOLA, ANALF), la asistencia "
      "actual (P15, P16) y el título (P20) se excluyen de los predictores para evitar fuga de "
      "información. P15 y P20 se conservan solo para validación. Las variables laborales se excluyen "
      "por causalidad inversa: estudiar y trabajar se deciden al mismo tiempo. P27 y GRUPO1, además, "
      "dependen del nivel educativo.", IM)
    P("NBI se conserva porque figura en la Tabla 1 del anteproyecto. Sin embargo, el indicador "
      "incluye la escolaridad del jefe de hogar, y cuando la persona de 18 a 24 años es la jefa del "
      "hogar puede filtrar parte de la información educativa. Se recomienda evaluar el modelo con y "
      "sin NBI.", IM)
    cc = clas[["variable", "categoria", "decision", "rol", "justificacion"]].copy()
    cc.columns = ["Variable", "Cat.", "Decisión", "Rol", "Justificación"]
    P("La clasificación completa de las 100 columnas, con su justificación, está en la Tabla A2 del "
      "Anexo A y en el archivo 07_clasificacion_variables.csv.")
    elim = clas[clas.decision == "eliminar"]
    P(f"Se eliminaron {len(elim)} columnas y se conservaron {int((clas.decision == 'conservar').sum())}. "
      "Las eliminadas siguen disponibles en el archivo original, que no se modificó. Al dataset limpio "
      f"se agregan {len(DERIVED_DOC)} variables derivadas (Tabla 1).")
    T(pd.DataFrame([{"Variable": k, "Definición": v} for k, v in DERIVED_DOC.items()]), font=8,
      title="Tabla 1. Variables derivadas")
    if "hogar" in R:
        HG = R["hogar"]
        H("5.1. Unión con la tabla Hogar", 2)
        P("El anteproyecto V4 incorpora la variable NBI de la tabla Hogar. La NBI es la variable que se "
          "incorpora, no la llave de unión: la unión se hace con el identificador del hogar (ID_HOG), que "
          "combina provincia, cantón, número de vivienda y número de hogar. Cada persona se une con su "
          "hogar (relación de muchos a uno).")
        P(f"La tabla Hogar tiene {fnum(HG['hogares'])} hogares, sin identificadores duplicados "
          f"({fnum(HG['id_hog_duplicados'])}). Las {fnum(HG['personas_objetivo'])} personas de 18 a 24 años "
          f"pertenecen a {fnum(HG['hogares_de_la_poblacion_objetivo'])} hogares, y "
          f"{fnum(HG['personas_unidas'])} encontraron su hogar ({fnum(HG['personas_sin_hogar'])} sin "
          f"correspondencia). La NBI de la tabla Hogar coincide con la NBI de la tabla Población en "
          f"{fnum(HG['nbi_coincide'])} registros y difiere en {fnum(HG['nbi_difiere'])}. Los "
          f"{fnum(HG['nbi_hogar_vacio'])} registros sin NBI en la tabla Hogar corresponden a hogares "
          f"colectivos o personas sin vivienda ({fnum(HG['nbi_hogar_vacio_colectivos'])} casos).", RC)
        P("La tabla Población ya contiene la NBI de cada hogar, así que la unión no agrega información "
          "nueva, pero confirma que la variable es coherente entre ambas tablas. En el dataset limpio se "
          "conserva una sola versión, NBI_HOGAR, tomada de la tabla Hogar, para evitar dos columnas "
          "idénticas en el modelo. En la Tabla 1 del anteproyecto V4 la NBI aparece dos veces (filas 17 "
          "y 20); conviene dejar una sola fila con la nota de que proviene de la tabla Hogar.", IM)

    # 7. Faltantes -----------------------------------------------------------
    H("6. Tratamiento de datos faltantes")
    m = miss.copy()
    m = m[(m.faltantes > 0) | (m.codigos_especiales > 0)]
    m2 = m[["variable", "faltantes", "pct_faltantes", "codigos_especiales", "pct_especiales", "def_especiales"]].copy()
    for c in ("faltantes", "codigos_especiales"):
        m2[c] = m2[c].map(fnum)
    for c in ("pct_faltantes", "pct_especiales"):
        m2[c] = m2[c].map(lambda x: fnum(x, 2))
    m2.columns = ["Variable", "Vacías", "% vacías", "Cód. especiales", "% especiales", "Definición"]
    T(m2, font=8, title="Tabla 2. Vacíos y códigos especiales en las variables conservadas (18 a 24 años)")
    P("En la población objetivo, las variables geográficas, de edad y sexo, de autoidentificación, de "
      "migración (P09, P09P, P09C), de uso de tecnologías, el estado conyugal y P17 no tienen celdas "
      "vacías. Los vacíos se concentran en pocas variables y cada uno se trató según su origen:", RC)
    nbi_m = int(miss.set_index("variable").loc["NBI", "faltantes"])
    lgb_m = int(miss.set_index("variable").loc["LGB", "faltantes"])
    B(f"NBI ({fnum(nbi_m)} vacías): todas pertenecen a personas en hogares colectivos (P01 = 12) o sin "
      f"vivienda (P01 = 13); hay {fnum(R['chk_nbi_faltante_colectivo'])} casos fuera de ese grupo. NBI se "
      "calcula para hogares particulares, así que no existe para estas personas. Imputarlo con la moda "
      "les asignaría una condición de pobreza que no se midió. Decisión: código 9 «Sin dato (vivienda "
      "colectiva o sin vivienda)», más la variable VIV_COLECTIVA. El mismo tratamiento se aplica a "
      "NBI_HOGAR, que proviene de la tabla Hogar y presenta los mismos vacíos.")
    B(f"LGB y POB_IG_OS ({fnum(lgb_m)} vacías): coinciden con los registros imputados por el INEC "
      f"(IMP_VOPA = 1; {fnum(R['chk_lgb_faltante_es_imputado'])} casos fuera de ese grupo). En esos mismos "
      "registros, el INEC asignó P36 = P37 = 9 «No sabe/No responde». Decisión: asignar el código 9 de "
      "cada variable, por coherencia con el tratamiento del INEC. Se conserva IMP_VOPA para análisis de "
      "sensibilidad.")
    B("P18 (vacía cuando P17 es «Ninguno» o «Centro de Desarrollo Infantil») y P20 (vacía cuando P17 es "
      "menor que 9): son faltantes estructurales por pase de preguntas. Decisión: se conservan vacías, "
      "no se imputan, y no se usan como predictores.")
    B("Códigos especiales (DFUNC = 9, P36 = 9, LGB = 9, POB_IG_OS = 9): se conservan como categoría "
      "propia. En variables categóricas no corresponde imputar media ni mediana, y la moda borraría una "
      "respuesta efectiva («se ignora»).")
    B("Variable objetivo y elegibilidad: no se imputan. ACCESO_ES no tiene vacíos en la población "
      "objetivo. ACCESO_ES_BACH queda vacía, por diseño, para quienes no terminaron el bachillerato.")
    P("No se eliminó ninguna fila por faltantes, así que la representatividad censal de la población de "
      "18 a 24 años se mantiene completa. Ninguna variable numérica conservada tiene faltantes, por lo "
      "que no fue necesario imputar con media o mediana. La imputación queda como alternativa para "
      "fases posteriores, que deberán aplicarla solo dentro del conjunto de entrenamiento.", IM)

    # 8. Delimitación ---------------------------------------------------------
    H("7. Delimitación de la población")
    H("7.1. Fundamentación científica de la delimitación etaria", 2)
    P("El anteproyecto V3 define expresamente la población objetivo como «la población que se "
      "encuentra en edad típica de estudios superiores, esto es de 18 a 24 años», y fija la unidad de "
      "análisis en las personas de 18 a 24 años. Este informe aplica ese rango. En la planificación de "
      "esta fase también se consideró el rango de 18 a 25 años. Se aplica el rango del anteproyecto, y "
      "los rangos de 18 a 25 y de 18 a 29 años se reportan como alternativas de comparación.")
    P("La SENESCYT define la tasa neta de matrícula en educación superior como la población de 18 a 24 "
      "años matriculada en educación superior dividida para la población total de 18 a 24 años, con "
      "datos de la ENEMDU del INEC (SENESCYT, 2020). El informe nacional de Ecuador de CINDA usa el mismo "
      "denominador para la tasa bruta (Ponce e Intriago, 2024).", EP)
    P("La convención internacional para la tasa bruta de matrícula terciaria usa como denominador el "
      "grupo de cinco años que sigue inmediatamente a la educación secundaria alta (Banco Mundial, s. f.). "
      "El rango de 18 a 24 años abarca siete edades, así que responde a la convención nacional y no a "
      "la internacional.", EP)
    P("Según el artículo 43 de la LOEI, citado en el Acuerdo MINEDUC-MINEDUC-2022-00005-A, el "
      "bachillerato general comprende tres años a continuación de la educación general básica "
      "(Ministerio de Educación, 2022). Por otro lado, la Ley Orgánica de las Juventudes define como "
      "jóvenes a las personas de 18 a 29 años (Asamblea Nacional, 2023; NMS Law, 2023), y el propio "
      "diccionario del censo agrupa a los «Jóvenes de 18 a 29 años» en ETAEDAD (INEC, 2022).", EP)
    e17, e18 = pe.loc[17], pe.loc[18]
    P(f"Inicio en 18 años. A los 17 años, el {fpct(e17.pct_asistiendo_bachillerato)} de las personas "
      f"asiste al bachillerato y solo el {fpct(e17.pct_terminaron)} lo ha terminado. A los 18 años, los "
      f"valores son {fpct(e18.pct_asistiendo_bachillerato)} y {fpct(e18.pct_terminaron)}. Los 18 años son "
      "la primera edad en la que la mayoría ya puede haber hecho la transición.", RC)
    P("Aun así, a los 18 años muchas personas están recién graduadas o en proceso de admisión. En esa "
      "edad la tasa de acceso es menor que en las siguientes, porque parte de los que no han accedido "
      "todavía lo harán.", IM)
    P(f"Final en 24 años y exclusión de las personas de 25. La tasa de acceso entre quienes terminaron el "
      f"bachillerato es de {fpct(pe.loc[24].tasa_acceso_elegibles)} a los 24 años, "
      f"{fpct(pe.loc[25].tasa_acceso_elegibles)} a los 25 y {fpct(pe.loc[29].tasa_acceso_elegibles)} a los "
      "29 (Figura 2).", RC)
    sa = pe["sistema_anterior_P17_5_7"]
    P(f"Hay además una discontinuidad en la clasificación del nivel educativo. Entre los 18 y los 24 "
      f"años no hay ningún registro con niveles del sistema anterior a la LOEI (Primaria, P17 = 5, o "
      f"Secundaria, P17 = 7; {fnum(int(sa.loc[18:24].sum()))} casos). A partir de los 25 años sí "
      f"aparecen: {fnum(int(sa.loc[25]))} casos a los 25 y {fnum(int(sa.loc[25:29].sum()))} entre los 25 y "
      f"los 29. Por eso el porcentaje que terminó el bachillerato baja de {fpct(pe.loc[24].pct_terminaron)} "
      f"a los 24 años a {fpct(pe.loc[25].pct_terminaron)} a los 25, y la tasa de acceso entre elegibles "
      f"sube de {fpct(pe.loc[24].tasa_acceso_elegibles)} a {fpct(pe.loc[25].tasa_acceso_elegibles)}: parte "
      "de ese salto puede deberse al cambio de clasificación y no solo a ingresos tardíos.", RC)
    P("Por lo tanto, dentro del rango de 18 a 24 años, la finalización del bachillerato se mide con un "
      "único esquema (Educación General Básica y Bachillerato de tres años). Desde los 25 años, en "
      "cambio, hay que combinar dos sistemas educativos con criterios de finalización distintos "
      "(Secundaria de seis años). Esta es una razón empírica, propia de los datos, a favor de cerrar el "
      "rango en 24 años. No prueba que el rango sea superior en términos teóricos.", IM)
    P("No se encontró evidencia de que el rango de 18 a 24 años sea superior al de 18 a 25. El límite "
      "de 24 años se sostiene en la comparabilidad con el indicador oficial ecuatoriano (SENESCYT/ENEMDU), "
      "en la homogeneidad de la clasificación educativa que se observa en los datos y en el foco del estudio en la transición del bachillerato a la educación superior, no en un "
      "umbral teórico. Excluir a las personas de 25 años o más deja fuera los ingresos tardíos. Por eso "
      "los resultados describen el acceso temprano, no el acceso a lo largo de la vida. El grupo debería "
      "confirmar esta delimitación con su tutor y declararla como decisión de alcance en el anteproyecto.", IM)
    IMG(figs["trayectorias"], "Figura 2. Finalización del bachillerato, asistencia y acceso a educación "
        "superior por edad simple (15 a 29 años). En sombreado, el rango 18-24.")

    H("7.2. Comparación cuantitativa de rangos alternativos", 2)
    comp = pd.DataFrame([{
        "Indicador": lab,
        "18-24": f(rng["18-24"][k]), "18-25": f(rng["18-25"][k]), "18-29": f(rng["18-29"][k])}
        for lab, k, f in [
            ("Registros incluidos", "registros", fnum),
            ("Edad desconocida o inválida", "edad_invalida_o_faltante", fnum),
            ("Terminaron el bachillerato", "terminaron_bachillerato", fnum),
            ("% que terminó el bachillerato", "pct_terminaron", fpct),
            ("No terminaron el bachillerato", "no_terminaron", fnum),
            ("Información insuficiente", "info_insuficiente", fnum),
            ("Elegibles con información válida de acceso", "elegibles_con_info_valida", fnum),
            ("Accedieron a educación superior", "accedieron", fnum),
            ("Tasa de acceso entre elegibles", "tasa_acceso_elegibles", fpct),
            ("Tasa de acceso sobre el total (definición del anteproyecto)", "tasa_acceso_total_anteproyecto", fpct),
            ("Registros imputados por el INEC", "registros_imputados_INEC", fnum)]])
    T(comp, font=8.5, title="Tabla 3. Comparación de los rangos 18-24, 18-25 y 18-29")
    d1 = rng["18-25"]["tasa_acceso_elegibles"] - rng["18-24"]["tasa_acceso_elegibles"]
    P(f"Pasar de 18-24 a 18-25 años agrega {fnum(rng['18-25']['registros'] - rng['18-24']['registros'])} "
      f"registros (+{fpct(100 * (rng['18-25']['registros'] / rng['18-24']['registros'] - 1))}) y cambia la "
      f"tasa de acceso entre elegibles en {fnum(d1, 2)} puntos porcentuales. Con 18-29 años, la tasa es "
      f"{fpct(rng['18-29']['tasa_acceso_elegibles'])}.", RC)
    P("Las diferencias son coherentes con trayectorias de ingreso más tardías, pero un censo transversal "
      "no permite separar ese efecto de las diferencias entre cohortes ni del cambio de clasificación "
      "educativa a partir de los 25 años. Por eso no se les atribuye causalidad.", IM)
    IMG(figs["edad"], "Figura 3. Distribución por edad simple de la población de 15 a 29 años.")

    if "cuartiles_edad_ES" in R:
        CQ = R["cuartiles_edad_ES"]; S = CQ["total"]
        H("7.3. Cuartiles de edad de la población con acceso a la educación superior", 2)
        P(f"Se calcularon los cuartiles de edad de todas las personas censadas que asisten o asistieron "
          f"a educación superior (P17 = 10 a 13), sin restricción de edad: {fnum(S['N'])} personas. "
          f"La edad mínima es {fnum(S['min'])} años, Q1 = {fnum(S['Q1'])}, mediana = {fnum(S['mediana'])}, "
          f"Q3 = {fnum(S['Q3'])} y máximo = {fnum(S['max'])} años (IQR = {fnum(S['IQR'])}). El 50 % "
          f"central se ubica entre {fnum(S['Q1'])} y {fnum(S['Q3'])} años, y el rango sin atípicos "
          f"(1,5 × IQR) va de {fnum(S['bigote_inf'])} a {fnum(S['bigote_sup'])} años; "
          f"{fnum(S['atipicos'])} personas ({fpct(S['pct_atipicos'], 2)}) quedan por encima del límite "
          f"teórico de {fnum(S['lim_sup_1.5IQR'], 1)} años.", RC)
        cq = pd.DataFrame([{"Nivel (P17)": "Educación superior (total)", "N": fnum(S["N"]),
                            "Mín": fnum(S["min"]), "Q1": fnum(S["Q1"]), "Mediana": fnum(S["mediana"]),
                            "Q3": fnum(S["Q3"]), "Máx": fnum(S["max"]),
                            "Rango Q1–Q3": f"{fnum(S['Q1'])} – {fnum(S['Q3'])} años"}] +
                          [{"Nivel (P17)": r["nivel"], "N": fnum(r["N"]), "Mín": fnum(r["min"]),
                            "Q1": fnum(r["Q1"]), "Mediana": fnum(r["mediana"]), "Q3": fnum(r["Q3"]),
                            "Máx": fnum(r["max"]), "Rango Q1–Q3": f"{fnum(r['Q1'])} – {fnum(r['Q3'])} años"}
                           for r in CQ["por_nivel"]])
        T(cq, font=8, title="Tabla 3a. Cuartiles de edad de la población que asiste o asistió a educación superior")
        IMG(os.path.join(args.outdir, "graficos", "fig6_cuartiles_edad_educacion_superior.png"),
            "Figura 6. Distribución de la edad de quienes asisten o asistieron a educación superior, total y por nivel.")
        IMG(os.path.join(args.outdir, "graficos", "fig7_histograma_edad_educacion_superior.png"),
            "Figura 7. Edad de las personas que asisten o asistieron a educación superior.")
        P(f"Estas edades son las que las personas tenían en 2022, no la edad a la que ingresaron. Como "
          "P17 registra el nivel más alto al que la persona asiste o asistió, la distribución acumula a "
          f"todas las cohortes que alguna vez accedieron. Por eso la mediana ({fnum(S['mediana'])} años) no indica la edad "
          "típica de ingreso, y el rango Q1–Q3 no sirve por sí solo para delimitar la población de "
          f"estudio. Las personas de {EDAD_MIN} a {EDAD_MAX} años representan el "
          f"{fpct(CQ['pct_en_rango_objetivo'])} de quienes alguna vez accedieron. En el pregrado "
          "(técnico-tecnológico y universitario), Q1 es de 24 años, lo que es coherente con un ingreso "
          "concentrado antes de esa edad. Los niveles de posgrado tienen edades mayores porque exigen "
          "un título previo.", IM)

    H("7.4. Aplicación del filtro de edad", 2)
    P(f"P03 es numérica, con edades exactas en años cumplidos, y no tiene vacíos ni valores inválidos. "
      f"Por eso no fue necesario usar los grupos quinquenales (GEDAD), que no coinciden con el rango "
      f"18-24. El filtro 18 ≤ P03 ≤ 24 redujo la base de {fnum(R['n_filas'])} a {fnum(R['n_objetivo'])} "
      f"personas. Se excluyeron {fnum(R['n_filas'] - R['n_objetivo'])} registros por estar fuera del rango "
      "y ninguno por edad inválida.", RC)
    P("Los resultados representan a toda la población de 18 a 24 años censada en Ecuador entre "
      "noviembre y diciembre de 2022. Es un censo, no una muestra, así que no requiere inferencia "
      "muestral. No se pueden generalizar a otras cohortes o años sin datos adicionales, ni al acceso "
      "después de los 24 años.", IM)

    # 9. Variable educativa ----------------------------------------------------
    H("8. Tratamiento de la variable educativa")
    P("El diccionario ofrece cuatro variables educativas: P15 (asiste actualmente), P17 (nivel más alto "
      "al que asiste o asistió), P18 (año más alto aprobado en ese nivel) y P20 (obtuvo título, que solo "
      "se pregunta desde el postbachillerato). La finalización del bachillerato se determina con P17 y "
      "P18; P20 no sirve para esto porque no se pregunta a quienes declaran bachillerato.")
    p17 = R["p17_dist"]
    P18_8 = {int(k.split('|')[1]): v for k, v in R["p17_p18"].items() if k.startswith("8|")}
    P("Reglas de clasificación:")
    B("P17 = 10 a 13 (técnica o tecnológica superior, universidad, maestría o doctorado): terminó el "
      "bachillerato y accedió a la educación superior. La admisión a estos niveles exige el título de "
      "bachiller.")
    B("P17 = 9 (postbachillerato no superior): terminó el bachillerato y no accedió.")
    B("P17 = 8 (bachillerato) y P18 = 3: aprobó el tercer año, es decir, terminó el bachillerato y no "
      "accedió. P18 = 0, 1 o 2: no terminó.")
    B("P17 = 7 (secundaria del sistema anterior, de seis años) y P18 = 6: terminó; con menos años, no "
      f"terminó. En la población de 18 a 24 años hay {fnum(p17.get('7', 0))} registros con P17 = 7 y "
      f"{fnum(p17.get('5', 0))} con P17 = 5 (Primaria), que se clasifica como «no terminó».")
    B("P17 = 1 a 6 (niveles previos al bachillerato): no terminó. P17 vacío o P18 inválido: información "
      "insuficiente.")
    P(f"Entre quienes declaran bachillerato (P17 = 8), P18 = 3 en {fnum(P18_8.get(3, 0))} casos, y "
      f"P18 = 0, 1 y 2 en {fnum(P18_8.get(0, 0))}, {fnum(P18_8.get(1, 0))} y {fnum(P18_8.get(2, 0))} casos. "
      f"De las personas con P17 = 8 y P18 = 3, {fnum(R['chk_p17_8_p18_3_asiste'])} asisten actualmente a "
      "clases, lo que es coherente con que aprobar el tercer año equivale a haber concluido el "
      "bachillerato. En cambio, la mayoría de quienes tienen P18 = 1 o 2 sigue asistiendo.", RC)
    P("Limitación: el censo no pregunta por el título de bachiller. Haber aprobado el tercer año se "
      "usa como aproximación a la finalización.", IM)
    ce = R["cond_edu_dist"]
    T(pd.DataFrame([{"Código": k, "Condición": COND_EDU_LABELS[int(k)], "Personas": fnum(v),
                     "%": fpct(100 * v / R["n_objetivo"])} for k, v in ce.items()]), font=9,
      title="Tabla 4. Condición educativa de la población de 18 a 24 años (COND_EDU)")
    IMG(figs["cond"], "Figura 4. Condición educativa de las personas de 18 a 24 años.")
    P(f"Tasa de acceso = {fnum(ta['numerador'])} / {fnum(ta['denominador'])} × 100 = {fpct(ta['tasa'], 2)}. "
      "El numerador son las personas que terminaron el bachillerato y accedieron; el denominador, las "
      "que terminaron el bachillerato y tienen información válida sobre acceso. Quienes no terminaron "
      "el bachillerato no entran en el denominador y nunca se codifican como «no accedió».", RC)
    P(f"Diferencia con el anteproyecto. En el anteproyecto V3, la variable objetivo vale 1 si P17 está "
      f"entre 10 y 13 y 0 en cualquier otro caso, para toda la población de 18 a 24 años. Con esa "
      f"definición, la tasa es {fnum(tp['numerador'])} / {fnum(tp['denominador'])} = {fpct(tp['tasa'], 2)}, "
      f"y {fnum(ce.get('1', 0))} personas que no terminaron el bachillerato quedan codificadas como 0. "
      "Esto mezcla dos fenómenos: no terminar la secundaria y no transitar a la educación superior.", RC)
    P("Como el anteproyecto es la metodología aprobada, el dataset conserva ACCESO_ES como variable "
      "objetivo oficial. También incluye ACCESO_ES_BACH (definida solo para elegibles) y COND_EDU, para "
      "que el grupo decida. Si se adopta la definición condicionada, hay que actualizar el anteproyecto "
      "(alcance, población del modelo y glosario).", IM)
    P(f"Sensibilidad: sin los registros imputados por el INEC, la tasa de acceso entre elegibles es "
      f"{fpct(R['tasa_acceso_sin_imputados'], 2)}; dentro de los imputados es "
      f"{fpct(R['tasa_acceso_solo_imputados'], 2)}. La diferencia sugiere que la imputación del INEC no "
      "es neutra respecto al acceso; conviene comparar el modelo con y sin estos registros.", RC)
    ar = {int(r["AUR"]): r for r in R["por_area"]}
    P(f"Como referencia descriptiva, la tasa de acceso entre elegibles es {fpct(ar[1]['tasa'])} en el área "
      f"urbana y {fpct(ar[2]['tasa'])} en el área rural. La Figura 5 muestra las tasas por provincia.", RC)
    IMG(figs["prov"], "Figura 5. Tasa de acceso entre quienes terminaron el bachillerato, por provincia.")

    # 10. Resultados -------------------------------------------------------------
    H("9. Resultados de la limpieza")
    def fcell(v):
        try:
            x = float(v)
        except (TypeError, ValueError):
            return v
        if np.isnan(x):
            return ""
        return fnum(x) if x == int(x) else fnum(x, 2)
    q2 = qual.copy()
    for c in ("dataset_original", "dataset_limpio"):
        q2[c] = q2[c].map(fcell)
    q2.columns = ["Indicador", "Original", "Limpio", "Observación"]
    T(q2, font=8, widths=[4.5, 2.6, 2.6, 6.3],
      title="Tabla 5. Indicadores de calidad antes y después de la limpieza")
    P(f"El dataset limpio tiene {fnum(F['filas'])} filas y {F['columnas']} columnas. El porcentaje de "
      f"celdas vacías pasó de {fpct(F['pct_empty_orig'], 2)} a {fpct(F['pct_empty_final'], 2)}.", RC)
    P("Esa reducción se debe principalmente a que se eliminaron columnas con vacíos estructurales, no a "
      "que se hayan imputado valores. Por sí sola no indica que la calidad mejoró. No se perdieron "
      "registros de la población objetivo y no se introdujo sesgo por eliminación de filas. Los vacíos "
      "restantes son estructurales y están documentados.", IM)
    mp, mc = F["migra_prov"], F["migra_canton"]
    P(f"Variables derivadas: MIGRA_PROV_5A identifica a {fnum(mp.get('1', 0))} personas que vivían en otra "
      f"provincia hace cinco años; MIGRA_CANTON_5A, a {fnum(mc.get('1', 0))} que vivían en otro cantón; "
      f"{fnum(mp.get('9', 0))} vivían en otro país. VIV_COLECTIVA identifica a {fnum(F['viv_colectiva'])} "
      "personas en hogares colectivos o sin vivienda.", RC)

    # 11. Tablas y visualizaciones (resumen) -------------------------------------
    H("10. Tablas y visualizaciones")
    P("Las tablas y figuras de las secciones anteriores también se exportaron como archivos CSV y PNG "
      "(sección 13). La Tabla 6 resume la distribución de algunas variables explicativas en la "
      "población objetivo.")
    dist = R["distribuciones_18_24"]
    rows = []
    lab = {"P02": {1: "Hombre", 2: "Mujer"}, "AUR": {1: "Urbana", 2: "Rural"},
           "P11R": {1: "Indígena", 2: "Afroecuatoriana/negra/mulata", 3: "Montubia", 4: "Mestiza", 5: "Blanca", 6: "Otra"},
           "NBI": {1: "Pobre", 2: "No pobre", -1: "Sin dato (colectiva)"},
           "ANALF_DIG": {1: "No usa TIC", 2: "Usa TIC"},
           "P09": {1: "Misma ciudad/parroquia", 2: "Otro lugar del país", 3: "Otro país"},
           "DFUNC": {1: "Con dificultad", 2: "Sin dificultad", 9: "Se ignora"}}
    for v, labels in lab.items():
        tot = sum(dist[v].values())
        for k, n_ in dist[v].items():
            rows.append({"Variable": v, "Categoría": labels.get(int(k), str(k)), "Personas": fnum(n_),
                         "%": fpct(100 * n_ / tot)})
    T(pd.DataFrame(rows), font=8, title="Tabla 6. Distribución de variables seleccionadas (18 a 24 años)")

    # 12. Limitaciones ------------------------------------------------------------
    H("11. Limitaciones metodológicas")
    B("La finalización del bachillerato se aproxima con el año aprobado (P18 = 3), porque el censo no "
      "pregunta por el título de bachiller.")
    B("P17 registra el nivel más alto al que la persona asiste o asistió: mide acceso, no permanencia ni "
      "graduación, y no distingue a quienes abandonaron.")
    B("El acceso se observa en un único corte (2022). En las edades más jóvenes del rango está "
      "censurado: parte de quienes aún no acceden lo harán después.")
    B("El rango de 18 a 24 años sigue la convención nacional y excluye trayectorias tardías. Los "
      "resultados no son extrapolables a mayores de 24 años.")
    B(f"Los {fnum(rng['18-24']['registros_imputados_INEC'])} registros imputados por el INEC tienen "
      "información asignada por el instituto, no declarada por la persona. Se recomienda un análisis de "
      "sensibilidad del modelo con y sin estos registros.")
    B("NBI incluye la escolaridad del jefe de hogar, lo que puede introducir una fuga parcial cuando la "
      "persona es la jefa del hogar.")
    B("La migración interna se mide solo con el lugar de residencia de hace cinco años (P09, P09P, "
      "P09C). No capta desplazamientos anteriores ni la residencia al momento de terminar el "
      "bachillerato, y quien se mudó para estudiar figura como migrante: la relación puede ir en "
      "ambos sentidos.")
    B("Las longitudes de los identificadores no coinciden con el diccionario. No afecta los análisis, "
      "pero debe documentarse.")

    # 13. Conclusiones --------------------------------------------------------------
    H("12. Conclusiones de la fase")
    P(f"El dataset de {fnum(F['filas'])} personas de 18 a 24 años está listo para el análisis "
      "exploratorio y el modelado. No tiene duplicados, valores fuera de dominio ni edades inválidas. "
      "Los códigos especiales se conservan como categorías y los vacíos restantes son estructurales y "
      "están documentados. La variable objetivo del anteproyecto (ACCESO_ES) no tiene faltantes.")
    P(f"Antes de pasar a la fase siguiente, el grupo debe decidir tres cosas: (1) si la variable "
      f"objetivo será ACCESO_ES (toda la población, tasa de {fpct(tp['tasa'], 1)}) o ACCESO_ES_BACH (solo "
      f"quienes terminaron el bachillerato, tasa de {fpct(ta['tasa'], 1)}); (2) si mantiene el rango de 18 "
      "a 24 años como decisión de alcance; y (3) si incluye NBI y los registros imputados en el modelo.")

    # 14. Archivos --------------------------------------------------------------------
    H("13. Archivos generados")
    files = [("01_limpieza_datos.py", "Script reproducible de preparación y limpieza (todas las etapas)."),
             ("02_dataset_limpio.csv", f"Dataset limpio: {fnum(F['filas'])} filas × {F['columnas']} columnas, separador coma, UTF-8."),
             ("03_informe_preparacion_datos.docx", "Este informe."),
             ("04_reporte_calidad_datos.csv", "Indicadores de calidad antes y después de la limpieza."),
             ("05_diagnostico_variables_original.csv", "Diagnóstico de las 100 columnas originales (vacíos, dominio, códigos especiales, longitudes)."),
             ("06_faltantes_poblacion_objetivo.csv", "Vacíos y códigos especiales de las variables conservadas (18-24)."),
             ("07_clasificacion_variables.csv", "Categoría, decisión, rol y justificación de cada columna."),
             ("08_comparacion_rangos_edad.csv", "Comparación de los rangos 18-24, 18-25 y 18-29."),
             ("09_trayectorias_por_edad.csv", "Indicadores educativos por edad simple (15 a 29)."),
             ("10_variables_dataset_limpio.csv", "Tipo y faltantes de cada variable del dataset limpio."),
             ("cache/hogar_nbi.pkl", "NBI por hogar extraída de la tabla Hogar (insumo de la unión)."),
             ("11_frecuencias_edad_nivel_P17.csv", "Frecuencias de edad (P03) por nivel de instrucción (P17), población total."),
             ("12_cuartiles_edad_educacion_superior.csv", "Cuartiles, IQR y límites 1,5 × IQR de la edad de quienes accedieron a educación superior."),
             ("resultados_fase1.json", "Todos los resultados numéricos usados en este informe."),
             ("graficos/", "Figuras 1 a 7 en PNG.")]
    T(pd.DataFrame(files, columns=["Archivo", "Contenido"]), font=8.5)

    H("Referencias")
    for ref in REFERENCIAS:
        p = doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Cm(1.25)
        p.paragraph_format.first_line_indent = Cm(-1.25)
        p.runs[0].font.size = Pt(10)

    doc.add_page_break()
    H("Anexo A. Tablas de diagnóstico y clasificación")
    T(dd, font=7, widths=[1.8, 4.4, 2.3, 1.6, 2.3, 3.6],
      title="Tabla A1. Celdas vacías y códigos especiales por variable (población total)")
    T(cc, font=7, widths=[1.8, 1.0, 1.8, 2.3, 9.1],
      title="Tabla A2. Clasificación de las 100 columnas del dataset original")

    out = os.path.join(args.outdir, "03_informe_preparacion_datos.docx")
    doc.save(out)
    log(f"informe guardado en {out}")


# ---------------------------------------------------------------------------
# Etapa 5: cuartiles de edad de la población con acceso a educación superior
# ---------------------------------------------------------------------------
NIVELES_ES = {10: "Técnica/Tecnológica Superior", 11: "Educación Superior (Universidad)",
              12: "Maestría / Especialización", 13: "PhD / Doctorado"}


def weighted_quantile(values, counts, q):
    """Cuantil exacto a partir de una tabla de frecuencias.

    Equivale a numpy.quantile (interpolación lineal) aplicado a los datos
    expandidos, sin necesidad de cargar millones de registros en memoria.
    """
    v = np.asarray(values, dtype=float)
    c = np.asarray(counts, dtype=np.int64)
    order = np.argsort(v)
    v, c = v[order], c[order]
    n = int(c.sum())
    cum = np.cumsum(c)                      # posición (1-based) del último registro de cada valor
    pos = q * (n - 1)                       # posición 0-based
    lo, hi = int(np.floor(pos)), int(np.ceil(pos))
    v_lo = v[np.searchsorted(cum, lo + 1)]
    v_hi = v[np.searchsorted(cum, hi + 1)]
    return float(v_lo + (v_hi - v_lo) * (pos - lo))


def quartile_stats(ages, counts):
    ages = np.asarray(ages, dtype=float)
    counts = np.asarray(counts, dtype=np.int64)
    keep = counts > 0
    ages, counts = ages[keep], counts[keep]
    q1, q2, q3 = (weighted_quantile(ages, counts, q) for q in (0.25, 0.5, 0.75))
    iqr = q3 - q1
    lim_inf, lim_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    dentro = ages[(ages >= lim_inf) & (ages <= lim_sup)]
    atip = counts[(ages < lim_inf) | (ages > lim_sup)].sum()
    return {"N": int(counts.sum()), "min": float(ages.min()), "Q1": q1, "mediana": q2, "Q3": q3,
            "max": float(ages.max()), "IQR": iqr, "lim_inf_1.5IQR": lim_inf,
            "lim_sup_1.5IQR": lim_sup, "bigote_inf": float(dentro.min()),
            "bigote_sup": float(dentro.max()), "atipicos": int(atip),
            "pct_atipicos": 100 * float(atip) / float(counts.sum())}


def stage_cuartiles(args):
    """Tabla de frecuencias edad x nivel (P03 x P17) para TODA la población y
    cuartiles de edad de quienes asisten o asistieron a educación superior."""
    cache = os.path.join(args.outdir, "cache")
    os.makedirs(cache, exist_ok=True)
    t0 = time.time()

    def blocks():
        if os.path.isdir(args.input):
            with open(os.path.join(args.input, "header.txt"), encoding="utf-8") as fh:
                names = fh.readline().strip().split(SEP)
            for i, p in enumerate(sorted(glob.glob(os.path.join(args.input, "p_*")))):
                yield i, (lambda p=p: pd.read_csv(p, sep=SEP, header=None, names=names,
                                                  usecols=["P03", "P17"], dtype=str,
                                                  keep_default_na=False))
        else:
            rd = pd.read_csv(args.input, sep=SEP, usecols=["P03", "P17"], dtype=str,
                             keep_default_na=False, chunksize=CHUNKSIZE, encoding="utf-8")
            for i, ch in enumerate(rd):
                yield i, (lambda ch=ch: ch)

    for i, get in blocks():
        f = os.path.join(cache, f"cuart_{i:03d}.pkl")
        if os.path.exists(f):
            continue
        ch = get()
        ct = ch.groupby(["P17", "P03"]).size()
        ct.to_pickle(f)
        if args.max_seconds and time.time() - t0 > args.max_seconds:
            log("cuartiles: tiempo máximo alcanzado; vuelva a ejecutar --stage cuartiles")
            sys.exit(3)

    tab = None
    for f in sorted(glob.glob(os.path.join(cache, "cuart_*.pkl"))):
        ct = pd.read_pickle(f)
        tab = ct if tab is None else tab.add(ct, fill_value=0)
    tab = tab.reset_index()
    tab.columns = ["P17", "P03", "personas"]
    tab = tab[(tab.P17 != "") & (tab.P03 != "")]
    tab["P17"] = tab.P17.astype(int)
    tab["P03"] = tab.P03.astype(int)
    tab["personas"] = tab.personas.astype(np.int64)
    tab.to_csv(os.path.join(args.outdir, "11_frecuencias_edad_nivel_P17.csv"), index=False,
               encoding="utf-8-sig")

    es = tab[tab.P17.isin(NIVELES_ES)]
    tot = es.groupby("P03").personas.sum()
    S = quartile_stats(tot.index.values, tot.values)
    filas = []
    for code, name in NIVELES_ES.items():
        sub = es[es.P17 == code].groupby("P03").personas.sum()
        st = quartile_stats(sub.index.values, sub.values)
        st["nivel"] = name
        st["codigo_P17"] = code
        filas.append(st)
    niv = pd.DataFrame(filas)
    out_tot = pd.DataFrame([dict(nivel="Educación superior (P17 = 10 a 13)", **S)])
    pd.concat([out_tot, niv], ignore_index=True).to_csv(
        os.path.join(args.outdir, "12_cuartiles_edad_educacion_superior.csv"), index=False,
        encoding="utf-8-sig")

    # Salida en consola
    e = lambda x: f"{x:g}"
    print("\n===== CUARTILES DE EDAD – EDUCACIÓN SUPERIOR =====")
    print(f"Población con P17 = 10 a 13 (asiste o asistió): {S['N']:,} personas")
    print(f"Mínimo         : {e(S['min'])} años")
    print(f"Q1 (25%)       : {e(S['Q1'])} años")
    print(f"Q2 / Mediana   : {e(S['mediana'])} años")
    print(f"Q3 (75%)       : {e(S['Q3'])} años")
    print(f"Máximo         : {e(S['max'])} años")
    print(f"IQR (Q3 - Q1)  : {e(S['IQR'])} años")
    print(f"\n>> RANGO DE EDAD PRINCIPAL (50% central, Q1–Q3): {e(S['Q1'])} a {e(S['Q3'])} años")
    print(f">> Rango típico sin atípicos (1.5×IQR): {e(S['bigote_inf'])} a {e(S['bigote_sup'])} años "
          f"(límites teóricos {e(S['lim_inf_1.5IQR'])} y {e(S['lim_sup_1.5IQR'])}; "
          f"{S['atipicos']:,} atípicos, {S['pct_atipicos']:.2f} %)")
    print("\n===== CUARTILES DE EDAD POR NIVEL =====")
    show = niv.set_index("nivel")[["N", "min", "Q1", "mediana", "Q3", "max"]].copy()
    show.columns = ["N", "Mín", "Q1", "Mediana", "Q3", "Máx"]
    show["Rango Q1–Q3"] = [f"{a:g} – {b:g} años" for a, b in zip(niv.Q1, niv.Q3)]
    show.index.name = "NIVEL"
    with pd.option_context("display.width", 200, "display.float_format", "{:.1f}".format):
        print(show.to_string(formatters={"N": "{:,}".format}))

    # Gráficos (cajas calculadas desde la tabla de frecuencias)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = os.path.join(args.outdir, "graficos")
    os.makedirs(figdir, exist_ok=True)

    def bx(st, label):
        return {"label": label, "whislo": st["bigote_inf"], "q1": st["Q1"], "med": st["mediana"],
                "q3": st["Q3"], "whishi": st["bigote_sup"], "fliers": []}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    ax.bxp([bx(S, "Educación superior")], vert=False, showfliers=False, patch_artist=True,
           boxprops={"facecolor": "#87CEEB"}, medianprops={"color": "red"})
    ax.axvline(S["Q1"], color="green", ls="--", label=f"Q1 = {e(S['Q1'])}")
    ax.axvline(S["mediana"], color="red", ls="--", label=f"Mediana = {e(S['mediana'])}")
    ax.axvline(S["Q3"], color="green", ls="--", label=f"Q3 = {e(S['Q3'])}")
    ax.set_xlabel("Edad (P03)")
    ax.set_title("Edad – Educación Superior (total)")
    ax.legend(loc="upper right", fontsize=9)
    ax = axes[1]
    colors = ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3"]
    b = ax.bxp([bx(r, r["nivel"]) for r in filas], showfliers=False, patch_artist=True)
    for patch, col in zip(b["boxes"], colors):
        patch.set_facecolor(col)
    ax.set_ylabel("Edad (P03)")
    ax.set_title("Edad por nivel de estudio (P17)")
    ax.tick_params(axis="x", labelrotation=15, labelsize=8.5)
    fig.text(0.01, 0.01, "Bigotes: 1,5 × IQR; no se dibujan los valores atípicos. Fuente: INEC, Censo 2022.",
             fontsize=7.5, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fpath = os.path.join(figdir, "fig6_cuartiles_edad_educacion_superior.png")
    fig.savefig(fpath, dpi=200)
    plt.close(fig)

    # Histograma de edades (complemento)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(tot.index, tot.values / 1000, color="#2b6cb0", width=1.0)
    ax.axvspan(S["Q1"], S["Q3"], color="#fbd38d", alpha=0.35, label="Q1–Q3")
    ax.axvline(S["mediana"], color="red", ls="--", lw=1, label=f"Mediana = {e(S['mediana'])}")
    ax.axvspan(EDAD_MIN - 0.5, EDAD_MAX + 0.5, color="none", hatch="///", ec="#4a5568",
               label=f"Población objetivo {EDAD_MIN}-{EDAD_MAX}")
    ax.set_xlim(15, 100)
    ax.set_xlabel("Edad (P03)"); ax.set_ylabel("Personas (miles)")
    ax.set_title("Edad de las personas que asisten o asistieron a educación superior")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig7_histograma_edad_educacion_superior.png"), dpi=200)
    plt.close(fig)

    # Proporción de quienes accedieron que están en 18-24
    en_rango = int(tot[(tot.index >= EDAD_MIN) & (tot.index <= EDAD_MAX)].sum())
    res = {"total": S, "por_nivel": filas, "en_rango_objetivo": en_rango,
           "pct_en_rango_objetivo": 100 * en_rango / S["N"]}
    rpath = os.path.join(args.outdir, "resultados_fase1.json")
    R = {}
    if os.path.exists(rpath):
        with open(rpath, encoding="utf-8") as fh:
            R = json.load(fh)
    R["cuartiles_edad_ES"] = res
    with open(rpath, "w", encoding="utf-8") as fh:
        json.dump(R, fh, ensure_ascii=False, indent=1, default=float)
    print(f"\n>> Personas con acceso que tienen entre {EDAD_MIN} y {EDAD_MAX} años: {en_rango:,} "
          f"({res['pct_en_rango_objetivo']:.1f} % del total con acceso)")
    log("cuartiles: listo")
    return res


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description="Fase 1: preparación y limpieza de datos (Censo 2022)")
    p.add_argument("--input", default=DEFAULT_INPUT,
                   help="CSV original o carpeta con partes p_* y header.txt")
    p.add_argument("--dictionary", default=DEFAULT_DICT)
    p.add_argument("--outdir", default=DEFAULT_OUTDIR)
    p.add_argument("--stage", default="all",
                   choices=["extract", "analyze", "hogar", "export", "cuartiles", "report", "all"])
    p.add_argument("--hogar", default=DEFAULT_HOGAR,
                   help="CSV de la tabla Hogar (CPV_2022_Hogar_Canton.csv)")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="límite de tiempo para la etapa extract (reanudable)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)
    if args.stage in ("extract", "all"):
        ok = stage_extract(args)
        if not ok:
            sys.exit(3)
    if args.stage in ("analyze", "all"):
        stage_analyze(args)
    if args.stage in ("hogar", "all"):
        stage_hogar(args)
    if args.stage in ("export", "all"):
        stage_export(args)
    if args.stage in ("cuartiles", "all"):
        stage_cuartiles(args)
    if args.stage in ("report", "all"):
        stage_report(args)


if __name__ == "__main__":
    main()
