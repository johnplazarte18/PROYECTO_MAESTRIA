# -*- coding: utf-8 -*-
"""
preguntas_censo.py
==================
Preguntas del formulario (tomadas del Censo 2022) y reglas para convertir las
respuestas en las 15 variables que recibe el modelo.

Varias variables del modelo no son preguntas directas del censo, sino índices
que el INEC construye a partir de varias preguntas. Aquí se reconstruyen con
las mismas reglas:

  DFUNC      dificultad funcional: 1 si responde "Mucha" o "Total dificultad"
             en al menos una de las seis preguntas P0701-P0706; 9 si alguna es
             "Se ignora" y ninguna es mucha/total; 2 en otro caso.
             (Coincide con el censo en el 100 % de los 2.094.608 registros.)
  P10R       idiomas: combinación de P1001-P1005 (15 combinaciones observadas,
             todas con una única categoría).
  POB_IG_OS  identidad de género y orientación sexual: a partir de P02, P36 y
             P37 (regla verificada contra las 50 combinaciones observadas).
  ANALF_DIG  1 si no usó celular, internet, computadora ni tablet (P2101-P2104).
  NBI_HOGAR  pobreza por NBI con la definición oficial del INEC para el Censo
             2022 (cinco dimensiones; el hogar es pobre si tiene al menos una
             carencia). Fuente: INEC, "Pobreza por Necesidades Básicas
             Insatisfechas (NBI): Una mirada desde el Censo 2022".
"""

import csv
import os

AQUI = os.path.dirname(os.path.abspath(__file__))


def cargar_cantones():
    with open(os.path.join(os.path.dirname(AQUI), "datos", "cantones_dpa.csv"), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# Opciones de respuesta (códigos del diccionario del INEC)
# ---------------------------------------------------------------------------
AREA = {1: "Urbana", 2: "Rural"}
SEXO = {1: "Hombre", 2: "Mujer"}
IDENTIDAD = {1: "Masculino", 2: "Femenino/a", 3: "Trans masculino", 4: "Trans femenina",
             5: "No binario", 9: "No sabe / No responde"}
ATRACCION = {1: "Hombres", 2: "Mujeres", 3: "Hombres y mujeres", 4: "Otro", 9: "No sabe / No responde"}
PARENTESCO = {1: "Representante del hogar", 2: "Cónyuge o conviviente", 3: "Hija o hijo",
              4: "Hijastra o hijastro", 5: "Nuera o yerno", 6: "Nieta o nieto", 7: "Madre o padre",
              8: "Suegra o suegro", 9: "Otro pariente", 10: "Otro no pariente",
              11: "Empleada/o doméstica/o", 12: "Miembro de hogar colectivo", 13: "Persona sin vivienda"}
ETNIA = {1: "Indígena", 2: "Afroecuatoriana/o, afrodescendiente", 3: "Negra/o", 4: "Mulata/o",
         5: "Montubia/o", 6: "Mestiza/o", 7: "Blanca/o", 8: "Otra"}
ESTADO_CONYUGAL = {1: "Unida/o", 2: "Separada/o", 3: "Divorciada/o", 4: "Viuda/o", 5: "Casada/o",
                   6: "Soltera/o"}
IDIOMAS = {1: "Idioma o lengua indígena", 2: "Castellano/español", 3: "Idioma extranjero",
           4: "Lengua de señas ecuatoriana", 5: "No habla / no se comunica"}
DIFICULTAD = {1: "No tiene dificultad", 2: "Alguna dificultad", 3: "Mucha dificultad",
              4: "Total dificultad", 9: "Se ignora"}
DIFICULTADES = {
    "P0701": "Caminar o subir o bajar gradas/escaleras",
    "P0702": "Bañarse, vestirse o alimentarse por sí mismo",
    "P0703": "Hablar, comunicarse o conversar",
    "P0704": "Oír, aun usando aparato auditivo",
    "P0705": "Ver, aun usando lentes",
    "P0706": "Recordar, entender o concentrarse",
}
RESIDENCIA_5A = {1: "En esta ciudad o parroquia rural", 2: "En otro lugar del país", 3: "En otro país"}
TIC = {"P2101": "Teléfono celular", "P2102": "Internet", "P2103": "Computadora o laptop", "P2104": "Tablet"}
SI_NO = {1: "Sí", 2: "No"}
# Vivienda y hogar (para la NBI)
PISO = {1: "Duela, parquet, tablón o piso flotante", 2: "Cerámica, baldosa, vinil o porcelanato",
        3: "Mármol o marmetón", 4: "Ladrillo o cemento", 5: "Tabla sin tratar", 6: "Caña sin tratar",
        7: "Tierra", 8: "Otro material"}
PAREDES = {1: "Hormigón", 2: "Ladrillo o bloque", 3: "Panel prefabricado (yeso, fibrocemento, etc.)",
           4: "Adobe o tapia", 5: "Madera", 6: "Caña revestida o bahareque", 7: "Caña no revestida",
           8: "Otro material"}
AGUA_RECIBE = {1: "Por tubería, dentro de la vivienda",
               2: "Por tubería, fuera de la vivienda pero dentro del edificio, lote o terreno",
               3: "Por tubería, fuera del edificio, lote o terreno",
               4: "No recibe agua por tubería, sino por otros medios"}
AGUA_FUENTE = {1: "Empresa pública / municipio", 2: "Juntas de agua / organizaciones comunitarias / GAD parroquial",
               3: "Pozo", 4: "Carro o tanquero repartidor",
               5: "Otras fuentes (río, vertiente, acequia, canal, grieta o agua lluvia)"}
HIGIENICO = {1: "Inodoro conectado a red pública de alcantarillado", 2: "Inodoro conectado a pozo séptico",
             3: "Inodoro conectado a biodigestor", 4: "Inodoro conectado a pozo ciego",
             5: "Inodoro con descarga directa al mar, río, lago o quebrada", 6: "Letrina", 7: "No tiene"}


# ---------------------------------------------------------------------------
# Reglas de construcción de las variables del modelo
# ---------------------------------------------------------------------------
def regla_dfunc(dif):
    """dif: dict P0701..P0706 -> código (1, 2, 3, 4 o 9)."""
    v = list(dif.values())
    if any(x in (3, 4) for x in v):
        return 1
    if any(x == 9 for x in v):
        return 9
    return 2


def regla_p10r(idiomas):
    """idiomas: conjunto de códigos marcados (1 indígena, 2 castellano, 3 extranjero,
    4 lengua de señas, 5 no habla)."""
    s = frozenset(idiomas)
    tabla = {frozenset({5}): 5, frozenset({4}): 4, frozenset({3}): 3, frozenset({2}): 2,
             frozenset({1}): 1, frozenset({1, 2}): 6, frozenset({2, 3}): 7, frozenset({1, 2, 3}): 8}
    return tabla.get(s, 9)


def regla_pob_ig_os(p02, p36, p37):
    """1 LGBT+, 2 no LGBT+, 9 no sabe/no responde (P02 sexo al nacer, P36 identidad, P37 atracción)."""
    if p36 in (3, 4, 5):
        return 1
    if (p02 == 1 and p36 == 2) or (p02 == 2 and p36 == 1):
        return 1
    if p37 in (3, 4):
        return 1
    if p37 == 9:
        return 9
    mismo_sexo = (p02 == 1 and p37 == 1) or (p02 == 2 and p37 == 2)
    if mismo_sexo:
        return 1
    return 2 if p36 in (1, 2) else 9


def regla_analf_dig(tic):
    """tic: dict P2101..P2104 -> 1 sí / 2 no."""
    return 1 if all(v == 2 for v in tic.values()) else 2


def regla_nbi(h):
    """Pobreza por NBI del hogar (INEC, Censo 2022). Devuelve (código, carencias).

    h: escolaridad_representante (años aprobados), personas (total del hogar),
       ocupados (personas que trabajan), ninos_no_asisten (bool: niños de 6 a 12
       años que no asisten a clases), piso (V07), paredes (V05), agua_recibe (V09),
       agua_fuente (V10), higienico (V11), dormitorios (H01).
    """
    car = {}
    por_ocupado = h["personas"] / h["ocupados"] if h["ocupados"] > 0 else float("inf")
    car["Dependencia económica"] = h["escolaridad_representante"] <= 3 and por_ocupado > 3
    car["Niños de 6 a 12 años que no asisten a clases"] = bool(h["ninos_no_asisten"])
    car["Características físicas de la vivienda"] = h["piso"] in (7, 8) or h["paredes"] in (7, 8)
    car["Servicios básicos"] = (h["higienico"] in (4, 5, 6, 7) or h["agua_fuente"] in (3, 4, 5)
                                or h["agua_recibe"] in (2, 3, 4))
    car["Hacinamiento"] = h["personas"] / max(h["dormitorios"], 1) > 3
    return (1 if any(car.values()) else 2), car


def construir_persona(r):
    """Convierte las respuestas del formulario en el diccionario que recibe el modelo.

    r contiene: CANTON, AUR, P01, P02, P03, P36, P37, P09, P09P, P09C, P11, P31,
    idiomas (conjunto), dificultades (dict), tic (dict) y hogar (dict para la NBI).
    """
    if r["P01"] in (12, 13):
        nbi, carencias = 9, {}           # el INEC no calcula NBI para hogares colectivos ni sin vivienda
    else:
        nbi, carencias = regla_nbi(r["hogar"])
    persona = {
        "CANTON": r["CANTON"], "AUR": r["AUR"], "P01": r["P01"], "P02": r["P02"], "P03": r["P03"],
        "P09": r["P09"], "P11": r["P11"], "P31": r["P31"],
        "P10R": regla_p10r(r["idiomas"]),
        "POB_IG_OS": regla_pob_ig_os(r["P02"], r["P36"], r["P37"]),
        "DFUNC": regla_dfunc(r["dificultades"]),
        "ANALF_DIG": regla_analf_dig(r["tic"]),
        "NBI_HOGAR": nbi,
    }
    if r["P09"] == 2:
        persona["P09P"] = r["P09C"][:2]
        persona["P09C"] = r["P09C"]
    return persona, carencias
