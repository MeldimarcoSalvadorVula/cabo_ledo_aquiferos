# -*- coding: utf-8 -*-
"""src/geoespacial.py — Utilitários geoespaciais v3.3 (WGS84, UTM 33S, GeoJSON/KML/SHP, ponto no polígono).

Centraliza:
  - Conversão exacta WGS84 <-> UTM (por defeito Zona 33S / EPSG:32733 para Cabo Ledo).
  - Validação de intervalos de coordenadas, cota e azimute.
  - Leitura da área de estudo (`data/real/area_estudo.geojson`) e conversão a partir de `.kml` / `.shp`.
  - Teste ponto-no-polígono (interior, exterior e fronteira) com `shapely` ou fallback puro Python.
  - Geometria das linhas de dispositivo (2 × AB/2 máx orientado por `Azimute_graus`).
"""
from __future__ import annotations

import json
import math
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

try:
    from shapely.geometry import Point, shape
    _HAS_SHAPELY = True
except ImportError:
    _HAS_SHAPELY = False

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

# ---------------------------------------------------------------------------
# Constantes do elipsoide WGS84 para projecção Transverse Mercator (UTM)
# ---------------------------------------------------------------------------
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)
_WGS84_EP2 = _WGS84_E2 / (1.0 - _WGS84_E2)
_UTM_K0 = 0.9996


def parse_utm_epsg(sistema: str) -> tuple[int, str]:
    """Extrai (zona, hemisferio) de cadeias como 'EPSG:32733' ou 'UTM 33S'."""
    s = (sistema or "EPSG:32733").strip().upper()
    m_epsg = re.search(r"32([67])(\d{2})", s)
    if m_epsg:
        hem = "N" if m_epsg.group(1) == "6" else "S"
        return int(m_epsg.group(2)), hem
    m_utm = re.search(r"(\d{1,2})\s*([NS])", s)
    if m_utm:
        return int(m_utm.group(1)), m_utm.group(2)
    return 33, "S"


def wgs84_para_utm(
    lat: float, lon: float, zona: int = 33, hemisferio: str = "S"
) -> tuple[float, float]:
    """Converte WGS84 (graus decimais) para UTM (Easting, Northing em metros)."""
    lat_r = math.radians(float(lat))
    lon_r = math.radians(float(lon))
    lon0_r = math.radians(zona * 6 - 183)

    sin_lat = math.sin(lat_r)
    cos_lat = math.cos(lat_r)
    tan_lat = math.tan(lat_r)

    N = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat ** 2)
    T = tan_lat ** 2
    C_val = _WGS84_EP2 * cos_lat ** 2
    A_val = cos_lat * (lon_r - lon0_r)

    e2 = _WGS84_E2
    M = _WGS84_A * (
        (1.0 - e2 / 4.0 - 3.0 * e2 ** 2 / 64.0 - 5.0 * e2 ** 3 / 256.0) * lat_r
        - (3.0 * e2 / 8.0 + 3.0 * e2 ** 2 / 32.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(2.0 * lat_r)
        + (15.0 * e2 ** 2 / 256.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(4.0 * lat_r)
        - (35.0 * e2 ** 3 / 3072.0) * math.sin(6.0 * lat_r)
    )

    easting = _UTM_K0 * N * (
        A_val
        + (1.0 - T + C_val) * A_val ** 3 / 6.0
        + (5.0 - 18.0 * T + T ** 2 + 72.0 * C_val - 58.0 * _WGS84_EP2) * A_val ** 5 / 120.0
    ) + 500000.0

    northing = _UTM_K0 * (
        M
        + N * tan_lat * (
            A_val ** 2 / 2.0
            + (5.0 - T + 9.0 * C_val + 4.0 * C_val ** 2) * A_val ** 4 / 24.0
            + (61.0 - 58.0 * T + T ** 2 + 600.0 * C_val - 330.0 * _WGS84_EP2) * A_val ** 6 / 720.0
        )
    )
    if hemisferio.upper() == "S":
        northing += 10000000.0
    return round(easting, 3), round(northing, 3)


def utm_para_wgs84(
    easting: float, northing: float, zona: int = 33, hemisferio: str = "S"
) -> tuple[float, float]:
    """Converte UTM (Easting, Northing em metros) para WGS84 (Latitude, Longitude decimais)."""
    x = float(easting) - 500000.0
    y = float(northing) - (10000000.0 if hemisferio.upper() == "S" else 0.0)
    lon0_deg = zona * 6 - 183

    e2 = _WGS84_E2
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    M = y / _UTM_K0
    mu = M / (_WGS84_A * (1.0 - e2 / 4.0 - 3.0 * e2 ** 2 / 64.0 - 5.0 * e2 ** 3 / 256.0))

    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1 ** 3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1 ** 2 / 16.0 - 55.0 * e1 ** 4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1 ** 3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1 ** 4 / 512.0) * math.sin(8.0 * mu)
    )

    sin_p1 = math.sin(phi1)
    cos_p1 = math.cos(phi1)
    tan_p1 = math.tan(phi1)
    C1 = _WGS84_EP2 * cos_p1 ** 2
    T1 = tan_p1 ** 2
    N1 = _WGS84_A / math.sqrt(1.0 - e2 * sin_p1 ** 2)
    R1 = _WGS84_A * (1.0 - e2) / ((1.0 - e2 * sin_p1 ** 2) ** 1.5)
    D = x / (N1 * _UTM_K0)

    lat_r = phi1 - (N1 * tan_p1 / R1) * (
        D ** 2 / 2.0
        - (5.0 + 3.0 * T1 + 10.0 * C1 - 4.0 * C1 ** 2 - 9.0 * _WGS84_EP2) * D ** 4 / 24.0
        + (61.0 + 90.0 * T1 + 298.0 * C1 + 45.0 * T1 ** 2 - 252.0 * _WGS84_EP2 - 3.0 * C1 ** 2) * D ** 6 / 720.0
    )
    lon_r = (
        D
        - (1.0 + 2.0 * T1 + C1) * D ** 3 / 6.0
        + (5.0 - 2.0 * C1 + 28.0 * T1 - 3.0 * C1 ** 2 + 8.0 * _WGS84_EP2 + 24.0 * T1 ** 2) * D ** 5 / 120.0
    ) / cos_p1

    return round(math.degrees(lat_r), 7), round(lon0_deg + math.degrees(lon_r), 7)


def distancia_metros_wgs84(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distância aproximada de Haversine em metros entre dois pontos WGS84."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def validar_coordenadas(
    coord_a: Optional[float],
    coord_b: Optional[float],
    sistema: str = "WGS84",
    cota_m: Optional[float] = None,
    azimute_graus: Optional[float] = None,
    pendente: bool = False,
) -> dict[str, Any]:
    """Valida coordenadas (WGS84 lat/lon ou UTM Easting/Northing), cota e azimute.

    Devolve dict com: ok, erro, lat, lon, cota_m, azimute_graus,
    sistema_referencia, x_original, y_original.
    """
    sist = (sistema or "WGS84").strip() or "WGS84"

    az_val = None
    if azimute_graus is not None and not (isinstance(azimute_graus, float) and math.isnan(azimute_graus)):
        az_val = float(azimute_graus)
        if not (0.0 <= az_val <= 360.0):
            return {"ok": False, "erro": f"Azimute inválido ({az_val}°): deve estar entre 0° e 360°."}

    cota_val = None
    if cota_m is not None and not (isinstance(cota_m, float) and math.isnan(cota_m)):
        cota_val = float(cota_m)
        if not (-500.0 <= cota_val <= 6000.0):
            return {"ok": False, "erro": f"Cota inválida ({cota_val} m): intervalo aceite [-500, 6000]."}

    vazio_a = coord_a is None or (isinstance(coord_a, float) and math.isnan(coord_a))
    vazio_b = coord_b is None or (isinstance(coord_b, float) and math.isnan(coord_b))
    if pendente or (vazio_a and vazio_b):
        return {
            "ok": True, "erro": None,
            "lat": np.nan, "lon": np.nan,
            "cota_m": cota_val, "azimute_graus": az_val,
            "sistema_referencia": sist,
            "x_original": np.nan, "y_original": np.nan,
        }

    if vazio_a or vazio_b:
        return {"ok": False, "erro": "Forneça ambas as coordenadas (Latitude/Longitude ou Easting/Northing)."}

    a = float(coord_a)
    b = float(coord_b)
    if "UTM" in sist.upper() or "327" in sist or "326" in sist:
        if not (100000.0 <= a <= 900000.0):
            return {"ok": False, "erro": f"Easting UTM inválido ({a} m): esperado entre 100 000 e 900 000 m."}
        if not (0.0 <= b <= 10000000.0):
            return {"ok": False, "erro": f"Northing UTM inválido ({b} m): esperado entre 0 e 10 000 000 m."}
        zona, hem = parse_utm_epsg(sist)
        lat, lon = utm_para_wgs84(a, b, zona=zona, hemisferio=hem)
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return {"ok": False, "erro": "Conversão UTM produziu coordenadas fora dos limites WGS84."}
        return {
            "ok": True, "erro": None,
            "lat": round(lat, 6), "lon": round(lon, 6),
            "latitude": round(lat, 6), "longitude": round(lon, 6),
            "cota_m": cota_val, "azimute_graus": az_val,
            "sistema_referencia": sist,
            "x_original": a, "y_original": b,
        }

    # WGS84 graus decimais
    if not (-90.0 <= a <= 90.0):
        return {"ok": False, "erro": f"Latitude inválida ({a}°): deve estar entre -90° e 90°."}
    if not (-180.0 <= b <= 180.0):
        return {"ok": False, "erro": f"Longitude inválida ({b}°): deve estar entre -180° e 180°."}
    return {
        "ok": True, "erro": None,
        "lat": round(a, 6), "lon": round(b, 6),
        "latitude": round(a, 6), "longitude": round(b, 6),
        "cota_m": cota_val, "azimute_graus": az_val,
        "sistema_referencia": "WGS84",
        "x_original": round(b, 6), "y_original": round(a, 6),
    }


# ---------------------------------------------------------------------------
# Leitura e conversão da área de estudo (.geojson / .kml / .shp)
# ---------------------------------------------------------------------------

def converter_kml_para_geojson(kml_bytes: bytes, origem: str = "digitalizado") -> dict:
    """Converte polígonos KML para GeoJSON FeatureCollection (WGS84)."""
    root = ET.fromstring(kml_bytes)
    features = []
    for idx, pm in enumerate(root.iter()):
        if not pm.tag.endswith("Placemark"):
            continue
        nome_el = next((el for el in pm if el.tag.endswith("name")), None)
        nome = nome_el.text.strip() if nome_el is not None and nome_el.text else f"Área {idx + 1}"
        for coords_el in pm.iter():
            if not coords_el.tag.endswith("coordinates") or not coords_el.text:
                continue
            pts = []
            for tok in coords_el.text.strip().split():
                parts = tok.split(",")
                if len(parts) >= 2:
                    pts.append([float(parts[0]), float(parts[1])])
            if len(pts) >= 3:
                if pts[0] != pts[-1]:
                    pts.append(pts[0])
                features.append({
                    "type": "Feature",
                    "properties": {"nome": nome, "Origem": origem},
                    "geometry": {"type": "Polygon", "coordinates": [pts]},
                })
    if not features:
        raise ValueError("Nenhum polígono válido encontrado no ficheiro KML.")
    return {"type": "FeatureCollection", "features": features}


def converter_shp_para_geojson(shp_bytes: bytes, origem: str = "digitalizado") -> dict:
    """Lê geometrias Polygon/PolygonZ de um ficheiro binário ESRI .shp (WGS84)."""
    if len(shp_bytes) < 100 or struct.unpack(">i", shp_bytes[:4])[0] != 9994:
        raise ValueError("Ficheiro .shp inválido (cabeçalho ESRI Shapefile ausente).")
    pos = 100
    features = []
    while pos + 8 <= len(shp_bytes):
        _rec_num, content_words = struct.unpack(">ii", shp_bytes[pos:pos + 8])
        pos += 8
        rec_bytes = content_words * 2
        if pos + rec_bytes > len(shp_bytes):
            break
        rec = shp_bytes[pos:pos + rec_bytes]
        pos += rec_bytes
        if len(rec) < 4:
            continue
        shape_type = struct.unpack("<i", rec[:4])[0]
        if shape_type in (5, 15, 25) and len(rec) >= 44:  # Polygon, PolygonZ, PolygonM
            num_parts, num_points = struct.unpack("<ii", rec[36:44])
            parts_end = 44 + 4 * num_parts
            parts = list(struct.unpack(f"<{num_parts}i", rec[44:parts_end]))
            pts = []
            for i in range(num_points):
                off = parts_end + i * 16
                x, y = struct.unpack("<dd", rec[off:off + 16])
                pts.append([x, y])
            rings = []
            for p_idx in range(num_parts):
                start = parts[p_idx]
                end = parts[p_idx + 1] if p_idx + 1 < num_parts else num_points
                ring = pts[start:end]
                if len(ring) >= 3:
                    if ring[0] != ring[-1]:
                        ring.append(ring[0])
                    rings.append(ring)
            if rings:
                features.append({
                    "type": "Feature",
                    "properties": {"nome": "Área de estudo", "Origem": origem},
                    "geometry": {"type": "Polygon", "coordinates": rings},
                })
    if not features:
        raise ValueError("Nenhum polígono encontrado no ficheiro .shp (verifique projecção WGS84).")
    return {"type": "FeatureCollection", "features": features}


def _extrair_aneis(geometry: dict) -> list[list[list[float]]]:
    """Extrai todos os anéis exteriores de Polygon ou MultiPolygon."""
    gtype = (geometry or {}).get("type", "")
    coords = (geometry or {}).get("coordinates", [])
    if gtype == "Polygon" and coords:
        return [coords[0]]
    if gtype == "MultiPolygon" and coords:
        return [poly[0] for poly in coords if poly]
    return []


def carregar_area_estudo(caminho: Optional[Path] = None) -> dict[str, Any]:
    """Carrega o polígono da área de estudo (`area_estudo.geojson`).

    Nunca falha se o ficheiro estiver ausente ou inválido; devolve aviso claro.
    """
    p = Path(caminho) if caminho is not None else C.AREA_ESTUDO_GEOJSON
    vazio = {
        "geojson": None,
        "poligonos_area": [],
        "poligonos_legais": [],
        "aneis_area": [],
        "aneis_legais": [],
        "origem": None,
        "rotulo": "Área de estudo não carregada",
        "eh_placeholder": False,
        "bounds": None,
        "aviso": "Polígono da área de estudo ausente ou inválido — painel a funcionar sem delimitação.",
    }
    if not p.exists():
        return vazio

    try:
        gj = json.loads(p.read_text(encoding="utf-8"))
        feats = gj.get("features", []) if isinstance(gj, dict) else []
        if gj.get("type") == "Feature":
            feats = [gj]
        if not feats:
            return vazio

        pol_area, pol_legal = [], []
        aneis_area, aneis_legal = [], []
        origens = []
        all_lon, all_lat = [], []

        for ft in feats:
            props = ft.get("properties") or {}
            geom = ft.get("geometry") or {}
            rings = _extrair_aneis(geom)
            if not rings:
                continue
            orig = str(props.get("Origem", props.get("origem", "desconhecida")))
            origens.append(orig)
            eh_legal = (
                str(props.get("estilo", "")).lower() == "tracejado"
                or "legal" in str(props.get("tipo", "")).lower()
                or bool(props.get("tracejado", False))
            )
            for ring in rings:
                for pt in ring:
                    all_lon.append(float(pt[0]))
                    all_lat.append(float(pt[1]))
            if eh_legal:
                aneis_legal.extend(rings)
                if _HAS_SHAPELY:
                    pol_legal.append(shape(geom))
            else:
                aneis_area.extend(rings)
                if _HAS_SHAPELY:
                    pol_area.append(shape(geom))

        if not aneis_area and not aneis_legal:
            return vazio
        if not aneis_area:
            aneis_area, pol_area = aneis_legal, pol_legal

        origem_princ = origens[0] if origens else "desconhecida"
        eh_ph = origem_princ == "ficticio_placeholder"
        rotulo = (
            "Área de estudo (esquemática, fictícia)"
            if eh_ph
            else "Limites geográficos de Cabo Ledo"
        )
        return {
            "geojson": gj,
            "poligonos_area": pol_area,
            "poligonos_legais": pol_legal,
            "aneis_area": aneis_area,
            "aneis_legais": aneis_legal,
            "origem": origem_princ,
            "rotulo": rotulo,
            "eh_placeholder": eh_ph,
            "bounds": (min(all_lat), min(all_lon), max(all_lat), max(all_lon)),
            "aviso": None,
        }
    except Exception as exc:
        vazio["aviso"] = f"Erro ao ler polígono ({p.name}): {exc}"
        return vazio


def _ponto_no_anel_py(lon: float, lat: float, anel: list[list[float]], tol: float = 1e-8) -> bool:
    """Ray-casting + verificação exacta na fronteira do polígono."""
    n = len(anel)
    if n < 3:
        return False
    # 1. Verificar se está exactamente sobre algum segmento da fronteira
    for i in range(n - 1):
        x1, y1 = float(anel[i][0]), float(anel[i][1])
        x2, y2 = float(anel[i + 1][0]), float(anel[i + 1][1])
        dx, dy = x2 - x1, y2 - y1
        cross = (lon - x1) * dy - (lat - y1) * dx
        seg_len = math.hypot(dx, dy)
        if seg_len > 0 and abs(cross) / seg_len <= tol:
            if min(x1, x2) - tol <= lon <= max(x1, x2) + tol and min(y1, y2) - tol <= lat <= max(y1, y2) + tol:
                return True
    # 2. Ray-casting
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(anel[i][0]), float(anel[i][1])
        xj, yj = float(anel[j][0]), float(anel[j][1])
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-30) + xi):
            inside = not inside
        j = i
    return inside


def ponto_na_area(lat: float, lon: float, area_info: Optional[dict] = None) -> int:
    """Devolve 1 se (lat, lon) está dentro ou na fronteira da área de estudo, 0 caso contrário."""
    if lat is None or lon is None or (isinstance(lat, float) and math.isnan(lat)) or (isinstance(lon, float) and math.isnan(lon)):
        return 0
    info = area_info if area_info is not None else carregar_area_estudo()
    pols = info.get("poligonos_area") or []
    if _HAS_SHAPELY and pols:
        pt = Point(float(lon), float(lat))
        return 1 if any(poly.covers(pt) or poly.distance(pt) <= 1e-8 for poly in pols) else 0
    aneis = info.get("aneis_area") or []
    return 1 if any(_ponto_no_anel_py(float(lon), float(lat), anel) for anel in aneis) else 0


def linha_dispositivo_coords(
    lat: float, lon: float, ab2_max_m: Optional[float], azimute_graus: Optional[float]
) -> Optional[list[tuple[float, float]]]:
    """Calcula os 2 extremos [(lat1, lon1), (lat2, lon2)] da linha SEV (comprimento = 2 * AB/2 máx)."""
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (lat, lon, ab2_max_m, azimute_graus)):
        return None
    half = float(ab2_max_m)
    if half <= 0:
        return None
    az_r = math.radians(float(azimute_graus))
    m_lat = 111320.0
    m_lon = max(111320.0 * math.cos(math.radians(float(lat))), 1.0)
    dlat = (half * math.cos(az_r)) / m_lat
    dlon = (half * math.sin(az_r)) / m_lon
    return [
        (round(float(lat) - dlat, 6), round(float(lon) - dlon, 6)),
        (round(float(lat) + dlat, 6), round(float(lon) + dlon, 6)),
    ]


def garantir_colunas_posicao(
    df: pd.DataFrame, area_info: Optional[dict] = None
) -> pd.DataFrame:
    """Garante todas as colunas de posição v3.3 e recalcula Dentro_da_Area_Estudo."""
    out = df.copy()
    defaults = {
        "Latitude": np.nan,
        "Longitude": np.nan,
        "Cota_m": np.nan,
        "Azimute_graus": np.nan,
        "Sistema_Referencia": "WGS84",
        "Origem_GPS": "pendente",
    }
    for col, val in defaults.items():
        if col not in out.columns:
            out[col] = val

    info = area_info if area_info is not None else carregar_area_estudo()
    dentro_vals = []
    for _, r in out.iterrows():
        lat_v = r.get("Latitude", np.nan)
        lon_v = r.get("Longitude", np.nan)
        orig_v = str(r.get("Origem_GPS", "pendente")).strip().lower()
        if orig_v == "pendente" or pd.isna(lat_v) or pd.isna(lon_v):
            dentro_vals.append(0)
        else:
            dentro_vals.append(ponto_na_area(float(lat_v), float(lon_v), info))
    out["Dentro_da_Area_Estudo"] = dentro_vals
    return out


def sincronizar_gps_reais_area() -> pd.DataFrame:
    """Actualiza data/real/sev_reais_gps.csv com Dentro_da_Area_Estudo calculado."""
    if not C.REAIS_GPS.exists():
        return pd.DataFrame()
    df = pd.read_csv(C.REAIS_GPS)
    df = garantir_colunas_posicao(df)
    df.to_csv(C.REAIS_GPS, index=False)
    return df
