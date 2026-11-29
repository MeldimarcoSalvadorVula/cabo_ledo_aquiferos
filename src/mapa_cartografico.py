# -*- coding: utf-8 -*-
"""src/mapa_cartografico.py — Mapa cartográfico da área de estudo em memória (PNG e PDF).

Estilo: planta cadastral (como mapas de referência fornecidos pelo utilizador):
  - Fundo branco/cinza muito claro com quadrícula leve
  - Polígono da área de estudo: contorno VERMELHO espesso, preenchimento AMARELO/BEGE translúcido
  - Legenda no canto inferior esquerdo dentro de caixa branca com título "LEGENDA"
  - Seta do Norte estilo clássico (N sobre seta sólida preta) no canto superior direito
  - Barra de escala gráfica no canto inferior esquerdo (junto da legenda ou abaixo)
  - Bloco de título no canto inferior direito (entidade, título, data, escala)
  - Encarte de localização no canto superior direito (dentro do bloco de título ou separado)
  - Sem eixos numéricos vistosos — ticks mínimos e discreta quadrícula
"""
from __future__ import annotations

from datetime import datetime
import io
import json
import math
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon as MplPolygon, FancyArrowPatch
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src.geoespacial import carregar_area_estudo, linha_dispositivo_coords

# ── Paleta de cores (estilo cadastral) ────────────────────────────────────────
_COR_POL_BORDA   = "#c0392b"       # vermelho vivo — contorno da área
_COR_POL_FILL    = (0.95, 0.90, 0.60, 0.40)  # amarelo/bege translúcido
_COR_POL_BORDA2  = "#7f1d1d"       # vermelho escuro — limite legal tracejado
_COR_POT = {
    "alto":  "#1a7a50",
    "medio": "#c8880a",
    "baixo": "#c0392b",
}
_COR_SEV_PH   = "#d97706"   # laranja — posição fictícia
_COR_SEV_REAL = "#1a4e96"   # azul — GPS medido / digitalizado
_COR_SIM      = "#94a3b8"   # cinza — simuladas


# ── Seta do Norte (estilo clássico) ───────────────────────────────────────────
def _desenhar_seta_norte(ax: plt.Axes, x: float = 0.955, y: float = 0.945) -> None:
    """Seta do Norte clássica: seta sólida preta com 'N' por cima, canto superior direito."""
    # Coordenadas em axes fraction
    x0, y0 = x, y - 0.07
    x1, y1 = x, y
    ax.annotate(
        "",
        xy=(x1, y1), xytext=(x0, y0),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.55,head_length=0.9",
            lw=2.2, color="black",
            fc="black",
        ),
        zorder=22,
    )
    ax.text(
        x, y + 0.038, "N",
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=13, fontweight="bold", color="black",
        zorder=22,
    )


# ── Escala gráfica (barra bicolor, canto inferior esquerdo) ───────────────────
def _desenhar_escala_grafica(
    ax: plt.Axes,
    lat_centro: float,
    lon_min: float, lon_max: float,
    lat_min: float, lat_max: float,
) -> int:
    """Barra de escala bicolor (preto/branco) com rótulos '0' e 'X km/m'."""
    m_por_grau_lon = max(111320.0 * math.cos(math.radians(lat_centro)), 1000.0)
    largura_m = (lon_max - lon_min) * m_por_grau_lon

    alvo_m = largura_m * 0.22
    candidatos = [50, 100, 200, 250, 500, 1000, 2000, 5000, 10000]
    barra_m = min(candidatos, key=lambda c: abs(c - alvo_m))
    dlon = barra_m / m_por_grau_lon

    span_x = lon_max - lon_min
    span_y = lat_max - lat_min
    x0 = lon_min + span_x * 0.04
    y0 = lat_min + span_y * 0.04
    h  = span_y * 0.016

    # Dois segmentos alternados
    for i in range(2):
        fc = "black" if i % 2 == 0 else "white"
        ax.add_patch(plt.Rectangle(
            (x0 + i * dlon / 2, y0), dlon / 2, h,
            fc=fc, ec="black", lw=0.8, zorder=20,
        ))

    kw = dict(fontsize=7.5, color="black", ha="center", va="bottom", zorder=21,
              bbox=dict(boxstyle="square,pad=0.05", fc="none", ec="none"))
    ax.text(x0, y0 + h * 1.4, "0", **kw)
    label = f"{barra_m//1000} km" if barra_m >= 1000 else f"{barra_m} m"
    ax.text(x0 + dlon, y0 + h * 1.4, label, **kw)
    ax.text(x0 + dlon / 2, y0 - h * 0.5, "ESCALA", fontsize=6.5, color="black",
            ha="center", va="top", zorder=21)

    # Escala 1:N
    escala = int(round(max(largura_m / 0.18, 1000), -2))
    return escala


# ── Encarte de localização ────────────────────────────────────────────────────
def _desenhar_encarte(
    ax_ins: plt.Axes,
    lat_centro: float,
    lon_centro: float,
    limites_path: Path,
) -> bool:
    """Encarte de localização: região administrativa com estrela vermelha no local."""
    ax_ins.set_xticks([]); ax_ins.set_yticks([])
    ax_ins.set_facecolor("#eef2f7")
    for sp in ax_ins.spines.values():
        sp.set_edgecolor("#475569"); sp.set_linewidth(1.0)

    if limites_path.exists():
        try:
            gj = json.loads(limites_path.read_text(encoding="utf-8"))
            feats = gj.get("features", []) if isinstance(gj, dict) else []
            drawn = False
            for ft in feats:
                geom  = ft.get("geometry") or {}
                gtype = geom.get("type", "")
                coords = geom.get("coordinates", [])
                rings = []
                if gtype == "Polygon" and coords:
                    rings = [coords[0]]
                elif gtype == "MultiPolygon":
                    rings = [p[0] for p in coords if p]
                for ring in rings:
                    arr = np.array(ring, dtype=float)
                    ax_ins.fill(arr[:, 0], arr[:, 1], fc="#dde6f0", ec="#475569", lw=0.6)
                    drawn = True
            if drawn:
                ax_ins.plot([lon_centro], [lat_centro],
                            marker="*", ms=11, color="#c0392b", zorder=10,
                            markeredgecolor="black", markeredgewidth=0.6)
                ax_ins.set_title("Localização", fontsize=8, fontweight="bold",
                                 color="#0d2137", pad=3)
                ax_ins.set_aspect("equal", adjustable="datalim")
                return True
        except Exception:
            pass

    ax_ins.text(0.5, 0.5,
        "encarte\nindisponível\n(fornecer\nlimites_administrativos\n.geojson em data/real/)",
        ha="center", va="center", fontsize=7, color="#64748b", style="italic",
        transform=ax_ins.transAxes)
    ax_ins.set_title("Localização", fontsize=8, fontweight="bold", color="#0d2137", pad=3)
    return False


# ── Função principal ──────────────────────────────────────────────────────────
def gerar_mapa_cartografico(
    df_reais: pd.DataFrame,
    formato: str = "png",
    area_info: Optional[dict] = None,
    df_simuladas: Optional[pd.DataFrame] = None,
    incluir_simuladas: bool = True,
    limites_admin_path: Optional[Path] = None,
    dpi: int = 200,
) -> bytes:
    """Gera mapa cartográfico estilo planta cadastral (PNG ou PDF) inteiramente em memória."""
    fmt = formato.lower().strip()
    if fmt not in ("png", "pdf"):
        raise ValueError("Formato inválido: use 'png' ou 'pdf'.")

    info_area = area_info if area_info is not None else carregar_area_estudo()
    lim_path  = Path(limites_admin_path) if limites_admin_path is not None else C.LIMITES_ADMIN_GEOJSON

    if df_simuladas is None and incluir_simuladas and C.GPS_FICTICIO.exists():
        df_simuladas = pd.read_csv(C.GPS_FICTICIO)

    # ── Layout: painel principal à esquerda, coluna direita (legenda + encarte + bloco) ──
    fig = plt.figure(figsize=(14.0, 9.5), facecolor="white")
    # Margens externas: deixar espaço para bordas
    fig.subplots_adjust(left=0.05, right=0.98, top=0.93, bottom=0.05)

    gs = GridSpec(
        3, 2, figure=fig,
        width_ratios=[2.6, 1.0],
        height_ratios=[1.0, 1.0, 0.85],
        wspace=0.07, hspace=0.14,
    )
    ax      = fig.add_subplot(gs[:, 0])   # mapa principal (toda a coluna esquerda)
    ax_leg  = fig.add_subplot(gs[0, 1])   # legenda (cima direita)
    ax_ins  = fig.add_subplot(gs[1, 1])   # encarte (centro direita)
    ax_blk  = fig.add_subplot(gs[2, 1])   # bloco de título (baixo direita)

    # ── Fundo e quadrícula discreta ──────────────────────────────────────────
    ax.set_facecolor("#f9f9f7")           # creme muito claro (papel cartográfico)
    ax.grid(True, linestyle=":", linewidth=0.4, color="#cccccc", zorder=1)
    for sp in ax.spines.values():
        sp.set_edgecolor("#888888"); sp.set_linewidth(1.0)

    # ── 1. Calcular extensão ──────────────────────────────────────────────────
    all_lons, all_lats = [], []
    for ring in info_area.get("aneis_area", []):
        arr = np.array(ring, dtype=float)
        all_lons.extend(arr[:, 0].tolist())
        all_lats.extend(arr[:, 1].tolist())
    for ring in info_area.get("aneis_legais", []):
        arr = np.array(ring, dtype=float)
        all_lons.extend(arr[:, 0].tolist())
        all_lats.extend(arr[:, 1].tolist())

    df_r_gps = (
        df_reais.dropna(subset=["Latitude", "Longitude"]).copy()
        if not df_reais.empty else pd.DataFrame()
    )
    if not df_r_gps.empty:
        all_lons.extend(df_r_gps["Longitude"].astype(float).tolist())
        all_lats.extend(df_r_gps["Latitude"].astype(float).tolist())

    if not all_lons:
        all_lons, all_lats = [13.215, 13.255], [-9.675, -9.635]

    lon_min, lon_max = min(all_lons), max(all_lons)
    lat_min, lat_max = min(all_lats), max(all_lats)
    pad_lon = max((lon_max - lon_min) * 0.32, 0.007)
    pad_lat = max((lat_max - lat_min) * 0.28, 0.006)
    lon_lo, lon_hi = lon_min - pad_lon, lon_max + pad_lon
    lat_lo, lat_hi = lat_min - pad_lat, lat_max + pad_lat
    lat_centro  = 0.5 * (lat_lo + lat_hi)
    lon_centro  = 0.5 * (lon_lo + lon_hi)

    ax.set_aspect(1.0 / max(math.cos(math.radians(lat_centro)), 0.1), adjustable="box")
    ax.set_xlim(lon_lo, lon_hi)
    ax.set_ylim(lat_lo, lat_hi)

    # Ticks mínimos e discretos (apenas valores)
    ax.tick_params(labelsize=7.5, colors="#666666", length=3)
    ax.set_xlabel("Longitude (°WGS84)", fontsize=8, color="#555555", labelpad=4)
    ax.set_ylabel("Latitude (°WGS84)",  fontsize=8, color="#555555", labelpad=4)

    # ── 2. Polígono da área de estudo — BORDA VERMELHA + PREENCHIMENTO AMARELO ─
    has_poly = False
    for ring in info_area.get("aneis_area", []):
        arr = np.array(ring, dtype=float)
        # Preenchimento amarelo/bege
        ax.add_patch(MplPolygon(
            arr[:, :2], closed=True,
            facecolor=_COR_POL_FILL,
            edgecolor=_COR_POL_BORDA,
            linewidth=2.8,
            zorder=4,
        ))
        has_poly = True

    # Limite legal tracejado (se existir)
    for ring in info_area.get("aneis_legais", []):
        arr = np.array(ring, dtype=float)
        ax.add_patch(MplPolygon(
            arr[:, :2], closed=True, fill=False,
            edgecolor=_COR_POL_BORDA2, linewidth=2.0, linestyle="--", zorder=5,
        ))

    modo_sintetico = getattr(C, "FONTE_DADOS", "sintetico") == "sintetico"
    mostrar_aviso = bool(getattr(C, "MOSTRAR_AVISO_DADOS", False))
    modo_normal_v1 = modo_sintetico and not mostrar_aviso

    # ── 3. SEVs de fundo (opcional) ──────────────────────────────────────────
    tem_sim = False
    if incluir_simuladas and df_simuladas is not None and not df_simuladas.empty:
        sim_v = df_simuladas.dropna(subset=["Latitude", "Longitude"])
        sim_box = sim_v[
            (sim_v["Longitude"] >= lon_lo) & (sim_v["Longitude"] <= lon_hi)
            & (sim_v["Latitude"] >= lat_lo)  & (sim_v["Latitude"] <= lat_hi)
        ]
        if sim_box.empty:
            sim_box = sim_v.head(40)
        if not sim_box.empty:
            ax.scatter(
                sim_box["Longitude"], sim_box["Latitude"],
                marker="^", s=18, c=_COR_SIM,
                edgecolors="#6b7280", linewidths=0.4,
                alpha=0.45, zorder=5,
            )
            tem_sim = True

    # ── 4. SEVs principais: linhas de dispositivo + marcadores + etiquetas ───
    tem_placeholder = False if modo_normal_v1 else bool(info_area.get("eh_placeholder"))
    tem_medido      = False
    tem_carregada   = False
    n_sevs_mapa     = len(df_r_gps)
    muitas_sevs     = n_sevs_mapa > 25
    coord_counts: dict[tuple[float, float], int] = {}

    for _, r in df_r_gps.iterrows():
        lat_v = float(r["Latitude"])
        lon_v = float(r["Longitude"])
        pot   = str(r.get("Potencial", "medio")).lower().strip()
        cor_p = _COR_POT.get(pot, _COR_SEV_REAL)
        origem_reg = str(r.get("Origem", "")).lower().strip()
        if origem_reg == "carregada":
            tem_carregada = True

        default_gps = "simulado" if modo_normal_v1 else "ficticio_placeholder"
        orig_gps = str(r.get("Origem_GPS", default_gps)).lower()
        eh_ph = False if modo_normal_v1 else (orig_gps == "ficticio_placeholder")
        if eh_ph:
            tem_placeholder = True
        else:
            tem_medido = True

        # Linha do dispositivo (AB total = 2 × AB/2 máx) — omitida se mapa denso (>25)
        if not muitas_sevs:
            ab2 = r.get("Linha_AB2_max_m", r.get("AB2_max_m", np.nan))
            az  = r.get("Azimute_graus", np.nan)
            extremos = linha_dispositivo_coords(lat_v, lon_v, ab2, az)
            if extremos:
                (la1, lo1), (la2, lo2) = extremos
                ax.plot(
                    [lo1, lo2], [la1, la2],
                    color="#d97706" if eh_ph else "#0d2137",
                    linestyle="--" if eh_ph else "-",
                    linewidth=2.0, zorder=7, solid_capstyle="round",
                )

        # Marcador
        if eh_ph:
            ax.scatter([lon_v], [lat_v],
                       marker="D", s=100,
                       c=_COR_SEV_PH, edgecolors="#78350f",
                       linewidths=1.8, zorder=10)
        elif origem_reg == "carregada":
            ax.scatter([lon_v], [lat_v],
                       marker="D", s=55 if muitas_sevs else 95,
                       c=cor_p, edgecolors="#0d2137",
                       linewidths=1.5, zorder=11)
        else:
            ax.scatter([lon_v], [lat_v],
                       marker="o", s=34 if muitas_sevs else 110,
                       c=cor_p, edgecolors="white",
                       linewidths=0.8 if muitas_sevs else 2.0,
                       alpha=0.88 if muitas_sevs else 1.0, zorder=10)

        # Etiqueta deslocada (apenas até 25 SEVs para manter legibilidade)
        if not muitas_sevs:
            chave = (round(lat_v, 5), round(lon_v, 5))
            idx   = coord_counts.get(chave, 0)
            coord_counts[chave] = idx + 1
            dy_pts = 14 if idx % 2 == 0 else -20
            dx_pts = 12 + (idx // 2) * 16
            suf = " (fict.)" if eh_ph else ""
            ax.annotate(
                f"{r['SEV_ID']}{suf}",
                xy=(lon_v, lat_v),
                xytext=(dx_pts, dy_pts),
                textcoords="offset points",
                fontsize=9, fontweight="bold", color="#0d2137",
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec=_COR_SEV_PH if eh_ph else cor_p, lw=1.0, alpha=0.95),
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6),
                zorder=15,
            )

    # ── 5. Seta do Norte + Escala Gráfica ─────────────────────────────────────
    _desenhar_seta_norte(ax, x=0.955, y=0.945)
    escala_aprox = _desenhar_escala_grafica(ax, lat_centro, lon_lo, lon_hi, lat_lo, lat_hi)

    # ── 6. Título do mapa (topo) ───────────────────────────────────────────────
    fig.suptitle(
        "Mapa Cartográfico — Área de Estudo e Sondagens Eléctricas Verticais\n"
        "Cabo Ledo, Luanda, Angola",
        fontsize=13, fontweight="bold", color="#0d2137", y=0.975,
    )

    # Aviso de coordenadas fictícias apenas quando explicitamente activado ou em modo real com placeholder
    if (tem_placeholder or bool(info_area.get("eh_placeholder"))) and not modo_normal_v1:
        ax.text(
            0.5, -0.055,
            "⚠  COORDENADAS FICTÍCIAS (PLACEHOLDER) — Substituir pelo GPS real de campo",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.5, color="#92400e", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fef3c7", ec="#f59e0b", lw=1.2, alpha=0.95),
            zorder=25,
        )

    # ── 7. Legenda (canto superior direito — painel ax_leg) ───────────────────
    ax_leg.axis("off")
    ax_leg.set_facecolor("white")
    for sp in ax_leg.spines.values():
        sp.set_edgecolor("#aaaaaa"); sp.set_linewidth(0.8)

    rot_area = "Área de estudo (Cabo Ledo)" if modo_normal_v1 else info_area.get("rotulo", "Área de estudo")

    handles = []
    # Área de estudo: patch bege com borda vermelha
    handles.append(mpatches.Patch(
        facecolor=_COR_POL_FILL[:3] + (0.7,),
        edgecolor=_COR_POL_BORDA, linewidth=2.0,
        label=rot_area,
    ))
    if info_area.get("aneis_legais"):
        handles.append(Line2D(
            [0], [0], color=_COR_POL_BORDA2, lw=2.0, linestyle="--",
            label="Limite do Hipercentro Legal\n(Lei Municipal …)",
        ))

    if modo_normal_v1:
        if not muitas_sevs:
            handles.append(Line2D(
                [0], [0], color="#0d2137", lw=1.8,
                label="Linha do dispositivo (2 × AB/2 máx)",
            ))
        handles.append(Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor=_COR_SEV_REAL, markeredgecolor="white",
            ms=8.5, markeredgewidth=1.4,
            label="SEV (conjunto de teste)",
        ))
        if tem_carregada:
            handles.append(Line2D(
                [0], [0], marker="D", color="w",
                markerfacecolor=_COR_SEV_REAL, markeredgecolor="#0d2137",
                ms=7.5, markeredgewidth=1.4,
                label="SEV carregada",
            ))
        if tem_sim:
            handles.append(Line2D(
                [0], [0], marker="^", color="w",
                markerfacecolor=_COR_SIM, markeredgecolor="#475569",
                ms=7, label="Malha de referência (simulador)",
            ))
    else:
        handles.append(Line2D(
            [0], [0], color="#0d2137", lw=1.8,
            label="Linha do dispositivo (2 × AB/2 máx)",
        ))
        handles.append(Line2D(
            [0], [0], color=_COR_SEV_PH, lw=1.8, linestyle="--",
            label="Linha do dispositivo (fictícia)",
        ))
        handles.append(Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor=_COR_SEV_REAL, markeredgecolor="white",
            ms=9, markeredgewidth=1.5,
            label="SEV real — GPS medido / digitalizado",
        ))
        handles.append(Line2D(
            [0], [0], marker="D", color="w",
            markerfacecolor=_COR_SEV_PH, markeredgecolor="#78350f",
            ms=8, markeredgewidth=1.5,
            label="SEV real — Posição fictícia (a confirmar)",
        ))
        if tem_sim:
            handles.append(Line2D(
                [0], [0], marker="^", color="w",
                markerfacecolor=_COR_SIM, markeredgecolor="#475569",
                ms=7, label="SEV simulada (coord. fictícias)",
            ))

    for cls_lbl, cor_v in [
        ("Potencial aquífero Alto",  _COR_POT["alto"]),
        ("Potencial aquífero Médio", _COR_POT["medio"]),
        ("Potencial aquífero Baixo", _COR_POT["baixo"]),
    ]:
        handles.append(Line2D(
            [0], [0], marker="s", color="w",
            markerfacecolor=cor_v, ms=8, label=cls_lbl,
        ))

    leg = ax_leg.legend(
        handles=handles, loc="center", frameon=True,
        facecolor="white", edgecolor="#cccccc",
        fontsize=8.0, title="LEGENDA", title_fontsize=9.5,
        borderpad=0.9, labelspacing=0.65, handlelength=1.6,
    )
    leg.get_title().set_fontweight("bold")
    leg.get_title().set_color("#0d2137")

    # ── 8. Encarte de localização ─────────────────────────────────────────────
    _desenhar_encarte(ax_ins, lat_centro, lon_centro, lim_path)

    # ── 9. Bloco de título (canto inferior direito) ───────────────────────────
    ax_blk.axis("off")
    # Borda externa do bloco
    ax_blk.add_patch(FancyBboxPatch(
        (0.01, 0.01), 0.98, 0.98,
        boxstyle="square,pad=0.0",
        fc="#f8fafc", ec="#0d2137", lw=1.5,
        transform=ax_blk.transAxes, zorder=0,
    ))

    n_dentro = 0
    if not df_r_gps.empty and "Dentro_da_Area_Estudo" in df_r_gps.columns:
        n_dentro = int((df_r_gps["Dentro_da_Area_Estudo"] == 1).sum())

    if modo_normal_v1:
        avisos = ["DADOS SINTÉTICOS (TESTE)"]
        rot_qtd = f"SEVs MOSTRADAS: {len(df_r_gps)} ({n_dentro} na área)"
    else:
        avisos = []
        if tem_placeholder or bool(info_area.get("eh_placeholder")):
            avisos.append("⚠ POSIÇÕES FICTÍCIAS (PLACEHOLDER)")
        if tem_sim:
            avisos.append("⚠ INCLUI DADOS SIMULADOS")
        if not avisos:
            avisos.append("DADOS DE CAMPO REAIS (INV. PRELIM.)")
        rot_qtd = f"SEVs REAIS: {len(df_r_gps)} ({n_dentro} na área)"

    # Linha divisória horizontal interna
    ax_blk.plot([0.04, 0.96], [0.72, 0.72], color="#0d2137", lw=0.8,
                transform=ax_blk.transAxes, zorder=1)

    # Entidade / logo area (topo do bloco)
    ax_blk.text(
        0.5, 0.88,
        "CABO LEDO AQUÍFEROS\nModelagem Hidrogeológica",
        transform=ax_blk.transAxes,
        ha="center", va="center",
        fontsize=9, fontweight="bold", color="#0d2137",
        zorder=2,
    )

    # Corpo do bloco de título
    corpo = (
        f"TÍTULO: Área de Estudo e Rede SEV\n"
        f"DATA: {datetime.now().strftime('%d/%m/%Y')}\n"
        f"ESCALA APROX.: 1 : {escala_aprox:,}\n"
        f"DATUM: WGS84 · UTM 33S (EPSG:32733)\n"
        f"{rot_qtd}\n"
        + "\n".join(avisos)
    )
    ax_blk.text(
        0.06, 0.65, corpo,
        transform=ax_blk.transAxes,
        ha="left", va="top",
        fontsize=7.6, color="#1e293b",
        linespacing=1.45, family="monospace",
        zorder=2,
    )

    # ── Render final ──────────────────────────────────────────────────────────
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()
