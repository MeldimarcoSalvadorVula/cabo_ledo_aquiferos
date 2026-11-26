# -*- coding: utf-8 -*-
"""src/mapa_cartografico.py — Mapa cartográfico da área de estudo em memória (PNG e PDF).

Gera mapas em BytesIO usando matplotlib (nunca grava no disco por defeito e nunca
abre aplicações no cliente). Inclui todos os elementos obrigatórios da v3.3:
  1. Título e bloco de título no canto (entidade, data, escala aproximada, avisos).
  2. Polígono da área de estudo com contorno vermelho (+ limite tracejado opcional).
  3. SEVs reais (medidas vs placeholder fictício + linhas de dispositivo AB/2) e simuladas.
  4. Legenda completa (área, SEVs reais/simuladas, classes de potencial).
  5. Seta do Norte e escala gráfica calculada a partir da latitude.
  6. Encarte de localização a partir de limites_administrativos.geojson (ou aviso "encarte indisponível").
  7. Base neutra com quadrícula WGS84 ou mosaico online opcional com atribuição visível.
"""
from __future__ import annotations

from datetime import datetime
import io
import json
import math
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon as MplPolygon
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from src.geoespacial import carregar_area_estudo, linha_dispositivo_coords

_COR_POT = {
    "alto": "#1a8a5c",
    "medio": "#d4a017",
    "baixo": "#c0392b",
}


def _desenhar_seta_norte(ax, x_frac: float = 0.06, y_frac: float = 0.88) -> None:
    """Desenha seta do Norte em coordenadas normalizadas do eixo."""
    ax.annotate(
        "N",
        xy=(x_frac, y_frac + 0.08),
        xytext=(x_frac, y_frac - 0.03),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#0d2137",
        arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", lw=2.0, color="#0d2137"),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.92),
        zorder=20,
    )


def _desenhar_escala_grafica(ax, lat_centro: float, lon_min: float, lon_max: float, lat_min: float, lat_max: float) -> int:
    """Desenha barra de escala gráfica calculada a partir da latitude e devolve escala 1:N."""
    m_por_grau_lon = max(111320.0 * math.cos(math.radians(lat_centro)), 1000.0)
    largura_m = (lon_max - lon_min) * m_por_grau_lon

    # Escolher comprimento elegante (~20–30% da largura)
    alvo_m = largura_m * 0.25
    candidatos = [100, 200, 500, 1000, 2000, 5000, 10000]
    barra_m = min(candidatos, key=lambda c: abs(c - alvo_m))
    dlon_barra = barra_m / m_por_grau_lon

    x0 = lon_min + (lon_max - lon_min) * 0.05
    y0 = lat_min + (lat_max - lat_min) * 0.06
    h_bar = (lat_max - lat_min) * 0.015

    # Duas metades alternadas preto / branco
    meio = x0 + dlon_barra / 2.0
    ax.add_patch(plt.Rectangle((x0, y0), dlon_barra / 2.0, h_bar, fc="#0d2137", ec="#0d2137", lw=0.8, zorder=20))
    ax.add_patch(plt.Rectangle((meio, y0), dlon_barra / 2.0, h_bar, fc="white", ec="#0d2137", lw=0.8, zorder=20))

    label_fim = f"{barra_m / 1000:.0f} km" if barra_m >= 1000 and barra_m % 1000 == 0 else (
        f"{barra_m / 1000:.1f} km" if barra_m >= 1000 else f"{barra_m} m"
    )
    txt_kw = dict(fontsize=8, color="#0d2137", fontweight="bold", ha="center", va="bottom", zorder=21,
                  bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.75))
    ax.text(x0, y0 + h_bar * 1.35, "0", **txt_kw)
    ax.text(x0 + dlon_barra, y0 + h_bar * 1.35, label_fim, **txt_kw)

    # Escala aproximada assumindo largura física útil do painel ~18 cm (0.18 m)
    escala = int(round(max(largura_m / 0.18, 1000), -2))
    return escala


def _desenhar_encarte(ax_ins, lat_centro: float, lon_centro: float, limites_path: Path) -> bool:
    """Desenha encarte de localização se limites_administrativos.geojson existir; senão 'encarte indisponível'."""
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])
    ax_ins.set_facecolor("#f8fafc")
    for sp in ax_ins.spines.values():
        sp.set_edgecolor("#64748b")
        sp.set_linewidth(1.0)

    if limites_path.exists():
        try:
            gj = json.loads(limites_path.read_text(encoding="utf-8"))
            feats = gj.get("features", []) if isinstance(gj, dict) else []
            drawn = False
            for ft in feats:
                geom = ft.get("geometry") or {}
                gtype = geom.get("type", "")
                coords = geom.get("coordinates", [])
                rings = []
                if gtype == "Polygon" and coords:
                    rings = [coords[0]]
                elif gtype == "MultiPolygon":
                    rings = [p[0] for p in coords if p]
                for ring in rings:
                    arr = np.array(ring, dtype=float)
                    ax_ins.fill(arr[:, 0], arr[:, 1], fc="#e2e8f0", ec="#475569", lw=0.7)
                    drawn = True
            if drawn:
                ax_ins.plot([lon_centro], [lat_centro], marker="*", ms=10, color="#c0392b", zorder=10)
                ax_ins.set_title("Encarte — Localização", fontsize=8.5, fontweight="bold", color="#0d2137", pad=4)
                ax_ins.set_aspect("equal", adjustable="datalim")
                return True
        except Exception:
            pass

    ax_ins.text(
        0.5, 0.5,
        "Encarte de localização\n\nencarte indisponível\n(fornecer limites_administrativos.geojson\nem data/real/)",
        ha="center", va="center", fontsize=8, color="#475569", style="italic",
        transform=ax_ins.transAxes,
    )
    ax_ins.set_title("Encarte — Localização", fontsize=8.5, fontweight="bold", color="#0d2137", pad=4)
    return False


def gerar_mapa_cartografico(
    df_reais: pd.DataFrame,
    formato: str = "png",
    area_info: Optional[dict] = None,
    df_simuladas: Optional[pd.DataFrame] = None,
    incluir_simuladas: bool = True,
    limites_admin_path: Optional[Path] = None,
    dpi: int = 200,
) -> bytes:
    """Gera o mapa cartográfico da área de estudo em PNG ou PDF inteiramente em memória (BytesIO)."""
    fmt = formato.lower().strip()
    if fmt not in ("png", "pdf"):
        raise ValueError("Formato inválido: use 'png' ou 'pdf'.")

    info_area = area_info if area_info is not None else carregar_area_estudo()
    lim_path = Path(limites_admin_path) if limites_admin_path is not None else C.LIMITES_ADMIN_GEOJSON

    if df_simuladas is None and incluir_simuladas and C.GPS_FICTICIO.exists():
        df_simuladas = pd.read_csv(C.GPS_FICTICIO)

    fig = plt.figure(figsize=(13.5, 8.2), facecolor="white")
    gs = GridSpec(3, 2, figure=fig, width_ratios=[2.35, 1.0], height_ratios=[1.15, 0.95, 0.90],
                  wspace=0.08, hspace=0.18, left=0.06, right=0.97, top=0.90, bottom=0.07)

    ax = fig.add_subplot(gs[:, 0])
    ax_leg = fig.add_subplot(gs[0, 1])
    ax_ins = fig.add_subplot(gs[1, 1])
    ax_blk = fig.add_subplot(gs[2, 1])

    ax.set_facecolor("#f8fafc")
    ax.grid(True, linestyle=":", linewidth=0.6, color="#cbd5e1", zorder=1)

    # 1. Polígono da área de estudo e limites
    all_lons, all_lats = [], []
    for ring in info_area.get("aneis_area", []):
        arr = np.array(ring, dtype=float)
        all_lons.extend(arr[:, 0].tolist())
        all_lats.extend(arr[:, 1].tolist())
        ax.add_patch(MplPolygon(
            arr[:, :2], closed=True,
            facecolor=(0.75, 0.22, 0.17, 0.10),
            edgecolor="#c0392b", linewidth=2.3, zorder=4,
        ))
    for ring in info_area.get("aneis_legais", []):
        arr = np.array(ring, dtype=float)
        all_lons.extend(arr[:, 0].tolist())
        all_lats.extend(arr[:, 1].tolist())
        ax.add_patch(MplPolygon(
            arr[:, :2], closed=True, fill=False,
            edgecolor="#7f1d1d", linewidth=1.6, linestyle="--", zorder=5,
        ))

    # 2. SEVs reais com coordenadas válidas
    df_r_gps = df_reais.dropna(subset=["Latitude", "Longitude"]).copy() if not df_reais.empty else pd.DataFrame()
    if not df_r_gps.empty:
        all_lons.extend(df_r_gps["Longitude"].astype(float).tolist())
        all_lats.extend(df_r_gps["Latitude"].astype(float).tolist())

    if not all_lons:
        all_lons, all_lats = [13.22, 13.25], [-9.67, -9.64]

    lon_min, lon_max = min(all_lons), max(all_lons)
    lat_min, lat_max = min(all_lats), max(all_lats)
    pad_lon = max((lon_max - lon_min) * 0.28, 0.006)
    pad_lat = max((lat_max - lat_min) * 0.22, 0.005)
    lon_lo, lon_hi = lon_min - pad_lon, lon_max + pad_lon
    lat_lo, lat_hi = lat_min - pad_lat, lat_max + pad_lat
    lat_centro = 0.5 * (lat_lo + lat_hi)
    lon_centro = 0.5 * (lon_lo + lon_hi)
    ax.set_aspect(1.0 / max(math.cos(math.radians(lat_centro)), 0.1), adjustable="box")
    ax.set_xlim(lon_lo, lon_hi)
    ax.set_ylim(lat_lo, lat_hi)

    # 3. Plot SEVs simuladas (fictícias) dentro do recorte ou com extensão visível
    tem_sim = False
    if incluir_simuladas and df_simuladas is not None and not df_simuladas.empty:
        sim_v = df_simuladas.dropna(subset=["Latitude", "Longitude"])
        sim_box = sim_v[
            (sim_v["Longitude"] >= lon_lo) & (sim_v["Longitude"] <= lon_hi)
            & (sim_v["Latitude"] >= lat_lo) & (sim_v["Latitude"] <= lat_hi)
        ]
        if sim_box.empty:
            sim_box = sim_v.head(40)
        if not sim_box.empty:
            ax.scatter(
                sim_box["Longitude"], sim_box["Latitude"],
                marker="^", s=24, c="#94a3b8", edgecolors="#475569", linewidths=0.5,
                alpha=0.55, zorder=6,
            )
            tem_sim = True

    # 4. Plot SEVs reais (linhas de dispositivo + marcadores + etiquetas sem sobreposição)
    tem_placeholder = bool(info_area.get("eh_placeholder"))
    tem_medido = False
    coord_counts: dict[tuple[float, float], int] = {}

    for _, r in df_r_gps.iterrows():
        lat_v = float(r["Latitude"])
        lon_v = float(r["Longitude"])
        pot = str(r.get("Potencial", "medio")).lower().strip()
        cor = _COR_POT.get(pot, "#1a6fb4")
        orig_gps = str(r.get("Origem_GPS", "ficticio_placeholder")).lower()
        eh_ph = orig_gps == "ficticio_placeholder"
        if eh_ph:
            tem_placeholder = True
        else:
            tem_medido = True

        # Linha do dispositivo (2 * AB/2 máx orientado por azimute)
        ab2 = r.get("Linha_AB2_max_m", r.get("AB2_max_m", np.nan))
        az = r.get("Azimute_graus", np.nan)
        extremos = linha_dispositivo_coords(lat_v, lon_v, ab2, az)
        if extremos:
            (la1, lo1), (la2, lo2) = extremos
            ax.plot(
                [lo1, lo2], [la1, la2],
                color="#0d2137" if not eh_ph else "#d97706",
                linestyle="-" if not eh_ph else "--",
                linewidth=1.8, zorder=8,
            )

        ax.scatter(
            [lon_v], [lat_v],
            marker="D" if eh_ph else "o",
            s=95 if not eh_ph else 85,
            c=cor,
            edgecolors="#0d2137" if not eh_ph else "#78350f",
            linewidths=1.6,
            zorder=10,
        )

        # Escalonamento vertical das etiquetas quando há múltiplas SEVs no mesmo ponto
        chave = (round(lat_v, 5), round(lon_v, 5))
        idx_mesmo = coord_counts.get(chave, 0)
        coord_counts[chave] = idx_mesmo + 1
        dy_pts = 12 if idx_mesmo % 2 == 0 else -18
        dx_pts = 10 + (idx_mesmo // 2) * 14
        suf_ph = " (fict.)" if eh_ph else ""
        ax.annotate(
            f"{r['SEV_ID']}{suf_ph}",
            xy=(lon_v, lat_v),
            xytext=(dx_pts, dy_pts),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#0d2137",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=cor, lw=1.0, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.7),
            zorder=15,
        )

    # 5. Seta do Norte, Escala Gráfica e Títulos dos Eixos
    _desenhar_seta_norte(ax)
    escala_aprox = _desenhar_escala_grafica(ax, lat_centro, lon_lo, lon_hi, lat_lo, lat_hi)

    ax.set_xlabel("Longitude (graus decimais WGS84)", fontsize=9.5, color="#334155")
    ax.set_ylabel("Latitude (graus decimais WGS84)", fontsize=9.5, color="#334155")
    ax.tick_params(labelsize=8.5, colors="#475569")

    # 6. Título principal + atribuição de base no rodapé do eixo
    fig.suptitle(
        "Mapa Cartográfico — Área de Estudo e Sondagens Eléctricas Verticais (Cabo Ledo, Angola)",
        fontsize=13, fontweight="bold", color="#0d2137", y=0.96,
    )
    ax.text(
        0.99, 0.015,
        "Base cartográfica neutra WGS84 · Dados de campo SuperSting · Sem validação por furos",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="#475569",
        bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.8),
        zorder=20,
    )

    # 7. Painel direito superior — Legenda
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], color="#c0392b", lw=2.3, label=info_area.get("rotulo", "Área de estudo")),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1a8a5c", markeredgecolor="#0d2137",
               ms=8, label="SEV real — GPS medido (Alto/Médio/Baixo)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#d4a017", markeredgecolor="#78350f",
               ms=7.5, label="SEV real — Posição fictícia / a confirmar"),
        Line2D([0], [0], color="#d97706", lw=1.8, linestyle="--", label="Linha do dispositivo (2 × AB/2 máx)"),
    ]
    if info_area.get("aneis_legais"):
        handles.append(Line2D([0], [0], color="#7f1d1d", lw=1.6, linestyle="--", label="Limite legal (tracejado)"))
    if tem_sim:
        handles.append(Line2D([0], [0], marker="^", color="w", markerfacecolor="#94a3b8",
                              markeredgecolor="#475569", ms=6.5, label="SEV simulada (coord. fictícias)"))
    for cls_lbl, cor_v in [("Potencial Alto", _COR_POT["alto"]),
                           ("Potencial Médio", _COR_POT["medio"]),
                           ("Potencial Baixo", _COR_POT["baixo"])]:
        handles.append(Line2D([0], [0], marker="s", color="w", markerfacecolor=cor_v, ms=7, label=cls_lbl))

    ax_leg.legend(
        handles=handles, loc="center", frameon=True, facecolor="white", edgecolor="#cbd5e1",
        fontsize=8, title="LEGENDA", title_fontsize=9, borderpad=0.8,
    )

    # 8. Painel direito central — Encarte
    _desenhar_encarte(ax_ins, lat_centro, lon_centro, lim_path)

    # 9. Painel direito inferior — Bloco de Título
    ax_blk.axis("off")
    ax_blk.add_patch(FancyBboxPatch(
        (0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.02",
        fc="#f8fafc", ec="#0d2137", lw=1.3, transform=ax_blk.transAxes,
    ))
    avisos_blk = []
    if tem_placeholder:
        avisos_blk.append("POSIÇÕES FICTÍCIAS (PLACEHOLDER)")
    if tem_sim:
        avisos_blk.append("INCLUI DADOS SIMULADOS")
    aviso_linhas = "\n  ".join(avisos_blk) if avisos_blk else "DADOS DE CAMPO REAIS (INV. PRELIM.)"
    n_dentro = int((df_r_gps.get("Dentro_da_Area_Estudo", pd.Series(0, index=df_r_gps.index)) == 1).sum()) if not df_r_gps.empty else 0

    bloco_txt = (
        f"PROJECTO: Cabo Ledo Aquíferos (v3.3)\n"
        f"TÍTULO: Área de Estudo e Rede SEV\n"
        f"DATA: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"ESCALA APROX.: 1 : {escala_aprox:,}\n"
        f"DATUM / PROJ.: WGS84 · Ref. UTM 33S\n"
        f"SEVs REAIS NO MAPA: {len(df_r_gps)} ({n_dentro} na área)\n"
        f"AVISO:\n  {aviso_linhas}"
    )
    ax_blk.text(
        0.06, 0.92, bloco_txt,
        transform=ax_blk.transAxes, va="top", ha="left",
        fontsize=7.6, color="#0f172a", linespacing=1.35, family="monospace",
    )

    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
