#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cria o modelo de upload de SEVs em Excel para o dashboard v3."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side


def criar_modelo(destino: Path) -> None:
    wb = openpyxl.Workbook()

    header_fill = PatternFill("solid", fgColor="1F4E79")
    header_font = Font(color="FFFFFF", bold=True)
    thin = Side(style="thin", color="AAAAAA")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    # --- Folha Curvas ---
    ws = wb.active
    ws.title = "Curvas"

    headers = [
        ("AB_2_m", 18, "Distância AB/2 (m)"),
        ("MN_2_m", 18, "Distância MN/2 (m)"),
        ("Apparent_Resistivity_Ohm_m", 35, "Resistividade aparente (Ohm.m)"),
        ("Resistance_V_I_Ohm", 24, "Resistência V/I (Ohm) — opcional"),
    ]

    for col_idx, (col_id, width, label) in enumerate(headers, start=1):
        ws.column_dimensions[chr(64 + col_idx)].width = width
        cell = ws.cell(row=1, column=col_idx, value=label)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
        cell.border = border

    # Linha de exemplo
    for col_idx, val in enumerate([12.5, 2.5, 48.3, ""], start=1):
        ws.cell(row=2, column=col_idx, value=val).border = border

    # Linhas vazias formatadas
    for row in range(3, 52):
        for col_idx in range(1, 5):
            ws.cell(row=row, column=col_idx).border = border

    # --- Folha Notas ---
    ws2 = wb.create_sheet("Notas")
    ws2.column_dimensions["A"].width = 55

    linhas = [
        ("MODELO DE UPLOAD DE SEVs — Cabo Ledo v3", True, 14, "1F4E79"),
        ("", False, 11, "000000"),
        ("INSTRUCOES:", True, 11, "000000"),
        ("1. Preencha a folha Curvas com os dados de campo.", False, 11, "000000"),
        ("2. Cada linha corresponde a um par AB/2 e MN/2 medido.", False, 11, "000000"),
        ("3. As colunas AB_2_m e MN_2_m sao obrigatorias.", False, 11, "000000"),
        ("4. A coluna Apparent_Resistivity_Ohm_m e obrigatoria.", False, 11, "000000"),
        ("5. Resistance_V_I_Ohm e opcional (verificacao do QC).", False, 11, "000000"),
        ("6. Guarde como .xlsx e faca upload no dashboard.", False, 11, "000000"),
        ("", False, 11, "000000"),
        ("FORMATOS ACEITES:", True, 11, "000000"),
        ("  .stg  — SuperSting (AGI)", False, 11, "000000"),
        ("  .csv  — com colunas AB_2_m, MN_2_m, Apparent_Resistivity_Ohm_m", False, 11, "000000"),
        ("  .xlsx — este modelo", False, 11, "000000"),
        ("", False, 11, "000000"),
        ("LIMITES:", True, 11, "000000"),
        ("  Tamanho maximo: 5 MB", False, 11, "000000"),
        ("  Registos maximos: 500 (apos QC)", False, 11, "000000"),
        ("", False, 11, "000000"),
        ("NOTAS:", True, 11, "000000"),
        ("  As coordenadas GPS sao opcionais (formulario do dashboard).", False, 11, "000000"),
        ("  A inversao e automatica (3-5 camadas por BIC, 30 inicios).", False, 11, "000000"),
        ("  E preliminar: confirmar em IPI2Win/pyGIMLi e com furos.", False, 11, "000000"),
        ("  O upload NAO retreina os modelos (sem rotulos de furos).", False, 11, "000000"),
    ]

    for row_idx, (texto, bold, size, color) in enumerate(linhas, start=1):
        cell = ws2.cell(row=row_idx, column=1, value=texto)
        cell.font = Font(bold=bold, size=size, color=color)

    destino.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(destino))
    print(f"Criado: {destino}  ({destino.stat().st_size:,} bytes)")


if __name__ == "__main__":
    out = ROOT / "data" / "real" / "modelo_upload_sevs_v3.xlsx"
    criar_modelo(out)
