# -*- coding: utf-8 -*-
"""run_all.py — Orquestrador do projecto Cabo Ledo v2.

Executa tudo de ponta a ponta:
  1. Verificar dados
  2. Treinar modelos (T1–T4)
  3. Avaliar e gerar resultados
  4. Gerar relatório

Uso: python run_all.py
"""
import logging
import sys
import time
from pathlib import Path

# Garantir que a raiz do projecto está no path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config as C

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_all")


def main():
    t0 = time.time()
    logger.info("╔══════════════════════════════════════════════╗")
    logger.info("║  Cabo Ledo v2 — Pipeline Completo           ║")
    logger.info("║  Dados SIMULADOS (semente 42)                ║")
    logger.info("╚══════════════════════════════════════════════╝")

    # ── Passo 1: Verificar dados ──
    logger.info("── Passo 1: Verificar dados ──")
    if not C.TREINO_CAMADAS.exists():
        logger.error("FALTA: %s", C.TREINO_CAMADAS)
        sys.exit(1)
    if not C.TREINO_SEV.exists():
        logger.error("FALTA: %s", C.TREINO_SEV)
        sys.exit(1)
    if not C.VARIAVEIS_JSON.exists():
        logger.error("FALTA: %s", C.VARIAVEIS_JSON)
        sys.exit(1)
    logger.info("  Dados verificados ✓")

    # ── Passo 2: Treinar modelos ──
    logger.info("── Passo 2: Treinar modelos ──")
    from src.treino import treinar_tudo
    resultado = treinar_tudo()
    logger.info("  Treino concluído ✓")

    # ── Passo 3: Avaliar ──
    logger.info("── Passo 3: Avaliar e gerar resultados ──")
    from src.avaliar import avaliar_tudo
    avaliacao = avaliar_tudo(resultado)
    logger.info("  Avaliação concluída ✓")

    # ── Passo 4: Validação com furos simulados ──
    logger.info("── Passo 4: Validação com furos simulados ──")
    logger.info("  ⚠ Teste do pipeline — NÃO é validação de campo")
    from src.validar_furos import validar_furos
    te_ids_set = set(resultado["te_ids"])
    validar_furos(
        furos_path=C.FUROS_SIMULADOS,
        previsoes_path=C.DIR_RESULTADOS / "previsoes_pontos.csv",
        te_ids=te_ids_set,
        label_origem="simulados",
    )
    logger.info("  Validação com furos concluída ✓")

    # ── Resumo final ──
    elapsed = time.time() - t0
    logger.info("╔══════════════════════════════════════════════╗")
    logger.info("║  Pipeline concluído em %.1f segundos         ║", elapsed)
    logger.info("╚══════════════════════════════════════════════╝")

    # Mostrar métricas principais
    metricas = resultado["metricas"]
    print("\n" + "=" * 60)
    print("MÉTRICAS PRINCIPAIS")
    print("=" * 60)
    print(metricas.to_string(index=False))
    print("=" * 60)

    if avaliacao.get("loso"):
        print("\nLOSO (Leave-One-Scenario-Out):")
        for sc, acc in sorted(avaliacao["loso"].items()):
            print(f"  {sc}: {acc:.4f}")

    print(f"\n✓ Modelos em: modelos/")
    print(f"✓ Resultados em: resultados/")
    print(f"✓ Dashboard: streamlit run app/app_streamlit.py")


if __name__ == "__main__":
    main()
