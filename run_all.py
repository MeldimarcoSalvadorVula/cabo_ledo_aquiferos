# -*- coding: utf-8 -*-
"""run_all.py — Orquestrador completo do projecto Cabo Ledo v3.

Executa tudo de ponta a ponta:
  1. Verificar dados de treino e entrada
  2. (Opcional) Ler SEVs reais (.stg) se presentes e não processadas (ou se --ler-stg)
  3. (Opcional) Verificar dados calibrados v3 (A6)
  4. Garantir y_Potencial_Camada (N8, SEED+2) e análise de sensibilidade AHP
  5. Treinar modelos (T1–T6, T3a–e, v2 vs calibrado, v2+calibrado)
  6. Avaliar modelos (CV, Bootstrap IC 95%, LOSO T2+T5, permutação, relatório)
  7. Verificar domínio (A5+A6) e aplicar modelos finais v2+calibrado às SEVs reais (A4)
  8. Validar pipeline com furos simulados (C1 — predição T4)
  9. Gerar resumo unificado por SEV (N5: resumo_sev.csv)

Uso: python run_all.py [--ler-stg]
"""
import logging
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config as C

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_all")


def _passo_ler_sev_reais(forcar: bool = False):
    """Passo opcional: lê ficheiros .stg e gera CSVs em data/real/."""
    stg_files = list(C.DATA_REAL.glob("*.stg"))
    if not stg_files:
        logger.info("  Sem ficheiros .stg em data/real/ — passo ignorado")
        return False

    if not forcar and C.REAIS_CURVAS.exists() and C.REAIS_INVERSAO_5CAM.exists():
        logger.info("  CSVs reais já existem em data/real/ (%d .stg presentes) — use --ler-stg para reprocessar",
                    len(stg_files))
        return True

    logger.info("  A processar %d ficheiros .stg...", len(stg_files))
    from src.ler_sev_reais import principal
    principal(str(C.DATA_REAL), str(C.DATA_REAL))
    logger.info("  SEVs reais processadas ✓")
    return True


def main():
    t0 = time.time()
    forcar_stg = "--ler-stg" in sys.argv

    logger.info("╔══════════════════════════════════════════════╗")
    logger.info("║  Cabo Ledo v3 — Pipeline Completo           ║")
    logger.info("║  Treino SIMULADO (v2+calibrado) | SEVs Reais ║")
    logger.info("╚══════════════════════════════════════════════╝")

    # Passo 1: Verificar dados
    for p in (C.TREINO_CAMADAS, C.TREINO_SEV, C.VARIAVEIS_JSON):
        if not p.exists():
            logger.error("FALTA: %s", p)
            sys.exit(1)
    logger.info("── Passo 1: Dados base verificados ✓ ──")

    # Passo 2: SEVs reais (.stg) opcionais — apenas se FONTE_DADOS usar reais
    logger.info("── Passo 2: SEVs reais (.stg) ──")
    fonte_ativa = getattr(C, "FONTE_DADOS", "sintetico")
    if fonte_ativa in ("real", "ambos"):
        _passo_ler_sev_reais(forcar=forcar_stg)
    else:
        logger.info("  FONTE_DADOS='%s' — ficheiros reais de data/real/ não são lidos", fonte_ativa)

    # Passo 3: Dados calibrados (A6) opcionais
    logger.info("── Passo 3: Dados calibrados (A6) ──")
    if C.TREINO_SEV_CALIBRADO.exists() and C.TREINO_CAMADAS_CALIBRADO.exists():
        logger.info("  Dados calibrados presentes ✓")
    elif fonte_ativa in ("real", "ambos") and (ROOT / "src" / "gerar_calibrado.py").exists() and C.REAIS_CURVAS.exists():
        logger.info("  A gerar dados calibrados…")
        subprocess.run([sys.executable, str(ROOT / "src" / "gerar_calibrado.py"), str(ROOT)], check=True)
    else:
        logger.info("  Passo ignorado (dados calibrados já em disco ou modo sintético)")

    # Passo 4: AHP alvo por camada + sensibilidade (N8)
    logger.info("── Passo 4: Potencial por camada AHP (N8) ──")
    from src.potencial_ahp import gravar_alvos_ahp_datasets
    gravar_alvos_ahp_datasets()

    # Passo 5: Treinar modelos
    logger.info("── Passo 5: Treino completo v3 ──")
    from src.treino import treinar_tudo
    resultado = treinar_tudo()

    # Passo 6: Avaliar
    logger.info("── Passo 6: Avaliação e relatório ──")
    from src.avaliar import avaliar_tudo
    avaliacao = avaliar_tudo(resultado)

    # Passo 7: Conjunto de teste (420 SEVs) e, se aplicável, domínio/previsões reais
    logger.info("── Passo 7: Conjunto de teste sintético (420 SEVs) e domínio ──")
    from src.prever_reais import gerar_sevs_demo
    gerar_sevs_demo()
    if fonte_ativa in ("real", "ambos") and C.REAIS_CURVAS.exists() and C.REAIS_INVERSAO_5CAM.exists():
        from src.dominio import verificar_dominio_real
        from src.prever_reais import prever_reais
        dom = verificar_dominio_real()
        prever_reais(dominio_df=dom)

    # Passo 8: Validação com furos simulados (C1)
    logger.info("── Passo 8: Validação com furos simulados ──")
    from src.validar_furos import validar_furos
    validar_furos(
        furos_path=C.FUROS_SIMULADOS,
        previsoes_path=C.DIR_RESULTADOS / "previsoes_pontos.csv",
        te_ids=set(resultado["te_ids"]),
        label_origem="simulados",
    )

    # Passo 9: Resumo unificado por SEV (N5)
    logger.info("── Passo 9: Resumo por SEV (N5) ──")
    from src.gerar_resumo_sev import gerar_resumo_sev
    gerar_resumo_sev()

    elapsed = time.time() - t0
    logger.info("╔══════════════════════════════════════════════╗")
    logger.info("║  Pipeline concluído em %.1f segundos         ║", elapsed)
    logger.info("╚══════════════════════════════════════════════╝")

    if avaliacao.get("loso"):
        print("\nLOSO T2 (média =", f"{sum(avaliacao['loso'].values())/len(avaliacao['loso']):.4f}):")
        for sc, acc in sorted(avaliacao["loso"].items()):
            print(f"  {sc}: T2={acc:.4f} | T5={avaliacao.get('loso_t5', {}).get(sc, '—')}")

    print("\n✓ Modelos em: modelos/ (e modelos/v2cal/ para SEVs reais)")
    print("✓ Resultados em: resultados/")
    print("✓ Dashboard: streamlit run app/app_streamlit.py")


if __name__ == "__main__":
    main()
