# -*- coding: utf-8 -*-
"""treino.py — Wrapper que chama treino_v3.treinar_tudo().

Mantém compatibilidade com run_all.py e avaliar.py.
"""
import logging
logger = logging.getLogger(__name__)

from src.treino_v3 import treinar_tudo  # noqa: F401

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    resultado = treinar_tudo()
    print("\nMétricas:")
    print(resultado["metricas"].to_string(index=False))
