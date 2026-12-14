"""Harmonização de classes: nome de origem -> classe canônica.

Ordem de resolução para cada (fonte, classe_origem):
  1. mapeamento específico da fonte  (taxonomia.yaml -> por_fonte)
  2. sinônimos globais               (taxonomia.yaml -> sinonimos)
  3. não mapeada -> "?"              (a imagem vai para quarentena, não é descartada)

O valor especial "ignorar" remove a caixa (ex.: 'Not Damage', 'Cat').
"""

from __future__ import annotations

import re

NAO_MAPEADA = "?"
IGNORAR = "ignorar"


def normalizar_nome(nome: str) -> str:
    n = str(nome).strip().lower()
    n = re.sub(r"^damage\s*-\s*", "", n)  # "DAMAGE - MINOR DENT" -> "minor dent"
    n = re.sub(r"[\s_\-]+", " ", n)
    return n.strip()


class Taxonomia:
    def __init__(self, cfg: dict):
        self.classes: list[str] = list(cfg["classes"].keys())
        self.descricoes: dict = cfg["classes"]
        self.sinonimos: dict[str, str] = {}
        for canonica, lista in (cfg.get("sinonimos") or {}).items():
            for s in lista:
                self.sinonimos[normalizar_nome(s)] = canonica
        self.por_fonte: dict[str, dict[str, str]] = {
            fonte: {normalizar_nome(k): v for k, v in (m or {}).items()}
            for fonte, m in (cfg.get("por_fonte") or {}).items()
        }
        validas = set(self.classes) | {IGNORAR}
        for origem, alvo in list(self.sinonimos.items()) + [
            (k, v) for m in self.por_fonte.values() for k, v in m.items()
        ]:
            if alvo not in validas:
                raise ValueError(f"Classe canônica desconhecida '{alvo}' (de '{origem}')")

    def mapear(self, fonte_id: str, classe_origem: str) -> str:
        especifico = self.por_fonte.get(fonte_id, {})
        chave = normalizar_nome(classe_origem)
        if chave in especifico:
            return especifico[chave]
        return self.sinonimos.get(normalizar_nome(classe_origem), NAO_MAPEADA)

    def indice(self, classe: str) -> int:
        return self.classes.index(classe)
