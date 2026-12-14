"""Leitura das configurações (YAML) e dos caminhos de trabalho."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

RAIZ_REPO = Path(__file__).resolve().parents[2]
CONFIGS = RAIZ_REPO / "configs"


def carregar_yaml(caminho: str | Path) -> dict:
    with open(caminho, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@dataclass
class Caminhos:
    """Organização das pastas de dados.

    raiz: pasta de trabalho rápida (no Colab: /content/work, disco local da VM).
    persistente: onde ficam os resultados que precisam sobreviver à sessão
    (no Colab: uma pasta do Google Drive).
    """

    raiz: Path
    persistente: Path | None = None

    @property
    def brutos(self) -> Path:
        return self.raiz / "raw"

    @property
    def intermediarios(self) -> Path:
        return self.raiz / "interim"

    @property
    def final(self) -> Path:
        return self.raiz / "final"

    @property
    def revisao(self) -> Path:
        return self.raiz / "review"

    def criar(self) -> "Caminhos":
        for p in (self.brutos, self.intermediarios, self.final, self.revisao):
            p.mkdir(parents=True, exist_ok=True)
        return self


def caminhos_padrao() -> Caminhos:
    raiz = Path(os.environ.get("PORTEIRO_RAIZ", RAIZ_REPO / "data"))
    pers = os.environ.get("PORTEIRO_PERSISTENTE")
    return Caminhos(raiz=raiz, persistente=Path(pers) if pers else None)


def config_porteiro(caminho: str | Path | None = None) -> dict:
    return carregar_yaml(caminho or CONFIGS / "porteiro.yaml")


def config_fontes(caminho: str | Path | None = None) -> dict:
    return carregar_yaml(caminho or CONFIGS / "fontes.yaml")


def config_taxonomia(caminho: str | Path | None = None) -> dict:
    return carregar_yaml(caminho or CONFIGS / "taxonomia.yaml")
