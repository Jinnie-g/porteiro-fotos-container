"""Linha de comando:  python -m porteiro.cli <etapa> [opções]

Etapas, na ordem: coletar, ingerir, medir, embeddings, porteiro, revisar, consolidar
('tudo' roda todas). Pastas: variável PORTEIRO_RAIZ (padrão ./data).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import coleta, pipeline, revisao
from .config import CONFIGS, caminhos_padrao, config_fontes, config_porteiro, config_taxonomia
from .taxonomia import Taxonomia


def _embeddings(cam, cfg) -> np.ndarray:
    from .embeddings import calcular_embeddings

    img = pd.read_parquet(cam.intermediarios / "imagens_brutas.parquet").sort_values("idx_bruto")
    med = pd.read_parquet(cam.intermediarios / "medidas.parquet")
    ruins = set(med.loc[med.get("erro_leitura", pd.Series(dtype=object)).notna(), "arquivo"]) \
        if "erro_leitura" in med else set()
    ok = ~img["arquivo"].isin(ruins)
    e = cfg["embeddings"]
    sub = calcular_embeddings(img.loc[ok, "arquivo"].tolist(),
                              cam.intermediarios / f"embeddings_{e['modelo']}_validas.npy",
                              modelo=e["modelo"], lado=e["lado"], lote=e["lote"],
                              trabalhadores=e["trabalhadores"])
    emb = np.zeros((len(img), sub.shape[1]), dtype=np.float16)
    emb[ok.to_numpy()] = sub
    return emb


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="porteiro")
    ap.add_argument("etapa", choices=["coletar", "ingerir", "medir", "embeddings", "porteiro",
                                      "revisar", "consolidar", "tudo"])
    ap.add_argument("--fontes", default=str(CONFIGS / "fontes.yaml"))
    ap.add_argument("--porteiro", default=str(CONFIGS / "porteiro.yaml"))
    ap.add_argument("--taxonomia", default=str(CONFIGS / "taxonomia.yaml"))
    ap.add_argument("--revisao-manual", default=str(CONFIGS / "revisao_manual.csv"))
    ap.add_argument("--sem-embeddings", action="store_true",
                    help="pula DINOv2: pHash remove sem confirmação (menos preciso); só para testes")
    ap.add_argument("--processos", type=int, default=None)
    ap.add_argument("--refazer-coleta", action="store_true")
    a = ap.parse_args(argv)

    cam = caminhos_padrao().criar()
    cfg = config_porteiro(a.porteiro)
    tax = Taxonomia(config_taxonomia(a.taxonomia))
    fontes = config_fontes(a.fontes)["fontes"]
    etapas = ["coletar", "ingerir", "medir", "embeddings", "porteiro", "revisar", "consolidar"]
    fazer = etapas if a.etapa == "tudo" else [a.etapa]

    if "coletar" in fazer:
        coleta.coletar(fontes, cam.brutos, refazer=a.refazer_coleta)
    if "ingerir" in fazer:
        _, anot = pipeline.ingerir(fontes, cam, tax)
        falta = pipeline.classes_nao_mapeadas(anot)
        if len(falta):
            falta.to_csv(cam.revisao / "classes_nao_mapeadas.csv", index=False)
            print("[ingestão] (informativo) classes sem sugestão em configs/taxonomia.yaml:")
            print(falta.to_string(index=False))
    if "medir" in fazer:
        pipeline.medir(cam, a.processos)
    emb = None
    if not a.sem_embeddings and ({"embeddings", "porteiro"} & set(fazer)):
        emb = _embeddings(cam, cfg)
    if "porteiro" in fazer:
        df = pipeline.porteiro(cam, tax, cfg, emb, Path(a.revisao_manual))
        print(df.groupby(["decisao", "motivo"]).size().to_string())
    if "revisar" in fazer:
        dec = pd.read_parquet(cam.intermediarios / "decisoes.parquet")
        feitas = revisao.folhas_calibracao(cam.revisao) + revisao.folha_quarentena(dec, cam.revisao)
        print("[revisão] folhas geradas:", *map(str, feitas), sep="\n  ")
    if "consolidar" in fazer:
        df = pipeline.consolidar(cam, tax, cfg)
        print(f"[consolidar] imagens aceitas: {(df.decisao == 'aceita').sum()}")
        print(f"[consolidar] dataset final em {cam.final}")


if __name__ == "__main__":
    main()
