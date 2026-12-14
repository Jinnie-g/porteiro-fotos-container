"""Folhas de contato para revisão humana e calibração de limiares.

A literatura de deduplicação (SemDeDup; Barz & Denzler, 2020) escolhe o limiar
olhando pares. Aqui geramos, para cada faixa de similaridade, uma grade de pares
lado a lado: você olha e decide a partir de qual faixa os pares são "a mesma foto".
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageOps

MINIATURA = 192


def _mini(caminho: str) -> Image.Image:
    try:
        with Image.open(caminho) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            return ImageOps.pad(im, (MINIATURA, MINIATURA), color=(30, 30, 30))
    except Exception:
        return Image.new("RGB", (MINIATURA, MINIATURA), (120, 0, 0))


def grade_de_pares(pares: pd.DataFrame, saida: Path, titulo: str, max_pares: int = 24,
                   semente: int = 0) -> Path | None:
    if pares.empty:
        return None
    amostra = pares.sample(min(max_pares, len(pares)), random_state=semente)
    colunas = 2
    linhas = (len(amostra) + colunas - 1) // colunas
    margem, legenda = 8, 18
    W = colunas * (2 * MINIATURA + 3 * margem)
    H = 30 + linhas * (MINIATURA + legenda + margem)
    tela = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(tela)
    d.text((margem, 8), titulo, fill="black")
    for k, r in enumerate(amostra.itertuples()):
        lin, col = divmod(k, colunas)
        x0 = col * (2 * MINIATURA + 3 * margem) + margem
        y0 = 30 + lin * (MINIATURA + legenda + margem)
        tela.paste(_mini(r.arquivo_a), (x0, y0))
        tela.paste(_mini(r.arquivo_b), (x0 + MINIATURA + margem, y0))
        d.text((x0, y0 + MINIATURA + 2),
               f"{r.valor:.3f} | {str(r.fonte_a)[:14]} x {str(r.fonte_b)[:14]}", fill="black")
    saida.parent.mkdir(parents=True, exist_ok=True)
    tela.save(saida, quality=90)
    return saida


def folhas_calibracao(pasta_revisao: Path, faixas_cos=(0.85, 0.90, 0.93, 0.95, 0.97, 1.01),
                      faixas_hamming=(0, 2, 4, 6, 8, 11)) -> list[Path]:
    feitas = []
    sem = pasta_revisao / "pares_semanticos.csv"
    if sem.exists():
        p = pd.read_csv(sem)
        for a, b in zip(faixas_cos[:-1], faixas_cos[1:]):
            f = grade_de_pares(p[(p.valor >= a) & (p.valor < b)],
                               pasta_revisao / f"calib_cos_{a:.2f}-{min(b, 1):.2f}.jpg",
                               f"DINOv2 cosseno em [{a:.2f}, {min(b, 1):.2f})")
            feitas += [f] if f else []
    ph = pasta_revisao / "pares_phash.csv"
    if ph.exists():
        p = pd.read_csv(ph)
        for a, b in zip(faixas_hamming[:-1], faixas_hamming[1:]):
            f = grade_de_pares(p[(p.valor >= a) & (p.valor < b)],
                               pasta_revisao / f"calib_hamming_{a}-{b - 1}.jpg",
                               f"pHash D4 Hamming em [{a}, {b - 1}]")
            feitas += [f] if f else []
    return feitas


def folha_quarentena(decisoes: pd.DataFrame, pasta_revisao: Path, por_motivo: int = 30) -> list[Path]:
    feitas = []
    q = decisoes[decisoes["decisao"] == "quarentena"]
    for motivo, g in q.groupby("motivo"):
        g = g.sample(min(por_motivo, len(g)), random_state=0)
        pares = pd.DataFrame({"arquivo_a": g["arquivo"], "arquivo_b": g["arquivo"],
                              "fonte_a": g["fonte_id"], "fonte_b": "",
                              "valor": g.get("atipicidade", pd.Series(0, index=g.index)).fillna(0)})
        f = grade_de_pares(pares, pasta_revisao / f"quarentena_{motivo.strip('?')}.jpg",
                           f"Quarentena: {motivo}", max_pares=por_motivo)
        feitas += [f] if f else []
    return feitas
