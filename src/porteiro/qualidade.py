"""Medidas por imagem, numa única leitura do arquivo.

- sha256 dos bytes do arquivo (duplicata literal: o mesmo arquivo)
- sha256 dos PIXELS decodificados (duplicata literal: mesma imagem salva com
  outros metadados/EXIF ou outro formato sem perda, ex. PNG <-> PNG)
- decodifica (arquivo corrompido?), largura/altura, modo de cor
- nitidez: variância do Laplaciano (Pech-Pacheco et al., 2000)
- exposição: brilho médio e fração de pixels estourados/escuros
- tons de cinza: imagem colorida que na prática é cinza (Roboflow "grayscale")
- pHash 64 bits das 8 transformações do grupo diedral D4 (rotações de 90° e
  espelhamentos), para reconhecer cópias geradas por augmentation (flip/rot90)
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LADO_ANALISE = 512  # medidas de nitidez/exposição numa versão reduzida (mais estável e rápido)


def _transformacoes_d4(im: Image.Image) -> list[Image.Image]:
    espelho = ImageOps.mirror(im)
    saida = []
    for base in (im, espelho):
        for rot in (0, 90, 180, 270):
            saida.append(base.rotate(rot, expand=True) if rot else base)
    return saida


def phash_bits(im: Image.Image, tamanho: int = 8, fator: int = 4) -> np.ndarray:
    """pHash (DCT) como vetor de 64 bits booleanos; igual ao imagehash.phash."""
    import imagehash

    return imagehash.phash(im, hash_size=tamanho, highfreq_factor=fator).hash.flatten()


def medir_imagem(caminho: str) -> dict:
    caminho = Path(caminho)
    r: dict = {"arquivo": str(caminho)}
    try:
        dados = caminho.read_bytes()
        r["sha256"] = hashlib.sha256(dados).hexdigest()
        r["bytes"] = len(dados)
        with Image.open(caminho) as im:
            im = ImageOps.exif_transpose(im)
            r["formato"] = im.format or caminho.suffix.lstrip(".").upper()
            r["modo"] = im.mode
            r["largura"], r["altura"] = im.size
            rgb = im.convert("RGB")
            px = np.asarray(rgb)
            r["sha256_pixels"] = hashlib.sha256(
                f"{px.shape}".encode() + px.tobytes()).hexdigest()
    except Exception as e:  # arquivo corrompido / truncado / não é imagem
        r["erro_leitura"] = f"{type(e).__name__}: {e}"[:200]
        return r

    import cv2

    peq = rgb.copy()
    peq.thumbnail((LADO_ANALISE, LADO_ANALISE))
    arr = np.asarray(peq)
    cinza = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    r["nitidez_lap"] = float(cv2.Laplacian(cinza, cv2.CV_64F).var())
    r["brilho"] = float(cinza.mean())
    r["frac_estourado"] = float((cinza >= 250).mean())
    r["frac_escuro"] = float((cinza <= 5).mean())
    canais = arr.astype(np.int16)
    r["cromaticidade"] = float(np.abs(canais - canais.mean(axis=2, keepdims=True)).mean())
    # Tons de cinza: R=G=B em (quase) todo pixel. A média acima confunde foto colorida
    # de contêiner branco/cinza com imagem convertida para cinza; o percentil 99 da
    # diferença máx-mín entre canais não: cinza real dá 0-2, foto colorida >= 9.
    r["croma_p99"] = float(np.percentile(canais.max(axis=2) - canais.min(axis=2), 99))
    bits = np.stack([phash_bits(t) for t in _transformacoes_d4(rgb.convert("L"))])
    r["phash_d4"] = np.packbits(bits, axis=1).tobytes()  # 8 x 8 bytes
    return r


def medir_lote(caminhos: list[str], processos: int | None = None) -> list[dict]:
    from tqdm.auto import tqdm

    if processos == 1:
        return [medir_imagem(c) for c in tqdm(caminhos, desc="medindo")]
    with ProcessPoolExecutor(max_workers=processos) as ex:
        return list(tqdm(ex.map(medir_imagem, caminhos, chunksize=32),
                         total=len(caminhos), desc="medindo"))


def desempacotar_phash(blob: bytes) -> np.ndarray:
    """bytes (8 transformações x 8 bytes) -> matriz booleana 8 x 64."""
    return np.unpackbits(np.frombuffer(blob, dtype=np.uint8).reshape(8, 8), axis=1).astype(bool)


def checar_caixas(anots: list[dict], largura: int, altura: int, cfg: dict) -> tuple[list[dict], list[str]]:
    """Recorta caixas à imagem e remove degeneradas. Retorna (caixas_ok, avisos)."""
    ok, avisos = [], []
    area_img = float(largura * altura)
    for a in anots:
        x1, y1 = max(0.0, a["x"]), max(0.0, a["y"])
        x2, y2 = min(float(largura), a["x"] + a["w"]), min(float(altura), a["y"] + a["h"])
        w, h = x2 - x1, y2 - y1
        if w < cfg["caixa_lado_min_px"] or h < cfg["caixa_lado_min_px"]:
            avisos.append("caixa_degenerada")
            continue
        if (x1, y1, x2, y2) != (a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]):
            avisos.append("caixa_recortada")
        if w * h / area_img > cfg["caixa_frac_area_max"]:
            avisos.append("caixa_quase_imagem_inteira")
        ok.append({**a, "x": x1, "y": y1, "w": w, "h": h})
    return ok, sorted(set(avisos))
