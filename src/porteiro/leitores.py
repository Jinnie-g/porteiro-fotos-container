"""Leitores de anotação: COCO, YOLO e Pascal VOC -> formato interno único.

Formato interno (um dicionário por imagem):
    {
      "arquivo": Path absoluto da imagem,
      "split_origem": "train" | "valid" | "test" | "",
      "largura": int | None, "altura": int | None,
      "anotacoes": [ {"classe_origem": str, "x": float, "y": float,
                      "w": float, "h": float, "poligono": list[float] | None} ]
    }
Caixas em PIXELS, canto superior esquerdo (x, y) + largura/altura (w, h).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

import yaml

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
NOMES_SPLIT = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}


def _split_do_caminho(caminho: Path, raiz: Path) -> str:
    for parte in caminho.relative_to(raiz).parts:
        if parte.lower() in NOMES_SPLIT:
            return NOMES_SPLIT[parte.lower()]
    return ""


def detectar_formato(raiz: Path) -> str:
    raiz = Path(raiz)
    if any(raiz.rglob("*.coco.json")) or any(raiz.rglob("_annotations*.json")):
        return "coco"
    if any(raiz.rglob("data.yaml")) or any(p.name == "labels" for p in raiz.rglob("labels")):
        return "yolo"
    if any(raiz.rglob("*.xml")):
        return "voc"
    return "somente_imagens"


# --------------------------------------------------------------------- COCO
def ler_coco(raiz: Path) -> Iterator[dict]:
    """Lê todos os JSON COCO da pasta (Roboflow gera um por split)."""
    raiz = Path(raiz)
    jsons = sorted(set(raiz.rglob("*.coco.json")) | set(raiz.rglob("_annotations*.json")))
    for js in jsons:
        dados = json.loads(js.read_text(encoding="utf-8"))
        anotadas = {a["category_id"] for a in dados.get("annotations", [])}
        cats = {}
        for c in dados.get("categories", []):
            # O Roboflow cria uma categoria "guarda-chuva" (supercategory "none")
            # com o nome do projeto e nenhuma anotação: não é uma classe real.
            if c.get("supercategory") == "none" and c["id"] not in anotadas:
                continue
            cats[c["id"]] = str(c["name"])
        por_imagem: dict[int, list] = {}
        for a in dados.get("annotations", []):
            if a.get("category_id") not in cats or not a.get("bbox"):
                continue
            x, y, w, h = (float(v) for v in a["bbox"])
            seg = a.get("segmentation")
            pol = seg[0] if isinstance(seg, list) and seg and isinstance(seg[0], list) else None
            por_imagem.setdefault(a["image_id"], []).append(
                {"classe_origem": cats[a["category_id"]], "x": x, "y": y, "w": w, "h": h,
                 "poligono": pol}
            )
        for img in dados.get("images", []):
            arquivo = js.parent / img["file_name"]
            if not arquivo.exists():
                continue
            yield {
                "arquivo": arquivo.resolve(),
                "split_origem": _split_do_caminho(js, raiz),
                "largura": img.get("width"),
                "altura": img.get("height"),
                "anotacoes": por_imagem.get(img["id"], []),
            }


# --------------------------------------------------------------------- YOLO
def _nomes_yolo(raiz: Path) -> dict[int, str]:
    for dy in raiz.rglob("data.yaml"):
        cfg = yaml.safe_load(dy.read_text(encoding="utf-8")) or {}
        nomes = cfg.get("names")
        if isinstance(nomes, dict):
            return {int(k): str(v) for k, v in nomes.items()}
        if isinstance(nomes, list):
            return dict(enumerate(map(str, nomes)))
    return {}


def ler_yolo(raiz: Path) -> Iterator[dict]:
    from PIL import Image

    raiz = Path(raiz)
    nomes = _nomes_yolo(raiz)
    for img in sorted(raiz.rglob("*")):
        if img.suffix.lower() not in EXTENSOES_IMAGEM or "images" not in img.parts:
            continue
        partes = list(img.parts)
        i = len(partes) - 1 - partes[::-1].index("images")
        partes[i] = "labels"
        rotulo = Path(*partes).with_suffix(".txt")
        try:
            with Image.open(img) as im:
                largura, altura = im.size
        except Exception:
            largura = altura = None
        anots = []
        if rotulo.exists() and largura:
            for linha in rotulo.read_text().splitlines():
                v = linha.split()
                if len(v) < 5:
                    continue
                cls = int(float(v[0]))
                nums = [float(t) for t in v[1:]]
                pol = None
                if len(nums) == 4:  # caixa: xc yc w h normalizados
                    xc, yc, w, h = nums
                else:  # polígono de segmentação normalizado
                    xs, ys = nums[0::2], nums[1::2]
                    xc, yc = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                    w, h = max(xs) - min(xs), max(ys) - min(ys)
                    pol = [c * (largura if k % 2 == 0 else altura) for k, c in enumerate(nums)]
                anots.append({
                    "classe_origem": nomes.get(cls, str(cls)),
                    "x": (xc - w / 2) * largura, "y": (yc - h / 2) * altura,
                    "w": w * largura, "h": h * altura, "poligono": pol,
                })
        yield {"arquivo": img.resolve(), "split_origem": _split_do_caminho(img, raiz),
               "largura": largura, "altura": altura, "anotacoes": anots}


# ---------------------------------------------------------------------- VOC
def ler_voc(raiz: Path) -> Iterator[dict]:
    raiz = Path(raiz)
    imagens = {p.stem: p for p in raiz.rglob("*") if p.suffix.lower() in EXTENSOES_IMAGEM}
    for xml in sorted(raiz.rglob("*.xml")):
        try:
            r = ET.parse(xml).getroot()
        except ET.ParseError:
            continue
        nome = r.findtext("filename") or xml.stem
        arquivo = xml.parent / nome
        if not arquivo.exists():
            arquivo = imagens.get(Path(nome).stem) or imagens.get(xml.stem)
        if arquivo is None or not Path(arquivo).exists():
            continue
        anots = []
        for o in r.findall("object"):
            bb = o.find("bndbox")
            if bb is None:
                continue
            x1, y1, x2, y2 = (float(bb.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax"))
            anots.append({"classe_origem": o.findtext("name", ""), "x": x1, "y": y1,
                          "w": x2 - x1, "h": y2 - y1, "poligono": None})
        tam = r.find("size")
        yield {
            "arquivo": Path(arquivo).resolve(),
            "split_origem": _split_do_caminho(xml, raiz),
            "largura": int(tam.findtext("width", "0")) or None if tam is not None else None,
            "altura": int(tam.findtext("height", "0")) or None if tam is not None else None,
            "anotacoes": anots,
        }


def ler_somente_imagens(raiz: Path) -> Iterator[dict]:
    """Imagens sem anotação (ex.: fotos próprias, negativos)."""
    raiz = Path(raiz)
    for img in sorted(raiz.rglob("*")):
        if img.suffix.lower() in EXTENSOES_IMAGEM:
            yield {"arquivo": img.resolve(), "split_origem": _split_do_caminho(img, raiz),
                   "largura": None, "altura": None, "anotacoes": []}


LEITORES = {"coco": ler_coco, "yolo": ler_yolo, "voc": ler_voc,
            "somente_imagens": ler_somente_imagens}


def ler(raiz: Path, formato: str = "auto") -> Iterator[dict]:
    formato = detectar_formato(raiz) if formato == "auto" else formato
    return LEITORES[formato](Path(raiz))
