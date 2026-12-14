"""Embeddings DINOv2 (Oquab et al., 2023) para duplicatas semânticas e domínio.

Os vetores são salvos em .npy no disco persistente: calcula UMA vez e reaproveita
em todas as sessões (é a parte que usa GPU; o resto da Fase 1 roda em CPU).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


# pesos oficiais da Meta (os mesmos que o torch.hub baixa)
_PESOS = "https://dl.fbaipublicfiles.com/dinov2/{n}/{n}_pretrain.pth"
_TIMM = {"dinov2_vits14": "vit_small_patch14_dinov2", "dinov2_vitb14": "vit_base_patch14_dinov2",
         "dinov2_vitl14": "vit_large_patch14_dinov2"}


def _via_timm(nome: str, lado: int):
    """Plano B sem GitHub: arquitetura do timm + pesos oficiais convertidos."""
    import timm
    import torch
    from timm.models.vision_transformer import checkpoint_filter_fn

    modelo = timm.create_model(_TIMM[nome], pretrained=False, img_size=lado, num_classes=0)
    sd = torch.hub.load_state_dict_from_url(_PESOS.format(n=nome), map_location="cpu")
    modelo.load_state_dict(checkpoint_filter_fn(sd, modelo))
    return modelo


def carregar_modelo(nome: str = "dinov2_vits14", dispositivo: str | None = None, lado: int = 224):
    import torch

    dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        modelo = torch.hub.load("facebookresearch/dinov2", nome, trust_repo=True)
    except Exception as e:  # sem acesso à API do GitHub / limite de requisições
        print(f"[embeddings] torch.hub falhou ({type(e).__name__}); usando timm + pesos oficiais")
        modelo = _via_timm(nome, lado)
    return modelo.eval().to(dispositivo), dispositivo


def _transformacao(lado: int):
    from torchvision import transforms as T

    return T.Compose([
        T.Resize(lado, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(lado),
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


class _Conjunto:
    def __init__(self, caminhos, tf):
        self.caminhos, self.tf = caminhos, tf

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, i):
        with Image.open(self.caminhos[i]) as im:
            return self.tf(ImageOps.exif_transpose(im).convert("RGB"))


def calcular_embeddings(
    caminhos: list[str],
    saida_npy: Path | None = None,
    modelo: str = "dinov2_vits14",
    lado: int = 224,
    lote: int = 128,
    trabalhadores: int = 2,
) -> np.ndarray:
    """Retorna matriz N x D normalizada (L2). Se saida_npy existir com N linhas, reaproveita."""
    import torch
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm

    if saida_npy and Path(saida_npy).exists():
        em = np.load(saida_npy)
        if len(em) == len(caminhos):
            print(f"[embeddings] reaproveitando {saida_npy}")
            return em

    net, disp = carregar_modelo(modelo, lado=lado)
    dl = DataLoader(_Conjunto(caminhos, _transformacao(lado)), batch_size=lote,
                    num_workers=trabalhadores, pin_memory=disp == "cuda")
    partes = []
    with torch.inference_mode(), torch.autocast(disp, enabled=disp == "cuda"):
        for x in tqdm(dl, desc=f"DINOv2 ({disp})"):
            f = net(x.to(disp, non_blocking=True)).float()
            partes.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    em = np.concatenate(partes).astype(np.float16)
    if saida_npy:
        Path(saida_npy).parent.mkdir(parents=True, exist_ok=True)
        np.save(saida_npy, em)
    return em
