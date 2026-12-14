"""Duplicatas em três níveis + agrupamento para evitar vazamento entre splits.

1. exata      : mesmo sha256 dos bytes
2. perceptual : pHash com distância de Hamming <= limiar em QUALQUER das 8
                transformações D4 (pega flip/rot90 de augmentation e reexportações)
3. semântica  : cosseno DINOv2 >= limiar (SemDeDup, Abbas et al., 2023)

Pares viram grafo; componentes conexas (union-find) viram grupos.
Dois limiares semânticos: um alto para REMOVER cópias, outro mais baixo só para
AGRUPAR (fotos quase iguais do mesmo contêiner ficam no mesmo split; Barz &
Denzler, 2020).
"""

from __future__ import annotations

import numpy as np


class UniaoBusca:
    def __init__(self, n: int):
        self.pai = np.arange(n)

    def achar(self, i: int) -> int:
        raiz = i
        while self.pai[raiz] != raiz:
            raiz = self.pai[raiz]
        while self.pai[i] != raiz:
            self.pai[i], i = raiz, self.pai[i]
        return raiz

    def unir(self, a: int, b: int) -> None:
        ra, rb = self.achar(a), self.achar(b)
        if ra != rb:
            self.pai[max(ra, rb)] = min(ra, rb)

    def grupos(self) -> np.ndarray:
        return np.array([self.achar(i) for i in range(len(self.pai))])


def _pares_por_similaridade(A, B, limiar, mesmo_conjunto, bloco, dispositivo):
    """Pares (i, j, sim) com A[i]·B[j] >= limiar, calculado em blocos (cabe na RAM/GPU)."""
    import torch

    disp = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    tipo = torch.float16 if disp == "cuda" else torch.float32
    Bt = torch.as_tensor(np.asarray(B), dtype=tipo, device=disp).T
    saida = []
    for ini in range(0, len(A), bloco):
        a = torch.as_tensor(np.asarray(A[ini:ini + bloco]), dtype=tipo, device=disp)
        s = (a @ Bt).float()
        if mesmo_conjunto:  # só j > i
            lin = torch.arange(ini, ini + len(a), device=disp)[:, None]
            s[torch.arange(s.shape[1], device=disp)[None, :] <= lin] = -1e9
        ii, jj = torch.nonzero(s >= limiar, as_tuple=True)
        saida.append(np.stack([(ii + ini).cpu().numpy(), jj.cpu().numpy(),
                               s[ii, jj].cpu().numpy()], axis=1))
    return np.concatenate(saida) if saida else np.zeros((0, 3))


def pares_phash(phash_d4: np.ndarray, hamming_max: int, bloco: int = 2048,
                dispositivo: str | None = None) -> np.ndarray:
    """phash_d4: N x 8 x 64 booleanos. Retorna pares (i, j, hamming) com i < j.

    Hamming entre bits vira produto escalar de vetores ±1: d = (64 - a·b) / 2.
    Compara as 8 transformações de i contra a versão original de j.
    """
    sinais = phash_d4.astype(np.float32) * 2 - 1  # N x 8 x 64
    original = sinais[:, 0, :]
    limiar = 64 - 2 * hamming_max
    melhores: dict[tuple[int, int], float] = {}
    for t in range(8):
        p = _pares_por_similaridade(sinais[:, t, :], original, limiar - 0.5, False,
                                    bloco, dispositivo)
        for i, j, s in p:
            i, j = int(i), int(j)
            if i == j:
                continue
            chave = (min(i, j), max(i, j))
            melhores[chave] = max(melhores.get(chave, -1e9), s)
    if not melhores:
        return np.zeros((0, 3))
    arr = np.array([(i, j, (64 - s) / 2) for (i, j), s in melhores.items()])
    return arr[np.argsort(arr[:, 2], kind="stable")]


def pares_semanticos(emb: np.ndarray, cos_min: float, bloco: int = 2048,
                     dispositivo: str | None = None) -> np.ndarray:
    return _pares_por_similaridade(emb, emb, cos_min, True, bloco, dispositivo)


def agrupar(n: int, *listas_de_pares: np.ndarray) -> np.ndarray:
    ub = UniaoBusca(n)
    for pares in listas_de_pares:
        for i, j in np.asarray(pares)[:, :2].astype(int):
            ub.unir(i, j)
    return ub.grupos()


def escore_atipicidade(emb: np.ndarray, k: int = 10, bloco: int = 2048,
                       dispositivo: str | None = None) -> np.ndarray:
    """1 - média do cosseno com os k vizinhos mais próximos (alto = foge do domínio)."""
    import torch

    disp = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    tipo = torch.float16 if disp == "cuda" else torch.float32
    E = torch.as_tensor(np.asarray(emb), dtype=tipo, device=disp)
    k = min(k, len(emb) - 1)
    if k < 1:
        return np.zeros(len(emb))
    out = []
    for ini in range(0, len(E), bloco):
        s = (E[ini:ini + bloco] @ E.T).float()
        s[torch.arange(len(s)), torch.arange(ini, ini + len(s))] = -1
        out.append((1 - s.topk(k, dim=1).values.mean(1)).cpu().numpy())
    return np.concatenate(out)
