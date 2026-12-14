"""Ajudantes para o Google Colab.

Estratégia de economia, a mesma das recomendações do FAQ do Colab e dos
notebooks do Roboflow/Ultralytics:
  * trabalhar no disco LOCAL da VM (/content/work): ler milhares de arquivos
    pequenos direto do Drive é lento e pode estourar cotas de operação do Drive;
  * guardar no Drive só PACOTES (.tar por fonte) e resultados pequenos (Parquet, .npy);
  * ligar GPU só na etapa de embeddings e liberar a sessão logo depois.
"""

from __future__ import annotations

import os
import shutil
import tarfile
from pathlib import Path

LOCAL = Path("/content/work")
DRIVE = Path("/content/drive/MyDrive/IC_porteiro")


def preparar(pasta_drive: str | Path = DRIVE, local: str | Path = LOCAL) -> dict:
    """Monta o Drive, define variáveis de ambiente e lê os segredos do Colab."""
    from google.colab import drive, userdata  # type: ignore

    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    pasta_drive, local = Path(pasta_drive), Path(local)
    for p in (pasta_drive / "raw", pasta_drive / "interim", local):
        p.mkdir(parents=True, exist_ok=True)
    os.environ["PORTEIRO_RAIZ"] = str(local)
    os.environ["PORTEIRO_PERSISTENTE"] = str(pasta_drive)
    for nome in ("ROBOFLOW_API_KEY", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        try:
            os.environ[nome] = userdata.get(nome)
        except Exception:  # segredo não cadastrado ou sem permissão no notebook
            pass
    info = {"local": str(local), "drive": str(pasta_drive), "gpu": _gpu()}
    print(info)
    return info


def _gpu() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "nenhuma (CPU)"
    except Exception:
        return "desconhecida"


def restaurar(pasta_drive: str | Path = DRIVE, local: str | Path = LOCAL) -> None:
    """Drive -> disco local: extrai raw/<fonte>.tar que faltam e copia interim/."""
    pasta_drive, local = Path(pasta_drive), Path(local)
    (local / "raw").mkdir(parents=True, exist_ok=True)
    for tar in sorted((pasta_drive / "raw").glob("*.tar")):
        destino = local / "raw" / tar.stem
        if not destino.exists():
            print(f"[restaurar] {tar.name}")
            with tarfile.open(tar) as t:
                t.extractall(local / "raw", filter="data")
    if (pasta_drive / "interim").exists():
        shutil.copytree(pasta_drive / "interim", local / "interim", dirs_exist_ok=True)


def salvar(pasta_drive: str | Path = DRIVE, local: str | Path = LOCAL, final: bool = False) -> None:
    """Disco local -> Drive. Imagens já são comprimidas (JPG), então .tar sem compressão."""
    pasta_drive, local = Path(pasta_drive), Path(local)
    for fonte in sorted((local / "raw").iterdir()) if (local / "raw").exists() else []:
        tar = pasta_drive / "raw" / f"{fonte.name}.tar"
        if fonte.is_dir() and not tar.exists():
            print(f"[salvar] raw/{fonte.name}.tar")
            with tarfile.open(tar, "w") as t:
                t.add(fonte, arcname=fonte.name)
    if (local / "interim").exists():
        shutil.copytree(local / "interim", pasta_drive / "interim", dirs_exist_ok=True)
    if (local / "review").exists():
        shutil.copytree(local / "review", pasta_drive / "review", dirs_exist_ok=True)
    if final and (local / "final").exists():
        print("[salvar] final.tar")
        with tarfile.open(pasta_drive / "dataset_final.tar", "w") as t:
            t.add(local / "final", arcname="final")


def coletar_para_drive(fontes_yaml: str | Path | None = None, ids: list[str] | None = None,
                       paralelo: int = 3, pasta_drive: str | Path = DRIVE,
                       local: str | Path = LOCAL) -> list[str]:
    """Baixa as fontes ativas direto para o Drive, uma de cada vez por *worker*.

    Mais seguro e mais rápido que `coletar` + `salvar` para o rodízio de forks:
      * pula quem já tem raw/<id>.tar no Drive SEM extrair nada (não precisa de restaurar());
      * baixa `paralelo` fontes ao mesmo tempo (o tempo é dominado pela espera do export
        no Roboflow e pela rede, não pela CPU);
      * grava cada .tar no Drive assim que a fonte termina (nome temporário + renomeia, para
        nunca deixar .tar pela metade) e apaga a cópia local, para o disco da VM não encher.
    Fork que ainda não existe na conta vira 'PENDENTE' e é pulado.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import yaml

    from . import coleta
    from .config import CONFIGS

    pasta_drive, local = Path(pasta_drive), Path(local)
    (pasta_drive / "raw").mkdir(parents=True, exist_ok=True)
    fontes = yaml.safe_load(open(fontes_yaml or CONFIGS / "fontes.yaml", encoding="utf-8"))["fontes"]
    fontes = [f for f in fontes if f.get("ativo", True) and f["tipo"] != "local"
              and (ids is None or f["id"] in ids)]
    falta = [f for f in fontes if not (pasta_drive / "raw" / f"{f['id']}.tar").exists()]
    print(f"[drive] {len(fontes) - len(falta)} já no Drive, {len(falta)} para baixar")

    def uma(f: dict) -> str:
        tmp = local / "raw_tmp"
        destino = tmp / f["id"]
        if destino.exists():
            shutil.rmtree(destino)
        feito = coleta.coletar([f], tmp, refazer=True)
        if not feito:
            return f"PENDENTE {f['id']}: faça o fork de {f.get('url_pagina')}"
        parcial = pasta_drive / "raw" / f"{f['id']}.tar.parcial"
        with tarfile.open(parcial, "w") as t:
            t.add(destino, arcname=f["id"])
        os.replace(parcial, pasta_drive / "raw" / f"{f['id']}.tar")
        shutil.rmtree(destino, ignore_errors=True)
        return f"OK {f['id']}"

    resultados = []
    with ThreadPoolExecutor(max_workers=paralelo) as ex:
        futuros = {ex.submit(uma, f): f["id"] for f in falta}
        for fut in as_completed(futuros):
            try:
                r = fut.result()
            except Exception as e:  # uma fonte com erro não derruba as outras
                r = f"ERRO {futuros[fut]}: {type(e).__name__}: {str(e)[:200]}"
            print("[drive]", r)
            resultados.append(r)
    return resultados


EXT_IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def conferir(pasta_drive: str | Path = DRIVE) -> "pd.DataFrame":
    """Confere cada raw/<fonte>.tar do Drive: abre, conta as imagens e compara com o
    número de imagens da versão exportada (_origem.json). Só quando o status é OK o
    projeto pode ser excluído do Roboflow com segurança."""
    import json

    import pandas as pd

    linhas = []
    for tar in sorted((Path(pasta_drive) / "raw").glob("*.tar")):
        lin = {"fonte": tar.stem, "tar_MB": round(tar.stat().st_size / 2**20, 1)}
        try:
            with tarfile.open(tar) as t:
                nomes = t.getnames()
                lin["imagens_no_tar"] = sum(n.lower().endswith(EXT_IMG) for n in nomes)
                origem = next((n for n in nomes if n.endswith("_origem.json")), None)
                info = json.load(t.extractfile(origem)) if origem else {}
            f = info.get("fonte", {})
            lin["projeto_roboflow"] = (f"{f.get('workspace')}/{f.get('projeto')}"
                                       if f.get("tipo") == "roboflow" else "-")
            lin["imagens_versao"] = info.get("imagens_versao")
            esperado = lin["imagens_versao"]
            ok = origem and (esperado is None or lin["imagens_no_tar"] >= esperado)
            da_conta = str(f.get("workspace")) == os.environ.get("ROBOFLOW_WORKSPACE", "giovanna-alcantara")
            if not ok:
                lin["status"] = "CONFERIR: incompleto"
            elif da_conta:
                lin["status"] = "OK: pode excluir do Roboflow"
            else:
                lin["status"] = "OK (projeto público de outro autor: nada a excluir)"
        except Exception as e:  # tar truncado/corrompido
            lin["status"] = f"ERRO: {type(e).__name__} (baixe de novo)"
        linhas.append(lin)
    df = pd.DataFrame(linhas)
    print(df.to_string(index=False))
    return df


def desligar() -> None:
    """Libera a VM na hora (para de gastar unidades de computação)."""
    from google.colab import runtime  # type: ignore

    runtime.unassign()
