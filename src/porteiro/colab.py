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
            lin["status"] = "OK: pode excluir do Roboflow" if ok else "CONFERIR: incompleto"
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
