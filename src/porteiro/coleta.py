"""Coleta: baixa cada fonte listada em configs/fontes.yaml para raw/<id>/.

Tipos de fonte suportados:
  roboflow  -> workspace/projeto/versão, exportado em COCO via API REST
               (traz caixas e polígonos; chave em ROBOFLOW_API_KEY)
  kaggle    -> slug "dono/dataset" (precisa de KAGGLE_USERNAME e KAGGLE_KEY)
  github    -> URL do repositório (git clone --depth 1) com subpasta opcional
  url       -> arquivo .zip público
  local     -> pasta já existente (ex.: fotos próprias no Drive)

Nada aqui altera os dados: a pasta raw/ é a cópia fiel da origem, e um
arquivo _origem.json registra de onde, quando e com que versão foi baixado.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def _registrar(destino: Path, fonte: dict, extra: dict | None = None) -> None:
    info = {"fonte": fonte, "baixado_em": datetime.now(timezone.utc).isoformat(), **(extra or {})}
    (destino / "_origem.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))


def _ja_baixado(destino: Path) -> bool:
    return (destino / "_origem.json").exists()


def _rf_api(caminho: str) -> dict:
    """GET na API REST do Roboflow com a chave no cabeçalho (não vai na URL/logs)."""
    chave = os.environ.get("ROBOFLOW_API_KEY")
    if not chave:
        raise RuntimeError("Defina ROBOFLOW_API_KEY (no Colab: Secrets -> ROBOFLOW_API_KEY).")
    req = urllib.request.Request(f"https://api.roboflow.com/{caminho}",
                                 headers={"Authorization": f"Bearer {chave}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def _rf_post(caminho: str, corpo: dict) -> dict:
    chave = os.environ.get("ROBOFLOW_API_KEY")
    if not chave:
        raise RuntimeError("Defina ROBOFLOW_API_KEY (no Colab: Secrets -> ROBOFLOW_API_KEY).")
    req = urllib.request.Request(f"https://api.roboflow.com/{caminho}", method="POST",
                                 data=json.dumps(corpo).encode(),
                                 headers={"Authorization": f"Bearer {chave}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


# Versão "limpa" gerada nos forks: só corrige a orientação EXIF. Sem resize, sem
# augmentation, sem tons de cinza, sem tile (regra da 1ª versão limpa da Fase 1).
VERSAO_LIMPA = {"preprocessing": {"auto-orient": True}, "augmentation": {}}
WORKSPACE_PADRAO = "giovanna-alcantara"


def resolver_fork(fonte: dict, workspace: str | None = None) -> dict | None:
    """Acha o fork de `fonte` no workspace da aluna e garante uma versão limpa.

    O Roboflow cria o fork com o slug original + sufixo aleatório (ex.:
    container-damage-3idpd -> container-damage-3idpd-6ab99). A API não faz fork, mas
    gera versão: se o fork não tiver versão limpa, gera uma com VERSAO_LIMPA.
    Retorna a fonte apontando para o fork, ou None se o fork ainda não existe.
    """
    ws = workspace or os.environ.get("ROBOFLOW_WORKSPACE", WORKSPACE_PADRAO)
    alvo = fonte["projeto"]
    projetos = _rf_api(ws)["workspace"]["projects"]
    achados = [p["id"].split("/", 1)[1] for p in projetos
               if p["id"].split("/", 1)[1] == alvo or p["id"].split("/", 1)[1].startswith(alvo + "-")]
    if not achados:
        return None
    slug = sorted(achados)[0]
    info = _rf_api(f"{ws}/{slug}")
    limpas = [v for v in info.get("versions", []) if not avisos_bloqueantes(v)]
    if not limpas:
        print(f"[coleta] {fonte['id']}: gerando versão limpa no fork {ws}/{slug} ...")
        _rf_post(f"{ws}/{slug}/generate", VERSAO_LIMPA)
        for _ in range(180):  # geração é assíncrona: espera até ~15 min
            time.sleep(5)
            info = _rf_api(f"{ws}/{slug}")
            limpas = [v for v in info.get("versions", [])
                      if v.get("images") and not avisos_bloqueantes(v)]
            if limpas:
                break
        else:
            raise TimeoutError(f"{fonte['id']}: versão do fork não ficou pronta")
    versao = min(int(str(v["id"]).rsplit("/", 1)[1]) for v in limpas)
    return {**fonte, "workspace": ws, "projeto": slug, "versao": versao,
            "fork_de": f"{fonte['workspace']}/{fonte['projeto']}"}


def avisos_bloqueantes(v: dict) -> list[str]:
    """Avisos que impedem usar a versão (augmentation, tons de cinza, tile)."""
    return [a for a in avisos_versao(v) if a.split(":")[0] in ("AUG", "CINZA", "TILE")]


def avisos_versao(v: dict) -> list[str]:
    """Problemas de uma versão do Roboflow para a Fase 1 (dados brutos e rótulos completos)."""
    avisos = []
    if v.get("augmentation"):
        avisos.append(f"AUG: tem augmentation {list(v['augmentation'])} -> cópias viram duplicatas")
    pre = v.get("preprocessing") or {}
    remap = (pre.get("remap") or {}).get("labels") or {}
    apagadas = [k for k, x in remap.items() if not (x or {}).get("override")]
    fundidas = {k: x["override"] for k, x in remap.items()
                if (x or {}).get("override") and x["override"] != k}
    if apagadas:
        avisos.append(f"REMAP-APAGA: remap apaga as classes {apagadas} -> rótulos incompletos")
    if len(set(fundidas.values())) < len(fundidas):
        avisos.append(f"REMAP-FUNDE: remap funde classes {fundidas} -> perde a distinção original")
    if "tile" in pre:
        avisos.append("TILE: a versão traz recortes, não as fotos originais")
    if "grayscale" in pre:
        avisos.append("CINZA: perde cor (ferrugem depende de cor)")
    if "Stretch" in str((pre.get("resize") or {}).get("format", "")):
        avisos.append("STRETCH: resize esticado, proporção da foto distorcida")
    return avisos


def baixar_roboflow(fonte: dict, destino: Path) -> Path:
    versao = fonte.get("versao")
    if versao is None:
        raise ValueError(
            f"{fonte['id']}: informe 'versao'. Projetos sem versão sem augmentation precisam de "
            "fork + 'Generate version' SEM augmentation (veja docs/datasets.md)."
        )
    formato = fonte.get("formato_export", "coco")
    caminho = f"{fonte['workspace']}/{fonte['projeto']}/{int(versao)}/{formato}"
    for _ in range(120):  # o Roboflow pode precisar gerar o export: espera até ~10 min
        resp = _rf_api(caminho)
        link = (resp.get("export") or {}).get("link")
        if link:
            break
        time.sleep(5)
    else:
        raise TimeoutError(f"{fonte['id']}: export não ficou pronto")
    v = resp.get("version") or {}
    for aviso in avisos_versao(v):
        print(f"[coleta] AVISO {fonte['id']} v{versao}: {aviso}")
    destino.mkdir(parents=True, exist_ok=True)
    arq = destino / "_download.zip"
    urllib.request.urlretrieve(link, arq)
    with zipfile.ZipFile(arq) as z:
        z.extractall(destino)
    arq.unlink()
    proj = resp.get("project") or {}
    _registrar(destino, fonte, {"projeto_roboflow": {k: proj.get(k) for k in (
                                    "id", "name", "type", "images", "classes", "splits", "license",
                                    "annotation", "created", "updated")},
                                "versao": versao, "formato_export": formato,
                                "augmentation": v.get("augmentation"),
                                "preprocessing": v.get("preprocessing"),
                                "imagens_versao": v.get("images")})
    return destino


def baixar_kaggle(fonte: dict, destino: Path) -> Path:
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", fonte["slug"], "-p", str(destino), "--unzip"],
        check=True,
    )
    _registrar(destino, fonte)
    return destino


def baixar_github(fonte: dict, destino: Path) -> Path:
    tmp = destino.with_name(destino.name + "_clone")
    shutil.rmtree(tmp, ignore_errors=True)
    cmd = ["git", "clone", "--depth", "1"]
    if fonte.get("ref"):
        cmd += ["--branch", fonte["ref"]]
    subprocess.run(cmd + [fonte["url"], str(tmp)], check=True)
    commit = subprocess.run(["git", "-C", str(tmp), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    origem = tmp / fonte.get("subpasta", "")
    shutil.rmtree(destino, ignore_errors=True)
    shutil.copytree(origem, destino)
    shutil.rmtree(tmp, ignore_errors=True)
    _registrar(destino, fonte, {"commit": commit})
    return destino


def baixar_url(fonte: dict, destino: Path) -> Path:
    destino.mkdir(parents=True, exist_ok=True)
    arq = destino / "_download.zip"
    urllib.request.urlretrieve(fonte["url"], arq)
    with zipfile.ZipFile(arq) as z:
        z.extractall(destino)
    arq.unlink()
    _registrar(destino, fonte)
    return destino


def usar_local(fonte: dict, destino: Path) -> Path:
    """Fonte local: não copia nada; a ingestão lê direto de fonte['caminho']."""
    origem = Path(fonte["caminho"]).expanduser()
    if not origem.exists():
        raise FileNotFoundError(origem)
    destino.mkdir(parents=True, exist_ok=True)
    _registrar(destino, fonte, {"lido_de": str(origem.resolve())})
    return destino


def raiz_da_fonte(fonte: dict, pasta_raw: Path) -> Path:
    if fonte["tipo"] == "local":
        return Path(fonte["caminho"]).expanduser().resolve()
    return Path(pasta_raw) / fonte["id"]


BAIXADORES = {"roboflow": baixar_roboflow, "kaggle": baixar_kaggle, "github": baixar_github,
              "url": baixar_url, "local": usar_local}


def coletar(fontes: list[dict], pasta_raw: Path, refazer: bool = False) -> list[Path]:
    """Baixa todas as fontes ativas. Pula as que já foram baixadas (retomável)."""
    feitos = []
    for f in fontes:
        if not f.get("ativo", True):
            continue
        destino = Path(pasta_raw) / f["id"]
        if _ja_baixado(destino) and not refazer:
            print(f"[coleta] {f['id']}: já baixado, pulando")
            feitos.append(destino)
            continue
        if f.get("fork"):
            resolvida = resolver_fork(f)
            if resolvida is None:
                print(f"[coleta] PENDENTE {f['id']}: faça o fork de {f.get('url_pagina')} "
                      "para o seu workspace e rode a coleta de novo")
                continue
            f = resolvida
        destino.mkdir(parents=True, exist_ok=True)
        print(f"[coleta] {f['id']} ({f['tipo']}) ...")
        feitos.append(BAIXADORES[f["tipo"]](f, destino))
    return feitos
