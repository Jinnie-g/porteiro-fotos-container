"""Inventário de projetos do Roboflow: classes, contagens, versões e augmentation.

Uso:
    ROBOFLOW_API_KEY=... python scripts/inventario_roboflow.py configs/fontes.yaml docs/inventario_roboflow.md

Para cada projeto, lista as versões e marca se têm augmentation. Regra da Fase 1:
baixar SEMPRE uma versão sem augmentation (as cópias aumentadas viram
duplicatas e vazam entre train/test). Se não houver, faça fork e gere uma.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

import yaml

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
from porteiro.coleta import avisos_versao  # noqa: E402

API = "https://api.roboflow.com"


def consultar(caminho: str) -> dict:
    req = urllib.request.Request(f"{API}/{caminho}")
    req.add_header("Authorization", f"Bearer {os.environ.get('ROBOFLOW_API_KEY', '')}")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except Exception as e:  # noqa: BLE001
        return {"erro": str(e)}


def linha(fonte: dict) -> str:
    d = consultar(f"{fonte['workspace']}/{fonte['projeto']}")
    p = d.get("project")
    if not p:
        return f"| {fonte['id']} | — | — | — | inacessível: {str(d)[:60]} | — |"
    classes = ", ".join(f"{k} ({v})" for k, v in sorted(p.get("classes", {}).items(),
                                                       key=lambda kv: -kv[1]))
    versoes = []
    for v in d.get("versions", []):
        num = v["id"].split("/")[-1]
        av = [a.split(":")[0] for a in avisos_versao(v)]
        versoes.append(f"v{num}: {v.get('images')} img" + (f" [{', '.join(av)}]" if av else " [ok]"))
    limpas = [v["id"].split("/")[-1] for v in d.get("versions", [])
              if not [a for a in avisos_versao(v) if not a.startswith("STRETCH")]]
    rec = f"v{limpas[0]}" if limpas else "fork + gerar versão limpa (sem aug/remap/tile)"
    return (f"| {fonte['id']} | {p.get('type')} | {p.get('images')} | {classes} | "
            f"{'; '.join(versoes) or 'nenhuma'} | {rec} |")


def main() -> None:
    entrada = sys.argv[1] if len(sys.argv) > 1 else "configs/fontes.yaml"
    saida = sys.argv[2] if len(sys.argv) > 2 else None
    fontes = [f for f in yaml.safe_load(open(entrada, encoding="utf-8"))["fontes"]
              if f["tipo"] == "roboflow"]
    linhas = ["| id | tipo | imagens (fonte) | classes (caixas) | versões | baixar |",
              "|---|---|---|---|---|---|"] + [linha(f) for f in fontes]
    legenda = ("\nLegenda: AUG = augmentation (cópias viram duplicatas); REMAP-APAGA = classes "
               "apagadas (rótulos incompletos); REMAP-FUNDE = classes fundidas; TILE = recortes; "
               "CINZA = tons de cinza; STRETCH = resize esticado (aceitável, só distorce a proporção).\n")
    texto = "\n".join(linhas) + "\n" + legenda
    if saida:
        open(saida, "w", encoding="utf-8").write(texto)
    print(texto)


if __name__ == "__main__":
    main()
