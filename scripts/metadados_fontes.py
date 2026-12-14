"""Salva os METADADOS DE REFERÊNCIA de todas as fontes, antes de qualquer processamento.

Uso:
    ROBOFLOW_API_KEY=... python scripts/metadados_fontes.py

Gera (versionado no Git, pasta metadados/):
    metadados/roboflow/<id>.json   resposta completa da API (projeto + todas as versões)
    metadados/fontes.xlsx          planilha: abas 'roboflow', 'versoes', 'classes', 'externos'
    metadados/fontes_roboflow.csv  mesma tabela da aba 'roboflow'
    metadados/versoes.csv          uma linha por versão (splits, pré-processamento, augmentation)
    metadados/classes.csv          uma linha por (fonte, classe) com nº de caixas
    metadados/FONTES.md            resumo legível com links e referência ABNT sugerida

Os metadados POR IMAGEM (split de origem, nome original, índice, anotações) são
gerados na ingestão e ficam em final/manifesto_*.parquet (no Drive).
"""

from __future__ import annotations

import csv
import json
import os
import sys
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from porteiro.coleta import avisos_versao  # noqa: E402

SAIDA = RAIZ / "metadados"
API = "https://api.roboflow.com"


def _api(caminho: str) -> dict:
    req = urllib.request.Request(f"{API}/{caminho}", headers={
        "Authorization": f"Bearer {os.environ.get('ROBOFLOW_API_KEY', '')}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except Exception as e:  # noqa: BLE001
        return {"erro": str(e)}


def _data(ts) -> str:
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).date().isoformat()
    except (TypeError, ValueError):
        return ""


def coletar(fontes: list[dict]) -> tuple[list, list, list]:
    (SAIDA / "roboflow").mkdir(parents=True, exist_ok=True)
    linhas, versoes, classes = [], [], []
    hoje = date.today().isoformat()
    for f in fontes:
        if f["tipo"] != "roboflow":
            continue
        d = _api(f"{f['workspace']}/{f['projeto']}")
        (SAIDA / "roboflow" / f"{f['id']}.json").write_text(
            json.dumps({"consultado_em": hoje, "fonte_config": f, "api": d},
                       indent=2, ensure_ascii=False))
        p, w = d.get("project") or {}, d.get("workspace") or {}
        vs = d.get("versions") or []
        url = f.get("url_pagina", "")
        linhas.append({
            "id": f["id"], "ativo_no_etl": f.get("ativo", True),
            "versao_escolhida": f.get("versao"), "pendencia": f.get("pendencia", ""),
            "autor_workspace": w.get("name", ""), "workspace_url": w.get("url", f["workspace"]),
            "projeto": p.get("name", f["projeto"]), "projeto_id": p.get("id", ""),
            "link": url, "tipo": p.get("type", ""), "licenca": p.get("license", f.get("licenca")),
            "publico": p.get("public", ""), "imagens": p.get("images", ""),
            "nao_anotadas": p.get("unannotated", ""),
            "split_train": (p.get("splits") or {}).get("train", ""),
            "split_valid": (p.get("splits") or {}).get("valid", ""),
            "split_test": (p.get("splits") or {}).get("test", ""),
            "n_classes": len(p.get("classes") or {}),
            "classes": json.dumps(p.get("classes") or {}, ensure_ascii=False),
            "n_versoes": len(vs), "criado_em": _data(p.get("created")),
            "atualizado_em": _data(p.get("updated")), "consultado_em": hoje,
            "erro_api": d.get("erro", "") or (d.get("error") or {}).get("message", ""),
            "referencia_abnt": (f"{w.get('url', f['workspace']).upper()}. **{p.get('name', f['projeto'])}**. "
                                f"Roboflow Universe, {_data(p.get('created'))[:4] or 's.d.'}. "
                                f"Disponível em: {url}. Acesso em: {hoje}."),
        })
        for nome, n in sorted((p.get("classes") or {}).items(), key=lambda kv: -kv[1]):
            classes.append({"id": f["id"], "classe_origem": nome, "caixas": n})
        for v in vs:
            sp = v.get("splits") or {}
            versoes.append({
                "id": f["id"], "versao": v["id"].split("/")[-1], "nome": v.get("name", ""),
                "criada_em": _data(v.get("created")), "imagens": v.get("images", ""),
                "train": sp.get("train", ""), "valid": sp.get("valid", ""), "test": sp.get("test", ""),
                "preprocessamento": json.dumps(v.get("preprocessing") or {}, ensure_ascii=False),
                "augmentation": json.dumps(v.get("augmentation") or {}, ensure_ascii=False),
                "avisos": " | ".join(avisos_versao(v)),
                "exports_prontos": ",".join(v.get("exports") or []),
            })
        print(f"[metadados] {f['id']}: {p.get('images', '?')} img, {len(vs)} versões")
    return linhas, versoes, classes


def _csv(caminho: Path, linhas: list[dict]) -> None:
    if not linhas:
        return
    with open(caminho, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def _xlsx(caminho: Path, abas: dict[str, list[dict]]) -> None:
    try:
        from openpyxl import Workbook
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("[metadados] openpyxl ausente: planilha .xlsx não gerada (CSVs gerados)")
        return
    wb = Workbook()
    wb.remove(wb.active)
    for nome, linhas in abas.items():
        ws = wb.create_sheet(nome)
        if not linhas:
            continue
        cab = list(linhas[0])
        ws.append(cab)
        for l in linhas:
            ws.append([l.get(c) for c in cab])
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        for i, c in enumerate(cab, 1):
            larg = max(len(str(c)), *(min(60, len(str(l.get(c, "")))) for l in linhas))
            ws.column_dimensions[get_column_letter(i)].width = larg + 2
    wb.save(caminho)


def _md(linhas, versoes, externos) -> str:
    hoje = date.today().isoformat()
    out = [f"# Metadados de referência das fontes\n",
           f"Gerado por `scripts/metadados_fontes.py` em {hoje}. Detalhes completos em "
           "`fontes.xlsx`/CSVs e a resposta bruta da API em `roboflow/<id>.json`.\n",
           "## Roboflow\n",
           "| id | autor (workspace) | projeto | tipo | imagens | train/valid/test | classes | licença | ETL |",
           "|---|---|---|---|---|---|---|---|---|"]
    for l in linhas:
        cls = ", ".join(f"{k} ({v})" for k, v in list(json.loads(l["classes"]).items())[:8])
        etl = f"v{l['versao_escolhida']}" if l["ativo_no_etl"] and l["versao_escolhida"] else (
            "não (" + (l["pendencia"] or "inativo") + ")")
        out.append(f"| {l['id']} | {l['autor_workspace']} (`{l['workspace_url']}`) | "
                   f"[{l['projeto']}]({l['link']}) | {l['tipo']} | {l['imagens']} | "
                   f"{l['split_train']}/{l['split_valid']}/{l['split_test']} | {cls} | "
                   f"{l['licenca']} | {etl} |")
    out += ["\n## Outras origens (catalogadas, não baixadas)\n",
            "| origem | autor | nome | tamanho | classes | licença | status |",
            "|---|---|---|---|---|---|---|"]
    for e in externos:
        out.append(f"| {e['origem']} | {e['autor']} | [{e['nome']}]({e['url']}) | {e['tamanho']} | "
                   f"{e['classes']} | {e['licenca']} | {e['status']} |")
    out += ["\n## Referências (ABNT, sugeridas)\n"] + [f"- {l['referencia_abnt']}" for l in linhas]
    return "\n".join(out) + "\n"


def main() -> None:
    fontes = yaml.safe_load(open(RAIZ / "configs/fontes.yaml", encoding="utf-8"))["fontes"]
    externos = yaml.safe_load(open(RAIZ / "configs/catalogo_externo.yaml",
                                   encoding="utf-8"))["externos"]
    linhas, versoes, classes = coletar(fontes)
    _csv(SAIDA / "fontes_roboflow.csv", linhas)
    _csv(SAIDA / "versoes.csv", versoes)
    _csv(SAIDA / "classes.csv", classes)
    _csv(SAIDA / "externos.csv", externos)
    _xlsx(SAIDA / "fontes.xlsx", {"roboflow": linhas, "versoes": versoes,
                                  "classes": classes, "externos": externos})
    (SAIDA / "FONTES.md").write_text(_md(linhas, versoes, externos), encoding="utf-8")
    print(f"[metadados] {len(linhas)} fontes Roboflow, {len(versoes)} versões, "
          f"{len(externos)} externas -> {SAIDA}")


if __name__ == "__main__":
    main()
