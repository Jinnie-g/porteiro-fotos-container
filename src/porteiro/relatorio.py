"""Datasheet do dataset consolidado (Gebru et al., 2021) e arquivo de atribuição.

CC BY 4.0 exige crédito à fonte: ATRIBUICAO.md lista cada fonte usada,
licença, link e quantas imagens dela entraram no dataset final.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd


def _tabela(df) -> str:
    if isinstance(df, pd.Series):
        df = df.to_frame()
    if df.empty:
        return "_(vazio)_"
    try:
        return df.to_markdown()
    except ImportError:  # sem 'tabulate'
        return "```\n" + df.to_string() + "\n```"


def escrever(df: pd.DataFrame, anot: pd.DataFrame, tax, cfg: dict, pasta: Path) -> None:
    aceitas = df[df["decisao"] == "aceita"]
    a = anot[anot["idx_bruto"].isin(aceitas["idx_bruto"])]
    com_split = (aceitas["split"] != "").any()

    funil = pd.crosstab(df["fonte_id"], df["decisao"], margins=True, margins_name="total")
    motivos = df[df["motivo"] != ""].groupby(["decisao", "motivo"]).size().rename("imagens")
    avisos = aceitas.explode("avisos").reset_index(drop=True)["avisos"].dropna().value_counts()
    classes_origem = (a.groupby(["fonte_id", "classe_origem"]).size().rename("caixas")
                      .reset_index().sort_values(["fonte_id", "caixas"], ascending=[True, False])
                      .set_index(["fonte_id", "classe_origem"]))
    sugestao = pd.crosstab(a["classe_origem"], a["classe"]) if "classe" in a else pd.DataFrame()
    n_fontes = aceitas["fontes_da_foto"].apply(len) if "fontes_da_foto" in aceitas else None
    sobreposicao = (n_fontes.value_counts().sort_index().rename("fotos")
                    if n_fontes is not None else pd.Series(dtype=int))
    area_rel = (a["w"] * a["h"]) / a["idx_bruto"].map(
        (aceitas["largura"] * aceitas["altura"]).set_axis(aceitas["idx_bruto"]))
    tamanhos = pd.cut(area_rel, [0, 0.01, 0.05, 0.2, 1.0001],
                      labels=["<1% (minúscula)", "1–5%", "5–20%", ">20%"]).value_counts().sort_index()
    resol = aceitas[["largura", "altura"]].min(axis=1).describe(percentiles=[.05, .5, .95]).round(0)

    secao_split = ""
    if com_split:
        secao_split = f"""
## Divisão
{_tabela(aceitas.groupby(["split", "fonte_id"]).size().unstack(fill_value=0))}

StratifiedGroupKFold agrupado por `grupo_vazamento`: fotos quase iguais nunca ficam em
splits diferentes.
"""

    texto = f"""# Datasheet: dataset consolidado (IC Fase 1)

Gerado em {date.today().isoformat()} pelo pipeline `porteiro`. Estrutura inspirada em
*Datasheets for Datasets* (Gebru et al., 2021). Nesta fase as **classes são metadado**:
estão guardadas como vieram de cada fonte (`manifesto_anotacoes.parquet`) e não
influenciaram nenhuma decisão do porteiro.

## Composição
- Imagens únicas aceitas: **{len(aceitas)}** de {len(df)} recebidas
- Imagens com anotação de origem: {int((aceitas['n_caixas'] > 0).sum())}; sem anotação: {int((aceitas['n_caixas'] == 0).sum())}
- Caixas de origem nas imagens aceitas: {len(a)}
- Grupos de vazamento (cenas/fotos quase iguais que devem ficar juntas num split futuro): {aceitas['grupo_vazamento'].nunique()}

### Em quantas fontes cada foto aparecia
{_tabela(sobreposicao)}

### Resolução (menor lado, px)
{_tabela(resol)}

## Funil do porteiro por fonte
{_tabela(funil)}

### Motivos de remoção / rejeição / quarentena
{_tabela(motivos)}

### Avisos nas imagens aceitas (não excluem, mas ficam registrados)
{_tabela(avisos.rename("imagens"))}

## Metadados de classe (como vieram das fontes)
{_tabela(classes_origem)}

### Tamanho relativo das caixas de origem (área da caixa / área da imagem)
{_tabela(tamanhos.rename("caixas"))}

### Sugestão de harmonização (taxonomia.yaml; só informativa nesta fase)
{_tabela(sugestao)}
{secao_split}
## Parâmetros usados
```yaml
{_yaml(cfg)}
```

## Licenças
Veja `ATRIBUICAO.md`. Metadados completos de cada fonte (projeto, classes, versão,
pré-processamento) estão em `metadados_fontes.json`.
"""
    (pasta / "DATASHEET.md").write_text(texto, encoding="utf-8")

    atr = aceitas.groupby(["fonte_id", "fonte_url", "licenca"]).size().rename("imagens").reset_index()
    linhas = ["# Atribuição das fontes\n",
              "Este dataset reúne imagens de terceiros. Licenças CC BY 4.0 exigem crédito ao autor "
              "e indicação de alterações (aqui: deduplicação, filtragem de qualidade e renomeação "
              "dos arquivos).\n",
              "| fonte | licença | imagens | link |", "|---|---|---|---|"]
    linhas += [f"| {r.fonte_id} | {r.licenca} | {r.imagens} | {r.fonte_url} |" for r in atr.itertuples()]
    (pasta / "ATRIBUICAO.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")


def _yaml(cfg: dict) -> str:
    import yaml

    return yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False).strip()
