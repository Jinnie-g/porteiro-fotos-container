# Porteiro de Fotos — IC (FAPESP): detecção de avarias em contêineres

Código da **Fase 1 (ETL + porteiro de fotos)**: consolida datasets de origens diferentes
(Roboflow, Kaggle, GitHub, locais) num dataset único, **sem duplicatas literais**, com os
metadados de referência de todas as fontes salvos antes do processamento.

## Documentos

| documento | conteúdo |
|---|---|
| [`docs/colab.md`](docs/colab.md) | configuração do Google Colab, custos, regras de economia |
| [`docs/datasets.md`](docs/datasets.md) | fontes ativas, forks pendentes, exclusões, fissuras |
| [`docs/inventario_roboflow.md`](docs/inventario_roboflow.md) | todas as versões de cada projeto Roboflow, com códigos de problema |
| [`metadados/`](metadados/) | metadados de referência de cada fonte (CSV, XLSX, `FONTES.md`, JSON bruto da API) |
| [`CLAUDE.md`](CLAUDE.md) | regras de rigor e documentação do projeto |

## Fluxo (Colab, nesta ordem)

| notebook | ambiente | faz |
|---|---|---|
| `notebooks/01_metadados_coleta.ipynb` | CPU | salva metadados e baixa a 1ª versão limpa de cada fonte → `MyDrive/IC_porteiro/raw/<fonte>.tar` |
| `notebooks/02_etl_duplicatas.ipynb` | CPU (GPU opcional) | ingere, mede, remove duplicatas literais, exclui tons de cinza, sinaliza qualidade |
| `notebooks/03_revisao_consolidacao.ipynb` | CPU | folhas de revisão, revisão manual, dataset consolidado → `dataset_final.tar` |

Secrets do Colab necessários: `GITHUB_TOKEN` (leitura deste repositório) e `ROBOFLOW_API_KEY`.

## Linha de comando

```bash
pip install -e . -r requirements.txt
```

```bash
python -m porteiro.cli tudo --sem-embeddings   # coletar → ingerir → medir → porteiro → revisar → consolidar
```

Etapas individuais: `coletar`, `ingerir`, `medir`, `embeddings`, `porteiro`, `revisar`, `consolidar`.
Pastas: `PORTEIRO_RAIZ` (trabalho; padrão `./data`) e `PORTEIRO_PERSISTENTE`.

## Configuração

- `configs/fontes.yaml`: fontes e versões (regra da 1ª versão limpa)
- `configs/porteiro.yaml`: todos os limiares, cada um com o motivo comentado
- `configs/taxonomia.yaml`: harmonização de classes (só informativa na Fase 1)
- `configs/revisao_manual.csv`: correções manuais de decisões

## Estrutura

```
src/porteiro/   coleta, leitores (COCO/YOLO/VOC), qualidade, duplicatas, embeddings,
                pipeline, relatorio (datasheet), revisao (folhas), colab, cli
scripts/        metadados_fontes.py, inventario_roboflow.py, gerar_notebooks.py, gerar_pdf_caderno.py
tests/          pytest (13 testes)
```

## Regenerar artefatos

```bash
python scripts/metadados_fontes.py
```

```bash
python scripts/gerar_notebooks.py
```

```bash
python scripts/gerar_pdf_caderno.py
```
