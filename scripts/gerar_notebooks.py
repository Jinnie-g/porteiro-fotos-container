"""Gera os notebooks do Colab (notebooks/*.ipynb) a partir deste script.

Assim o texto dos notebooks fica versionado e revisável no Git; editar aqui e rodar
`python scripts/gerar_notebooks.py` em vez de editar o .ipynb à mão.
"""

from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]

SETUP_MD = """### Preparar a sessão (rode sempre que abrir o notebook)
O repositório é **privado**. Cadastre em *Secrets* (ícone de chave, à esquerda), com "Acesso ao notebook" ligado:
`GITHUB_TOKEN` (token *fine-grained* só de leitura deste repositório) e `ROBOFLOW_API_KEY`.
Nunca cole chaves no código: o notebook pode ser compartilhado e as chaves vazariam."""

SETUP = """import os, subprocess
from google.colab import userdata
REPO = "/content/porteiro-fotos-container"
BRANCH = "main"   # enquanto o código não for mesclado: "claude/laughing-darwin-pmo3jx"
if not os.path.exists(REPO):
    token = userdata.get("GITHUB_TOKEN")
    subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH,
                    f"https://{token}@github.com/jinnie-g/porteiro-fotos-container.git", REPO], check=True)
else:
    subprocess.run(["git", "-C", REPO, "pull"], check=True)
%cd {REPO}
# torch, torchvision, opencv, pandas já vêm no Colab: o pip só instala o que falta
%pip install -q -e . -r requirements.txt"""

PREPARAR = """from porteiro import colab
info = colab.preparar()      # monta o Drive, lê os Secrets, define as pastas
colab.restaurar()            # traz do Drive o que já foi baixado/calculado"""


def md(t):
    return nbf.v4.new_markdown_cell(t)


def code(t):
    return nbf.v4.new_code_cell(t)


def nb(celulas):
    n = nbf.v4.new_notebook()
    n.metadata = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}}
    n.cells = celulas
    return n


N01 = nb([
    md("""# 01 · Metadados e coleta (CPU)

**Ambiente de execução: CPU** (Ambiente de execução → Alterar tipo → CPU). Nada aqui usa GPU.

O que este notebook faz (Fase 1 = ETL):
1. **Extract (metadados)**: salva TODOS os metadados de referência de cada fonte *antes* de qualquer processamento
   (link, autor, licença, classes, divisão train/valid/test, versões, pré-processamento, augmentation).
2. **Extract (dados)**: baixa a **primeira versão limpa** (sem augmentation, sem tons de cinza, sem tile) de cada
   fonte ativa em `configs/fontes.yaml` e guarda um `.tar` por fonte no Drive (`MyDrive/IC_porteiro/raw/`).
   Depois disso o Roboflow não é mais necessário: não se gasta exportação de novo."""),
    md(SETUP_MD), code(SETUP),
    code("""from porteiro import colab
info = colab.preparar()   # monta o Drive e lê os Secrets (aqui NÃO precisa restaurar nada)"""),
    md("""### 1. (Opcional) Metadados de referência de todas as fontes
Gera `metadados/` (CSV, XLSX, `FONTES.md` e a resposta bruta da API por fonte) e copia para o Drive.
Já estão versionados no Git; rode só se quiser uma cópia atualizada no Drive (leva alguns minutos)."""),
    code("""!python scripts/metadados_fontes.py
import shutil
shutil.copytree("metadados", f"{info['drive']}/metadados", dirs_exist_ok=True)"""),
    md("""### 2. Baixar as fontes ativas direto para o Drive
3 fontes ao mesmo tempo; cada uma vira `MyDrive/IC_porteiro/raw/<id>.tar` assim que termina (se a sessão
cair, nada se perde). Quem já está no Drive é pulado sem ser extraído. Forks novos na sua conta são
achados sozinhos e ganham a versão limpa pela API; forks que ainda não existem aparecem como PENDENTE."""),
    code("""resultado = colab.coletar_para_drive(paralelo=3)"""),
    md("""### 3. O que já pode ser excluído do Roboflow
Abre cada `.tar` do Drive e confere se todas as imagens estão lá. **Só exclua do Roboflow os projetos com
status "OK: pode excluir do Roboflow".** Linhas `PENDENTE` na célula anterior = forks que ainda não existem
na sua conta: faça o fork (botão *Fork Project* no link) e rode as células 2 e 3 de novo."""),
    code("conferencia = colab.conferir()"),
    code("colab.desligar()  # libera a VM e para de contar tempo"),
])

N02 = nb([
    md("""# 02 · ETL: ingestão, medidas e remoção de duplicatas literais (CPU)

**Ambiente de execução: CPU.** A remoção de duplicatas desta fase é **literal** (hash SHA-256 dos bytes e dos
pixels decodificados), não precisa de GPU.

Regras da Fase 1 (`configs/porteiro.yaml`, bloco `etl`):
* remove **somente** imagens literalmente iguais (mesmo arquivo ou mesmos pixels);
* a mesma cena em outro ângulo **fica** (vira só o metadado `grupo_quase_identica`);
* imagens em tons de cinza ficam fora;
* qualidade (borrada, escura, baixa resolução) **só sinaliza** em `avisos`; nada é excluído por isso;
* classes são **só metadado**: nenhuma decisão depende delas."""),
    md(SETUP_MD), code(SETUP), code(PREPARAR),
    md("### 1. Ler anotações de todos os formatos (COCO/YOLO/VOC) e medir as imagens"),
    code("""!python -m porteiro.cli ingerir
!python -m porteiro.cli medir
colab.salvar()"""),
    code("""import pandas as pd
img = pd.read_parquet('/content/work/interim/imagens_brutas.parquet')
img.groupby(['fonte_id', 'split_origem']).size().unstack(fill_value=0)"""),
    md("""### 2. (Opcional, GPU T4) embeddings DINOv2 para os metadados de quase-duplicatas
Só rode esta célula se quiser a coluna `grupo_quase_identica` confirmada semanticamente e o escore de
atipicidade. **Troque o ambiente para GPU T4 antes** e volte para CPU depois. Sem ela, o ETL funciona igual
(a remoção é literal); os grupos ficam só por pHash."""),
    code("""# !nvidia-smi --query-gpu=name,memory.total --format=csv
# !python -m porteiro.cli embeddings
# colab.salvar()"""),
    md("### 3. Decisões do porteiro (ETL)"),
    code("""import glob
# com embeddings já calculados (célula opcional acima) eles são reaproveitados; sem eles, nada de GPU
FLAG = '' if glob.glob('/content/work/interim/embeddings_*_validas.npy') else '--sem-embeddings'
!python -m porteiro.cli porteiro {FLAG}
!python -m porteiro.cli revisar
colab.salvar()"""),
    code("""d = pd.read_parquet('/content/work/interim/decisoes.parquet')
display(d.groupby(['fonte_id', 'decisao']).size().unstack(fill_value=0))
d.motivo.value_counts()"""),
    code("colab.desligar()"),
])

N03 = nb([
    md("""# 03 · Revisão e consolidação (CPU)

Olhe as folhas em `MyDrive/IC_porteiro/review/` (pares de duplicatas literais e de calibração).
Se discordar de alguma decisão, anote em `configs/revisao_manual.csv` (`arquivo,decisao_manual,nota`),
faça `git push` e rode este notebook de novo."""),
    md(SETUP_MD), code(SETUP), code(PREPARAR),
    code("""from IPython.display import Image, display
import glob
for f in sorted(glob.glob('/content/work/review/*.jpg'))[:6]:
    print(f); display(Image(f, width=900))"""),
    md("""### Consolidar
Gera `final/images/<image_id>.<ext>`, os manifestos (Parquet), `metadados_fontes.json`, `DATASHEET.md`
e `ATRIBUICAO.md`, e guarda `dataset_final.tar` no Drive."""),
    code("""import glob
FLAG = '' if glob.glob('/content/work/interim/embeddings_*_validas.npy') else '--sem-embeddings'
!python -m porteiro.cli porteiro {FLAG}   # aplica configs/revisao_manual.csv
!python -m porteiro.cli consolidar
colab.salvar(final=True)"""),
    code("print(open('/content/work/final/DATASHEET.md').read()[:4000])"),
    code("colab.desligar()"),
])

if __name__ == "__main__":
    pasta = RAIZ / "notebooks"
    for antigo in pasta.glob("*.ipynb"):
        antigo.unlink()
    for nome, n in {"01_metadados_coleta": N01, "02_etl_duplicatas": N02,
                    "03_revisao_consolidacao": N03}.items():
        nbf.write(n, pasta / f"{nome}.ipynb")
        print(pasta / f"{nome}.ipynb")
