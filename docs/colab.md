# Configuração do Google Colab para a Fase 1

## Resposta curta

- **A Fase 1 não precisa do Colab Pro.** Coleta, leitura de anotações, medidas de
  qualidade, hashes e divisão rodam em **CPU**. Só uma etapa usa GPU: os embeddings
  DINOv2. Ela roda **uma única vez**, leva minutos numa T4 do plano gratuito e o resultado
  fica salvo no Drive.
- **O Pro vale a pena na Fase 2 (treino).** A forma mais barata é comprar
  **unidades de computação avulsas (pay-as-you-go)** só nos meses de treino, sem
  assinatura mensal.

## Quanto a Fase 1 custa em tempo

Medido neste repositório (container com 4 vCPUs, sem GPU) com 1.845 imagens reais:

| etapa | tempo medido | estimativa no Colab gratuito para ~60 mil imagens |
|---|---|---|
| medir (sha256, nitidez, exposição, pHash ×8) | 13 s (~140 img/s) | 2 vCPUs, ~60–70 img/s → **15–20 min** |
| embeddings DINOv2 ViT-S/14 | ~60 s em **CPU** | T4: o gargalo é decodificar JPEG com 2 vCPUs → **10–20 min** |
| pares de duplicatas (matriz de similaridade) | < 5 s | 60k × 60k em blocos na GPU → **1–3 min** |
| consolidar (cópia + rótulos YOLO) | segundos | **5–10 min** (escrita em disco) |

As estimativas para 60 mil imagens são extrapolação linear das medidas acima, então
confira na primeira execução. O plano gratuito dá conta, desde que você siga as regras
de economia abaixo.

## Os planos (dez/2026)

| plano | preço | o que dá | quando usar |
|---|---|---|---|
| Gratuito | US$ 0 | T4 quando disponível, sessões de até ~12 h; limites **não são publicados** e variam | toda a Fase 1 |
| Pay-as-you-go | US$ 9,99 / 100 unidades | GPUs melhores (L4, A100) enquanto houver saldo; as unidades **expiram** (confira o prazo no FAQ) | meses de treino (Fase 2) |
| Colab Pro | US$ 9,99/mês (100 unidades) | o mesmo, renovando todo mês, mais RAM | só se treinar todo mês |
| Colab Pro+ | US$ 49,99/mês (600 unidades) | execução em segundo plano | não compensa para uma IC |

Consumo aproximado por hora, segundo medições de terceiros (o Google não publica):
T4 ≈ 1,2 unidade/h, **L4 ≈ 1,7 u/h**, A100 40 GB ≈ 5,4 u/h. Com 100 unidades: ~80 h de
T4, **~58 h de L4** ou ~18 h de A100. Para treinar YOLO/RT-DETR em ~30 mil imagens, a
**L4** costuma ter o melhor custo por época: tem 24 GB, suporta bf16 e custa pouco mais
que a T4. A A100 só compensa em modelos grandes.

Para complementar de graça, o **Kaggle Notebooks** oferece uma cota semanal de GPU (P100
ou 2×T4) e é bom para treinos de validação. Confira a cota atual no site.

Também vale perguntar ao orientador se a Reserva Técnica da bolsa FAPESP (se houver)
pode cobrir unidades de computação.

## Passo a passo da configuração

1. **Drive:** crie a pasta `MyDrive/IC_porteiro/`. O código cria `raw/`, `interim/` e
   `review/` dentro dela.
2. **Secrets do Colab** (ícone de chave, à esquerda), cada um com "Acesso ao notebook"
   ligado:
   - `ROBOFLOW_API_KEY`: em app.roboflow.com → Settings → API Keys (use a *Private API Key*);
   - `GITHUB_TOKEN`: token *fine-grained* com acesso **somente leitura** a este repositório,
     necessário porque o repositório é privado;
   - `KAGGLE_USERNAME` e `KAGGLE_KEY`: só se for usar fonte do Kaggle.

   Nunca cole chaves dentro do notebook. Os notebooks ficam salvos no Drive e podem ser
   compartilhados.
3. Abra os notebooks pelo GitHub (Arquivo → Abrir notebook → GitHub), na ordem:

| notebook | tipo de ambiente | o que faz |
|---|---|---|
| `01_metadados_coleta.ipynb` | **CPU** | salva os metadados de todas as fontes e baixa a 1ª versão limpa de cada uma para o Drive |
| `02_etl_duplicatas.ipynb` | **CPU** (célula opcional em GPU T4) | lê anotações, mede imagens, remove duplicatas literais, sinaliza qualidade |
| `03_revisao_consolidacao.ipynb` | **CPU** | folhas de revisão, revisão manual, dataset final consolidado |

Na Fase 1 a GPU é **opcional**: a remoção de duplicatas é literal (hash) e não usa rede neural.
A GPU só serve para os embeddings DINOv2, que preenchem os metadados de quase-duplicatas.

## Regras de economia (e por quê)

1. **Use CPU sempre que não houver rede neural rodando.** Uma sessão com GPU parada
   gasta unidades (no Pro) ou queima sua cota (no gratuito), e a cota baixa faz o Colab
   negar GPU nos dias seguintes.
2. **Trabalhe no disco local (`/content/work`), não direto no Drive.** O Drive
   montado é lento para milhares de arquivos pequenos e tem cotas de operações por
   arquivo/usuário; estourar dá `Input/output error` (FAQ do Colab). Por isso o código
   guarda cada fonte como um único `raw/<fonte>.tar` no Drive e extrai na VM no início
   da sessão (`colab.restaurar()`).
3. **Nunca recalcule:** cada etapa grava Parquet/`.npy`. Os embeddings são o único
   passo caro, ficam em `interim/embeddings_*.npy` e são reaproveitados automaticamente.
4. **Salve depois de cada etapa** (`colab.salvar()`): a sessão pode cair por
   inatividade ou pelo limite de ~12 h.
5. **Desligue ao terminar** com `colab.desligar()`, em vez de só fechar a aba. Fechar a
   aba deixa a VM ligada até o tempo limite de inatividade.
6. **Não reinstale o PyTorch.** O Colab já traz `torch` com CUDA. O `requirements.txt`
   não fixa versões justamente para o pip não baixar ~2 GB à toa.
7. **Use modelo do tamanho certo.** ViT-S/14 (21 M parâmetros) é suficiente para
   deduplicação. ViT-B/L custam 4–15× mais sem ganho prático nessa tarefa.
8. **Fase 2:** treine com `cache=disk` ou com imagens já redimensionadas, `amp=True`, e
   salve checkpoints no Drive a cada época para poder retomar se a sessão cair.

## Fontes
- Google Colab FAQ: https://research.google.com/colaboratory/faq.html (limites não
  garantidos, cotas do Drive, planos)
- Medições de unidades por GPU: https://fastero.com/blog/colab-compute-units e
  https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/
- Preços: https://fastero.com/blog/google-colab-pro
- Alternativas gratuitas: https://tensorcore.si/free-gpu-for-ai/
