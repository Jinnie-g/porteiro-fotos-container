# Regras do projeto (Iniciação Científica – Porteiro de Fotos, FAPESP)

Este repositório é de uma Iniciação Científica. **Todo trabalho aqui segue o máximo rigor
científico possível.** Isso vale para toda sessão, sem precisar ser pedido de novo.

## Sempre
1. **Tudo que for aplicado é documentado, salvo e registrado.** Cada decisão (limiar, filtro,
   versão de dataset, configuração do Colab) tem: o que foi feito, por quê, com que evidência
   (números do teste, folhas de revisão) e a referência que a sustenta.
2. **Referências para cada escolha**: literatura revisada por pares em primeiro lugar; depois
   documentação oficial, cursos, vídeos e blogs técnicos, marcados como "material complementar".
   Nunca inventar referência, DOI, URL ou número; o que não foi verificado é marcado como tal.
3. **Caderno de estudo da aluna** (`docs/estudo/`, **fora do Git**: está no `.gitignore`; é
   material pessoal dela). A cada etapa, atualizar o caderno com
   - explicação **didática e lúdica** (analogias, sem jargão);
   - explicação **técnica** (definições, fórmulas, parâmetros, limitações);
   - **registro do procedimento** (o que rodou, quando, com quais números);
   - **referências da literatura** e **materiais de estudo/revisão** (cursos, vídeos, livros, docs);
   - gerar o **PDF** do caderno (`python scripts/gerar_pdf_caderno.py`) e **mandar o PDF (e o .md
     fonte) para a aluna no chat**. Nunca commitar o caderno nem o PDF. Se a pasta não existir na
     sessão, pedir à aluna a última versão do `.md` para continuar a partir dela.
4. **Reprodutibilidade**: configs em YAML versionadas, sementes fixas, metadados das fontes salvos
   antes de processar, manifestos com proveniência de cada imagem.
5. **Validar antes de afirmar**: limiar novo só depois de olhar amostras (folhas em `review/`) e
   registrar o resultado. Erros encontrados também são registrados (o que estava errado e a correção).

## Decisões vigentes da Fase 1 (ETL)
- Remover **apenas duplicatas literais** (SHA-256 dos bytes ou dos pixels). Mesma cena em outro
  ângulo fica; vira metadado (`grupo_quase_identica`).
- Classes são **só metadado**: nenhuma decisão do ETL depende delas.
- Roboflow: usar a **primeira versão limpa** (sem augmentation, sem tons de cinza, sem tile).
  Fork só quando o projeto não tem versão limpa baixável; a coleta acha o fork no workspace
  `giovanna-alcantara` e gera a versão limpa pela API. Só excluir projeto do Roboflow depois
  que `colab.conferir()` marcar o `.tar` dele no Drive como OK.
- Imagens em tons de cinza **ficam**, só com aviso `tons_de_cinza` (critério `croma_p99 <= 4`).
  Versões do Roboflow com pré-processamento grayscale continuam evitadas na coleta.
- Qualidade (borrada, escura, resolução) só gera aviso.
- Tudo roda no Google Colab (CPU por padrão); dados brutos em `MyDrive/IC_porteiro/raw/<fonte>.tar`.
- Chaves de API só em Colab Secrets / variáveis de ambiente, nunca no código.
