# Fontes de dados da Fase 1: análise e decisões

Metadados completos (link, autor, licença, classes, divisão train/valid/test, versões) em
`metadados/FONTES.md`, `metadados/fontes.xlsx` e na resposta bruta da API em
`metadados/roboflow/<id>.json`. Este documento registra **as decisões** e o porquê.

## Regra de versão

Usa-se a **primeira versão limpa** de cada projeto: sem *augmentation* (`AUG`), sem tons de
cinza (`CINZA`) e sem *tile* (`TILE`). Os códigos de cada versão estão em
`docs/inventario_roboflow.md`. Remapeamento de classes e *stretch* são aceitos e registrados,
porque nesta fase as classes são só metadado.

## Roboflow: 18 ativas (baixam direto, sem fork)

| id | projeto | versão | imagens |
|---|---|---|---|
| rf_lta_container_damage | lta-hutke/container-damage-aeiq9 | v1 | 955 |
| rf_giovanna_container_defection | giovanna-alcantara/container_defection-cbak0 | v1 (criada via API) | 435 |
| rf_segzf5mp_container_damage_2 | segmentation-zf5mp/container_damage_detection_2 | v1 | 35 |
| rf_konkuk_container | konkuk-unv/container-exygr | v1 | 385 |
| rf_hi_container_damage_v2 | hi-vtisn/container-damage-v2-flw1z | v5 | 1.507 |
| rf_gvpak_uekkr | project-gvpak/container-damage-detection-uekkr | v2 | 1.278 |
| rf_ha37k_new | project-ha37k/new-container-damage-detection | v1 | 470 |
| rf_5hrxk_latest_dent | project-5hrxk/latest-container-dataset-with-dent | v1 | 4.885 |
| rf_amar_aug2 | amar-arxww/container-damage-detection-aug2 | v3 | 12.467 |
| rf_giovanna_my_dataset | giovanna-alcantara/my-dataset-jmujn-zizgr | v1 (criada via API) | 5.041 |
| rf_giovanna_final_container | giovanna-alcantara/final-container-dataset-prasz | v1 (criada via API) | 2.739 |
| rf_giovanna_lt | giovanna-alcantara/container-damage-detection-lt-6ylwp | v1 (criada via API) | 5.761 |
| rf_port_of_kiel | port-of-kiel/container-damage-detection-vkaoe | v1 | 4.666 |
| rf_rapport_damage_2 | rapport-4eukc/container-damage-2 | v1 | 2.234 |
| rf_fianna_container | fianna-0apa5/container-74mkx | v2 | 200 |
| rf_latech2_damages | latech2/container-damages | v2 | 513 |
| rf_vmu_damege_cont1 | vietnam-meritime-university/damege-cont_1 | v1 | 291 |
| rf_leon22_damage | leon22/container-damage-7c3hh | v3 | 255 |

Total ≈ 44 mil imagens antes da deduplicação. Quando a 1ª versão é a única limpa mas tem menos
imagens que versões posteriores, isso fica registrado: rapport v1 2.234 vs v6 3.842;
hi-vtisn v5 1.507 vs v13 2.139; vmu v1 291 vs v4 737. As versões maiores têm augmentation ou
tons de cinza, por isso não foram usadas.

## Forks e projetos do seu workspace (atualizado em 14/12/2026)

A API não faz fork, mas **gera versão**. A coleta (`notebooks/01`) procura cada fonte com
`fork: true` no workspace `giovanna-alcantara` (o Roboflow cria o fork com o slug original +
sufixo), gera a v1 limpa (só *auto-orient*) se faltar e baixa. Fork que ainda não existe vira
uma linha `PENDENTE` e é pulado.

### Prontos (já no seu workspace, v1 limpa gerada pela API)

| id | origem (Universe) | imagens |
|---|---|---|
| rf_serein12_damage | serein12/container-damage-3idpd | 4.251 |
| rf_achmad_damage_container | 011-achmad-arfandi-asnawis-j2xnz/damage-container | 114 |
| rf_hmenv_container_damage | containerdamage-hmenv/container-damage-ithvn | 9.652 |
| rf_ai_ynq9p | ai-lhbpv/container-damage-ynq9p | 1.906 |
| rf_ha37k_o25wv | project-ha37k/container-damage-o25wv | 469 |
| rf_cdd_00abu | container-damage-detection/container-damage-detection-00abu | 447 |
| rf_cardamage_qq5h6 | cardamage-fvhwg/container-damage-detection-qq5h6 (segmentação) | 389 |
| rf_masterwork_fach7 | 25099823-siswa-um-edu-my/container-damage-fach7 | 260 |
| rf_giovanna_rdi | (não achado no Universe; conferir origem) | 239 |
| rf_zhengmou_bump | zhengmou/container-damage-bump | 102 |
| rf_timsspace_types | timsspace/container-damage-types (MIT) | 100 |
| rf_ctnr_ycxon | ctnr/container-damage-ycxon | 95 |
| rf_labeler_wyyqa | labeler-projects/container-damage-wyyqa | 77 |
| rf_a2tech_ciecd | a2tech-h4wxc/container-damage-ciecd (segmentação) | 61 |

Fora (outro domínio, só registro): `innovation-hangar-v2` (aviões) e `rust-detection-38s6e`
(corrosão genérica).

### Forks a fazer, por prioridade (11)

| # | id | link | por quê |
|---|---|---|---|
| 1 | rf_nothing_container_damage | https://universe.roboflow.com/nothing-yzatr/container-damage-kczfp | 311 caixas de **fissura** |
| 2 | rf_thanh_yolonas | https://universe.roboflow.com/thanh-fscay/container-damage-hmvl7 | 4.587 img, ~10 % fissuras |
| 3 | rf_ly_damage_seg | https://universe.roboflow.com/ly-b65yp/container-damage-detection-f4wcq | 6.391 img com segmentação |
| 4 | rf_gustavo_multiclass_seg | https://universe.roboflow.com/gustavo-ljpis/container-damage-multiclass-segmentation | segmentação multiclasse (273) |
| 5 | rf_ctnr_damage | https://universe.roboflow.com/ctnr/damage-yx0ch | 1.071 img |
| 6 | rf_ai_damage | https://universe.roboflow.com/ai-lhbpv/damage-2laqu | 190 img |
| 7 | rf_containerdetect | https://universe.roboflow.com/containerdetect-jq144/container-damage-xvxov | 100 img |
| 8 | rf_gvpak_full | https://universe.roboflow.com/project-gvpak/container-damage-detection-full | tem 310 "Not Damage" (negativos) |
| 9 | rf_ha37k_3 | https://universe.roboflow.com/project-ha37k/container-damage-detection-3 | 474 "Not Damage"; resto provável cópia do ha37k |
| 10 | rf_dissertation_compiled | https://universe.roboflow.com/dissertation-hgsyw/compiled-mixed-container-damage | provável compilação de fontes já incluídas |
| 11 | rf_mytrux_container_damage | https://universe.roboflow.com/mytrux-qiv3s/container-damage-detection-evwxq | provável subconjunto do port-of-kiel |

Rodízio (limite da conta): rodar o notebook 01 → `colab.conferir()` → excluir do Roboflow só
os projetos com **OK** → fazer o próximo lote de forks → rodar o notebook 01 de novo.

## Excluídas (com motivo)

| id | motivo |
|---|---|
| rf_7p9vx_balanced_automl, rf_gvpak_balanced_classes | clones do konkuk (mesmas 385 imagens e contagens) |
| rf_amar_aug | redundante com amar_aug2 |
| rf_duyanh_lt | original do seu `rf_giovanna_lt`; fica só para atribuição |
| rf_publicfree_inspection | duplicata do ly-b65yp |
| rf_capstone_container | não é de avaria (só serviria como negativo) |

## Fissuras (crack), a classe sub-representada

| fonte | fissuras | situação |
|---|---|---|
| lta-hutke | 132 crack + 543 broken | ativa |
| nothing-yzatr | 311 crack | precisa de fork |
| thanh-fscay | ~10 % das caixas | precisa de fork + reanotação |
| container_defection (sua) | 10 cracked | ativa |
| segzf5mp | 5 Crack | ativa |

Política sem domínio cruzado: **não** usar datasets de fissura em concreto, asfalto ou parede.
A textura e o contexto são outros; seria domínio cruzado, contra o objetivo da IC.

## Fontes externas (Kaggle, GitHub, Hugging Face, Zenodo)

Catálogo em `configs/catalogo_externo.yaml` e `metadados/externos.csv` (14 entradas). Destaques:
Kaggle hellofan e mehmedumer0028 (precisam de conferência de sobreposição com o Roboflow);
Hugging Face Guztavu/container-damage (acesso restrito; dent/hole/rust, 791 negativos);
GitHub BugYellow987/container_damage_dataset_9000. Excluído: SeaFront (Zenodo), que é sintético.
Nenhuma externa está ativa ainda. Para ativar, adicione-a em `configs/fontes.yaml` com
`tipo: kaggle | github | url | local`; o ETL lê do mesmo jeito.
