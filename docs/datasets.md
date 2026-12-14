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

## Roboflow: 13 que precisam de fork (nenhuma versão limpa baixável)

A API pública não faz fork. Para cada um: abrir o link → **Fork Dataset** → no seu workspace,
**Generate** uma versão só com *auto-orient* (sem augmentation, sem grayscale, sem tile). Depois
disso, troque `workspace`/`versao` em `configs/fontes.yaml` e ponha `ativo: true`.

| id | link | observação |
|---|---|---|
| rf_nothing_container_damage | https://universe.roboflow.com/nothing-yzatr/container-damage-kczfp | **311 caixas de crack**: prioridade para fissuras |
| rf_ha37k_3 | https://universe.roboflow.com/project-ha37k/container-damage-detection-3 | tem 474 "Not Damage" (negativos) |
| rf_containerdetect | https://universe.roboflow.com/containerdetect-jq144/container-damage-xvxov | projeto sem versão |
| rf_dissertation_compiled | https://universe.roboflow.com/dissertation-hgsyw/compiled-mixed-container-damage | provável compilação de konkuk + outros |
| rf_gustavo_multiclass_seg | https://universe.roboflow.com/gustavo-ljpis/container-damage-multiclass-segmentation | segmentação; classes 0/1/2 sem nome |
| rf_ly_damage_seg | https://universe.roboflow.com/ly-b65yp/container-damage-detection-f4wcq | segmentação, 6.391 imagens |
| rf_ctnr_damage | https://universe.roboflow.com/ctnr/damage-yx0ch | versões têm tile |
| rf_ai_damage | https://universe.roboflow.com/ai-lhbpv/damage-2laqu | |
| rf_gvpak_full | https://universe.roboflow.com/project-gvpak/container-damage-detection-full | tem "Not Damage" |
| rf_thanh_yolonas | https://universe.roboflow.com/thanh-fscay/container-damage-hmvl7 | ~10 % fissuras; candidato a reanotação |
| rf_mytrux_container_damage | https://universe.roboflow.com/mytrux-qiv3s/container-damage-detection-evwxq | provável subconjunto do port-of-kiel |
| rf_serein12_damage | https://universe.roboflow.com/serein12/container-damage-3idpd | |
| rf_achmad_damage_container | https://universe.roboflow.com/011-achmad-arfandi-asnawis-j2xnz/damage-container | |

Os projetos já existentes na sua conta **não precisam** ser apagados para baixar os 18 ativos.
Depois que os `.tar` estiverem no Drive, você pode apagá-los se quiser liberar espaço.

## Excluídas (com motivo)

| id | motivo |
|---|---|
| rf_7p9vx_balanced_automl, rf_gvpak_balanced_classes | clones do konkuk (mesmas 385 imagens e contagens) |
| rf_amar_aug | redundante com amar_aug2 |
| rf_duyanh_lt | original do seu `rf_giovanna_lt`; fica só para atribuição |
| rf_publicfree_inspection | duplicata do ly-b65yp |
| rf_capstone_container | não é de avaria (só serviria como negativo) |
| rf_hmenv_container_damage | ativar só depois de medir sobreposição com as fontes acima |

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
