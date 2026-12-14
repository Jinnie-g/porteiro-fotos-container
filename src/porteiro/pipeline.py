"""Etapas da Fase 1. Cada etapa lê/grava Parquet em interim/, então dá para
parar a sessão do Colab e retomar da etapa seguinte sem recalcular nada.

  ingerir   raw/<fonte>  -> interim/imagens_brutas.parquet + anotacoes.parquet
  medir                  -> interim/medidas.parquet          (CPU, paralelo)
  embeddings             -> interim/embeddings_<modelo>.npy  (GPU, 1x só)
  porteiro               -> interim/decisoes.parquet + review/*.csv|png
  consolidar             -> final/ (YOLO + manifesto + datasheet + atribuição)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import duplicatas, leitores, qualidade
from .coleta import raiz_da_fonte
from .config import Caminhos
from .taxonomia import IGNORAR, NAO_MAPEADA, Taxonomia


def _nome_original(arquivo: str) -> str:
    """Roboflow renomeia 'foto.jpg' para 'foto_jpg.rf.<hash>.jpg'; recupera 'foto'."""
    nome = Path(arquivo).name
    base = nome.split(".rf.")[0]
    for ext in ("_jpg", "_jpeg", "_png", "_JPG", "_JPEG", "_PNG"):
        if base.endswith(ext):
            return base[: -len(ext)]
    return Path(base).stem


# ------------------------------------------------------------------ ingestão
def ingerir(fontes: list[dict], cam: Caminhos, tax: Taxonomia) -> tuple[pd.DataFrame, pd.DataFrame]:
    linhas, caixas = [], []
    for f in fontes:
        if not f.get("ativo", True):
            continue
        raiz = raiz_da_fonte(f, cam.brutos)
        if not raiz.exists():
            print(f"[ingestão] {f['id']}: pasta {raiz} não existe (rode a coleta)")
            continue
        n0 = len(linhas)
        for reg in leitores.ler(raiz, f.get("formato", "auto")):
            idx = len(linhas)
            linhas.append({
                "idx_bruto": idx,
                "fonte_id": f["id"],
                "fonte_tipo": f["tipo"],
                "fonte_url": f.get("url_pagina") or f.get("url", ""),
                "licenca": f.get("licenca", "desconhecida"),
                "prioridade_fonte": int(f.get("prioridade", 50)),
                "split_origem": reg["split_origem"],
                "arquivo": str(reg["arquivo"]),
                "nome_original": _nome_original(str(reg["arquivo"])),
            })
            for a in reg["anotacoes"]:
                caixas.append({
                    "idx_bruto": idx, "fonte_id": f["id"],
                    "classe_origem": a["classe_origem"],
                    "classe": tax.mapear(f["id"], a["classe_origem"]),
                    "x": a["x"], "y": a["y"], "w": a["w"], "h": a["h"],
                    "poligono": json.dumps(a["poligono"]) if a.get("poligono") else None,
                })
        print(f"[ingestão] {f['id']}: {len(linhas) - n0} imagens")
    img = pd.DataFrame(linhas)
    anot = pd.DataFrame(caixas, columns=["idx_bruto", "fonte_id", "classe_origem", "classe",
                                         "x", "y", "w", "h", "poligono"])
    img.to_parquet(cam.intermediarios / "imagens_brutas.parquet", index=False)
    anot.to_parquet(cam.intermediarios / "anotacoes_brutas.parquet", index=False)
    return img, anot


def classes_nao_mapeadas(anot: pd.DataFrame) -> pd.DataFrame:
    """Tabela (fonte, classe_origem, n) do que falta mapear em taxonomia.yaml."""
    falta = anot[anot["classe"] == NAO_MAPEADA]
    return (falta.groupby(["fonte_id", "classe_origem"]).size()
            .rename("n_caixas").reset_index().sort_values("n_caixas", ascending=False))


# -------------------------------------------------------------------- medir
def medir(cam: Caminhos, processos: int | None = None) -> pd.DataFrame:
    img = pd.read_parquet(cam.intermediarios / "imagens_brutas.parquet")
    saida = cam.intermediarios / "medidas.parquet"
    ja = pd.read_parquet(saida) if saida.exists() else pd.DataFrame(columns=["arquivo"])
    if len(ja) and not {"sha256_pixels", "croma_p99"} <= set(ja.columns):  # medidas antigas: refaz
        ja = pd.DataFrame(columns=["arquivo"])
    faltam = sorted(set(img["arquivo"]) - set(ja["arquivo"]))
    if faltam:
        novos = pd.DataFrame(qualidade.medir_lote(faltam, processos))
        ja = pd.concat([ja, novos], ignore_index=True) if len(ja) else novos
        ja.to_parquet(saida, index=False)
    return ja


# ----------------------------------------------------------------- porteiro
def modo_taxonomia(cfg: dict) -> bool:
    return (cfg.get("classes") or {}).get("modo", "metadado") == "taxonomia"


def _escolher_representante(df: pd.DataFrame) -> pd.Series:
    """Dentro de cada grupo de duplicatas fica 1 imagem: a de fonte com maior
    prioridade (número menor), mais caixas válidas, maior resolução e mais nítida."""
    ordem = df.assign(_px=df["largura"].fillna(0) * df["altura"].fillna(0)).sort_values(
        ["grupo_remocao", "prioridade_fonte", "n_caixas", "_px", "nitidez_lap"],
        ascending=[True, True, False, False, False], kind="stable")
    rep = ordem.groupby("grupo_remocao")["idx_bruto"].first()
    return df["grupo_remocao"].map(rep)


def porteiro(cam: Caminhos, tax: Taxonomia, cfg: dict, emb: np.ndarray | None = None,
             revisao_manual: Path | None = None) -> pd.DataFrame:
    q, d = cfg["qualidade"], cfg["duplicatas"]
    img = pd.read_parquet(cam.intermediarios / "imagens_brutas.parquet")
    anot = pd.read_parquet(cam.intermediarios / "anotacoes_brutas.parquet")
    med = pd.read_parquet(cam.intermediarios / "medidas.parquet")
    df = img.merge(med, on="arquivo", how="left").sort_values("idx_bruto").reset_index(drop=True)
    assert (df["idx_bruto"].values == np.arange(len(df))).all()
    df["avisos"] = [[] for _ in range(len(df))]
    df["motivo"] = ""
    df["decisao"] = "aceita"

    etl = cfg.get("etl") or {}
    so_sinaliza = etl.get("qualidade_so_sinaliza", True)

    def marcar(mascara, decisao, motivo):
        """No ETL (padrão) problemas de qualidade só viram AVISO; a única exclusão
        por qualidade é arquivo corrompido (não dá para abrir)."""
        if so_sinaliza and motivo != "arquivo_corrompido":
            avisar(mascara, motivo.rstrip("?"))
            return
        alvo = mascara & (df["decisao"] == "aceita")
        df.loc[alvo, "decisao"] = decisao
        df.loc[alvo, "motivo"] = motivo

    def avisar(mascara, aviso):
        for i in np.flatnonzero(mascara.values):
            df.at[i, "avisos"].append(aviso)

    # 1) integridade e tamanho
    erro = df["erro_leitura"].notna() if "erro_leitura" in df else pd.Series(False, index=df.index)
    marcar(erro, "rejeitada", "arquivo_corrompido")
    lado = df[["largura", "altura"]].min(axis=1)
    marcar(lado < q["lado_min_rejeitar"], "rejeitada", "resolucao_muito_baixa")
    avisar(lado < q["lado_min_alertar"], "resolucao_baixa")
    proporcao = df[["largura", "altura"]].max(axis=1) / lado.clip(lower=1)
    avisar(proporcao > q["proporcao_max"], "proporcao_extrema")

    # 2) exposição, nitidez, tons de cinza
    marcar((df["brilho"] < q["brilho_min"]) | (df["brilho"] > q["brilho_max"]),
           "quarentena", "exposicao_extrema")
    marcar(df["nitidez_lap"] < q["nitidez_quarentena"], "quarentena", "muito_borrada")
    avisar(df["nitidez_lap"] < q["nitidez_alertar"], "pouco_nitida")
    cinza = df["croma_p99"] <= q["cinza_croma_p99_max"]
    if etl.get("excluir_tons_de_cinza", True):  # decisão da IC: não usar imagens em cinza
        alvo = cinza & (df["decisao"] == "aceita")
        df.loc[alvo, ["decisao", "motivo"]] = ["rejeitada", "tons_de_cinza"]
    else:
        avisar(cinza, "tons_de_cinza")

    # 3) caixas: recorte, degeneradas, classes
    caixas_ok = []
    for idx, grp in anot.groupby("idx_bruto"):
        lin = df.loc[idx]
        if pd.isna(lin["largura"]):
            continue
        boas, avs = qualidade.checar_caixas(grp.to_dict("records"), int(lin["largura"]),
                                           int(lin["altura"]), q)
        for a in avs:
            df.at[idx, "avisos"].append(a)
        caixas_ok.extend(boas)
    anot_ok = pd.DataFrame(caixas_ok, columns=anot.columns)
    # Classes como METADADO (padrão da Fase 1): as classes de origem são guardadas
    # como vieram e não influenciam nenhuma decisão. Modo "taxonomia" (opcional,
    # p/ Fase 2) usa a classe canônica, descarta 'ignorar' e põe '?' em quarentena.
    usar_tax = modo_taxonomia(cfg)
    col_classe = "classe" if usar_tax else "classe_origem"
    if usar_tax:
        anot_ok = anot_ok[anot_ok["classe"] != IGNORAR]
        tem_nao_mapeada = anot_ok.groupby("idx_bruto")["classe"].apply(
            lambda s: (s == NAO_MAPEADA).any())
        marcar(df["idx_bruto"].map(tem_nao_mapeada).fillna(False).astype(bool),
               "quarentena", "classe_nao_mapeada")
    df["n_caixas"] = df["idx_bruto"].map(anot_ok.groupby("idx_bruto").size()).fillna(0).astype(int)
    df["classes"] = df["idx_bruto"].map(
        anot_ok.groupby("idx_bruto")[col_classe].apply(lambda s: sorted(set(map(str, s))))).apply(
        lambda v: v if isinstance(v, list) else [])
    df["negativa"] = df["n_caixas"] == 0
    origem_tinha_caixa = df["idx_bruto"].isin(anot["idx_bruto"])
    avisar(df["negativa"] & origem_tinha_caixa, "todas_caixas_descartadas")

    # 4) duplicatas
    validas = df["decisao"] != "rejeitada"
    ids = np.flatnonzero(validas.values)
    # 4a) duplicatas LITERAIS: mesmo arquivo (sha256 dos bytes) ou mesma imagem
    #     (sha256 dos pixels decodificados). São as únicas removidas no ETL padrão.
    pares_exatos = []
    for chave in ("sha256", "sha256_pixels"):
        for _, g in df[validas].dropna(subset=[chave]).groupby(chave):
            v = g["idx_bruto"].to_numpy()
            pares_exatos += [(v[0], o, 0) for o in v[1:]]
    pares_exatos = np.array(pares_exatos).reshape(-1, 3)
    # 4b) quase-duplicatas (pHash D4, DINOv2): só METADADO no ETL padrão

    hashes = np.stack([qualidade.desempacotar_phash(b) for b in df.loc[ids, "phash_d4"]])
    pp = duplicatas.pares_phash(hashes, d["phash_hamming_agrupar"])
    pp[:, :2] = ids[pp[:, :2].astype(int)] if len(pp) else pp[:, :2]
    pp_rem = pp[pp[:, 2] <= d["phash_hamming_remover"]]

    ps_rem = ps_grp = np.zeros((0, 3))
    if emb is not None:
        e = emb[ids]
        ps = duplicatas.pares_semanticos(e, min(d["cos_agrupar"], d["cos_calibracao_min"]))
        if len(ps):
            ps[:, :2] = ids[ps[:, :2].astype(int)]
        ps_rem = ps[ps[:, 2] >= d["cos_remover"]]
        ps_grp = ps[ps[:, 2] >= d["cos_agrupar"]]
        # Calibração: pHash sozinho junta cenas de câmera fixa com contêineres
        # diferentes; só remove se o DINOv2 também confirmar.
        sim = {(int(i), int(j)): c for i, j, c in ps}
        conf = [k for k, (i, j, _) in enumerate(pp_rem)
                if sim.get((min(int(i), int(j)), max(int(i), int(j))), 0) >= d["cos_confirmar_phash"]]
        pp_rem = pp_rem[conf]
        _salvar_pares(cam, df, ps, "pares_semanticos.csv")
        df["atipicidade"] = np.nan
        df.loc[ids, "atipicidade"] = duplicatas.escore_atipicidade(e, k=d["atipicidade_k"])
    _salvar_pares(cam, df, pp, "pares_phash.csv")

    modo_dup = etl.get("remover_duplicatas", "literais")
    if modo_dup == "literais":
        df["grupo_remocao"] = duplicatas.agrupar(len(df), pares_exatos)
    else:  # "proximas": também remove cópias quase idênticas (cos >= cos_remover)
        df["grupo_remocao"] = duplicatas.agrupar(len(df), pares_exatos, pp_rem, ps_rem)
    # sempre registrados, para a etapa seguinte do porteiro decidir:
    df["grupo_quase_identica"] = duplicatas.agrupar(len(df), pares_exatos, pp_rem, ps_rem)
    df["grupo_vazamento"] = duplicatas.agrupar(len(df), pares_exatos, pp, ps_grp)
    df["tamanho_grupo_remocao"] = df.groupby("grupo_remocao")["idx_bruto"].transform("size")
    rep = _escolher_representante(df)
    df["representante"] = rep
    eh_copia = (df["idx_bruto"] != rep)
    exatas = set(pares_exatos[:, :2].astype(int).ravel()) if len(pares_exatos) else set()
    tipo = np.where(df["idx_bruto"].isin(exatas), "duplicata_literal", "duplicata_proxima")
    for i in np.flatnonzero(eh_copia.values & (df["decisao"] == "aceita").values):
        df.at[i, "decisao"], df.at[i, "motivo"] = "removida", tipo[i]
    # conflito: cópias com classes diferentes (rótulos divergentes entre fontes)
    if usar_tax:
        conj = df.groupby("grupo_remocao")["classes"].apply(lambda s: len({tuple(c) for c in s}) > 1)
        avisar(df["grupo_remocao"].map(conj).fillna(False) & ~eh_copia,
               "rotulos_divergentes_nas_copias")
    # metadado útil: de quais fontes/arquivos veio cada foto (todas as cópias)
    origens = df.groupby("grupo_remocao").apply(
        lambda g: sorted(set(g["fonte_id"])), include_groups=False)
    df["fontes_da_foto"] = df["grupo_remocao"].map(origens)

    # 5) domínio: atípicas (podem não ser contêiner) vão para revisão
    if "atipicidade" in df and df["atipicidade"].notna().any():
        corte = np.nanquantile(df["atipicidade"], 1 - d["atipicidade_quantil"])
        marcar(df["atipicidade"] >= max(corte, d["atipicidade_min"]), "quarentena", "fora_do_dominio?")

    # 6) revisão manual sobrescreve tudo (configs/revisao_manual.csv)
    if revisao_manual and Path(revisao_manual).exists():
        rv = pd.read_csv(revisao_manual)
        for _, r in rv.iterrows():
            m = df["arquivo"].str.endswith(str(r["arquivo"]))
            if r["decisao_manual"] in ("aceita", "rejeitada", "removida"):
                df.loc[m, "decisao"] = r["decisao_manual"]
                df.loc[m, "motivo"] = "revisao_manual:" + str(r.get("nota", ""))

    df["image_id"] = df["sha256"].fillna("").str[:16] + "_" + df["idx_bruto"].astype(str)
    df = df.drop(columns=["phash_d4"])
    df["avisos"] = df["avisos"].apply(lambda v: sorted(set(v)))
    df.to_parquet(cam.intermediarios / "decisoes.parquet", index=False)
    anot_ok.to_parquet(cam.intermediarios / "anotacoes_validas.parquet", index=False)
    df[df["decisao"] == "quarentena"][["arquivo", "fonte_id", "motivo", "classes", "nitidez_lap",
                                       "brilho"]].assign(decisao_manual="", nota="").to_csv(
        cam.revisao / "quarentena.csv", index=False)
    return df


def _salvar_pares(cam: Caminhos, df: pd.DataFrame, pares: np.ndarray, nome: str) -> None:
    if not len(pares):
        return
    i, j = pares[:, 0].astype(int), pares[:, 1].astype(int)
    pd.DataFrame({
        "arquivo_a": df["arquivo"].values[i], "fonte_a": df["fonte_id"].values[i],
        "arquivo_b": df["arquivo"].values[j], "fonte_b": df["fonte_id"].values[j],
        "valor": pares[:, 2],
    }).to_csv(cam.revisao / nome, index=False)


# --------------------------------------------------------------- consolidar
def dividir(df: pd.DataFrame, cfg: dict, tax: Taxonomia) -> pd.Series:
    """Split estratificado por classe e agrupado por 'grupo_vazamento'
    (StratifiedGroupKFold): nenhuma foto quase igual cruza train/val/test."""
    from sklearn.model_selection import StratifiedGroupKFold

    s = cfg["divisao"]
    split = pd.Series("", index=df.index)
    ok = df["decisao"] == "aceita"
    teste_fixo = ok & df["fonte_id"].isin(s.get("fontes_so_teste") or [])
    split[teste_fixo] = "test"
    resto = df[ok & ~teste_fixo]
    if modo_taxonomia(cfg):  # estratifica pela classe mais rara da imagem
        freq = pd.Series([c for cs in resto["classes"] for c in cs]).value_counts()
        rotulo = resto["classes"].apply(
            lambda cs: min(cs, key=lambda c: freq.get(c, 0)) if cs else "negativa")
    else:  # sem taxonomia: estratifica pela fonte
        rotulo = resto["fonte_id"]
    n = s["n_dobras"]
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=s["semente"])
    dobra = pd.Series(-1, index=resto.index)
    for k, (_, te) in enumerate(sgkf.split(resto, rotulo, groups=resto["grupo_vazamento"])):
        dobra.iloc[te] = k
    n_teste, n_val = s["dobras_teste"], s["dobras_val"]
    split[resto.index] = np.where(dobra < n_teste, "test",
                                  np.where(dobra < n_teste + n_val, "val", "train"))
    return split


def limitar_negativas(df: pd.DataFrame, frac_max: float, semente: int) -> pd.DataFrame:
    """Imagens sem avaria (fundo) ajudam a reduzir falso positivo, mas em excesso
    diluem o treino; a Ultralytics sugere ~0–10% de imagens de fundo."""
    df = df.copy()
    for sp, g in df[df["decisao"] == "aceita"].groupby("split"):
        neg = g[g["negativa"]]
        limite = int(frac_max * (len(g) - len(neg)) / max(1e-9, 1 - frac_max))
        if len(neg) > limite:
            sobra = neg.sample(len(neg) - limite, random_state=semente).index
            df.loc[sobra, ["decisao", "motivo"]] = ["removida", "excesso_de_negativas"]
    return df


def consolidar(cam: Caminhos, tax: Taxonomia, cfg: dict, copiar: bool = True) -> pd.DataFrame:
    """Gera final/: imagens únicas + manifesto (metadados) + anotações de origem.

    Padrão da Fase 1: uma pasta só (final/images/<image_id>.ext), sem split e sem
    rótulos YOLO. O 'grupo_vazamento' fica no manifesto para que QUALQUER divisão
    futura mantenha fotos quase iguais juntas. Com divisao.ativar e classes.modo
    'taxonomia', exporta também train/val/test no formato YOLO (Fase 2).
    """
    import shutil

    from . import relatorio

    df = pd.read_parquet(cam.intermediarios / "decisoes.parquet")
    df["classes"] = df["classes"].apply(list)
    anot = pd.read_parquet(cam.intermediarios / "anotacoes_validas.parquet")
    dv = cfg["divisao"]
    if dv.get("ativar", False):
        df["split"] = dividir(df, cfg, tax)
        df = limitar_negativas(df, dv["frac_negativas_max"], dv["semente"])
        df.loc[df["decisao"] != "aceita", "split"] = ""
    else:
        df["split"] = ""
    exportar_yolo = dv.get("ativar", False) and modo_taxonomia(cfg)

    final = cam.final
    aceitas = df[df["decisao"] == "aceita"]
    por_img = dict(tuple(anot.groupby("idx_bruto")))
    destinos = {}
    for _, r in aceitas.iterrows():
        ext = Path(r["arquivo"]).suffix.lower()
        pasta = final / "images" / r["split"]
        pasta.mkdir(parents=True, exist_ok=True)
        alvo = pasta / f"{r['image_id']}{ext}"
        if not alvo.exists():
            if copiar:
                shutil.copy2(r["arquivo"], alvo)
            else:
                alvo.symlink_to(r["arquivo"])
        destinos[r["idx_bruto"]] = str(alvo.relative_to(final))
        if not exportar_yolo:
            continue
        W, H = float(r["largura"]), float(r["altura"])
        linhas = []
        for _, a in por_img.get(r["idx_bruto"], pd.DataFrame()).iterrows():
            if a["classe"] not in tax.classes:  # '?' aceito manualmente: caixa fica de fora
                continue
            xc, yc = (a["x"] + a["w"] / 2) / W, (a["y"] + a["h"] / 2) / H
            linhas.append(f"{tax.indice(a['classe'])} {xc:.6f} {yc:.6f} {a['w'] / W:.6f} {a['h'] / H:.6f}")
        (final / "labels" / r["split"]).mkdir(parents=True, exist_ok=True)
        (final / "labels" / r["split"] / f"{r['image_id']}.txt").write_text("\n".join(linhas))
    df["arquivo_final"] = df["idx_bruto"].map(destinos)

    if exportar_yolo:
        (final / "data.yaml").write_text(
            "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
            f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(tax.classes)))
    df.to_parquet(final / "manifesto_imagens.parquet", index=False)
    anot.assign(image_id=anot["idx_bruto"].map(df.set_index("idx_bruto")["image_id"])).to_parquet(
        final / "manifesto_anotacoes.parquet", index=False)
    _copiar_metadados_fontes(cam, final)
    relatorio.escrever(df, anot, tax, cfg, final)
    return df


def _copiar_metadados_fontes(cam: Caminhos, final: Path) -> None:
    """Junta os _origem.json (projeto, classes, versão, pré-processamento) de cada fonte."""
    meta = {}
    for f in sorted(cam.brutos.glob("*/_origem.json")):
        meta[f.parent.name] = json.loads(f.read_text())
    (final / "metadados_fontes.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
