"""Testes rápidos (CPU, sem internet): python -m pytest -q"""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageOps

from porteiro import duplicatas, leitores, qualidade
from porteiro.coleta import avisos_versao
from porteiro.config import config_taxonomia
from porteiro.pipeline import _nome_original
from porteiro.taxonomia import NAO_MAPEADA, Taxonomia


def _foto(caminho, semente=0, tam=(320, 240)):
    rng = np.random.default_rng(semente)
    base = rng.integers(0, 255, (tam[1] // 8, tam[0] // 8, 3), dtype=np.uint8)
    Image.fromarray(base).resize(tam, Image.BILINEAR).save(caminho)
    return caminho


def test_taxonomia_mapeia_variacoes():
    t = Taxonomia(config_taxonomia())
    assert t.mapear("x", "DAMAGE - MINOR DENT") == "dent"
    assert t.mapear("x", "Minor-Dent") == "dent"
    assert t.mapear("x", "cracked") == "crack"
    assert t.mapear("x", "Not Damage") == "ignorar"
    assert t.mapear("x", "0") == NAO_MAPEADA
    assert t.mapear("rf_segzf5mp_container_damage_2", "Dent - Rust") == "dent"


def test_taxonomia_rejeita_classe_inexistente():
    with pytest.raises(ValueError):
        Taxonomia({"classes": {"dent": ""}, "sinonimos": {"furo": ["hole"]}})


def test_nome_original_roboflow():
    assert _nome_original("/a/IMG_12_jpg.rf.abc123.jpg") == "IMG_12"
    assert _nome_original("/a/foto.png") == "foto"


def test_phash_d4_reconhece_espelho_e_rotacao(tmp_path):
    a = _foto(tmp_path / "a.png", 1)
    with Image.open(a) as im:
        ImageOps.mirror(im).rotate(90, expand=True).save(tmp_path / "b.png")
    _foto(tmp_path / "c.png", 2)
    meds = [qualidade.medir_imagem(str(tmp_path / n)) for n in ("a.png", "b.png", "c.png")]
    h = np.stack([qualidade.desempacotar_phash(m["phash_d4"]) for m in meds])
    pares = duplicatas.pares_phash(h, hamming_max=4, dispositivo="cpu")
    assert {(int(i), int(j)) for i, j, _ in pares} == {(0, 1)}


def test_medir_detecta_corrompida(tmp_path):
    ruim = tmp_path / "ruim.jpg"
    ruim.write_bytes(b"isto nao e imagem")
    assert "erro_leitura" in qualidade.medir_imagem(str(ruim))


def test_checar_caixas():
    cfg = {"caixa_lado_min_px": 2, "caixa_frac_area_max": 0.95}
    anots = [{"x": -5, "y": 0, "w": 20, "h": 10},   # sai da imagem -> recorta
             {"x": 10, "y": 10, "w": 1, "h": 1},    # degenerada -> remove
             {"x": 0, "y": 0, "w": 100, "h": 100}]  # imagem inteira -> aviso
    ok, avisos = qualidade.checar_caixas(anots, 100, 100, cfg)
    assert len(ok) == 2 and ok[0]["x"] == 0 and ok[0]["w"] == 15
    assert set(avisos) == {"caixa_recortada", "caixa_degenerada", "caixa_quase_imagem_inteira"}


def test_uniao_busca_e_semanticos():
    e = np.array([[1, 0], [0.999, 0.045], [0, 1]], dtype=np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    pares = duplicatas.pares_semanticos(e, 0.99, dispositivo="cpu")
    g = duplicatas.agrupar(3, pares)
    assert g[0] == g[1] != g[2]


def test_leitor_coco_ignora_supercategoria_do_roboflow(tmp_path):
    (tmp_path / "train").mkdir()
    _foto(tmp_path / "train" / "x.jpg")
    coco = {"images": [{"id": 0, "file_name": "x.jpg", "width": 320, "height": 240}],
            "categories": [{"id": 0, "name": "projeto", "supercategory": "none"},
                           {"id": 1, "name": "crack", "supercategory": "projeto"}],
            "annotations": [{"id": 0, "image_id": 0, "category_id": 1, "bbox": [1, 2, 30, 40]}]}
    (tmp_path / "train" / "_annotations.coco.json").write_text(json.dumps(coco))
    regs = list(leitores.ler(tmp_path))
    assert len(regs) == 1 and regs[0]["split_origem"] == "train"
    assert [a["classe_origem"] for a in regs[0]["anotacoes"]] == ["crack"]


def test_leitor_yolo(tmp_path):
    (tmp_path / "valid" / "images").mkdir(parents=True)
    (tmp_path / "valid" / "labels").mkdir(parents=True)
    _foto(tmp_path / "valid" / "images" / "y.jpg", tam=(200, 100))
    (tmp_path / "valid" / "labels" / "y.txt").write_text("1 0.5 0.5 0.2 0.4\n")
    (tmp_path / "data.yaml").write_text("names: [dent, hole]\n")
    r = list(leitores.ler(tmp_path))[0]
    a = r["anotacoes"][0]
    assert r["split_origem"] == "valid" and a["classe_origem"] == "hole"
    assert a["x"] == pytest.approx(80) and a["w"] == pytest.approx(40) and a["h"] == pytest.approx(40)


def test_avisos_versao_remap_que_apaga():
    v = {"augmentation": {}, "preprocessing": {"remap": {"labels": {
        "Minor-Dent": {"override": None}, "Hole": {"override": "Damage"},
        "Rust": {"override": "Damage"}}}}}
    codigos = {a.split(":")[0] for a in avisos_versao(v)}
    assert codigos == {"REMAP-APAGA", "REMAP-FUNDE"}


def test_dividir_sem_vazamento():
    from porteiro.pipeline import dividir

    n = 400
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "decisao": "aceita", "fonte_id": "f",
        "classes": [[c] for c in rng.choice(["dent", "rust", "crack"], n, p=[.5, .4, .1])],
        "grupo_vazamento": rng.integers(0, 120, n),
    })
    cfg = {"divisao": {"n_dobras": 10, "dobras_teste": 1, "dobras_val": 1, "semente": 0}}
    split = dividir(df, cfg, None)
    assert set(split) == {"train", "val", "test"}
    assert (df.assign(s=split).groupby("grupo_vazamento")["s"].nunique() == 1).all()


def test_sha256_pixels_pega_mesma_imagem_salva_em_formato_diferente(tmp_path):
    """Duplicata literal: mesmos pixels, bytes diferentes (PNG x BMP)."""
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (64, 80, 3), dtype=np.uint8))
    im.save(tmp_path / "a.png")
    im.save(tmp_path / "b.bmp")
    a = qualidade.medir_imagem(str(tmp_path / "a.png"))
    b = qualidade.medir_imagem(str(tmp_path / "b.bmp"))
    assert a["sha256"] != b["sha256"]
    assert a["sha256_pixels"] == b["sha256_pixels"]
    # um único pixel diferente já não é duplicata literal
    arr = np.asarray(im).copy()
    arr[0, 0, 0] ^= 1
    Image.fromarray(arr).save(tmp_path / "c.png")
    c = qualidade.medir_imagem(str(tmp_path / "c.png"))
    assert c["sha256_pixels"] != a["sha256_pixels"]


def test_tons_de_cinza_nao_confunde_conteiner_branco(tmp_path):
    """Foto quase branca com um carimbo vermelho NÃO é cinza; conversão para L é."""
    arr = np.full((200, 200, 3), 200, dtype=np.uint8)
    arr[180:195, 120:195] = (220, 40, 40)  # carimbo de data vermelho (~4% da área)
    Image.fromarray(arr).save(tmp_path / "branco.jpg", quality=90)
    Image.fromarray(arr).convert("L").convert("RGB").save(tmp_path / "cinza.jpg", quality=90)
    branco = qualidade.medir_imagem(str(tmp_path / "branco.jpg"))
    cinza = qualidade.medir_imagem(str(tmp_path / "cinza.jpg"))
    assert branco["cromaticidade"] < 10       # a média sozinha seria enganada
    assert branco["croma_p99"] > 4
    assert cinza["croma_p99"] <= 4
