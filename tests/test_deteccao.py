"""Testes do pacote `deteccao`.

A maior parte roda sem modelo e sem rede: as camadas de filtro, zona, rastreio
e relatório trabalham só com `Deteccao`, que é um dataclass puro.

Os testes que precisam do modelo de verdade são marcados e **pulam** quando os
pesos não estão no disco — assim o repositório continua testável em uma máquina
que ainda não baixou o `.pt`.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from deteccao import (
    ClasseDesconhecida,
    Deteccao,
    Detector,
    Filtro,
    RastreadorIoU,
    ResultadoImagem,
    Zona,
    associar_gulosamente,
    area_poligono,
    calcular_estatisticas,
    catalogo,
    contar_por_zona,
    converter_boxes,
    filtrar_por_area,
    filtrar_por_classes,
    filtrar_por_confianca,
    filtrar_por_proporcao,
    fora_de_todas,
    indice_por_nome,
    iou,
    listar_imagens,
    mais_confiantes_n,
    maiores_n,
    nome_pt,
    para_json,
    ponto_em_poligono,
    resolver_classes,
    resumo_texto,
    retangulo,
    salvar_csv,
    salvar_json,
)
from deteccao.cli import main as cli_main
from deteccao.zonas import parse_zona, ponto_no_segmento

RAIZ = Path(__file__).resolve().parent.parent
PESOS = RAIZ / "pesos" / "yolo11n.pt"
IMAGEM_EXEMPLO = RAIZ / "exemplos" / "bus.jpg"

precisa_pesos = pytest.mark.skipif(
    not PESOS.exists(),
    reason=f"pesos ausentes em {PESOS} — baixe com: "
    f"python -c \"from ultralytics import YOLO; YOLO('yolo11n.pt')\"",
)
precisa_imagem = pytest.mark.skipif(
    not IMAGEM_EXEMPLO.exists(),
    reason=f"imagem de exemplo ausente em {IMAGEM_EXEMPLO}",
)


# -- utilidades -----------------------------------------------------------


def det(x1, y1, x2, y2, classe_id=0, conf=0.9, rastro_id=None) -> Deteccao:
    """Constrói uma `Deteccao` sem precisar do modelo."""
    from deteccao.classes_ptbr import COCO_EN, COCO_PT

    return Deteccao(
        classe_id=classe_id,
        classe_en=COCO_EN[classe_id],
        classe_pt=COCO_PT[classe_id],
        confianca=conf,
        x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
        rastro_id=rastro_id,
    )


def imagem_sintetica(largura=320, altura=240, semente=7) -> np.ndarray:
    """Cena BGR sintética: fundo em gradiente com dois retângulos sólidos."""
    rng = np.random.default_rng(semente)
    img = np.zeros((altura, largura, 3), dtype=np.uint8)
    img[:, :, 0] = np.linspace(20, 200, largura, dtype=np.uint8)[None, :]
    img[:, :, 1] = np.linspace(30, 160, altura, dtype=np.uint8)[:, None]
    img[:, :, 2] = rng.integers(0, 60, size=(altura, largura), dtype=np.uint8)
    img[60:180, 40:120] = (200, 40, 40)
    img[100:200, 200:290] = (30, 220, 90)
    return img


# =========================================================================
# 1. IoU — valores calculados à mão
# =========================================================================


def test_iou_caixas_identicas_da_um():
    """Duas caixas iguais têm interseção == união, logo IoU = 1."""
    a = (0.0, 0.0, 10.0, 10.0)
    assert iou(a, a) == pytest.approx(1.0)


def test_iou_caixas_disjuntas_da_zero():
    a = (0.0, 0.0, 10.0, 10.0)
    b = (50.0, 50.0, 60.0, 60.0)
    assert iou(a, b) == 0.0
    assert iou(b, a) == 0.0


def test_iou_sobreposicao_conhecida_um_setimo():
    """(0,0,10,10) x (5,5,15,15): interseção 5x5=25, união 100+100-25=175 -> 1/7."""
    valor = iou((0, 0, 10, 10), (5, 5, 15, 15))
    assert valor == pytest.approx(25 / 175)
    assert valor == pytest.approx(1 / 7)
    assert valor == pytest.approx(0.142857, abs=1e-6)


def test_iou_meia_sobreposicao_da_um_terco():
    """(0,0,10,10) x (5,0,15,10): interseção 5x10=50, união 150 -> 1/3."""
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_iou_contida_e_simetrico_e_bate_com_a_razao_de_areas():
    """Caixa 5x5 dentro de 10x10: interseção 25, união 100 -> 0.25."""
    grande = (0.0, 0.0, 10.0, 10.0)
    pequena = (2.0, 2.0, 7.0, 7.0)
    assert iou(grande, pequena) == pytest.approx(0.25)
    assert iou(pequena, grande) == pytest.approx(iou(grande, pequena))


def test_iou_caixas_que_so_encostam_da_zero():
    """Bordas coladas têm interseção de área zero, não IoU positivo."""
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0
    assert iou((0, 0, 10, 10), (0, 10, 10, 20)) == 0.0


def test_iou_caixa_degenerada_nao_estoura():
    """Caixa de área zero: união zero não pode virar divisão por zero."""
    assert iou((5, 5, 5, 5), (5, 5, 5, 5)) == 0.0
    assert iou((0, 0, 0, 0), (0, 0, 10, 10)) == 0.0


# =========================================================================
# 2. Ponto em polígono — incluindo a borda
# =========================================================================


def test_ponto_dentro_e_fora_de_retangulo():
    quadrado = retangulo(0, 0, 10, 10)
    assert ponto_em_poligono((5, 5), quadrado) is True
    assert ponto_em_poligono((15, 5), quadrado) is False
    assert ponto_em_poligono((-1, 5), quadrado) is False
    assert ponto_em_poligono((5, 11), quadrado) is False


def test_ponto_na_borda_conta_como_dentro_por_padrao():
    quadrado = retangulo(0, 0, 10, 10)
    for ponto in [(0, 5), (10, 5), (5, 0), (5, 10)]:
        assert ponto_em_poligono(ponto, quadrado) is True, ponto


def test_ponto_no_vertice_conta_como_dentro():
    quadrado = retangulo(0, 0, 10, 10)
    for vertice in [(0, 0), (10, 0), (10, 10), (0, 10)]:
        assert ponto_em_poligono(vertice, quadrado) is True, vertice


def test_borda_pode_ser_excluida():
    quadrado = retangulo(0, 0, 10, 10)
    assert ponto_em_poligono((0, 5), quadrado, borda_conta=False) is False
    assert ponto_em_poligono((5, 5), quadrado, borda_conta=False) is True


def test_ponto_em_poligono_concavo_em_forma_de_l():
    """Um "L": o canto reentrante precisa ficar de fora."""
    ele = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]
    assert ponto_em_poligono((2, 2), ele) is True     # braço comum
    assert ponto_em_poligono((8, 2), ele) is True     # braço horizontal
    assert ponto_em_poligono((2, 8), ele) is True     # braço vertical
    assert ponto_em_poligono((8, 8), ele) is False    # buraco do L
    assert ponto_em_poligono((4, 4), ele) is True     # vértice reentrante


def test_ponto_alinhado_com_vertice_nao_conta_duas_vezes():
    """Um triângulo com o raio passando exatamente na altura de um vértice."""
    triangulo = [(0, 0), (10, 5), (0, 10)]
    assert ponto_em_poligono((1, 5), triangulo) is True
    assert ponto_em_poligono((-1, 5), triangulo) is False
    assert ponto_em_poligono((11, 5), triangulo) is False


def test_poligono_com_menos_de_tres_vertices_e_erro():
    with pytest.raises(ValueError):
        ponto_em_poligono((0, 0), [(0, 0), (1, 1)])


def test_ponto_no_segmento_e_area_do_poligono():
    assert ponto_no_segmento((5, 0), (0, 0), (10, 0)) is True
    assert ponto_no_segmento((5, 1), (0, 0), (10, 0)) is False
    assert ponto_no_segmento((15, 0), (0, 0), (10, 0)) is False
    assert area_poligono(retangulo(0, 0, 10, 20)) == pytest.approx(200.0)


# =========================================================================
# 3. Zonas de interesse
# =========================================================================


def test_zona_conta_pelo_centro_da_caixa():
    """Caixa que invade a zona mas tem centro fora não conta — critério do módulo."""
    zona = Zona.de_retangulo("vaga", 100, 100, 200, 200)
    dentro = det(140, 140, 160, 160)          # centro (150,150)
    encostando = det(180, 180, 260, 260)      # centro (220,220), fora
    assert zona.contem(dentro) is True
    assert zona.contem(encostando) is False
    assert [d.centro for d in zona.filtrar([dentro, encostando])] == [(150.0, 150.0)]


def test_contagem_por_zona_e_fora_de_todas():
    zonas = [
        Zona.de_retangulo("esquerda", 0, 0, 100, 100),
        Zona.de_retangulo("direita", 200, 0, 300, 100),
    ]
    dets = [
        det(10, 10, 30, 30, classe_id=0),      # esquerda, pessoa
        det(40, 40, 60, 60, classe_id=2),      # esquerda, carro
        det(210, 10, 230, 30, classe_id=2),    # direita, carro
        det(500, 500, 520, 520, classe_id=2),  # fora
    ]
    contagens = contar_por_zona(dets, zonas)
    assert [c.total for c in contagens] == [2, 1]
    assert contagens[0].por_classe == {"carro": 1, "pessoa": 1}
    assert len(fora_de_todas(dets, zonas)) == 1


def test_parse_zona_retangulo_e_poligono():
    r = parse_zona("vaga:100,200,400,500")
    assert r.nome == "vaga"
    assert r.poligono == [(100.0, 200.0), (400.0, 200.0), (400.0, 500.0), (100.0, 500.0)]

    p = parse_zona("faixa:0,0;10,0;10,10")
    assert p.nome == "faixa" and len(p.poligono) == 3

    with pytest.raises(ValueError):
        parse_zona("sem_dois_pontos")
    with pytest.raises(ValueError):
        parse_zona("errado:1,2,3")


# =========================================================================
# 4. Filtros
# =========================================================================


def test_filtro_por_confianca_e_inclusivo_no_limite():
    dets = [det(0, 0, 10, 10, conf=0.9), det(0, 0, 10, 10, conf=0.5), det(0, 0, 10, 10, conf=0.1)]
    assert len(filtrar_por_confianca(dets, 0.5)) == 2
    assert len(filtrar_por_confianca(dets, 0.0)) == 3
    assert len(filtrar_por_confianca(dets, 0.95)) == 0


def test_filtro_por_classes():
    dets = [det(0, 0, 5, 5, classe_id=0), det(0, 0, 5, 5, classe_id=2), det(0, 0, 5, 5, classe_id=5)]
    assert [d.classe_id for d in filtrar_por_classes(dets, [0, 5])] == [0, 5]
    assert len(filtrar_por_classes(dets, None)) == 3
    assert len(filtrar_por_classes(dets, [])) == 3


def test_filtro_por_area_descarta_caixa_minuscula():
    minuscula = det(0, 0, 3, 3)      # área 9
    media = det(0, 0, 50, 50)        # área 2500
    enorme = det(0, 0, 500, 500)     # área 250000
    dets = [minuscula, media, enorme]
    assert [d.area for d in filtrar_por_area(dets, minima=100)] == [2500.0, 250000.0]
    assert [d.area for d in filtrar_por_area(dets, maxima=10000)] == [9.0, 2500.0]
    assert [d.area for d in filtrar_por_area(dets, 100, 10000)] == [2500.0]


def test_filtro_de_area_relativa_e_proporcao():
    from deteccao import filtrar_por_area_relativa

    area_img = 1000 * 1000
    pequena = det(0, 0, 10, 10)       # 0.001% da imagem
    grande = det(0, 0, 500, 500)      # 25% da imagem
    sobrou = filtrar_por_area_relativa([pequena, grande], area_img, minima_pct=0.01)
    assert sobrou == [grande]

    larga = det(0, 0, 100, 10)        # razão 10
    alta = det(0, 0, 10, 100)         # razão 0.1
    assert filtrar_por_proporcao([larga, alta], minima=1.0) == [larga]


def test_filtro_composto_aplica_tudo_e_reporta_estar_ativo():
    dets = [
        det(0, 0, 100, 100, classe_id=0, conf=0.9),    # pessoa grande e confiante
        det(0, 0, 4, 4, classe_id=0, conf=0.95),       # pessoa minúscula
        det(0, 0, 100, 100, classe_id=2, conf=0.9),    # carro
        det(0, 0, 100, 100, classe_id=0, conf=0.2),    # pessoa pouco confiante
    ]
    f = Filtro(classes=[0], conf_minima=0.5, area_minima=100)
    assert f.ativo is True
    sobrou = f.aplicar(dets, area_imagem=1000 * 1000)
    assert len(sobrou) == 1
    assert sobrou[0].classe_id == 0 and sobrou[0].confianca == 0.9
    assert Filtro().ativo is False


def test_filtro_relativo_sem_area_da_imagem_e_erro():
    with pytest.raises(ValueError):
        Filtro(area_minima_pct=0.1).aplicar([det(0, 0, 10, 10)])


def test_maiores_e_mais_confiantes():
    a = det(0, 0, 10, 10, conf=0.3)
    b = det(0, 0, 100, 100, conf=0.5)
    c = det(0, 0, 50, 50, conf=0.9)
    assert maiores_n([a, b, c], 2) == [b, c]
    assert mais_confiantes_n([a, b, c], 2) == [c, b]
    assert maiores_n([a, b, c], 0) == []


# =========================================================================
# 5. Mapeamento de classes pt-BR
# =========================================================================


def test_mapa_de_classes_tem_as_80_do_coco_alinhadas():
    from deteccao.classes_ptbr import COCO_EN, COCO_PT

    assert len(COCO_EN) == len(COCO_PT) == 80
    assert COCO_EN[0] == "person" and COCO_PT[0] == "pessoa"
    assert COCO_EN[5] == "bus" and COCO_PT[5] == "ônibus"
    assert COCO_EN[79] == "toothbrush" and COCO_PT[79] == "escova de dentes"
    assert len(set(COCO_PT)) == 80, "as traduções precisam ser únicas"
    assert len(catalogo()) == 80


def test_indice_por_nome_aceita_pt_en_acento_e_caixa():
    assert indice_por_nome("pessoa") == 0
    assert indice_por_nome("person") == 0
    assert indice_por_nome("PESSOA") == 0
    assert indice_por_nome("ônibus") == 5
    assert indice_por_nome("onibus") == 5
    assert indice_por_nome("bus") == 5
    assert indice_por_nome("  Carro ") == 2
    assert indice_por_nome("moto") == 3        # sinônimo
    assert indice_por_nome("5") == 5           # índice em texto
    assert nome_pt(2) == "carro"


def test_classe_desconhecida_levanta_erro():
    with pytest.raises(ClasseDesconhecida):
        indice_por_nome("jabuticaba")
    with pytest.raises(ClasseDesconhecida):
        indice_por_nome("999")
    with pytest.raises(ClasseDesconhecida):
        nome_pt(80)


def test_resolver_classes_da_lista_ordenada_e_sem_repeticao():
    assert resolver_classes("pessoa,carro") == [0, 2]
    assert resolver_classes("carro,pessoa,car") == [0, 2]
    assert resolver_classes(["ônibus", "caminhão"]) == [5, 7]
    assert resolver_classes(None) is None
    assert resolver_classes("") is None


# =========================================================================
# 6. Rastreamento
# =========================================================================


def test_rastreador_mantem_id_de_objeto_que_anda_devagar():
    r = RastreadorIoU(iou_minimo=0.3)
    q1 = r.atualizar([det(0, 0, 100, 100)])
    q2 = r.atualizar([det(10, 0, 110, 100)])   # IoU = 90/110 ≈ 0.818
    q3 = r.atualizar([det(20, 0, 120, 100)])
    assert q1[0].rastro_id == q2[0].rastro_id == q3[0].rastro_id == 1
    assert r.total_objetos == 1


def test_rastreador_cria_id_novo_quando_o_salto_e_grande():
    r = RastreadorIoU(iou_minimo=0.3)
    r.atualizar([det(0, 0, 100, 100)])
    saida = r.atualizar([det(400, 400, 500, 500)])   # IoU = 0
    assert saida[0].rastro_id == 2
    assert r.total_objetos == 2


def test_rastreador_nao_troca_id_entre_classes_diferentes():
    """Mesma posição, classe diferente: não pode herdar o ID."""
    r = RastreadorIoU(iou_minimo=0.3)
    r.atualizar([det(0, 0, 100, 100, classe_id=0)])
    saida = r.atualizar([det(0, 0, 100, 100, classe_id=2)])
    assert saida[0].rastro_id == 2


def test_trilha_expira_depois_de_max_ausencia():
    r = RastreadorIoU(iou_minimo=0.3, max_ausencia=2)
    r.atualizar([det(0, 0, 100, 100)])
    for _ in range(3):
        r.atualizar([])
    assert r.ativas == []
    assert len(r.encerradas) == 1
    # O objeto volta na mesma posição, mas a trilha já morreu: ID novo.
    saida = r.atualizar([det(0, 0, 100, 100)])
    assert saida[0].rastro_id == 2


def test_associacao_gulosa_escolhe_o_maior_iou_e_nao_repete():
    trilhas_dets = [det(0, 0, 100, 100), det(200, 0, 300, 100)]
    r = RastreadorIoU()
    r.atualizar(trilhas_dets)
    pares, sem_trilha, sem_det = associar_gulosamente(
        r.ativas,
        [det(205, 0, 305, 100), det(5, 0, 105, 100), det(900, 900, 950, 950)],
        iou_minimo=0.3,
    )
    assert sorted(pares) == [(0, 1), (1, 0)]
    assert sem_trilha == []
    assert sem_det == [2]


def test_resumo_do_rastreio_conta_objetos_unicos_e_nao_deteccoes():
    r = RastreadorIoU(iou_minimo=0.3)
    for deslocamento in range(0, 40, 10):
        r.atualizar([
            det(deslocamento, 0, 100 + deslocamento, 100, classe_id=0),
            det(deslocamento, 200, 100 + deslocamento, 300, classe_id=2),
        ])
    resumo = r.resumo()
    assert resumo["quadros_processados"] == 4
    assert resumo["objetos_unicos"] == 2            # e não 8 detecções
    assert resumo["por_classe"] == {"carro": 1, "pessoa": 1}
    trilha_pessoa = [t for t in resumo["trilhas"] if t["classe_pt"] == "pessoa"][0]
    assert trilha_pessoa["quadros_vistos"] == 4
    assert trilha_pessoa["deslocamento_px"] == pytest.approx(30.0)


def test_min_quadros_descarta_trilha_que_piscou():
    r = RastreadorIoU(iou_minimo=0.3, min_quadros=3)
    for _ in range(4):
        r.atualizar([det(0, 0, 100, 100, classe_id=0)])
    r.atualizar([det(500, 500, 560, 560, classe_id=0)])  # aparece só uma vez
    assert r.total_objetos == 1


def test_rastreador_rejeita_iou_minimo_invalido():
    with pytest.raises(ValueError):
        RastreadorIoU(iou_minimo=0.0)
    with pytest.raises(ValueError):
        RastreadorIoU(iou_minimo=1.5)


# =========================================================================
# 7. Detecção: conversão, geometria e relatório
# =========================================================================


def test_converter_boxes_produz_deteccoes_com_nomes_pt():
    dets = converter_boxes(
        xyxy=[[10, 20, 110, 220], [0, 0, 5, 5]],
        confiancas=[0.91, 0.42],
        classes=[0, 2],
        nomes={0: "person", 2: "car"},
    )
    assert len(dets) == 2
    assert dets[0].classe_pt == "pessoa" and dets[0].classe_en == "person"
    assert dets[0].largura == 100 and dets[0].altura == 200
    assert dets[0].area == 20000
    assert dets[0].centro == (60.0, 120.0)
    assert dets[1].classe_pt == "carro"
    assert dets[0].porte == "grande" and dets[1].porte == "pequeno"


def test_porte_segue_os_cortes_do_coco():
    assert det(0, 0, 31, 31).porte == "pequeno"    # 961 < 1024
    assert det(0, 0, 40, 40).porte == "medio"      # 1600
    assert det(0, 0, 95, 95).porte == "medio"      # 9025 < 9216
    assert det(0, 0, 96, 96).porte == "grande"     # 9216


def test_estatisticas_agregam_contagem_confianca_e_porte():
    dets = [
        det(0, 0, 100, 100, classe_id=0, conf=0.9),
        det(0, 0, 100, 100, classe_id=0, conf=0.7),
        det(0, 0, 10, 10, classe_id=2, conf=0.5),
    ]
    est = calcular_estatisticas(dets)
    assert est.total == 3
    assert [c.classe_pt for c in est.por_classe] == ["pessoa", "carro"]
    pessoa = est.por_classe[0]
    assert pessoa.quantidade == 2
    assert pessoa.conf_media == pytest.approx(0.8)
    assert pessoa.conf_minima == pytest.approx(0.7)
    assert pessoa.conf_maxima == pytest.approx(0.9)
    assert pessoa.area_media == pytest.approx(10000.0)
    assert est.distribuicao_porte == {"pequeno": 1, "medio": 0, "grande": 2}
    assert est.conf_media_geral == pytest.approx(0.7)
    texto = resumo_texto(est)
    assert "pessoa" in texto and "3 detecção(ões)" in texto


def test_estatisticas_de_lista_vazia_nao_estouram():
    est = calcular_estatisticas([])
    assert est.total == 0 and est.conf_media_geral == 0.0
    assert "nenhuma detecção" in resumo_texto(est)


def test_json_e_csv_saem_com_acento_e_uma_linha_por_deteccao(tmp_path):
    resultado = ResultadoImagem(
        caminho="rua.jpg", largura=640, altura=480,
        deteccoes=[
            det(0, 0, 100, 100, classe_id=5, conf=0.88),     # ônibus
            det(10, 10, 30, 30, classe_id=0, conf=0.62),     # pessoa
        ],
    )
    est = calcular_estatisticas(resultado.deteccoes, imagens=1)

    caminho_json = salvar_json(tmp_path / "s.json", est, [resultado])
    dados = json.loads(caminho_json.read_text(encoding="utf-8"))
    assert dados["resumo"]["total_deteccoes"] == 2
    assert dados["imagens"][0]["deteccoes"][0]["classe_pt"] == "ônibus"
    assert "ônibus" in para_json(est)

    caminho_csv = salvar_csv(tmp_path / "s.csv", [resultado])
    with caminho_csv.open(encoding="utf-8-sig", newline="") as fh:
        linhas = list(csv.DictReader(fh))
    assert len(linhas) == 2
    assert linhas[0]["classe_pt"] == "ônibus"
    assert float(linhas[0]["area"]) == 10000.0
    assert linhas[0]["porte"] == "grande"


def test_json_inclui_zonas_e_rastreio_quando_existem(tmp_path):
    dets = [det(10, 10, 30, 30, classe_id=2)]
    zonas = [Zona.de_retangulo("vaga", 0, 0, 100, 100)]
    est = calcular_estatisticas(dets, zonas=contar_por_zona(dets, zonas))
    texto = para_json(est, rastreio={"objetos_unicos": 1})
    dados = json.loads(texto)
    assert dados["resumo"]["zonas"][0]["zona"] == "vaga"
    assert dados["resumo"]["zonas"][0]["total"] == 1
    assert dados["rastreio"]["objetos_unicos"] == 1


def test_listar_imagens_encontra_por_extensao(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.PNG").write_bytes(b"x")
    (tmp_path / "c.txt").write_bytes(b"x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "d.jpeg").write_bytes(b"x")

    assert [p.name for p in listar_imagens(tmp_path)] == ["a.jpg", "b.PNG"]
    assert len(listar_imagens(tmp_path, recursivo=True)) == 3
    assert [p.name for p in listar_imagens(tmp_path / "a.jpg")] == ["a.jpg"]
    with pytest.raises(FileNotFoundError):
        listar_imagens(tmp_path / "nao_existe")


def test_detector_nao_carrega_o_modelo_ate_a_primeira_inferencia():
    """Instanciar precisa ser barato: sem disco, sem rede, sem torch."""
    d = Detector("modelo_que_nao_existe.pt")
    assert d.carregado is False
    assert d.modelo == "modelo_que_nao_existe.pt"


def test_anotacao_desenha_sem_alterar_a_imagem_original():
    from deteccao.anotacao import PALETA_BGR, cor_da_classe, desenhar

    original = imagem_sintetica()
    copia = original.copy()
    saida = desenhar(original, [det(40, 60, 120, 180, classe_id=0)],
                     zonas=[Zona.de_retangulo("z", 10, 10, 300, 220)])
    assert saida.shape == original.shape
    assert np.array_equal(original, copia), "a imagem de entrada não pode ser alterada"
    assert not np.array_equal(saida, original), "algo tinha que ser desenhado"
    # A cor é estável e dá a volta na paleta.
    assert cor_da_classe(0) == cor_da_classe(len(PALETA_BGR))
    assert cor_da_classe(79) in PALETA_BGR


# =========================================================================
# 8. CLI
# =========================================================================


def test_cli_classes_lista_e_busca(capsys):
    assert cli_main(["classes"]) == 0
    saida = capsys.readouterr().out
    assert "pessoa" in saida and "80 de 80 classes COCO" in saida

    assert cli_main(["classes", "--buscar", "onibus"]) == 0
    saida = capsys.readouterr().out
    assert "ônibus" in saida and "1 de 80" in saida

    assert cli_main(["classes", "--buscar", "jabuticaba"]) == 1


def test_cli_reporta_classe_invalida_com_codigo_2(capsys, tmp_path):
    imagem = tmp_path / "x.jpg"
    imagem.write_bytes(b"x")
    assert cli_main(["imagem", str(imagem), "--classes", "jabuticaba"]) == 2
    assert "classe desconhecida" in capsys.readouterr().err


def test_cli_reporta_zona_invalida_com_codigo_1(capsys, tmp_path):
    imagem = tmp_path / "x.jpg"
    imagem.write_bytes(b"x")
    assert cli_main(["imagem", str(imagem), "--zona", "faltando_numeros"]) == 1
    assert "erro:" in capsys.readouterr().err


# =========================================================================
# 9. Detecção real — pulam sem os pesos
# =========================================================================


@precisa_pesos
def test_deteccao_real_em_imagem_sintetica_roda_ponta_a_ponta():
    """Inferência de verdade numa cena sintética: o contrato tem que se sustentar.

    Não afirmamos *o que* o modelo acha numa cena artificial — só que a
    conversão para `Deteccao` produz objetos bem formados.
    """
    d = Detector(str(PESOS))
    resultado = d.detectar_imagem(imagem_sintetica(640, 480), conf=0.25)
    assert isinstance(resultado.deteccoes, list)
    assert (resultado.largura, resultado.altura) == (640, 480)
    for caixa in resultado.deteccoes:
        assert 0.25 <= caixa.confianca <= 1.0
        assert 0 <= caixa.classe_id < 80
        assert caixa.classe_pt == nome_pt(caixa.classe_id)
        assert caixa.x1 <= caixa.x2 and caixa.y1 <= caixa.y2
        assert caixa.area >= 0


@precisa_pesos
@precisa_imagem
def test_deteccao_real_na_foto_de_exemplo_acha_onibus_e_pessoas():
    """Na foto `exemplos/bus.jpg` o YOLO11n acha 1 ônibus e 4 pessoas em conf=0.25."""
    d = Detector(str(PESOS))
    resultado = d.detectar_imagem(str(IMAGEM_EXEMPLO), conf=0.25)
    classes = sorted(x.classe_pt for x in resultado.deteccoes)
    assert classes.count("ônibus") == 1
    assert classes.count("pessoa") == 4
    onibus = [x for x in resultado.deteccoes if x.classe_pt == "ônibus"][0]
    assert onibus.confianca > 0.9
    assert onibus.porte == "grande"
    assert (resultado.largura, resultado.altura) == (810, 1080)


@precisa_pesos
@precisa_imagem
def test_zona_real_separa_quem_esta_na_metade_de_baixo_da_foto():
    """Zona sobre a metade inferior de bus.jpg: as pessoas ficam dentro, o ônibus não."""
    d = Detector(str(PESOS))
    resultado = d.detectar_imagem(str(IMAGEM_EXEMPLO), conf=0.25)
    metade_baixo = Zona.de_retangulo("calcada", 0, 540, 810, 1080)
    contagem = contar_por_zona(resultado.deteccoes, [metade_baixo])[0]
    assert contagem.total == 4
    assert contagem.por_classe == {"pessoa": 4}


@precisa_pesos
@precisa_imagem
def test_cli_ponta_a_ponta_grava_json_csv_e_imagem_anotada(tmp_path):
    """A CLI inteira, com pesos locais, gerando os três artefatos de saída."""
    destino_json = tmp_path / "saida.json"
    destino_csv = tmp_path / "saida.csv"
    destino_png = tmp_path / "anotada.jpg"
    codigo = cli_main([
        "imagem", str(IMAGEM_EXEMPLO),
        "--modelo", str(PESOS),
        "--classes", "pessoa",
        "--conf", "0.25",
        "--area-min", "500",
        "--zona", "calcada:0,540,810,1080",
        "--json", str(destino_json),
        "--csv", str(destino_csv),
        "--salvar", str(destino_png),
        "--sem-barra",
    ])
    assert codigo == 0
    dados = json.loads(destino_json.read_text(encoding="utf-8"))
    assert dados["resumo"]["total_deteccoes"] == 4
    assert dados["resumo"]["por_classe"][0]["classe_pt"] == "pessoa"
    assert dados["resumo"]["zonas"][0]["total"] == 4
    with destino_csv.open(encoding="utf-8-sig", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 4
    assert destino_png.exists() and destino_png.stat().st_size > 0


@precisa_pesos
@precisa_imagem
def test_rastreio_real_em_video_sintetico_mantem_os_ids(tmp_path):
    """Vídeo montado deslocando bus.jpg: os mesmos objetos têm que manter o ID.

    Não é uma cena filmada, mas o movimento é real e a inferência também — é o
    que valida a associação por IoU quadro a quadro com detecções verdadeiras.
    """
    import cv2

    quadro_base = cv2.imread(str(IMAGEM_EXEMPLO))
    altura, largura = quadro_base.shape[:2]
    destino = tmp_path / "movimento.mp4"
    escritor = cv2.VideoWriter(
        str(destino), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (largura, altura)
    )
    assert escritor.isOpened()
    for i in range(6):
        deslocado = np.roll(quadro_base, i * 8, axis=1)
        escritor.write(deslocado)
    escritor.release()
    assert destino.stat().st_size > 0

    d = Detector(str(PESOS))
    rastreador = RastreadorIoU(iou_minimo=0.3, max_ausencia=2)
    quadros = 0
    for resultado in d.detectar_video(str(destino), conf=0.5, mostrar_progresso=False):
        resultado.deteccoes = rastreador.atualizar(resultado.deteccoes)
        quadros += 1
    assert quadros == 6
    resumo = rastreador.resumo()
    assert resumo["quadros_processados"] == 6
    # Sem rastreio seriam ~30 detecções; com IoU o número de IDs fica na casa
    # dos objetos realmente presentes na cena.
    assert 1 <= resumo["objetos_unicos"] <= 10
    assert "ônibus" in resumo["por_classe"]


@precisa_pesos
def test_modulo_executavel_responde_ao_version():
    """`python -m deteccao.cli --version` precisa funcionar de fora do pytest."""
    saida = subprocess.run(
        [sys.executable, "-m", "deteccao.cli", "--version"],
        capture_output=True, text=True, cwd=str(RAIZ),
    )
    assert saida.returncode == 0
    assert "deteccao" in saida.stdout
