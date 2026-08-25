"""Detecção de objetos com YOLO: filtros, zonas de interesse, rastreio e relatório.

O pacote é organizado em camadas para que quase tudo seja testável sem carregar
o modelo:

    detector    -> fala com o ultralytics e produz `Deteccao`
    filtros     -> corta por classe, confiança, área e proporção
    zonas       -> ponto-em-polígono, contagem por região
    rastreio    -> IoU e rastreador guloso entre quadros
    relatorio   -> estatísticas, tabela de terminal, JSON e CSV
    anotacao    -> desenho das caixas e zonas com OpenCV
    classes_ptbr-> mapa das 80 classes COCO para português
"""

from .classes_ptbr import (
    COCO_EN,
    COCO_PT,
    ClasseDesconhecida,
    catalogo,
    indice_por_nome,
    nome_en,
    nome_pt,
    resolver_classes,
)
from .detector import (
    Deteccao,
    Detector,
    ResultadoImagem,
    converter_boxes,
    deteccoes_de_results,
    listar_imagens,
)
from .filtros import (
    Filtro,
    filtrar_por_area,
    filtrar_por_area_relativa,
    filtrar_por_classes,
    filtrar_por_confianca,
    filtrar_por_proporcao,
    mais_confiantes_n,
    maiores_n,
)
from .rastreio import (
    RastreadorIoU,
    Trilha,
    associar_gulosamente,
    iou,
    iou_deteccoes,
)
from .relatorio import (
    Estatisticas,
    calcular_estatisticas,
    para_json,
    resumo_texto,
    salvar_csv,
    salvar_json,
    tabela_classes,
    tabela_trilhas,
    tabela_zonas,
)
from .zonas import (
    ContagemZona,
    Zona,
    area_poligono,
    contar_por_zona,
    fora_de_todas,
    parse_zona,
    ponto_em_poligono,
    retangulo,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # classes
    "COCO_EN", "COCO_PT", "ClasseDesconhecida", "catalogo", "indice_por_nome",
    "nome_en", "nome_pt", "resolver_classes",
    # detector
    "Deteccao", "Detector", "ResultadoImagem", "converter_boxes",
    "deteccoes_de_results", "listar_imagens",
    # filtros
    "Filtro", "filtrar_por_area", "filtrar_por_area_relativa",
    "filtrar_por_classes", "filtrar_por_confianca", "filtrar_por_proporcao",
    "mais_confiantes_n", "maiores_n",
    # zonas
    "ContagemZona", "Zona", "area_poligono", "contar_por_zona", "fora_de_todas",
    "parse_zona", "ponto_em_poligono", "retangulo",
    # rastreio
    "RastreadorIoU", "Trilha", "associar_gulosamente", "iou", "iou_deteccoes",
    # relatorio
    "Estatisticas", "calcular_estatisticas", "para_json", "resumo_texto",
    "salvar_csv", "salvar_json", "tabela_classes", "tabela_trilhas", "tabela_zonas",
]
