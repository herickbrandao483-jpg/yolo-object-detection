"""Detecção de objetos com YOLO: filtros, zonas de interesse, rastreio e relatório."""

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
    "COCO_EN", "COCO_PT", "ClasseDesconhecida", "catalogo", "indice_por_nome",
    "nome_en", "nome_pt", "resolver_classes",
    "Deteccao", "Detector", "ResultadoImagem", "converter_boxes",
    "deteccoes_de_results", "listar_imagens",
    "Filtro", "filtrar_por_area", "filtrar_por_area_relativa",
    "filtrar_por_classes", "filtrar_por_confianca", "filtrar_por_proporcao",
    "mais_confiantes_n", "maiores_n",
    "ContagemZona", "Zona", "area_poligono", "contar_por_zona", "fora_de_todas",
    "parse_zona", "ponto_em_poligono", "retangulo",
    "RastreadorIoU", "Trilha", "associar_gulosamente", "iou", "iou_deteccoes",
]
