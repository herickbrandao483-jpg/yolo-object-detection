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

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "COCO_EN", "COCO_PT", "ClasseDesconhecida", "catalogo", "indice_por_nome",
    "nome_en", "nome_pt", "resolver_classes",
    "Deteccao", "Detector", "ResultadoImagem", "converter_boxes",
    "deteccoes_de_results", "listar_imagens",
]
