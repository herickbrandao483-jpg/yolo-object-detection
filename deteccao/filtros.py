"""Filtros aplicados depois da inferência, sobre `list[Deteccao]`.

Todos os filtros são funções puras: recebem e devolvem listas novas, na mesma
ordem relativa. Isso permite encadear sem surpresa e testar sem modelo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .detector import Deteccao


def filtrar_por_confianca(
    deteccoes: Iterable[Deteccao], minima: float = 0.0
) -> list[Deteccao]:
    """Mantém detecções com `confianca >= minima` (comparação inclusiva)."""
    return [d for d in deteccoes if d.confianca >= minima]


def filtrar_por_classes(
    deteccoes: Iterable[Deteccao], classes: Sequence[int] | None
) -> list[Deteccao]:
    """Mantém apenas as classes cujos índices COCO estão em `classes`.

    `None` (ou lista vazia) significa "não filtrar".
    """
    if not classes:
        return list(deteccoes)
    permitidas = set(int(c) for c in classes)
    return [d for d in deteccoes if d.classe_id in permitidas]


def filtrar_por_area(
    deteccoes: Iterable[Deteccao],
    minima: float | None = None,
    maxima: float | None = None,
) -> list[Deteccao]:
    """Descarta caixas fora do intervalo de área em pixels² (limites inclusivos).

    É o filtro que mais rende na prática: detecção espúria costuma ser uma
    caixa minúscula com confiança medíocre num canto da imagem.
    """
    saida = []
    for d in deteccoes:
        area = d.area
        if minima is not None and area < minima:
            continue
        if maxima is not None and area > maxima:
            continue
        saida.append(d)
    return saida


def filtrar_por_area_relativa(
    deteccoes: Iterable[Deteccao],
    area_imagem: float,
    minima_pct: float | None = None,
    maxima_pct: float | None = None,
) -> list[Deteccao]:
    """Idem, mas com limites em fração da área da imagem (0.01 = 1%).

    Mais portável entre resoluções diferentes do que o limite em pixels.
    """
    if area_imagem <= 0:
        raise ValueError("area_imagem precisa ser positiva")
    minima = None if minima_pct is None else minima_pct * area_imagem
    maxima = None if maxima_pct is None else maxima_pct * area_imagem
    return filtrar_por_area(deteccoes, minima, maxima)


def filtrar_por_proporcao(
    deteccoes: Iterable[Deteccao],
    minima: float | None = None,
    maxima: float | None = None,
) -> list[Deteccao]:
    """Filtra pela razão largura/altura. Caixas de altura zero são descartadas."""
    saida = []
    for d in deteccoes:
        if d.altura <= 0:
            continue
        razao = d.largura / d.altura
        if minima is not None and razao < minima:
            continue
        if maxima is not None and razao > maxima:
            continue
        saida.append(d)
    return saida


def maiores_n(deteccoes: Iterable[Deteccao], n: int) -> list[Deteccao]:
    """As `n` caixas de maior área, da maior para a menor."""
    return sorted(deteccoes, key=lambda d: d.area, reverse=True)[: max(0, n)]


def mais_confiantes_n(deteccoes: Iterable[Deteccao], n: int) -> list[Deteccao]:
    """As `n` detecções de maior confiança, da mais para a menos confiante."""
    return sorted(deteccoes, key=lambda d: d.confianca, reverse=True)[: max(0, n)]


@dataclass
class Filtro:
    """Conjunto de critérios aplicado de uma vez — o que a CLI monta a partir das flags.

    A ordem é intencional: classe (mais barato) -> confiança -> área absoluta
    -> área relativa -> proporção -> corte por quantidade.
    """

    classes: Sequence[int] | None = None
    conf_minima: float = 0.0
    area_minima: float | None = None
    area_maxima: float | None = None
    area_minima_pct: float | None = None
    area_maxima_pct: float | None = None
    proporcao_minima: float | None = None
    proporcao_maxima: float | None = None
    limite: int | None = None

    def aplicar(
        self, deteccoes: Iterable[Deteccao], area_imagem: float | None = None
    ) -> list[Deteccao]:
        """Aplica todos os critérios configurados e devolve a lista sobrevivente."""
        saida = filtrar_por_classes(deteccoes, self.classes)
        saida = filtrar_por_confianca(saida, self.conf_minima)
        saida = filtrar_por_area(saida, self.area_minima, self.area_maxima)
        if self.area_minima_pct is not None or self.area_maxima_pct is not None:
            if area_imagem is None:
                raise ValueError(
                    "filtro por área relativa exige area_imagem (largura*altura)"
                )
            saida = filtrar_por_area_relativa(
                saida, area_imagem, self.area_minima_pct, self.area_maxima_pct
            )
        if self.proporcao_minima is not None or self.proporcao_maxima is not None:
            saida = filtrar_por_proporcao(
                saida, self.proporcao_minima, self.proporcao_maxima
            )
        if self.limite is not None:
            saida = mais_confiantes_n(saida, self.limite)
        return saida

    @property
    def ativo(self) -> bool:
        """True se algum critério além do padrão foi configurado."""
        return any(
            [
                bool(self.classes),
                self.conf_minima > 0.0,
                self.area_minima is not None,
                self.area_maxima is not None,
                self.area_minima_pct is not None,
                self.area_maxima_pct is not None,
                self.proporcao_minima is not None,
                self.proporcao_maxima is not None,
                self.limite is not None,
            ]
        )
