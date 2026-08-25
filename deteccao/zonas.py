"""Zonas de interesse: contar só o que cai dentro de um polígono.

É a diferença entre "detectei 12 carros" e "há 3 carros na vaga proibida".
O teste de pertinência é feito no **centro** da caixa — critério estável e
fácil de explicar para quem vai olhar o relatório.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .detector import Deteccao

Ponto = tuple[float, float]


def _quase_zero(valor: float, tol: float) -> bool:
    return abs(valor) <= tol


def ponto_no_segmento(
    ponto: Ponto, a: Ponto, b: Ponto, tolerancia: float = 1e-9
) -> bool:
    """True se `ponto` está sobre o segmento fechado [a, b]."""
    (px, py), (ax, ay), (bx, by) = ponto, a, b
    cruzado = (px - ax) * (by - ay) - (py - ay) * (bx - ax)
    if not _quase_zero(cruzado, tolerancia * max(1.0, abs(bx - ax) + abs(by - ay))):
        return False
    # Colinear: falta checar se está entre os extremos.
    if min(ax, bx) - tolerancia <= px <= max(ax, bx) + tolerancia:
        if min(ay, by) - tolerancia <= py <= max(ay, by) + tolerancia:
            return True
    return False


def ponto_em_poligono(
    ponto: Ponto, poligono: Sequence[Ponto], borda_conta: bool = True
) -> bool:
    """Ray casting (regra par-ímpar) com tratamento explícito da borda.

    O raio é lançado para +x. Vértices e arestas são verificados antes do
    laço: sem isso um ponto exatamente sobre a linha da zona responde
    aleatoriamente "dentro" ou "fora" conforme o erro de ponto flutuante, que é
    exatamente o caso que aparece quando alguém desenha a zona colada no meio-fio.

    `borda_conta=False` inverte a decisão só para pontos sobre a borda.
    """
    if len(poligono) < 3:
        raise ValueError("um polígono precisa de pelo menos 3 vértices")

    px, py = float(ponto[0]), float(ponto[1])
    n = len(poligono)

    for i in range(n):
        a = (float(poligono[i][0]), float(poligono[i][1]))
        b = (float(poligono[(i + 1) % n][0]), float(poligono[(i + 1) % n][1]))
        if ponto_no_segmento((px, py), a, b):
            return borda_conta

    dentro = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poligono[i][0]), float(poligono[i][1])
        xj, yj = float(poligono[j][0]), float(poligono[j][1])
        # A aresta cruza a horizontal y=py? Comparação assimétrica (< e >=)
        # para não contar duas vezes um vértice que toca o raio.
        if (yi > py) != (yj > py):
            x_cruzamento = (xj - xi) * (py - yi) / (yj - yi) + xi
            if px < x_cruzamento:
                dentro = not dentro
        j = i
    return dentro


def retangulo(x1: float, y1: float, x2: float, y2: float) -> list[Ponto]:
    """Polígono de 4 vértices a partir de dois cantos opostos (ordem horária)."""
    xa, xb = (x1, x2) if x1 <= x2 else (x2, x1)
    ya, yb = (y1, y2) if y1 <= y2 else (y2, y1)
    return [(xa, ya), (xb, ya), (xb, yb), (xa, yb)]


def area_poligono(poligono: Sequence[Ponto]) -> float:
    """Área pelo método do cadarço (shoelace), sempre positiva."""
    if len(poligono) < 3:
        return 0.0
    soma = 0.0
    n = len(poligono)
    for i in range(n):
        x1, y1 = poligono[i]
        x2, y2 = poligono[(i + 1) % n]
        soma += x1 * y2 - x2 * y1
    return abs(soma) / 2.0


@dataclass
class Zona:
    """Região nomeada da imagem. `poligono` é uma lista de vértices (x, y)."""

    nome: str
    poligono: list[Ponto]
    borda_conta: bool = True

    def __post_init__(self) -> None:
        self.poligono = [(float(x), float(y)) for x, y in self.poligono]
        if len(self.poligono) < 3:
            raise ValueError(f"zona {self.nome!r} precisa de pelo menos 3 vértices")

    @classmethod
    def de_retangulo(
        cls, nome: str, x1: float, y1: float, x2: float, y2: float
    ) -> "Zona":
        return cls(nome=nome, poligono=retangulo(x1, y1, x2, y2))

    @property
    def area(self) -> float:
        return area_poligono(self.poligono)

    @property
    def caixa_envolvente(self) -> tuple[float, float, float, float]:
        xs = [p[0] for p in self.poligono]
        ys = [p[1] for p in self.poligono]
        return (min(xs), min(ys), max(xs), max(ys))

    def contem_ponto(self, ponto: Ponto) -> bool:
        return ponto_em_poligono(ponto, self.poligono, self.borda_conta)

    def contem(self, deteccao: Deteccao) -> bool:
        """True se o **centro** da caixa cai dentro da zona."""
        return self.contem_ponto(deteccao.centro)

    def filtrar(self, deteccoes: Iterable[Deteccao]) -> list[Deteccao]:
        return [d for d in deteccoes if self.contem(d)]

    def para_dict(self) -> dict:
        return {
            "nome": self.nome,
            "poligono": [[round(x, 2), round(y, 2)] for x, y in self.poligono],
            "area": round(self.area, 2),
            "borda_conta": self.borda_conta,
        }


@dataclass
class ContagemZona:
    """Resultado da contagem de uma zona."""

    zona: Zona
    deteccoes: list[Deteccao] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.deteccoes)

    @property
    def por_classe(self) -> dict[str, int]:
        contagem: dict[str, int] = {}
        for d in self.deteccoes:
            contagem[d.classe_pt] = contagem.get(d.classe_pt, 0) + 1
        return dict(sorted(contagem.items(), key=lambda kv: (-kv[1], kv[0])))

    def para_dict(self) -> dict:
        return {
            "zona": self.zona.nome,
            "total": self.total,
            "por_classe": self.por_classe,
            "poligono": [[round(x, 2), round(y, 2)] for x, y in self.zona.poligono],
        }


def contar_por_zona(
    deteccoes: Iterable[Deteccao], zonas: Sequence[Zona]
) -> list[ContagemZona]:
    """Conta as detecções de cada zona. Uma detecção pode cair em zonas sobrepostas."""
    lista = list(deteccoes)
    return [ContagemZona(zona=z, deteccoes=z.filtrar(lista)) for z in zonas]


def fora_de_todas(
    deteccoes: Iterable[Deteccao], zonas: Sequence[Zona]
) -> list[Deteccao]:
    """Detecções cujo centro não cai em nenhuma das zonas."""
    lista = list(deteccoes)
    return [d for d in lista if not any(z.contem(d) for z in zonas)]


def parse_zona(spec: str) -> Zona:
    """Interpreta a sintaxe da CLI para zonas.

    Dois formatos, ambos com o nome antes do dois-pontos:

    * retângulo: ``"vaga:100,200,400,500"`` (x1,y1,x2,y2)
    * polígono:  ``"faixa:10,10;300,20;280,400;5,380"`` (pares separados por ;)
    """
    if ":" not in spec:
        raise ValueError(
            f"zona sem nome: {spec!r}. Use 'nome:x1,y1,x2,y2' ou "
            f"'nome:x1,y1;x2,y2;x3,y3'"
        )
    nome, corpo = spec.split(":", 1)
    nome = nome.strip()
    corpo = corpo.strip()
    if not nome:
        raise ValueError(f"zona sem nome: {spec!r}")

    if ";" in corpo:
        vertices: list[Ponto] = []
        for par in corpo.split(";"):
            par = par.strip()
            if not par:
                continue
            partes = [p.strip() for p in par.split(",")]
            if len(partes) != 2:
                raise ValueError(f"vértice inválido em {spec!r}: {par!r}")
            vertices.append((float(partes[0]), float(partes[1])))
        return Zona(nome=nome, poligono=vertices)

    numeros = [p.strip() for p in corpo.split(",") if p.strip()]
    if len(numeros) != 4:
        raise ValueError(
            f"retângulo precisa de 4 números (x1,y1,x2,y2), veio {len(numeros)} em {spec!r}"
        )
    x1, y1, x2, y2 = (float(v) for v in numeros)
    return Zona.de_retangulo(nome, x1, y1, x2, y2)
