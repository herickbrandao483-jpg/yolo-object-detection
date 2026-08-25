"""Rastreamento entre quadros por IoU, com associação gulosa.

Deliberadamente simples e sem dependências: nenhum filtro de Kalman, nenhum
descritor de aparência. O que ele faz bem é manter o ID de um objeto que se
move pouco entre quadros consecutivos. O que ele *não* faz está documentado no
README — sem re-identificação, o ID troca depois de uma oclusão longa.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .detector import Deteccao

Caixa = tuple[float, float, float, float]


def area_caixa(caixa: Caixa) -> float:
    """Área de uma caixa (x1, y1, x2, y2). Caixa degenerada tem área 0."""
    x1, y1, x2, y2 = caixa
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def intersecao(a: Caixa, b: Caixa) -> float:
    """Área da interseção de duas caixas no formato (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    largura = min(ax2, bx2) - max(ax1, bx1)
    altura = min(ay2, by2) - max(ay1, by1)
    if largura <= 0 or altura <= 0:
        return 0.0
    return largura * altura


def iou(a: Caixa, b: Caixa) -> float:
    """Intersection over Union de duas caixas. Implementação à mão, sem numpy.

    Devolve 0.0 quando a união é zero (duas caixas degeneradas), em vez de
    estourar uma divisão por zero.
    """
    inter = intersecao(a, b)
    if inter <= 0.0:
        return 0.0
    uniao = area_caixa(a) + area_caixa(b) - inter
    if uniao <= 0.0:
        return 0.0
    return inter / uniao


def iou_deteccoes(a: Deteccao, b: Deteccao) -> float:
    """IoU entre duas `Deteccao`."""
    return iou(a.xyxy, b.xyxy)


@dataclass
class Trilha:
    """Um objeto sendo seguido ao longo dos quadros."""

    id: int
    deteccao: Deteccao
    classe_id: int
    primeiro_quadro: int
    ultimo_quadro: int
    idade: int = 1          # quantos quadros essa trilha já foi atualizada
    ausencia: int = 0       # quantos quadros seguidos sem casar com nada
    historico: list[tuple[float, float]] = field(default_factory=list)

    @property
    def classe_pt(self) -> str:
        return self.deteccao.classe_pt

    @property
    def centro(self) -> tuple[float, float]:
        return self.deteccao.centro

    @property
    def deslocamento(self) -> float:
        """Distância euclidiana entre o primeiro e o último centro observados."""
        if len(self.historico) < 2:
            return 0.0
        (x0, y0), (x1, y1) = self.historico[0], self.historico[-1]
        return ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5

    def para_dict(self) -> dict:
        return {
            "id": self.id,
            "classe_pt": self.deteccao.classe_pt,
            "classe_en": self.deteccao.classe_en,
            "primeiro_quadro": self.primeiro_quadro,
            "ultimo_quadro": self.ultimo_quadro,
            "quadros_vistos": self.idade,
            "deslocamento_px": round(self.deslocamento, 2),
            "confianca_ultima": round(self.deteccao.confianca, 4),
        }


def associar_gulosamente(
    trilhas: Sequence[Trilha],
    deteccoes: Sequence[Deteccao],
    iou_minimo: float = 0.3,
    mesma_classe: bool = True,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Casa trilhas com detecções pelo maior IoU, sem repetir nenhum dos lados.

    Devolve `(pares, trilhas_sem_par, deteccoes_sem_par)`, onde `pares` é uma
    lista de `(indice_trilha, indice_deteccao)`.

    Guloso, não húngaro: ordena todos os pares candidatos por IoU decrescente e
    vai fixando o melhor disponível. Não é o ótimo global, mas com poucos
    objetos por quadro a diferença é rara e o custo é O(n·m·log) em vez de O(n³).
    """
    candidatos: list[tuple[float, int, int]] = []
    for i, trilha in enumerate(trilhas):
        for j, det in enumerate(deteccoes):
            if mesma_classe and trilha.classe_id != det.classe_id:
                continue
            valor = iou(trilha.deteccao.xyxy, det.xyxy)
            if valor >= iou_minimo:
                candidatos.append((valor, i, j))

    # Desempate estável: maior IoU primeiro, depois menor índice.
    candidatos.sort(key=lambda t: (-t[0], t[1], t[2]))

    trilhas_usadas: set[int] = set()
    dets_usadas: set[int] = set()
    pares: list[tuple[int, int]] = []
    for _valor, i, j in candidatos:
        if i in trilhas_usadas or j in dets_usadas:
            continue
        trilhas_usadas.add(i)
        dets_usadas.add(j)
        pares.append((i, j))

    sem_par_trilhas = [i for i in range(len(trilhas)) if i not in trilhas_usadas]
    sem_par_dets = [j for j in range(len(deteccoes)) if j not in dets_usadas]
    return pares, sem_par_trilhas, sem_par_dets


class RastreadorIoU:
    """Rastreador por IoU com IDs persistentes e expiração por ausência.

    Uso típico: chame `atualizar(deteccoes)` uma vez por quadro; ele devolve as
    detecções do quadro já com `rastro_id` preenchido.
    """

    def __init__(
        self,
        iou_minimo: float = 0.3,
        max_ausencia: int = 5,
        mesma_classe: bool = True,
        min_quadros: int = 1,
    ) -> None:
        if not 0.0 < iou_minimo <= 1.0:
            raise ValueError("iou_minimo precisa estar em (0, 1]")
        self.iou_minimo = iou_minimo
        self.max_ausencia = max_ausencia
        self.mesma_classe = mesma_classe
        self.min_quadros = min_quadros
        self.ativas: list[Trilha] = []
        self.encerradas: list[Trilha] = []
        self.quadro = -1
        self._proximo_id = 1

    # -- ciclo por quadro -------------------------------------------------

    def atualizar(self, deteccoes: Iterable[Deteccao]) -> list[Deteccao]:
        """Processa um quadro e devolve as detecções com `rastro_id` atribuído."""
        self.quadro += 1
        dets = list(deteccoes)

        pares, trilhas_sem_par, dets_sem_par = associar_gulosamente(
            self.ativas, dets, self.iou_minimo, self.mesma_classe
        )

        saida: list[Deteccao | None] = [None] * len(dets)

        for i, j in pares:
            trilha = self.ativas[i]
            trilha.deteccao = dets[j]
            trilha.ultimo_quadro = self.quadro
            trilha.idade += 1
            trilha.ausencia = 0
            trilha.historico.append(dets[j].centro)
            saida[j] = dets[j].com_rastro(trilha.id)

        for j in dets_sem_par:
            trilha = Trilha(
                id=self._proximo_id,
                deteccao=dets[j],
                classe_id=dets[j].classe_id,
                primeiro_quadro=self.quadro,
                ultimo_quadro=self.quadro,
                historico=[dets[j].centro],
            )
            self._proximo_id += 1
            self.ativas.append(trilha)
            saida[j] = dets[j].com_rastro(trilha.id)

        # Envelhece as trilhas que não casaram e expira as que sumiram demais.
        for i in trilhas_sem_par:
            self.ativas[i].ausencia += 1
        sobreviventes = []
        for trilha in self.ativas:
            if trilha.ausencia > self.max_ausencia:
                self.encerradas.append(trilha)
            else:
                sobreviventes.append(trilha)
        self.ativas = sobreviventes

        return [d for d in saida if d is not None]

    # -- consulta ---------------------------------------------------------

    @property
    def todas_trilhas(self) -> list[Trilha]:
        """Trilhas ativas e encerradas, ordenadas por ID."""
        return sorted(self.ativas + self.encerradas, key=lambda t: t.id)

    @property
    def total_objetos(self) -> int:
        """Quantos IDs distintos duraram pelo menos `min_quadros` quadros.

        Filtrar por duração é o que separa "objeto que passou" de "detecção que
        piscou em um único quadro".
        """
        return sum(1 for t in self.todas_trilhas if t.idade >= self.min_quadros)

    def contagem_por_classe(self) -> dict[str, int]:
        """Objetos únicos (não detecções) por classe, em português."""
        contagem: dict[str, int] = {}
        for t in self.todas_trilhas:
            if t.idade < self.min_quadros:
                continue
            contagem[t.classe_pt] = contagem.get(t.classe_pt, 0) + 1
        return dict(sorted(contagem.items(), key=lambda kv: (-kv[1], kv[0])))

    def resumo(self) -> dict:
        return {
            "quadros_processados": self.quadro + 1,
            "objetos_unicos": self.total_objetos,
            "por_classe": self.contagem_por_classe(),
            "trilhas": [
                t.para_dict() for t in self.todas_trilhas if t.idade >= self.min_quadros
            ],
        }
