"""Desenho das caixas e das zonas sobre a imagem, com OpenCV.

Existe separado do `Results.plot()` do ultralytics por um motivo prático: o
`plot()` desenha o que o modelo devolveu, não o que sobrou depois dos filtros e
das zonas. Se você filtrou por área e por classe, precisa desenhar você mesmo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .detector import Deteccao
from .zonas import Zona

# Paleta BGR (OpenCV usa BGR, não RGB) — cores distinguíveis em foto colorida.
PALETA_BGR: tuple[tuple[int, int, int], ...] = (
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255),
    (49, 210, 207), (10, 249, 72), (23, 204, 146), (134, 219, 61),
    (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0),
    (147, 69, 52), (255, 115, 100), (236, 24, 0), (255, 56, 132),
    (133, 0, 82), (255, 56, 203), (200, 149, 255), (199, 55, 255),
)


def cor_da_classe(classe_id: int) -> tuple[int, int, int]:
    """Cor estável (BGR) para um índice de classe."""
    return PALETA_BGR[int(classe_id) % len(PALETA_BGR)]


def desenhar(
    imagem: Any,
    deteccoes: Sequence[Deteccao],
    zonas: Sequence[Zona] = (),
    espessura: int = 2,
    mostrar_conf: bool = True,
    mostrar_id: bool = True,
) -> Any:
    """Devolve uma cópia da imagem (array BGR) com caixas, rótulos e zonas.

    Não altera a imagem recebida.
    """
    import cv2

    tela = imagem.copy()
    altura, largura = tela.shape[:2]
    escala = max(0.4, min(1.0, largura / 1280.0))
    fonte = cv2.FONT_HERSHEY_SIMPLEX

    for zona in zonas:
        import numpy as np

        pontos = np.array([[int(x), int(y)] for x, y in zona.poligono], dtype=np.int32)
        cv2.polylines(tela, [pontos], isClosed=True, color=(0, 255, 255), thickness=max(1, espessura))
        rotulo = zona.nome
        x0, y0 = pontos[0]
        cv2.putText(tela, rotulo, (int(x0) + 4, max(14, int(y0) - 6)), fonte,
                    0.6 * escala + 0.2, (0, 255, 255), 1, cv2.LINE_AA)

    for d in deteccoes:
        cor = cor_da_classe(d.classe_id)
        p1 = (int(round(d.x1)), int(round(d.y1)))
        p2 = (int(round(d.x2)), int(round(d.y2)))
        cv2.rectangle(tela, p1, p2, cor, espessura, cv2.LINE_AA)

        partes = [d.classe_pt]
        if mostrar_id and d.rastro_id is not None:
            partes.append(f"#{d.rastro_id}")
        if mostrar_conf:
            partes.append(f"{d.confianca:.2f}")
        rotulo = " ".join(partes)

        tamanho_fonte = 0.5 * escala + 0.2
        (tw, th), base = cv2.getTextSize(rotulo, fonte, tamanho_fonte, 1)
        y_topo = max(0, p1[1] - th - base - 2)
        cv2.rectangle(tela, (p1[0], y_topo), (p1[0] + tw + 4, y_topo + th + base + 2), cor, -1)
        cv2.putText(tela, rotulo, (p1[0] + 2, y_topo + th), fonte, tamanho_fonte,
                    (255, 255, 255), 1, cv2.LINE_AA)

    return tela


def salvar(imagem: Any, destino: str | Path) -> Path:
    """Grava um array BGR em disco, criando o diretório se preciso."""
    import cv2

    caminho = Path(destino)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(caminho), imagem):
        raise RuntimeError(f"não consegui gravar a imagem em {caminho}")
    return caminho


def anotar_arquivo(
    origem: str | Path,
    destino: str | Path,
    deteccoes: Sequence[Deteccao],
    zonas: Sequence[Zona] = (),
    **kwargs: Any,
) -> Path:
    """Lê a imagem de `origem`, desenha e grava em `destino`."""
    import cv2

    imagem = cv2.imread(str(origem))
    if imagem is None:
        raise FileNotFoundError(f"não consegui ler a imagem: {origem}")
    return salvar(desenhar(imagem, deteccoes, zonas, **kwargs), destino)
