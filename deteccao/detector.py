"""Detecção de objetos em imagem, lote e vídeo sobre o modelo YOLO da ultralytics.

O módulo separa deliberadamente duas camadas:

* `Deteccao` — uma caixa já convertida para tipos nativos do Python. Todo o
  resto do pacote (filtros, zonas, rastreio, relatório) trabalha só com isso,
  sem depender de torch nem de ultralytics. É o que torna os testes rápidos.
* `Detector` — a casca fina que fala com o `ultralytics.YOLO` e converte
  `Results` em `list[Deteccao]`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXTENSOES_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


@dataclass(frozen=True)
class Deteccao:
    """Uma caixa detectada, em coordenadas absolutas de pixel da imagem original.

    `x1, y1` é o canto superior esquerdo e `x2, y2` o inferior direito, no
    mesmo referencial de `Results.boxes.xyxy`.
    """

    classe_id: int
    classe_en: str
    classe_pt: str
    confianca: float
    x1: float
    y1: float
    x2: float
    y2: float
    rastro_id: int | None = None

    @property
    def largura(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def altura(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        """Área da caixa em pixels quadrados."""
        return self.largura * self.altura

    @property
    def centro(self) -> tuple[float, float]:
        """Centro geométrico da caixa — é o ponto usado pelas zonas de interesse."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def porte(self) -> str:
        """Porte da caixa na convenção do COCO: pequeno <32², médio <96², grande."""
        area = self.area
        if area < 32 * 32:
            return "pequeno"
        if area < 96 * 96:
            return "medio"
        return "grande"

    def com_rastro(self, rastro_id: int | None) -> "Deteccao":
        """Cópia da detecção com um ID de rastreio associado."""
        return Deteccao(
            classe_id=self.classe_id,
            classe_en=self.classe_en,
            classe_pt=self.classe_pt,
            confianca=self.confianca,
            x1=self.x1, y1=self.y1, x2=self.x2, y2=self.y2,
            rastro_id=rastro_id,
        )

    def para_dict(self) -> dict[str, Any]:
        cx, cy = self.centro
        return {
            "classe_id": self.classe_id,
            "classe_en": self.classe_en,
            "classe_pt": self.classe_pt,
            "confianca": round(self.confianca, 4),
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
            "x2": round(self.x2, 2),
            "y2": round(self.y2, 2),
            "largura": round(self.largura, 2),
            "altura": round(self.altura, 2),
            "area": round(self.area, 2),
            "centro_x": round(cx, 2),
            "centro_y": round(cy, 2),
            "porte": self.porte,
            "rastro_id": self.rastro_id,
        }


@dataclass
class ResultadoImagem:
    """O que saiu de uma imagem: origem, dimensões e as detecções já filtradas."""

    caminho: str
    largura: int
    altura: int
    deteccoes: list[Deteccao] = field(default_factory=list)
    ms_inferencia: float | None = None
    indice_quadro: int | None = None

    @property
    def area_imagem(self) -> int:
        return self.largura * self.altura

    def para_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "caminho": self.caminho,
            "largura": self.largura,
            "altura": self.altura,
            "total": len(self.deteccoes),
            "deteccoes": [x.para_dict() for x in self.deteccoes],
        }
        if self.ms_inferencia is not None:
            d["ms_inferencia"] = round(self.ms_inferencia, 2)
        if self.indice_quadro is not None:
            d["quadro"] = self.indice_quadro
        return d


def converter_boxes(
    xyxy: Sequence[Sequence[float]],
    confiancas: Sequence[float],
    classes: Sequence[float],
    nomes: dict[int, str] | Sequence[str],
    ids: Sequence[float] | None = None,
) -> list[Deteccao]:
    """Converte arrays crus (xyxy, conf, cls) em `Deteccao`.

    Função pura, sem torch e sem ultralytics — é o ponto de costura testável
    entre o modelo e o resto do pacote.
    """
    from .classes_ptbr import COCO_PT

    saida: list[Deteccao] = []
    for i, caixa in enumerate(xyxy):
        cid = int(classes[i])
        if isinstance(nomes, dict):
            nome_en = str(nomes.get(cid, f"classe_{cid}"))
        else:
            nome_en = str(nomes[cid]) if cid < len(nomes) else f"classe_{cid}"
        nome_pt = COCO_PT[cid] if 0 <= cid < len(COCO_PT) else nome_en
        rastro = None
        if ids is not None and i < len(ids) and ids[i] is not None:
            rastro = int(ids[i])
        x1, y1, x2, y2 = (float(v) for v in caixa[:4])
        saida.append(
            Deteccao(
                classe_id=cid,
                classe_en=nome_en,
                classe_pt=nome_pt,
                confianca=float(confiancas[i]),
                x1=x1, y1=y1, x2=x2, y2=y2,
                rastro_id=rastro,
            )
        )
    return saida


def deteccoes_de_results(resultado: Any) -> list[Deteccao]:
    """Extrai `list[Deteccao]` de um `ultralytics.engine.results.Results`.

    Usa apenas atributos confirmados por introspecção: `boxes.xyxy`,
    `boxes.conf`, `boxes.cls`, `boxes.id` e `names`.
    """
    caixas = resultado.boxes
    if caixas is None or len(caixas) == 0:
        return []
    xyxy = caixas.xyxy.cpu().numpy().tolist()
    conf = caixas.conf.cpu().numpy().tolist()
    cls = caixas.cls.cpu().numpy().tolist()
    ids = None
    if getattr(caixas, "id", None) is not None:
        ids = caixas.id.cpu().numpy().tolist()
    return converter_boxes(xyxy, conf, cls, resultado.names, ids)


def listar_imagens(caminho: str | Path, recursivo: bool = False) -> list[Path]:
    """Lista arquivos de imagem em um diretório (ou devolve o próprio arquivo)."""
    p = Path(caminho)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"caminho inexistente: {p}")
    padrao = "**/*" if recursivo else "*"
    return sorted(
        f for f in p.glob(padrao)
        if f.is_file() and f.suffix.lower() in EXTENSOES_IMAGEM
    )


class Detector:
    """Casca sobre `ultralytics.YOLO`, com carregamento preguiçoso do modelo.

    O modelo só é carregado na primeira inferência, então importar e instanciar
    `Detector` não toca em disco nem em rede.
    """

    def __init__(
        self,
        modelo: str | Path = "yolo11n.pt",
        device: str | None = None,
    ) -> None:
        self.modelo = str(modelo)
        self.device = device
        self._yolo: Any = None

    # -- ciclo de vida ----------------------------------------------------

    @property
    def carregado(self) -> bool:
        return self._yolo is not None

    def carregar(self) -> Any:
        """Carrega (uma vez) o modelo YOLO e devolve o objeto do ultralytics."""
        if self._yolo is None:
            from ultralytics import YOLO  # import tardio: pesado (torch)

            self._yolo = YOLO(self.modelo)
        return self._yolo

    @property
    def nomes(self) -> dict[int, str]:
        return dict(self.carregar().names)

    # -- imagem única -----------------------------------------------------

    def detectar_imagem(
        self,
        origem: str | Path | Any,
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 640,
        classes: list[int] | None = None,
        max_det: int = 300,
    ) -> ResultadoImagem:
        """Roda o modelo em uma imagem (caminho ou array BGR) e devolve o resultado.

        `classes` é repassado ao ultralytics, que filtra ainda dentro do NMS —
        mais barato do que descartar depois.
        """
        yolo = self.carregar()
        saida = yolo.predict(
            origem,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            classes=classes,
            max_det=max_det,
            device=self.device,
            verbose=False,
        )
        res = saida[0]
        altura, largura = res.orig_shape
        ms = None
        velocidade = getattr(res, "speed", None)
        if isinstance(velocidade, dict):
            ms = float(velocidade.get("inference", 0.0))
        if isinstance(origem, (str, Path)):
            caminho = str(getattr(res, "path", "") or origem)
        else:
            caminho = "<array>"
        return ResultadoImagem(
            caminho=caminho,
            largura=int(largura),
            altura=int(altura),
            deteccoes=deteccoes_de_results(res),
            ms_inferencia=ms,
        )

    # -- lote -------------------------------------------------------------

    def detectar_lote(
        self,
        origens: Iterable[str | Path],
        mostrar_progresso: bool = True,
        **kwargs: Any,
    ) -> list[ResultadoImagem]:
        """Roda o modelo em vários arquivos, um a um, com barra de progresso.

        Um a um de propósito: um lote grande carregado de uma vez estoura a
        memória, e a barra fica inútil porque só atualiza no fim.
        """
        itens = [Path(o) for o in origens]
        iterador: Iterable[Path] = itens
        if mostrar_progresso and itens:
            iterador = _barra(itens, descricao="imagens", total=len(itens))
        return [self.detectar_imagem(item, **kwargs) for item in iterador]

    # -- vídeo ------------------------------------------------------------

    def detectar_video(
        self,
        caminho: str | Path,
        passo: int = 1,
        max_quadros: int | None = None,
        mostrar_progresso: bool = True,
        **kwargs: Any,
    ) -> Iterator[ResultadoImagem]:
        """Itera quadros de um vídeo, devolvendo um `ResultadoImagem` por quadro lido.

        `passo` pula quadros (passo=3 processa 1 a cada 3). Gerador: o vídeo
        nunca é carregado inteiro na memória.
        """
        import cv2

        caminho = str(caminho)
        captura = cv2.VideoCapture(caminho)
        if not captura.isOpened():
            raise RuntimeError(f"não consegui abrir o vídeo: {caminho}")
        total = int(captura.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        previstos = (total + passo - 1) // passo if total > 0 else None
        if max_quadros is not None:
            previstos = min(previstos, max_quadros) if previstos else max_quadros

        barra = _barra(None, descricao="quadros", total=previstos) if mostrar_progresso else None
        try:
            indice = 0
            processados = 0
            while True:
                ok, quadro = captura.read()
                if not ok:
                    break
                if indice % passo == 0:
                    res = self.detectar_imagem(quadro, **kwargs)
                    res.caminho = caminho
                    res.indice_quadro = indice
                    processados += 1
                    if barra is not None:
                        barra.update(1)
                    yield res
                    if max_quadros is not None and processados >= max_quadros:
                        break
                indice += 1
        finally:
            captura.release()
            if barra is not None:
                barra.close()

    # -- anotação ---------------------------------------------------------

    def anotar_e_salvar(
        self,
        origem: str | Path,
        destino: str | Path,
        **kwargs: Any,
    ) -> str:
        """Roda a detecção e grava a imagem com as caixas desenhadas pelo ultralytics.

        Só serve para o caso simples "detectei e quero ver". Se você aplicou
        filtros ou zonas, use `deteccao.anotacao.desenhar` para desenhar
        exatamente as caixas que sobreviveram.
        """
        yolo = self.carregar()
        saida = yolo.predict(origem, verbose=False, device=self.device, **kwargs)
        destino = Path(destino)
        destino.parent.mkdir(parents=True, exist_ok=True)
        return saida[0].save(filename=str(destino))


def _barra(iteravel: Any, descricao: str, total: int | None = None) -> Any:
    """Barra de progresso via tqdm, com degradação silenciosa se ele faltar."""
    if os.environ.get("DETECCAO_SEM_BARRA"):
        return iteravel if iteravel is not None else _BarraFalsa()
    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover - tqdm está em requirements
        return iteravel if iteravel is not None else _BarraFalsa()
    if iteravel is None:
        return tqdm(total=total, desc=descricao, unit=" q", leave=False)
    return tqdm(iteravel, desc=descricao, total=total, unit=" img", leave=False)


class _BarraFalsa:
    """Objeto no formato do tqdm que não escreve nada."""

    def update(self, _n: int = 1) -> None:
        return None

    def close(self) -> None:
        return None
