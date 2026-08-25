"""Interface de linha de comando.

    python -m deteccao.cli imagem foto.jpg --classes pessoa,carro --conf 0.4
    python -m deteccao.cli lote ./fotos --json saida.json --csv saida.csv
    python -m deteccao.cli video rua.mp4 --passo 2 --zona "calcada:0,400,600,720"
    python -m deteccao.cli classes --buscar onibus
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .classes_ptbr import ClasseDesconhecida, catalogo, resolver_classes
from .detector import Deteccao, Detector, ResultadoImagem, listar_imagens
from .filtros import Filtro
from .rastreio import RastreadorIoU
from .relatorio import (
    calcular_estatisticas,
    resumo_texto,
    salvar_csv,
    salvar_json,
    tabela_trilhas,
)
from .zonas import Zona, contar_por_zona, parse_zona

MODELO_PADRAO = os.environ.get("DETECCAO_MODELO", "yolo11n.pt")


# -- argumentos compartilhados -------------------------------------------


def _adicionar_comuns(p: argparse.ArgumentParser) -> None:
    modelo = p.add_argument_group("modelo")
    modelo.add_argument("--modelo", default=MODELO_PADRAO,
                        help=f"arquivo .pt ou nome do modelo (padrão: {MODELO_PADRAO})")
    modelo.add_argument("--conf", type=float, default=0.25,
                        help="confiança mínima passada ao modelo (padrão: 0.25)")
    modelo.add_argument("--iou", type=float, default=0.7,
                        help="limiar de IoU do NMS (padrão: 0.7)")
    modelo.add_argument("--imgsz", type=int, default=640,
                        help="lado da imagem na inferência (padrão: 640)")
    modelo.add_argument("--dispositivo", default=None,
                        help="'cpu', '0', 'cuda:0'... (padrão: escolha do ultralytics)")

    filtro = p.add_argument_group("filtros pós-detecção")
    filtro.add_argument("--classes", default=None,
                        help="nomes em pt ou en separados por vírgula: 'pessoa,carro'")
    filtro.add_argument("--conf-min", type=float, default=0.0,
                        help="descarta caixas abaixo desta confiança (depois do modelo)")
    filtro.add_argument("--area-min", type=float, default=None,
                        help="área mínima da caixa em px²")
    filtro.add_argument("--area-max", type=float, default=None,
                        help="área máxima da caixa em px²")
    filtro.add_argument("--area-min-pct", type=float, default=None,
                        help="área mínima como fração da imagem (0.01 = 1%%)")
    filtro.add_argument("--area-max-pct", type=float, default=None,
                        help="área máxima como fração da imagem")
    filtro.add_argument("--limite", type=int, default=None,
                        help="mantém só as N detecções mais confiantes")

    zona = p.add_argument_group("zonas de interesse")
    zona.add_argument("--zona", action="append", default=[], metavar="SPEC",
                      help="'nome:x1,y1,x2,y2' ou 'nome:x1,y1;x2,y2;x3,y3' (repetível)")
    zona.add_argument("--so-zonas", action="store_true",
                      help="descarta detecções fora de todas as zonas")

    saida = p.add_argument_group("saída")
    saida.add_argument("--json", dest="json_saida", default=None, metavar="ARQUIVO")
    saida.add_argument("--csv", dest="csv_saida", default=None, metavar="ARQUIVO")
    saida.add_argument("--sem-tabela", action="store_true",
                       help="não imprime a tabela no terminal")
    saida.add_argument("--sem-barra", action="store_true",
                       help="desliga a barra de progresso")
    saida.add_argument("--detalhado", action="store_true",
                       help="lista cada detecção, uma por linha")


def _montar_filtro(args: argparse.Namespace, classes: list[int] | None) -> Filtro:
    return Filtro(
        classes=classes,
        conf_minima=args.conf_min,
        area_minima=args.area_min,
        area_maxima=args.area_max,
        area_minima_pct=args.area_min_pct,
        area_maxima_pct=args.area_max_pct,
        limite=args.limite,
    )


def _montar_zonas(specs: Sequence[str]) -> list[Zona]:
    return [parse_zona(s) for s in specs]


def _linha_detalhe(r: ResultadoImagem, d: Deteccao) -> str:
    cx, cy = d.centro
    quadro = f" q{r.indice_quadro}" if r.indice_quadro is not None else ""
    rastro = f" #{d.rastro_id}" if d.rastro_id is not None else ""
    return (
        f"  {Path(r.caminho).name}{quadro}{rastro} {d.classe_pt:<16} "
        f"conf={d.confianca:.3f} caixa=({d.x1:.0f},{d.y1:.0f})-({d.x2:.0f},{d.y2:.0f}) "
        f"centro=({cx:.0f},{cy:.0f}) area={d.area:.0f} {d.porte}"
    )


def _emitir(
    args: argparse.Namespace,
    resultados: list[ResultadoImagem],
    zonas: list[Zona],
    rastreio: dict | None = None,
) -> None:
    """Imprime a tabela e grava JSON/CSV, conforme as flags."""
    todas = [d for r in resultados for d in r.deteccoes]
    contagens = contar_por_zona(todas, zonas) if zonas else []
    est = calcular_estatisticas(todas, imagens=len(resultados), zonas=contagens)

    if not args.sem_tabela:
        print(resumo_texto(est))
        if args.detalhado and todas:
            print("\ndetecções:")
            for r in resultados:
                for d in r.deteccoes:
                    print(_linha_detalhe(r, d))
        if rastreio:
            print(f"\nrastreamento: {rastreio['objetos_unicos']} objeto(s) único(s) "
                  f"em {rastreio['quadros_processados']} quadro(s)")
            print(tabela_trilhas(rastreio))

    if args.json_saida:
        caminho = salvar_json(args.json_saida, est, resultados, rastreio)
        print(f"\nJSON gravado em {caminho}")
    if args.csv_saida:
        caminho = salvar_csv(args.csv_saida, resultados)
        print(f"CSV gravado em {caminho}")


def _aplicar(
    resultados: list[ResultadoImagem], filtro: Filtro, zonas: list[Zona], so_zonas: bool
) -> None:
    """Aplica filtro (e recorte por zona) in-place em cada resultado."""
    for r in resultados:
        r.deteccoes = filtro.aplicar(r.deteccoes, area_imagem=r.area_imagem)
        if so_zonas and zonas:
            r.deteccoes = [d for d in r.deteccoes if any(z.contem(d) for z in zonas)]


# -- subcomandos ----------------------------------------------------------


def cmd_imagem(args: argparse.Namespace) -> int:
    classes = resolver_classes(args.classes)
    zonas = _montar_zonas(args.zona)
    filtro = _montar_filtro(args, classes)

    det = Detector(args.modelo, device=args.dispositivo)
    resultado = det.detectar_imagem(
        args.caminho, conf=args.conf, iou=args.iou, imgsz=args.imgsz, classes=classes
    )
    _aplicar([resultado], filtro, zonas, args.so_zonas)
    _emitir(args, [resultado], zonas)

    if args.salvar:
        import cv2

        from .anotacao import desenhar, salvar

        imagem = cv2.imread(str(args.caminho))
        if imagem is None:
            print(f"aviso: não consegui reabrir {args.caminho} para anotar", file=sys.stderr)
        else:
            destino = salvar(desenhar(imagem, resultado.deteccoes, zonas), args.salvar)
            print(f"imagem anotada em {destino}")
    return 0


def cmd_lote(args: argparse.Namespace) -> int:
    arquivos = listar_imagens(args.caminho, recursivo=args.recursivo)
    if not arquivos:
        print(f"nenhuma imagem encontrada em {args.caminho}", file=sys.stderr)
        return 1

    classes = resolver_classes(args.classes)
    zonas = _montar_zonas(args.zona)
    filtro = _montar_filtro(args, classes)

    det = Detector(args.modelo, device=args.dispositivo)
    resultados = det.detectar_lote(
        arquivos,
        mostrar_progresso=not args.sem_barra,
        conf=args.conf, iou=args.iou, imgsz=args.imgsz, classes=classes,
    )
    _aplicar(resultados, filtro, zonas, args.so_zonas)
    _emitir(args, resultados, zonas)

    if args.salvar:
        import cv2

        from .anotacao import desenhar, salvar

        pasta = Path(args.salvar)
        pasta.mkdir(parents=True, exist_ok=True)
        gravadas = 0
        for r in resultados:
            imagem = cv2.imread(r.caminho)
            if imagem is None:
                continue
            salvar(desenhar(imagem, r.deteccoes, zonas), pasta / Path(r.caminho).name)
            gravadas += 1
        print(f"{gravadas} imagem(ns) anotada(s) em {pasta}")
    return 0


def cmd_video(args: argparse.Namespace) -> int:
    classes = resolver_classes(args.classes)
    zonas = _montar_zonas(args.zona)
    filtro = _montar_filtro(args, classes)

    det = Detector(args.modelo, device=args.dispositivo)
    rastreador = RastreadorIoU(
        iou_minimo=args.iou_rastreio,
        max_ausencia=args.max_ausencia,
        min_quadros=args.min_quadros,
    )

    escritor = None
    resultados: list[ResultadoImagem] = []
    try:
        for r in det.detectar_video(
            args.caminho,
            passo=args.passo,
            max_quadros=args.max_quadros,
            mostrar_progresso=not args.sem_barra,
            conf=args.conf, iou=args.iou, imgsz=args.imgsz, classes=classes,
        ):
            r.deteccoes = filtro.aplicar(r.deteccoes, area_imagem=r.area_imagem)
            if args.so_zonas and zonas:
                r.deteccoes = [d for d in r.deteccoes if any(z.contem(d) for z in zonas)]
            r.deteccoes = rastreador.atualizar(r.deteccoes)
            resultados.append(r)

            if args.salvar_video:
                import cv2

                from .anotacao import desenhar

                if escritor is None:
                    Path(args.salvar_video).parent.mkdir(parents=True, exist_ok=True)
                    codec = cv2.VideoWriter_fourcc(*args.codec)
                    escritor = cv2.VideoWriter(
                        args.salvar_video, codec, args.fps, (r.largura, r.altura)
                    )
                    if not escritor.isOpened():
                        raise RuntimeError(
                            f"não consegui abrir o gravador de vídeo com codec {args.codec}"
                        )
                quadro = _reler_quadro(args.caminho, r.indice_quadro)
                if quadro is not None:
                    escritor.write(desenhar(quadro, r.deteccoes, zonas))
    finally:
        if escritor is not None:
            escritor.release()

    if not resultados:
        print("nenhum quadro processado", file=sys.stderr)
        return 1

    _emitir(args, resultados, zonas, rastreio=rastreador.resumo())
    if args.salvar_video:
        print(f"vídeo anotado em {args.salvar_video}")
    return 0


def _reler_quadro(caminho: str, indice: int | None):
    """Relê um quadro específico do vídeo para anotar (evita guardar tudo na RAM)."""
    import cv2

    if indice is None:
        return None
    captura = cv2.VideoCapture(str(caminho))
    try:
        captura.set(cv2.CAP_PROP_POS_FRAMES, indice)
        ok, quadro = captura.read()
        return quadro if ok else None
    finally:
        captura.release()


def cmd_classes(args: argparse.Namespace) -> int:
    from .relatorio import montar_tabela

    itens = catalogo()
    if args.buscar:
        from .classes_ptbr import _normalizar

        alvo = _normalizar(args.buscar)
        itens = [t for t in itens if alvo in _normalizar(t[1]) or alvo in _normalizar(t[2])]
        if not itens:
            print(f"nenhuma classe casa com {args.buscar!r}", file=sys.stderr)
            return 1
    print(montar_tabela(
        ["índice", "inglês (modelo)", "português"],
        [[i, en, pt] for i, en, pt in itens],
        ["d", "e", "e"],
    ))
    print(f"\n{len(itens)} de 80 classes COCO")
    return 0


# -- montagem -------------------------------------------------------------


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="deteccao",
        description="Detecção de objetos com YOLO: filtros, zonas e rastreio.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--version", action="version", version=f"deteccao {__version__}")
    sub = p.add_subparsers(dest="comando", required=True)

    pi = sub.add_parser("imagem", help="detecta objetos em uma imagem")
    pi.add_argument("caminho")
    pi.add_argument("--salvar", default=None, metavar="ARQUIVO",
                    help="grava a imagem com as caixas desenhadas")
    _adicionar_comuns(pi)
    pi.set_defaults(func=cmd_imagem)

    pl = sub.add_parser("lote", help="detecta em todas as imagens de uma pasta")
    pl.add_argument("caminho")
    pl.add_argument("--recursivo", action="store_true", help="entra nas subpastas")
    pl.add_argument("--salvar", default=None, metavar="PASTA",
                    help="grava as imagens anotadas nesta pasta")
    _adicionar_comuns(pl)
    pl.set_defaults(func=cmd_lote)

    pv = sub.add_parser("video", help="detecta e rastreia objetos em um vídeo")
    pv.add_argument("caminho")
    pv.add_argument("--passo", type=int, default=1,
                    help="processa 1 a cada N quadros (padrão: 1)")
    pv.add_argument("--max-quadros", type=int, default=None,
                    help="para depois de N quadros processados")
    pv.add_argument("--iou-rastreio", type=float, default=0.3,
                    help="IoU mínimo para ligar duas caixas de quadros vizinhos")
    pv.add_argument("--max-ausencia", type=int, default=5,
                    help="quadros sem casar antes de encerrar a trilha")
    pv.add_argument("--min-quadros", type=int, default=1,
                    help="descarta trilhas vistas em menos de N quadros")
    pv.add_argument("--salvar-video", default=None, metavar="ARQUIVO")
    pv.add_argument("--fps", type=float, default=25.0, help="fps do vídeo gravado")
    pv.add_argument("--codec", default="mp4v", help="fourcc do gravador (padrão: mp4v)")
    _adicionar_comuns(pv)
    pv.set_defaults(func=cmd_video)

    pc = sub.add_parser("classes", help="lista as 80 classes COCO em pt-BR")
    pc.add_argument("--buscar", default=None, help="filtra por parte do nome")
    pc.set_defaults(func=cmd_classes)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    if getattr(args, "sem_barra", False):
        os.environ["DETECCAO_SEM_BARRA"] = "1"
    try:
        return int(args.func(args))
    except ClasseDesconhecida as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, RuntimeError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover
        print("\ninterrompido", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
