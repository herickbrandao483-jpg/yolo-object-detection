"""Estatísticas das detecções e saída em tabela de terminal, JSON e CSV.

A tabela é desenhada à mão (sem rich/tabulate) para o pacote não arrastar
dependência só por causa de bordinha.
"""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .detector import Deteccao, ResultadoImagem
from .zonas import ContagemZona

PORTES = ("pequeno", "medio", "grande")
ROTULO_PORTE = {"pequeno": "pequeno (<32²)", "medio": "médio (<96²)", "grande": "grande (≥96²)"}


@dataclass
class EstatisticaClasse:
    """Resumo de uma classe: quantas, quão confiantes, quão grandes."""

    classe_pt: str
    classe_en: str
    classe_id: int
    quantidade: int
    conf_media: float
    conf_minima: float
    conf_maxima: float
    area_media: float
    area_mediana: float
    portes: dict[str, int] = field(default_factory=dict)

    def para_dict(self) -> dict[str, Any]:
        return {
            "classe_id": self.classe_id,
            "classe_pt": self.classe_pt,
            "classe_en": self.classe_en,
            "quantidade": self.quantidade,
            "conf_media": round(self.conf_media, 4),
            "conf_minima": round(self.conf_minima, 4),
            "conf_maxima": round(self.conf_maxima, 4),
            "area_media": round(self.area_media, 1),
            "area_mediana": round(self.area_mediana, 1),
            "portes": dict(self.portes),
        }


@dataclass
class Estatisticas:
    """Agregado de um conjunto de detecções (uma imagem, um lote ou um vídeo)."""

    total: int
    por_classe: list[EstatisticaClasse]
    distribuicao_porte: dict[str, int]
    conf_media_geral: float
    imagens: int = 1
    zonas: list[ContagemZona] = field(default_factory=list)

    def para_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "imagens": self.imagens,
            "total_deteccoes": self.total,
            "conf_media_geral": round(self.conf_media_geral, 4),
            "distribuicao_porte": dict(self.distribuicao_porte),
            "por_classe": [c.para_dict() for c in self.por_classe],
        }
        if self.zonas:
            d["zonas"] = [z.para_dict() for z in self.zonas]
        return d


def calcular_estatisticas(
    deteccoes: Iterable[Deteccao],
    imagens: int = 1,
    zonas: Sequence[ContagemZona] | None = None,
) -> Estatisticas:
    """Agrega contagem, confiança e distribuição de tamanho por classe.

    Ordena por quantidade decrescente e, no empate, por nome — para a tabela
    sair estável entre execuções.
    """
    lista = list(deteccoes)
    agrupado: dict[int, list[Deteccao]] = {}
    for d in lista:
        agrupado.setdefault(d.classe_id, []).append(d)

    por_classe: list[EstatisticaClasse] = []
    for classe_id, itens in agrupado.items():
        confs = [x.confianca for x in itens]
        areas = [x.area for x in itens]
        portes = {p: 0 for p in PORTES}
        for x in itens:
            portes[x.porte] += 1
        por_classe.append(
            EstatisticaClasse(
                classe_pt=itens[0].classe_pt,
                classe_en=itens[0].classe_en,
                classe_id=classe_id,
                quantidade=len(itens),
                conf_media=statistics.fmean(confs),
                conf_minima=min(confs),
                conf_maxima=max(confs),
                area_media=statistics.fmean(areas),
                area_mediana=statistics.median(areas),
                portes=portes,
            )
        )
    por_classe.sort(key=lambda c: (-c.quantidade, c.classe_pt))

    distribuicao = {p: 0 for p in PORTES}
    for d in lista:
        distribuicao[d.porte] += 1

    return Estatisticas(
        total=len(lista),
        por_classe=por_classe,
        distribuicao_porte=distribuicao,
        conf_media_geral=statistics.fmean([d.confianca for d in lista]) if lista else 0.0,
        imagens=imagens,
        zonas=list(zonas or []),
    )


# -- tabela de terminal ---------------------------------------------------


def montar_tabela(
    cabecalho: Sequence[str],
    linhas: Sequence[Sequence[Any]],
    alinhamento: Sequence[str] | None = None,
) -> str:
    """Tabela ASCII com colunas de largura automática.

    `alinhamento` recebe 'e' (esquerda) ou 'd' (direita) por coluna.
    """
    colunas = len(cabecalho)
    alinhamento = list(alinhamento or ["e"] * colunas)
    texto = [[str(c) for c in cabecalho]] + [[str(c) for c in linha] for linha in linhas]
    larguras = [max(len(linha[i]) for linha in texto) for i in range(colunas)]

    def formatar(linha: Sequence[str]) -> str:
        celulas = []
        for i, valor in enumerate(linha):
            celulas.append(
                valor.rjust(larguras[i]) if alinhamento[i] == "d" else valor.ljust(larguras[i])
            )
        return "  ".join(celulas).rstrip()

    separador = "  ".join("-" * l for l in larguras)
    return "\n".join([formatar(texto[0]), separador] + [formatar(l) for l in texto[1:]])


def tabela_classes(est: Estatisticas) -> str:
    """Tabela principal: uma linha por classe detectada."""
    if not est.por_classe:
        return "nenhuma detecção"
    linhas = [
        [
            c.classe_pt,
            c.classe_en,
            c.quantidade,
            f"{c.conf_media:.3f}",
            f"{c.conf_minima:.3f}",
            f"{c.conf_maxima:.3f}",
            f"{c.area_media:,.0f}".replace(",", "."),
            f"{c.portes['pequeno']}/{c.portes['medio']}/{c.portes['grande']}",
        ]
        for c in est.por_classe
    ]
    return montar_tabela(
        ["classe", "classe (en)", "qtd", "conf méd", "conf mín", "conf máx", "área méd", "P/M/G"],
        linhas,
        ["e", "e", "d", "d", "d", "d", "d", "d"],
    )


def tabela_zonas(est: Estatisticas) -> str:
    """Tabela de contagem por zona de interesse."""
    if not est.zonas:
        return ""
    linhas = []
    for z in est.zonas:
        detalhe = ", ".join(f"{k}={v}" for k, v in z.por_classe.items()) or "-"
        linhas.append([z.zona.nome, z.total, f"{z.zona.area:,.0f}".replace(",", "."), detalhe])
    return montar_tabela(
        ["zona", "dentro", "área (px²)", "por classe"], linhas, ["e", "d", "d", "e"]
    )


def tabela_trilhas(resumo: dict) -> str:
    """Tabela do resumo de rastreamento devolvido por `RastreadorIoU.resumo()`."""
    trilhas = resumo.get("trilhas", [])
    if not trilhas:
        return "nenhuma trilha"
    linhas = [
        [
            t["id"],
            t["classe_pt"],
            t["primeiro_quadro"],
            t["ultimo_quadro"],
            t["quadros_vistos"],
            f"{t['deslocamento_px']:.1f}",
            f"{t['confianca_ultima']:.3f}",
        ]
        for t in trilhas
    ]
    return montar_tabela(
        ["id", "classe", "1º quadro", "últ. quadro", "quadros", "desloc. px", "conf"],
        linhas,
        ["d", "e", "d", "d", "d", "d", "d"],
    )


def resumo_texto(est: Estatisticas) -> str:
    """Bloco completo para o terminal: cabeçalho, tabela de classes, portes e zonas."""
    partes: list[str] = []
    sufixo = "imagem" if est.imagens == 1 else "imagens"
    partes.append(
        f"{est.total} detecção(ões) em {est.imagens} {sufixo} | "
        f"confiança média {est.conf_media_geral:.3f}"
    )
    partes.append("")
    partes.append(tabela_classes(est))
    if est.total:
        dist = est.distribuicao_porte
        partes.append("")
        partes.append(
            "porte das caixas: "
            + " | ".join(f"{ROTULO_PORTE[p]}: {dist.get(p, 0)}" for p in PORTES)
        )
    if est.zonas:
        partes.append("")
        partes.append("zonas de interesse:")
        partes.append(tabela_zonas(est))
    return "\n".join(partes)


# -- serialização ---------------------------------------------------------


def para_json(
    est: Estatisticas,
    resultados: Sequence[ResultadoImagem] | None = None,
    rastreio: dict | None = None,
    indent: int = 2,
) -> str:
    """Serializa estatísticas (e opcionalmente cada imagem) como JSON."""
    payload: dict[str, Any] = {"resumo": est.para_dict()}
    if resultados is not None:
        payload["imagens"] = [r.para_dict() for r in resultados]
    if rastreio is not None:
        payload["rastreio"] = rastreio
    return json.dumps(payload, ensure_ascii=False, indent=indent)


def salvar_json(caminho: str | Path, *args: Any, **kwargs: Any) -> Path:
    """Grava o JSON de `para_json` em disco (UTF-8) e devolve o caminho."""
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(para_json(*args, **kwargs), encoding="utf-8")
    return destino


CAMPOS_CSV = [
    "arquivo", "quadro", "classe_id", "classe_pt", "classe_en", "confianca",
    "x1", "y1", "x2", "y2", "largura", "altura", "area", "centro_x", "centro_y",
    "porte", "rastro_id",
]


def linhas_csv(resultados: Sequence[ResultadoImagem]) -> list[dict[str, Any]]:
    """Uma linha por detecção, achatando imagem + caixa."""
    linhas: list[dict[str, Any]] = []
    for r in resultados:
        for d in r.deteccoes:
            item = d.para_dict()
            linhas.append(
                {
                    "arquivo": r.caminho,
                    "quadro": r.indice_quadro if r.indice_quadro is not None else "",
                    "classe_id": item["classe_id"],
                    "classe_pt": item["classe_pt"],
                    "classe_en": item["classe_en"],
                    "confianca": item["confianca"],
                    "x1": item["x1"], "y1": item["y1"],
                    "x2": item["x2"], "y2": item["y2"],
                    "largura": item["largura"], "altura": item["altura"],
                    "area": item["area"],
                    "centro_x": item["centro_x"], "centro_y": item["centro_y"],
                    "porte": item["porte"],
                    "rastro_id": item["rastro_id"] if item["rastro_id"] is not None else "",
                }
            )
    return linhas


def salvar_csv(caminho: str | Path, resultados: Sequence[ResultadoImagem]) -> Path:
    """Grava um CSV com uma detecção por linha (UTF-8 com BOM, para o Excel abrir certo)."""
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", newline="", encoding="utf-8-sig") as fh:
        escritor = csv.DictWriter(fh, fieldnames=CAMPOS_CSV)
        escritor.writeheader()
        for linha in linhas_csv(resultados):
            escritor.writerow(linha)
    return destino
