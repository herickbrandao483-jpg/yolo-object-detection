"""Mapa das 80 classes do COCO (nomes do modelo YOLO) para português do Brasil.

A lista `COCO_EN` é exatamente `model.names` do YOLO11 (verificado por
introspecção com ultralytics 8.4.127), na ordem dos índices 0..79.
"""

from __future__ import annotations

import unicodedata

# Índice COCO -> nome em inglês, exatamente como o modelo devolve em `Results.names`.
COCO_EN: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

# Tradução por índice. Mantida como tupla na mesma ordem de COCO_EN.
COCO_PT: tuple[str, ...] = (
    "pessoa", "bicicleta", "carro", "motocicleta", "avião", "ônibus", "trem",
    "caminhão", "barco", "semáforo", "hidrante", "placa de pare",
    "parquímetro", "banco", "pássaro", "gato", "cachorro", "cavalo", "ovelha",
    "vaca", "elefante", "urso", "zebra", "girafa", "mochila", "guarda-chuva",
    "bolsa", "gravata", "mala", "frisbee", "esquis", "snowboard",
    "bola esportiva", "pipa", "taco de beisebol", "luva de beisebol",
    "skate", "prancha de surfe", "raquete de tênis", "garrafa", "taça de vinho",
    "copo", "garfo", "faca", "colher", "tigela", "banana", "maçã",
    "sanduíche", "laranja", "brócolis", "cenoura", "cachorro-quente", "pizza",
    "rosquinha", "bolo", "cadeira", "sofá", "vaso de planta", "cama",
    "mesa de jantar", "vaso sanitário", "televisão", "notebook", "mouse",
    "controle remoto", "teclado", "celular", "micro-ondas", "forno",
    "torradeira", "pia", "geladeira", "livro", "relógio", "vaso", "tesoura",
    "urso de pelúcia", "secador de cabelo", "escova de dentes",
)

assert len(COCO_EN) == len(COCO_PT) == 80, "COCO tem exatamente 80 classes"

EN_PARA_PT: dict[str, str] = dict(zip(COCO_EN, COCO_PT))
PT_PARA_EN: dict[str, str] = dict(zip(COCO_PT, COCO_EN))

# Sinônimos e variantes regionais que as pessoas realmente digitam.
SINONIMOS_PT: dict[str, str] = {
    "gente": "pessoa",
    "pedestre": "pessoa",
    "homem": "pessoa",
    "mulher": "pessoa",
    "automovel": "carro",
    "automóvel": "carro",
    "auto": "carro",
    "veiculo": "carro",
    "veículo": "carro",
    "moto": "motocicleta",
    "onibus": "ônibus",
    "buzao": "ônibus",
    "caminhao": "caminhão",
    "bike": "bicicleta",
    "aviao": "avião",
    "cao": "cachorro",
    "cão": "cachorro",
    "tv": "televisão",
    "laptop": "notebook",
    "sinal": "semáforo",
    "farol": "semáforo",
    "celular": "celular",
    "telefone": "celular",
    "xicara": "copo",
    "xícara": "copo",
    "skate": "skate",
}


def _normalizar(texto: str) -> str:
    """Minúsculas, sem acentos, sem espaços nas pontas, hífen/underscore -> espaço."""
    texto = texto.strip().lower().replace("_", " ").replace("-", " ")
    texto = " ".join(texto.split())
    decomposto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in decomposto if unicodedata.category(c) != "Mn")


# Índice de busca: forma normalizada -> índice COCO.
_INDICE_BUSCA: dict[str, int] = {}
for _i, (_en, _pt) in enumerate(zip(COCO_EN, COCO_PT)):
    _INDICE_BUSCA[_normalizar(_en)] = _i
    _INDICE_BUSCA[_normalizar(_pt)] = _i
for _apelido, _canonico in SINONIMOS_PT.items():
    _INDICE_BUSCA.setdefault(_normalizar(_apelido), _INDICE_BUSCA[_normalizar(_canonico)])


class ClasseDesconhecida(ValueError):
    """Nome de classe que não existe no conjunto COCO."""


def nome_pt(indice: int) -> str:
    """Nome em português da classe COCO de índice `indice`."""
    if not 0 <= int(indice) < len(COCO_PT):
        raise ClasseDesconhecida(f"índice de classe fora do intervalo 0..79: {indice}")
    return COCO_PT[int(indice)]


def nome_en(indice: int) -> str:
    """Nome em inglês (o mesmo que o modelo devolve) da classe de índice `indice`."""
    if not 0 <= int(indice) < len(COCO_EN):
        raise ClasseDesconhecida(f"índice de classe fora do intervalo 0..79: {indice}")
    return COCO_EN[int(indice)]


def indice_por_nome(nome: str) -> int:
    """Índice COCO a partir de um nome em português, inglês ou sinônimo.

    Aceita variação de acento, caixa e separador: "ÔNIBUS", "onibus" e "bus"
    resolvem todos para 5. Um número em texto ("5") também é aceito.
    """
    bruto = str(nome).strip()
    if bruto.lstrip("+-").isdigit():
        indice = int(bruto)
        if not 0 <= indice < len(COCO_EN):
            raise ClasseDesconhecida(f"índice de classe fora do intervalo 0..79: {bruto}")
        return indice
    chave = _normalizar(bruto)
    if chave not in _INDICE_BUSCA:
        raise ClasseDesconhecida(
            f"classe desconhecida: {nome!r}. Use `python -m deteccao.cli classes` "
            f"para ver os 80 nomes aceitos."
        )
    return _INDICE_BUSCA[chave]


def resolver_classes(spec: str | list[str] | None) -> list[int] | None:
    """Converte "pessoa,carro" (ou uma lista) em [0, 2]. `None`/vazio devolve None.

    `None` significa "não filtrar por classe" e é o que o ultralytics espera
    no parâmetro `classes` de `predict`.
    """
    if spec is None:
        return None
    itens = spec.split(",") if isinstance(spec, str) else list(spec)
    indices = [indice_por_nome(item) for item in itens if str(item).strip()]
    if not indices:
        return None
    return sorted(set(indices))


def catalogo() -> list[tuple[int, str, str]]:
    """Lista (índice, nome_en, nome_pt) das 80 classes, em ordem de índice."""
    return [(i, COCO_EN[i], COCO_PT[i]) for i in range(len(COCO_EN))]
