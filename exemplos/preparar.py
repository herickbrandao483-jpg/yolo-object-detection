"""Baixa o que os testes de detecção real precisam: os pesos e uma foto de exemplo.

    python exemplos/preparar.py

Grava `pesos/yolo11n.pt` (~5,4 MB) e `exemplos/bus.jpg` (~137 KB). Nada disso é
versionado — veja o `.gitignore`. Sem esses arquivos, os testes marcados como
"detecção real" simplesmente pulam, e o resto da suíte continua rodando.
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PESOS = RAIZ / "pesos" / "yolo11n.pt"
FOTO = RAIZ / "exemplos" / "bus.jpg"
URL_FOTO = "https://github.com/ultralytics/assets/raw/main/im/bus.jpg"


def baixar_pesos() -> Path:
    """Usa o próprio ultralytics para buscar o yolo11n.pt e o move para `pesos/`."""
    if PESOS.exists():
        print(f"pesos já existem: {PESOS}")
        return PESOS
    from ultralytics import YOLO

    print("baixando yolo11n.pt pelo ultralytics...")
    YOLO("yolo11n.pt")  # baixa para o diretório atual na primeira chamada
    origem = Path("yolo11n.pt")
    if not origem.exists():
        raise SystemExit("o ultralytics não deixou o yolo11n.pt no diretório atual")
    PESOS.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(origem), str(PESOS))
    print(f"pesos em {PESOS} ({PESOS.stat().st_size / 1e6:.1f} MB)")
    return PESOS


def baixar_foto() -> Path:
    """Foto de exemplo do repositório de assets da ultralytics (mesma do `bus.jpg`)."""
    if FOTO.exists():
        print(f"foto já existe: {FOTO}")
        return FOTO
    FOTO.parent.mkdir(parents=True, exist_ok=True)
    print(f"baixando {URL_FOTO} ...")
    with urllib.request.urlopen(URL_FOTO, timeout=60) as resposta:
        FOTO.write_bytes(resposta.read())
    print(f"foto em {FOTO} ({FOTO.stat().st_size / 1e3:.0f} KB)")
    return FOTO


def main() -> int:
    baixar_pesos()
    try:
        baixar_foto()
    except Exception as erro:  # rede pode falhar; os pesos já bastam para a maioria dos testes
        print(f"aviso: não consegui baixar a foto de exemplo ({erro})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
