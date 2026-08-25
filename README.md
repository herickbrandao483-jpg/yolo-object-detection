# yolo-object-detection

Detecção de objetos com YOLO11, em português, com o que normalmente falta em
volta do modelo: **filtros que descartam lixo**, **zonas de interesse**,
**rastreamento entre quadros** e **relatório em tabela, JSON e CSV**.

Chamar `YOLO('yolo11n.pt').predict(foto)` são três linhas. O trabalho de
verdade começa depois: sobrou uma caixa de 12 px² com confiança 0,26 no canto
da imagem; você quer contar só o que está *dentro da vaga proibida*, não na rua
inteira; e num vídeo de 300 quadros o mesmo carro vira 280 "detecções" se
ninguém amarrar as caixas entre quadros. É esse miolo que este repositório
implementa.

---

## O que tem aqui

| Módulo | O que faz |
|---|---|
| `deteccao/detector.py` | Casca sobre o `ultralytics.YOLO`. Imagem, lote e vídeo (gerador, com barra de progresso). Converte `Results` no dataclass `Deteccao`. |
| `deteccao/filtros.py` | Corta por classe, confiança, área absoluta (px²), área relativa (% da imagem) e proporção largura/altura. `Filtro` junta tudo numa passada. |
| `deteccao/zonas.py` | Ponto-em-polígono (ray casting **com a borda tratada explicitamente**), retângulos, contagem por zona, "o que ficou fora de todas". |
| `deteccao/rastreio.py` | IoU implementado à mão e `RastreadorIoU`: associação gulosa entre quadros vizinhos, ID persistente, expiração por ausência. |
| `deteccao/relatorio.py` | Contagem por classe, confiança média/mín/máx, distribuição de porte. Tabela ASCII, JSON e CSV. |
| `deteccao/classes_ptbr.py` | As 80 classes COCO em português, com sinônimos ("moto", "onibus", "pedestre") e busca sem acento. |
| `deteccao/anotacao.py` | Desenha as caixas **que sobraram** dos filtros, mais as zonas, com OpenCV. |
| `deteccao/cli.py` | `imagem`, `lote`, `video` e `classes`. |
| `tests/test_deteccao.py` | 55 testes. Os 49 primeiros não tocam no modelo; 6 rodam detecção de verdade e pulam sem os pesos. |

Uma escolha estrutural sustenta o resto: **`Deteccao` é um dataclass puro**, sem
torch e sem ultralytics. Filtros, zonas, rastreio e relatório só conhecem esse
tipo, então quase toda a lógica é testável em milissegundos e sem GPU.

---

## Instalação

```bash
git clone <este-repo>
cd yolo-object-detection
pip install -r requirements.txt
```

Os pesos do YOLO11 são baixados na primeira execução (`yolo11n.pt`, ~5,4 MB) e
não são versionados. Para deixar tudo pronto de uma vez — pesos em `pesos/` e a
foto de exemplo em `exemplos/` — rode:

```bash
python exemplos/preparar.py
```

Sem esses arquivos o pacote continua funcionando; apenas os testes marcados como
"detecção real" pulam.

---

## Modelos

A família YOLO11 de detecção tem cinco tamanhos. Os nomes abaixo são os arquivos
reais publicados pela ultralytics (`yolo11n.pt` … `yolo11x.pt`).

**Medido aqui**, com os cinco pesos baixados de fato, na foto `exemplos/bus.jpg`
(810×1080), CPU Intel Xeon @ 2,80 GHz, 2 núcleos, `imgsz=640`, PyTorch 2.13 sem
CUDA. `ms/inf` é o melhor de 3 execuções depois de um aquecimento — é o tempo
de ponta a ponta da chamada, não só a inferência do grafo.

| Modelo | Arquivo | MB | Parâmetros | ms/chamada (CPU) | Detecções em `bus.jpg` |
|---|---|---:|---:|---:|---|
| YOLO11n | `yolo11n.pt` | 5,6 | 2,62 M | 109 | 1 ônibus + 4 pessoas |
| YOLO11s | `yolo11s.pt` | 19,3 | 9,46 M | 283 | 1 ônibus + 4 pessoas |
| YOLO11m | `yolo11m.pt` | 40,7 | 20,11 M | 622 | 1 ônibus + 4 pessoas |
| YOLO11l | `yolo11l.pt` | 51,4 | 25,37 M | 807 | 1 ônibus + 4 pessoas |
| YOLO11x | `yolo11x.pt` | 114,6 | 56,97 M | 1648 | 1 ônibus + 4 pessoas |

O trade-off aparece com clareza: **do `n` ao `x` são 22× mais parâmetros e 15×
mais tempo por quadro**. Nesta foto — objetos grandes, bem iluminados, sem
oclusão — os cinco acham exatamente as mesmas cinco coisas, e o `n` já resolve.
Modelos maiores ganham quando o objeto é pequeno, está parcialmente escondido ou
a cena é confusa; para julgar isso *na sua* cena, rode os dois e compare em vez
de escolher pelo tamanho.

**Sobre mAP:** não medi mAP em COCO neste repositório (isso exige o dataset de
validação inteiro), então não há números de mAP nesta tabela. Se você precisar
deles, consulte a documentação oficial da ultralytics — e trate os valores de lá
como o que são: medidas em COCO val2017, não uma promessa sobre as suas imagens.

Trocar de modelo é uma flag:

```bash
python -m deteccao.cli imagem foto.jpg --modelo yolo11m.pt
# ou, para não repetir sempre:
export DETECCAO_MODELO=pesos/yolo11m.pt
```

---

## Exemplo de uso

Todas as saídas desta seção foram **executadas de verdade** neste repositório,
com `pesos/yolo11n.pt` e a foto `exemplos/bus.jpg`, e coladas sem edição.

### Uma imagem

```bash
python -m deteccao.cli imagem exemplos/bus.jpg --modelo pesos/yolo11n.pt --conf 0.25
```

```
5 detecção(ões) em 1 imagem | confiança média 0.837

classe  classe (en)  qtd  conf méd  conf mín  conf máx  área méd  P/M/G
------  -----------  ---  --------  --------  --------  --------  -----
pessoa  person         4     0.811     0.622     0.888    60.156  0/0/4
ônibus  bus            1     0.940     0.940     0.940   395.427  0/0/1

porte das caixas: pequeno (<32²): 0 | médio (<96²): 0 | grande (≥96²): 5
```

A coluna `P/M/G` é a distribuição de porte das caixas daquela classe, nos cortes
do COCO (área < 32² px, < 96² px, ≥ 96² px). `área méd` usa ponto como separador
de milhar: `395.427` são 395 427 px².

### Com filtros, zonas, JSON, CSV e imagem anotada

```bash
python -m deteccao.cli imagem exemplos/bus.jpg --modelo pesos/yolo11n.pt \
  --conf 0.25 --area-min 5000 \
  --zona "calcada:0,540,810,1080" \
  --zona "faixa_onibus:0,0;810,0;810,540;0,540" \
  --detalhado \
  --json saidas/bus.json --csv saidas/bus.csv --salvar saidas/bus_anotada.jpg
```

```
5 detecção(ões) em 1 imagem | confiança média 0.837

classe  classe (en)  qtd  conf méd  conf mín  conf máx  área méd  P/M/G
------  -----------  ---  --------  --------  --------  --------  -----
pessoa  person         4     0.811     0.622     0.888    60.156  0/0/4
ônibus  bus            1     0.940     0.940     0.940   395.427  0/0/1

porte das caixas: pequeno (<32²): 0 | médio (<96²): 0 | grande (≥96²): 5

zonas de interesse:
zona          dentro  área (px²)  por classe
------------  ------  ----------  ----------
calcada            4     437.400  pessoa=4
faixa_onibus       1     437.400  ônibus=1

detecções:
  bus.jpg ônibus           conf=0.940 caixa=(4,229)-(796,728) centro=(400,479) area=395427 grande
  bus.jpg pessoa           conf=0.888 caixa=(671,395)-(810,879) centro=(740,637) area=67159 grande
  bus.jpg pessoa           conf=0.878 caixa=(47,400)-(239,904) centro=(143,652) area=96836 grande
  bus.jpg pessoa           conf=0.856 caixa=(223,409)-(344,860) centro=(284,635) area=54846 grande
  bus.jpg pessoa           conf=0.622 caixa=(0,556)-(69,872) centro=(34,714) area=21781 grande

JSON gravado em saidas/bus.json
CSV gravado em saidas/bus.csv
imagem anotada em saidas/bus_anotada.jpg
```

O CSV sai com uma detecção por linha (UTF-8 com BOM, para o Excel não comer os
acentos):

```
arquivo,quadro,classe_id,classe_pt,classe_en,confianca,x1,y1,x2,y2,largura,altura,area,centro_x,centro_y,porte,rastro_id
/home/.../exemplos/bus.jpg,,5,ônibus,bus,0.9402,3.83,229.36,796.19,728.41,792.36,499.05,395426.55,400.01,478.89,grande,
/home/.../exemplos/bus.jpg,,0,pessoa,person,0.8882,671.02,394.83,809.81,878.71,138.79,483.88,67158.85,740.41,636.77,grande,
```

### Lote de imagens

```bash
python -m deteccao.cli lote ./fotos --modelo pesos/yolo11n.pt --conf 0.4 --classes pessoa
```

Executado sobre uma pasta com três variações da foto de exemplo:

```
12 detecção(ões) em 3 imagens | confiança média 0.803

classe  classe (en)  qtd  conf méd  conf mín  conf máx  área méd   P/M/G
------  -----------  ---  --------  --------  --------  --------  ------
pessoa  person        12     0.803     0.577     0.889    44.753  0/1/11

porte das caixas: pequeno (<32²): 0 | médio (<96²): 1 | grande (≥96²): 11
```

Durante o processamento aparece uma barra de progresso do `tqdm`
(`imagens: 67%|██████▋   | 2/3 [00:04<00:01,  1.80s/ img]`), que some ao final e
não polui o stdout — a tabela continua sendo a única coisa no `stdout`.

### Vídeo

```bash
python -m deteccao.cli video exemplos/rua.mp4 --modelo pesos/yolo11n.pt \
  --conf 0.5 --passo 2 --min-quadros 2 --salvar-video saidas/rua_anotado.mp4 --fps 5
```

```
49 detecção(ões) em 10 imagens | confiança média 0.804

classe  classe (en)  qtd  conf méd  conf mín  conf máx  área méd   P/M/G
------  -----------  ---  --------  --------  --------  --------  ------
pessoa  person        38     0.773     0.531     0.908    54.923  0/0/38
ônibus  bus           11     0.910     0.656     0.948   343.283  0/0/11

porte das caixas: pequeno (<32²): 0 | médio (<96²): 0 | grande (≥96²): 49

rastreamento: 6 objeto(s) único(s) em 10 quadro(s)
id  classe  1º quadro  últ. quadro  quadros  desloc. px   conf
--  ------  ---------  -----------  -------  ----------  -----
 1  ônibus          0            9       10        54.9  0.916
 2  pessoa          0            5        6       166.3  0.556
 3  pessoa          0            9       10       109.5  0.893
 4  pessoa          0            9       10       107.8  0.858
 5  pessoa          0            9        7       109.4  0.531
 6  pessoa          5            9        5        28.8  0.822
vídeo anotado em saidas/rua_anotado.mp4
```

> **Honestidade sobre este vídeo:** não é uma cena filmada. É `bus.jpg`
> deslocada horizontalmente 6 px por quadro (`numpy.roll`), 20 quadros a 10 fps.
> A *inferência é real* — 49 detecções verdadeiras do YOLO11n — e o movimento
> também, que é o que o rastreador precisa exercitar. O que ele não representa é
> ruído de câmera, mudança de iluminação e oclusão real.

Repare no número que importa: **49 detecções viraram 6 objetos**. Sem
rastreamento, um relatório diria "38 pessoas", o que é falso.

O `--min-quadros 2` já está trabalhando aqui. Sem ele a mesma execução devolve
7 trilhas: uma delas é um ônibus visto em **um único quadro** — a beirada da
imagem que reentra pela esquerda por causa do `roll`. Trilha de um quadro só
quase sempre é ruído.

### Biblioteca

```python
from deteccao import Detector, Filtro, RastreadorIoU, Zona, calcular_estatisticas, resumo_texto

det = Detector("pesos/yolo11n.pt")
resultado = det.detectar_imagem("exemplos/bus.jpg", conf=0.25)

filtro = Filtro(classes=[0], conf_minima=0.5, area_minima_pct=0.005)
pessoas = filtro.aplicar(resultado.deteccoes, area_imagem=resultado.area_imagem)

vaga = Zona.de_retangulo("calcada", 0, 540, 810, 1080)
print(f"{len(vaga.filtrar(pessoas))} pessoa(s) na calçada")

print(resumo_texto(calcular_estatisticas(pessoas)))
```

### Classes em português

```bash
python -m deteccao.cli classes --buscar carro
```

```
índice  inglês (modelo)  português
------  ---------------  ---------
     2  car              carro
    51  carrot           cenoura

2 de 80 classes COCO
```

`--classes` aceita português, inglês, sinônimos e índice, com ou sem acento:
`--classes "pessoa,onibus"`, `--classes "moto,bike"` e `--classes "0,5"` são
todos válidos.

---

## Zonas de interesse

Uma zona é um polígono nomeado sobre a imagem. Uma detecção pertence à zona se o
**centro da caixa** cai dentro dela.

Duas sintaxes na CLI, ambas com o nome antes do dois-pontos:

```bash
--zona "vaga:100,200,400,500"                 # retângulo x1,y1,x2,y2
--zona "faixa:0,0;810,0;810,540;0,540"        # polígono, vértices separados por ;
```

`--zona` é repetível, e `--so-zonas` descarta tudo que ficou de fora de todas.

No exemplo acima, a mesma foto com as mesmas 5 detecções vira duas respostas
diferentes e úteis: **4 pessoas na calçada** e **1 ônibus na faixa** — em vez de
"detectei 5 objetos". É essa tradução que faz a diferença entre um número e uma
decisão.

**Por que o centro, e não a sobreposição de área?** Porque é estável e fácil de
explicar para quem lê o relatório. Uma pessoa em pé na borda de uma vaga tem uma
caixa alta que invade a vaga inteira; contar por área diria que ela está dentro.
O centro dá a resposta que um humano daria olhando a foto. O custo é o caso do
objeto muito grande e diagonal, em que o centro geométrico cai fora da região
que você desenhou — se isso importa na sua cena, desenhe a zona um pouco maior.

**A borda é tratada de propósito.** `ponto_em_poligono` verifica primeiro se o
ponto está sobre alguma aresta ou vértice e só depois lança o raio. Sem isso, um
centro que cai exatamente na linha da zona responde "dentro" ou "fora" conforme
o arredondamento de ponto flutuante — e isso acontece o tempo todo, porque as
pessoas desenham a zona colada no meio-fio, na faixa, na linha da porta. O
padrão é `borda_conta=True`; `Zona(..., borda_conta=False)` inverte só esse caso.
Há testes para os quatro lados e os quatro vértices de um quadrado.

```python
from deteccao import Zona, ponto_em_poligono, retangulo

ponto_em_poligono((0, 5), retangulo(0, 0, 10, 10))                    # True (borda)
ponto_em_poligono((0, 5), retangulo(0, 0, 10, 10), borda_conta=False) # False

ele = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]  # polígono côncavo
ponto_em_poligono((8, 8), ele)   # False — o "buraco" do L
```

---

## Rastreamento por IoU

`RastreadorIoU` liga as caixas de quadros consecutivos. Por quadro:

1. calcula o IoU de cada trilha ativa contra cada detecção nova (só entre a
   **mesma classe**, por padrão);
2. ordena todos os pares com IoU ≥ `iou_minimo` do maior para o menor e vai
   fixando o melhor par ainda disponível dos dois lados (**associação gulosa**);
3. detecção que não casou vira trilha nova com ID inédito;
4. trilha que não casou envelhece; passou de `max_ausencia` quadros sem casar,
   é encerrada.

O IoU é implementado à mão (`interseção / união`, sem numpy) e testado contra
valores calculados no papel: caixas idênticas → 1,0; disjuntas → 0,0;
`(0,0,10,10)` × `(5,5,15,15)` → 25/175 = **1/7**; `(0,0,10,10)` × `(5,0,15,10)`
→ 50/150 = **1/3**. Caixas que só se encostam têm interseção de área zero, então
IoU 0,0 — e caixa degenerada devolve 0,0 em vez de estourar divisão por zero.

### As limitações, sem rodeio

Isto é um rastreador de baseline, e vale saber onde ele quebra:

- **Não há re-identificação.** Nenhum descritor de aparência é extraído. Se o
  objeto some por mais de `max_ausencia` quadros e volta, ele recebe um **ID
  novo**. O rastreador não tem como saber que é o mesmo carro.
- **Oclusão troca ID.** Dois objetos que se cruzam podem trocar de identidade:
  no quadro da sobreposição, a caixa de A tem IoU maior com a detecção de B. O
  guloso escolhe o maior IoU, não a história.
- **Movimento rápido rompe a trilha.** A associação depende de as caixas do
  quadro *n* e *n+1* se sobreporem. Objeto rápido, câmera com pouco FPS ou
  `--passo` alto e o IoU cai abaixo do limiar: ID novo. Baixar `--iou-rastreio`
  ajuda até virar o problema oposto — trilhas grudando em objetos errados.
- **Sem predição de movimento.** Não há filtro de Kalman nem velocidade
  estimada; a trilha "aposta" que o objeto ficou onde estava.
- **Guloso, não ótimo.** A associação não é o algoritmo húngaro. Com poucos
  objetos por quadro a diferença raramente aparece, e o custo cai de O(n³) para
  ordenar os pares candidatos.

Duas defesas baratas contra o efeito prático disso: `--min-quadros N` descarta
trilhas que apareceram em menos de N quadros (a maior parte do ruído), e a
restrição de mesma classe impede que uma pessoa herde o ID de um carro que
estava no mesmo lugar.

Se você precisa de contagem confiável de linha em produção, com oclusão e
reidentificação, o caminho é um ByteTrack/BoT-SORT — o próprio ultralytics traz
`model.track()` com eles. Este módulo existe para ser legível, sem dependência
extra e testável contra números feitos à mão.

---

## Decisões que valem explicação

**`Deteccao` é um dataclass congelado, sem torch.** Todo o resto do pacote
trabalha só com ele. É por isso que 49 dos 55 testes rodam em 0,3 s: a lógica de
filtro, zona, rastreio e relatório nunca precisa carregar um modelo.

**O modelo carrega tarde.** `Detector("x.pt")` não toca em disco nem em rede;
o `import ultralytics` só acontece na primeira inferência. Assim a CLI responde
`--help`, `classes` e erros de argumento na hora, sem esperar o torch subir.

**Desenho próprio em vez de `Results.plot()`.** O `plot()` do ultralytics
desenha o que o *modelo* devolveu. Depois de `--classes`, `--area-min` e
`--so-zonas`, isso não é mais o que você quer ver. `deteccao/anotacao.py`
desenha as caixas que sobreviveram, com o ID de rastreio e com as zonas por
cima.

**O filtro por classe vai para dentro do `predict`, não depois.** O ultralytics
aceita `classes=[...]` e aplica dentro do NMS; filtrar lá é mais barato do que
descartar depois. Os filtros de `filtros.py` são para o que o modelo não sabe
fazer — área, proporção, corte por quantidade.

**Vídeo é gerador, não lista.** `detectar_video` devolve um quadro por vez; um
vídeo de 10 minutos nunca entra inteiro na memória. Para gravar o vídeo anotado,
o quadro é relido do arquivo em vez de ficar guardado.

**Área em px² *e* em % da imagem.** O limite em pixels é o que se pensa primeiro,
mas quebra quando você troca a resolução da câmera. `--area-min-pct 0.005`
sobrevive à troca; `--area-min 5000` não.

**Confiança tem dois estágios.** `--conf` vai para o modelo (afeta o NMS e o
custo); `--conf-min` corta depois. Serve para inspecionar o efeito de um limiar
mais alto sem reprocessar, e para aplicar limiares diferentes por saída.

**CSV em UTF-8 com BOM.** Sem o BOM, o Excel em português abre `ônibus` como
`Ã´nibus`. O `utf-8-sig` custa 3 bytes e resolve.

**Tabela desenhada à mão.** Sem `rich` nem `tabulate`: são 30 linhas em
`montar_tabela`, e o pacote já arrasta torch — não precisa arrastar mais nada
por causa de bordinha.

---

## Testes

```bash
python -m pytest tests/ -q
```

Saída real desta execução, **com** os pesos presentes em `pesos/yolo11n.pt` e a
foto em `exemplos/bus.jpg`:

```
.......................................................                  [100%]
55 passed in 7.20s
```

Os 6 testes de detecção real rodaram de verdade:

```
tests/test_deteccao.py::test_deteccao_real_em_imagem_sintetica_roda_ponta_a_ponta PASSED [ 16%]
tests/test_deteccao.py::test_deteccao_real_na_foto_de_exemplo_acha_onibus_e_pessoas PASSED [ 33%]
tests/test_deteccao.py::test_zona_real_separa_quem_esta_na_metade_de_baixo_da_foto PASSED [ 50%]
tests/test_deteccao.py::test_cli_ponta_a_ponta_grava_json_csv_e_imagem_anotada PASSED [ 66%]
tests/test_deteccao.py::test_rastreio_real_em_video_sintetico_mantem_os_ids PASSED [ 83%]
tests/test_deteccao.py::test_modulo_executavel_responde_ao_version PASSED [100%]

======================= 6 passed, 49 deselected in 6.38s =======================
```

**Sem os pesos**, esses 6 pulam e o resto continua passando — verificado
removendo o `.pt` e rodando de novo:

```
.................................................ssssss                  [100%]
49 passed, 6 skipped in 0.28s
```

Os 0,28 s dessa segunda execução são a prova de que a lógica está isolada do
modelo. O que os testes cobrem, em blocos:

| Bloco | Testes | O que garante |
|---|---:|---|
| IoU | 7 | Valores calculados à mão (1,0 / 0,0 / 1/7 / 1/3 / 0,25), simetria, caixas encostadas, caixa degenerada. |
| Ponto em polígono | 8 | Dentro, fora, **os 4 lados e os 4 vértices**, `borda_conta=False`, polígono côncavo em L, raio alinhado com vértice, ponto no segmento e área do polígono. |
| Zonas | 3 | Contagem pelo centro, múltiplas zonas, `fora_de_todas`, parsing das duas sintaxes. |
| Filtros | 7 | Confiança inclusiva no limite, classes, área absoluta e relativa, proporção, filtro composto, erro sem `area_imagem`. |
| Classes pt-BR | 4 | 80 classes alinhadas com o `names` do modelo, acento/caixa/sinônimo/índice, erros. |
| Rastreio | 8 | ID persistente, ID novo em salto, sem troca entre classes, expiração, associação gulosa, `min_quadros`, validação. |
| Conversão e relatório | 9 | `converter_boxes`, cortes de porte do COCO, estatísticas (inclusive lista vazia), JSON/CSV com acento, zonas e rastreio no JSON, listagem de imagens, carregamento preguiçoso, anotação. |
| CLI | 3 | `classes`, busca, códigos de saída 1 e 2 para erro de zona e de classe. |
| **Detecção real** | 6 | Inferência de verdade, zona sobre detecções reais, CLI ponta a ponta gerando JSON+CSV+imagem, rastreio em vídeo. |

---

## Status de verificação

Rodado de verdade neste ambiente (Python 3.11.15, ultralytics 8.4.127,
torch 2.13.0+cu130 em CPU, OpenCV 4.13.0, numpy 2.4.4):

✅ **Verificado, executado, saída colada sem edição**

- `python -m pytest tests/ -q` → **55 passed in 7.20s**, com os pesos presentes.
- Mesma suíte sem os pesos → **49 passed, 6 skipped in 0.28s**.
- Detecção real em `exemplos/bus.jpg` com `yolo11n.pt`: **1 ônibus (conf 0,940)
  + 4 pessoas (0,888 / 0,878 / 0,856 / 0,622)**.
- Os **cinco** modelos da tabela (`n`, `s`, `m`, `l`, `x`) foram baixados,
  carregados e cronometrados; parâmetros e MB são medidos, não copiados.
- CLI `imagem` com `--classes`, `--area-min`, duas `--zona`, `--detalhado`,
  `--json`, `--csv` e `--salvar`: gerou os três arquivos, imagem anotada de
  810×1080 px.
- CLI `lote` sobre 3 imagens, com barra de progresso do tqdm.
- CLI `video` sobre um vídeo mp4 de 20 quadros: 49 detecções → **6 trilhas**,
  vídeo anotado gravado (689 KB, codec `mp4v`).
- CLI `classes` e `classes --buscar`.
- Zona sobre detecções reais separando **4 pessoas na calçada** de **1 ônibus na
  faixa** — coberto por teste automatizado, não só pela CLI.

⚠️ **Não verificado**

- **mAP dos modelos.** Nenhum número de mAP aparece neste README porque não
  rodei validação em COCO. A tabela de modelos tem só o que eu medi.
- **GPU.** Tudo rodou em CPU (`torch.cuda.is_available()` é `False` aqui). A
  flag `--dispositivo cuda:0` é repassada ao ultralytics, mas não foi exercitada.
- **Vídeo de câmera real.** O único vídeo testado é sintético (`bus.jpg`
  deslocada por `numpy.roll`). A inferência e o rastreamento são reais; ruído de
  sensor, mudança de luz e oclusão de verdade não estão representados.
- **Robustez do rastreador sob oclusão.** As limitações da seção acima são
  consequência do algoritmo e estão descritas por análise; não foram medidas em
  um benchmark de tracking (MOT17 e afins).
- **Outros formatos de vídeo e codecs.** Testado só com `mp4v` em `.mp4`. A CLI
  aceita `--codec`, mas os demais fourcc não foram exercitados.
- **Windows e macOS.** Rodou apenas em Linux x86_64.
- **`--limite`, `--recursivo`, `--so-zonas` e `--conf-min` pela CLI.** A lógica
  por trás está coberta por testes unitários; essas flags específicas não foram
  exercitadas em uma execução de linha de comando.

---

## Licença

O código deste repositório é [MIT](LICENSE).

**Atenção à dependência.** O pacote `ultralytics` — que traz o YOLO11 e os pesos
pré-treinados — é distribuído sob **AGPL-3.0**, uma licença copyleft forte. Não
é um detalhe burocrático:

- A AGPL-3.0 alcança o **uso em rede**. Se o seu serviço expõe por HTTP algo que
  usa o ultralytics, os usuários desse serviço têm direito ao código-fonte
  correspondente da obra combinada — mesmo que você nunca distribua um binário.
- Isso costuma ser **incompatível com produto fechado**. Embutir isto num SaaS
  ou num produto proprietário sem tratar a licença é o tipo de coisa que morde
  depois, em auditoria ou em due diligence.
- Os **pesos pré-treinados** vêm sob os mesmos termos do pacote, e o COCO tem
  suas próprias condições de uso.
- A ultralytics vende uma **licença comercial** exatamente para esse caso. Se o
  seu uso é comercial e fechado, converse com eles ou com o jurídico *antes* de
  colocar em produção.

A licença MIT aqui cobre o código que eu escrevi — filtros, zonas, rastreio,
relatório, CLI. Ela **não** relicencia o ultralytics nem os pesos.
