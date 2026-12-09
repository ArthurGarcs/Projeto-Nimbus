# Projeto Nimbus

A ideia é simples: mostrar uma foto do céu para o modelo e ele dizer se o
céu está limpo, nublado ou de tempestade. A partir disso a gente estima o
risco de chuva forte.

## O dataset

São 22 fotos, separadas em três pastas dentro de `dataset/`:

- `ceu_limpo/` — 5 fotos de céu azul, com pouca nuvem
- `nublado/` — 10 fotos de céu cinzento, encoberto
- `tempestade/` — 7 fotos de nuvens escuras, tipo cumulonimbus

Todas as fotos são de uso livre (Creative Commons ou CC0), peguei no
Openverse e no Wikimedia Commons. A lista com a origem de cada uma está
no `FONTES.json`.

É um dataset pequeno, feito para o trabalho. Dá para treinar e testar a
ideia, mas não é suficiente para um sistema de verdade. Isso está
explicado melhor no relatório.

## As classes e o risco

- céu limpo: risco baixo
- nublado: risco moderado
- tempestade: risco alto

## Como rodar

Criar o ambiente virtual e instalar as dependências:
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

## Treinar o modelo:
- python treinar_ceu.py: Ele separa as fotos em treino e validação, treina o YOLOv8 e mostra a
acurácia no final. O modelo treinado fica em
`runs/ceu_yolov8n_cls/weights/best.pt`.


## Testar uma foto nova:

Ele responde a classe, a confiança e o risco. Com `--clima` ele ainda
consulta a previsão do Open-Meteo para Caldas Novas e compara com o que
a foto mostra.

## Resultado do treino (08/12)

Na validação acertou 4 de 5 fotos, 80%. Errou uma de céu limpo, uma foto
com uma nuvem branca grande que ele confundiu com tempestade.

Nos testes com fotos novas acertou 1 de 3: a de tempestade ele acertou
com confiança 0.94, mas errou a de céu limpo e a de nublado, e nas duas
a confiança foi baixa. Quando está em dúvida ele tende a responder
tempestade.

## Para melhorar depois

Colocar mais fotos de céu limpo no dataset e treinar de novo. Também
ajudaria usar só fotos em que o céu ocupa a maior parte da imagem, sem
muito chão ou paisagem no meio.
