# Dataset — Previsão de risco de tempestade a partir do céu

Projeto do assessment Clube de Programação e ML.
Ideia: classificar a foto do céu e estimar o risco de chuva forte / tempestade.

## Estrutura

```
dataset/
  ceu_limpo/    5 imagens — céu azul, pouca ou nenhuma nuvem
  nublado/     10 imagens — céu cinzento, encoberto, sem tempestade
  tempestade/   7 imagens — nuvens escuras / cumulonimbus, céu de tempestade
```

Total: **22 imagens**. É um dataset pequeno, de protótipo: para o treino de
hoje à noite vamos usar aumento de dados (rotação, brilho, espelho) e um
modelo pré-treinado (YOLOv8-cls), e deixar claro no relatório que a acurácia
vale para este conjunto de demonstração, não para previsão operacional.

## Classes e risco

| Classe | Significado | Risco de chuva forte |
|---|---|---|
| ceu_limpo | Céu azul, poucas nuvens | Baixo |
| nublado | Céu encoberto, cinzento | Moderado |
| tempestade | Nuvens escuras / cumulonimbus | Alto |

## Fontes

Todas as imagens são de uso livre (Creative Commons ou CC0), buscadas via
Openverse e Wikimedia Commons. Lista completa com URL de origem e licença
em `FONTES.json`.

- ceu_limpo: Flickr via Openverse, licença CC BY (ex.: "Single white cloud on a clear blue sky", Horia Varlan).
- nublado: WordPress Photos (CC0) e Flickr/Wikimedia (CC BY).
- tempestade: Flickr via Openverse (CC BY) e Wikimedia Commons
  (ex.: "Thunderstorm Clouds - panoramio", "Clouds-dusk-thunderstorm-near").

Observações de qualidade (conferidas por amostragem):
- limpo-01: céu azul com uma nuvem branca — ótimo exemplo da classe.
- nublado-01: céu encoberto sobre cidade/montanhas — céu domina o quadro, ok.
- tempestade-03: grande cumulonimbus — bom exemplo, apesar de ainda haver azul no topo.
- Algumas fotos do Flickr retornaram 403 e foram descartadas; por isso
  ceu_limpo ficou com 5 e tempestade com 7. Se sobrar tempo, completar
  ceu_limpo e tempestade até 10 cada.

## Como rodar 

- `treinar_ceu.py` — separa treino/validação (17 treino + 5 validação, seed 42),
  treina o YOLOv8n-cls por 30 épocas e imprime a acurácia por classe.
  Modelo salvo em `runs/ceu_yolov8n_cls/weights/best.pt`.
- `prever_ceu.py <foto.jpg> [--clima]` — classifica uma foto nova e, com
  `--clima`, cruza com o Open-Meteo de Caldas Novas/GO (API gratuita,
  verificada em 08/12: responde com probabilidade de chuva por hora).

Passos:
```bash
pip install ultralytics opencv-python
python3 treinar_ceu.py
python3 prever_ceu.py dataset/tempestade/tempestade-03.jpg --clima
```

