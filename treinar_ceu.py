#!/usr/bin/env python3
"""Treina o classificador de céu com YOLOv8.

Como usar:
    pip install ultralytics opencv-python
    python treinar_ceu.py

O script separa o dataset em treino e validação, treina o modelo
yolov8n-cls por 30 épocas e mostra a acurácia no final. 
O modelo treinado fica em runs/ceu_yolov8n_cls/weights/best.pt.
"""
import random
import shutil
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATASET = BASE / "dataset"
SPLIT = BASE / "dataset_split"
CLASSES = ["ceu_limpo", "nublado", "tempestade"]
# Quantas fotos de cada classe vão para a validação.
VAL_POR_CLASSE = {"ceu_limpo": 1, "nublado": 2, "tempestade": 2}
SEED = 42
# SEED é usado para padronizar o embaralhamento das fotos/materiais


def preparar_split() -> None:
    if SPLIT.exists():
        shutil.rmtree(SPLIT)
    rng = random.Random(SEED)
    for classe in CLASSES:
        arquivos = sorted((DATASET / classe).glob("*.jpg"))
        if not arquivos:
            print(f"ERRO: nenhuma imagem em {DATASET / classe}")
            sys.exit(1)
        rng.shuffle(arquivos)
        n_val = VAL_POR_CLASSE[classe]
        val, treino = arquivos[:n_val], arquivos[n_val:]
        for subconjunto, lista in (("train", treino), ("val", val)):
            destino = SPLIT / subconjunto / classe
            destino.mkdir(parents=True, exist_ok=True)
            for arq in lista:
                shutil.copy2(arq, destino / arq.name)
        print(f"{classe}: {len(treino)} treino + {len(val)} validação")


def main() -> None:
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics não instalado. Rode primeiro:")
        print("    pip install ultralytics opencv-python")
        sys.exit(1)

    #SPlIT: Separação das imagens do dataset em Treino e Validação
    # Se fosse usado material de treino em validação, o modelo acertaria tudo 
    preparar_split()
    modelo = YOLO("yolov8n-cls.pt")  # baixa o peso pré-treinado na primeira vez
    resultados = modelo.train(
        data=str(SPLIT),
        epochs=30,
        imgsz=224,
        batch=8,
        patience=10,
        project=str(BASE / "runs"),
        name="ceu_yolov8n_cls",
    )
    print(f"\nTop-1 validação: {resultados.top1:.3f} | Top-5: {resultados.top5:.3f}")

    # Confere o acerto em cada classe nas fotos da validação.
    melhor = BASE / "runs" / "ceu_yolov8n_cls" / "weights" / "best.pt"
    modelo = YOLO(str(melhor))
    acertos = {c: 0 for c in CLASSES}
    totais = {c: 0 for c in CLASSES}
    for classe in CLASSES:
        for img in sorted((SPLIT / "val" / classe).glob("*.jpg")):
            pred = modelo.predict(str(img), verbose=False)[0]
            previsto = pred.names[int(pred.probs.top1)]
            totais[classe] += 1
            if previsto == classe:
                acertos[classe] += 1
            print(f"  {img.name}: esperado={classe} previsto={previsto} "
                  f"({float(pred.probs.top1conf):.2f})")
    print("\nAcurácia por classe (validação):")
    for classe in CLASSES:
        print(f"  {classe}: {acertos[classe]}/{totais[classe]}")
    print(f"\nModelo salvo em: {melhor}")
    print("Próximo passo: python prever_ceu.py <foto.jpg> --clima")


if __name__ == "__main__":
    main()

# Melhor modelo salvo em runs/ceu_yolov8n_cls/weights/best.pt