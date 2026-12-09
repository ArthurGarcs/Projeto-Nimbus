#!/usr/bin/env python3
"""Classifica uma foto do céu e estima o risco de chuva forte.

Como usar:
    python prever_ceu.py <foto.jpg> [--clima]

Precisa do modelo treinado pelo treinar_ceu.py, que fica em
runs/ceu_yolov8n_cls/weights/best.pt.

Com --clima, o script também consulta a previsão gratuita do Open-Meteo
para Caldas Novas - Goias e compara com o que a foto mostra. Sem internet,
só a classificação da foto funciona.

O risco segue a classe da foto:
    céu limpo   -> BAIXO
    nublado     -> MODERADO
    tempestade  -> ALTO
"""

import argparse
import json
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parent
MODELO = BASE / "runs" / "ceu_yolov8n_cls" / "weights" / "best.pt"
RISCO = {
    "ceu_limpo": ("BAIXO", "Céu azul, poucas nuvens."),
    "nublado": ("MODERADO", "Céu encoberto, chuva fraca possível."),
    "tempestade": ("ALTO", "Nuvens escuras / cumulonimbus, chuva forte possível."),
}
# Caldas Novas - Goias
LAT, LON = -17.74, -48.62
FUSO = ZoneInfo("America/Sao_Paulo")


def previsao_open_meteo() -> dict | None:
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={LAT}&longitude={LON}"
        "&hourly=precipitation_probability,precipitation"
        "&forecast_days=1&timezone=America%2FSao_Paulo"
    )
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            dados = json.load(resp)
    except Exception as exc:  # sem internet, vale só a foto
        print(f"Open-Meteo indisponível ({exc}); usando só a imagem.")
        return None
    horas = dados["hourly"]["time"]
    probs = dados["hourly"]["precipitation_probability"]
    # Pega as próximas 6 horas a partir da hora atual.
    agora = datetime.now(FUSO).strftime("%Y-%m-%dT%H:00")
    if agora in horas:
        inicio = horas.index(agora)
    else:
        # Se a hora exata não está na lista, usa a primeira hora depois dela.
        futuras = [i for i, h in enumerate(horas) if h >= agora]
        inicio = futuras[0] if futuras else 0
    proximas = probs[inicio:inicio + 6]
    return {
        "max_prob_6h": max(proximas) if proximas else None,
        "primeira_hora": horas[inicio] if inicio < len(horas) else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("foto", help="foto do céu para classificar")
    ap.add_argument("--clima", action="store_true",
                    help="cruzar com o Open-Meteo (Caldas Novas/GO)")
    args = ap.parse_args()

    if not MODELO.exists():
        print(f"Modelo não encontrado: {MODELO}")
        print("Rode primeiro: python treinar_ceu.py")
        sys.exit(1)
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics não instalado. Rode: pip install ultralytics opencv-python")
        sys.exit(1)

    modelo = YOLO(str(MODELO))
    pred = modelo.predict(args.foto, verbose=False)[0]
    classe = pred.names[int(pred.probs.top1)]
    conf = float(pred.probs.top1conf)
    risco, descricao = RISCO[classe]
    print(f"Foto: {args.foto}")
    print(f"Classe: {classe} (confiança {conf:.2f})")
    print(f"Risco de chuva forte: {risco} — {descricao}")

    if args.clima:
        clima = previsao_open_meteo()
        if clima and clima["max_prob_6h"] is not None:
            print(f"Open-Meteo Caldas Novas: prob. máx. de chuva nas próx. 6h: "
                  f"{clima['max_prob_6h']}% (a partir de {clima['primeira_hora']})")
            if classe == "tempestade" and clima["max_prob_6h"] >= 50:
                print("Alerta final: ALTO + chuva provável — imagem e dado meteorológico concordam.")
            elif classe == "ceu_limpo" and clima["max_prob_6h"] >= 50:
                print("Alerta final: imagem diz céu limpo, mas o Open-Meteo prevê chuva — "
                      "registrar a divergência no relatório.")
            else:
                print(f"Alerta final: {risco}.")


if __name__ == "__main__":
    main()
