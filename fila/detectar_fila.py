#!/usr/bin/env python3
"""Estima quanto tempo uma fila vai demorar, a partir de uma foto ou de um vídeo.

Como usar (com o .venv ativado):
    python fila/detectar_fila.py fila/imagens/fila-01.jpg
    python fila/detectar_fila.py fila/videos/fila-aeroporto.mp4 --tempo 2

O que ele faz:
1. Usa o YOLOv8 já treinado (yolov8n.pt) e conta as pessoas na foto
   (ou 1 frame por segundo no vídeo).
2. O tempo de espera é: pessoas na fila vezes o tempo de atendimento.
   O tempo padrão é 0,5 min por pessoa (30 segundos por pessoa).
   Isso é só uma hipótese para a demonstração, o tempo de verdade
   depende do guichê. No aeroporto, por exemplo, um atendimento
   demora mais de 1 minuto por pessoa, então faz mais sentido
   falar em minutos por pessoa do que em pessoas por minuto.
3. Na foto ele mostra a contagem e o tempo. No vídeo ele mostra a contagem
   a cada segundo e, no final, a média, o máximo e a mediana.
   A mediana é o valor do meio: ela não é puxada pelos picos nem pelas
   quedas de um segundo só (quando alguém some atrás de outra pessoa),
   então ela é o valor final que representa melhor a fila.

O vídeo principal é o do aeroporto no Pexels, que precisa ser baixado
na mão ("Busy Airport Terminal with Crowded Queue", 17 segundos):
https://www.pexels.com/video/busy-airport-terminal-with-crowded-queue-41128089/
"""
import argparse
import statistics
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
PESSOA = 0  # classe "person" no COCO


def estimar_espera(n_pessoas: int, tempo_por_pessoa: float) -> float:
    """Tempo de espera em minutos: fila x tempo de atendimento."""
    if tempo_por_pessoa <= 0:
        return float("inf")
    return n_pessoas * tempo_por_pessoa


def contar_pessoas(modelo, origem) -> int:
    res = modelo.predict(str(origem), classes=[PESSOA], conf=0.25, verbose=False)[0]
    return len(res.boxes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("entrada", help="foto (.jpg) ou vídeo (.mp4/.webm) da fila")
    ap.add_argument("--tempo", type=float, default=0.5,
                    help="tempo de atendimento em minutos por pessoa (padrão: 0,5)")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="confiança mínima da detecção (padrão: 0,25)")
    args = ap.parse_args()

    entrada = Path(args.entrada)
    if not entrada.exists():
        print(f"ERRO: arquivo não encontrado: {entrada}")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics não instalado. Com o .venv ativado, rode:")
        print("    pip install ultralytics opencv-python")
        sys.exit(1)

    modelo = YOLO("yolov8n.pt")  # baixa o peso pré-treinado na 1ª vez

    if entrada.suffix.lower() in (".jpg", ".jpeg", ".png"):
        n = contar_pessoas(modelo, entrada)
        espera = estimar_espera(n, args.tempo)
        print(f"{entrada.name}: {n} pessoas na fila")
        print(f"Tempo de atendimento: {args.tempo} min/pessoa")
        print(f"Tempo de espera estimado: {espera:.1f} min")
        return

    # Vídeo: 1 frame por segundo, via OpenCV.
    try:
        import cv2
    except ImportError:
        print("opencv-python não instalado.")
        sys.exit(1)
    cap = cv2.VideoCapture(str(entrada))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    passo = max(1, int(round(fps)))
    contagens, frame_i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_i % passo == 0:
            res = modelo.predict(frame, classes=[PESSOA], conf=args.conf,
                                 verbose=False)[0]
            n = len(res.boxes)
            contagens.append(n)
            t = frame_i / fps
            print(f"  t={t:5.1f}s: {n} pessoas "
                  f"(espera ~{estimar_espera(n, args.tempo):.1f} min)")
        frame_i += 1
    cap.release()
    if contagens:
        media = sum(contagens) / len(contagens)
        mediana = statistics.median(contagens)
        print(f"\n{entrada.name}: {len(contagens)} amostras (1/s)")
        print(f"Tempo de atendimento: {args.tempo} min/pessoa")
        print(f"Pessoas na fila: média {media:.1f} | máx. {max(contagens)}")
        print(f"Espera estimada (média): {estimar_espera(media, args.tempo):.1f} min")
        print(f"Espera estimada (pico):  {estimar_espera(max(contagens), args.tempo):.1f} min")
        print(f"Valor final (mediana): {mediana:.1f} pessoas | espera {estimar_espera(mediana, args.tempo):.1f} min")


if __name__ == "__main__":
    main()
