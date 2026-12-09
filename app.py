#!/usr/bin/env python3
"""Front simples do Projeto Nimbus.

Como usar:
    pip install -r requirements.txt
    python app.py

Depois abre no navegador: http://127.0.0.1:5000

A página recebe uma foto do céu, manda para o servidor e mostra
a classe, a confiança e o risco. O modelo é o mesmo best.pt
treinado pelo treinar_ceu.py.
"""
from pathlib import Path

from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).resolve().parent
MODELO = BASE / "runs" / "ceu_yolov8n_cls" / "weights" / "best.pt"
RISCO = {
    "ceu_limpo": ("BAIXO", "Céu azul, poucas nuvens."),
    "nublado": ("MODERADO", "Céu encoberto, chuva fraca possível."),
    "tempestade": ("ALTO", "Nuvens escuras / cumulonimbus, chuva forte possível."),
}

app = Flask(__name__)
modelo = None


def carregar_modelo():
    global modelo
    if modelo is None:
        from ultralytics import YOLO

        if not MODELO.exists():
            raise FileNotFoundError(
                f"Modelo não encontrado: {MODELO}. Rode primeiro: python treinar_ceu.py"
            )
        modelo = YOLO(str(MODELO))
    return modelo


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/classificar", methods=["POST"])
def classificar():
    foto = request.files.get("foto")
    if foto is None or foto.filename == "":
        return jsonify({"erro": "Nenhuma foto enviada."}), 400
    if not foto.filename.lower().endswith((".jpg", ".jpeg", ".png")):
        return jsonify({"erro": "Envie uma foto .jpg, .jpeg ou .png."}), 400

    caminho = BASE / "foto_teste.jpg"
    foto.save(caminho)
    modelo = carregar_modelo()
    pred = modelo.predict(str(caminho), verbose=False)[0]
    classe = pred.names[int(pred.probs.top1)]
    conf = float(pred.probs.top1conf)
    risco, descricao = RISCO[classe]
    return jsonify({
        "classe": classe,
        "confianca": round(conf, 2),
        "risco": risco,
        "descricao": descricao,
    })


if __name__ == "__main__":
    app.run(debug=True)
