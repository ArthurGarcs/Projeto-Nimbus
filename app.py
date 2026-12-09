#!/usr/bin/env python3
"""Front simples do Projeto Nimbus, com dois modos: céu e fila.

Como usar:
    pip install -r requirements.txt
    python app.py

Depois abre no navegador: http://127.0.0.1:5000

Na página você escolhe o modo:
- Céu: manda uma foto do céu e ele mostra a classe, a confiança e o risco.
  Usa o modelo best.pt treinado pelo treinar_ceu.py.
- Fila: manda uma foto ou um vídeo de uma fila. Na foto ele conta as
  pessoas, mostra a foto com as pessoas marcadas e o tempo de espera.
  No vídeo ele olha 1 frame por segundo e mostra a média, o pico e a
  contagem de cada segundo. Usa o yolov8n.pt já treinado para detectar
  pessoas. O tempo de atendimento (minutos por pessoa) pode ser mudado
  na página. No aeroporto, por exemplo, um atendimento demora mais de
  1 minuto por pessoa, então faz mais sentido falar em minutos por
  pessoa do que em pessoas por minuto.
- Os vídeos de demonstração que estão em fila/videos/ aparecem na
  página, com um botão para contar as pessoas de cada um.
"""
import base64
import io
import statistics
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

BASE = Path(__file__).resolve().parent
PASTA_VIDEOS = BASE / "fila" / "videos"
MODELO_CEU = BASE / "runs" / "ceu_yolov8n_cls" / "weights" / "best.pt"
RISCO = {
    "ceu_limpo": ("BAIXO", "Céu azul, poucas nuvens."),
    "nublado": ("MODERADO", "Céu encoberto, chuva fraca possível."),
    "tempestade": ("ALTO", "Nuvens escuras / cumulonimbus, chuva forte possível."),
}
EXT_FOTO = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
EXT_VIDEO = (".mp4", ".webm", ".mov")

app = Flask(__name__)
_modelo_ceu = None
_modelo_fila = None


def carregar_modelo_ceu():
    global _modelo_ceu
    if _modelo_ceu is None:
        from ultralytics import YOLO

        if not MODELO_CEU.exists():
            raise FileNotFoundError(
                f"Modelo não encontrado: {MODELO_CEU}. Rode primeiro: python treinar_ceu.py"
            )
        _modelo_ceu = YOLO(str(MODELO_CEU))
    return _modelo_ceu


def carregar_modelo_fila():
    global _modelo_fila
    if _modelo_fila is None:
        from ultralytics import YOLO

        _modelo_fila = YOLO("yolov8n.pt")  # baixa o peso pré-treinado na 1ª vez
    return _modelo_fila


def foto_anotada_base64(resultado):
    """A foto com as caixas das pessoas marcadas, em base64 para a página."""
    from PIL import Image

    # plot() devolve a imagem com as caixas, em BGR; vira RGB para o JPEG.
    marcada = resultado.plot()[..., ::-1]
    buf = io.BytesIO()
    Image.fromarray(marcada).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def contar_video(modelo, caminho, tempo):
    """Conta pessoas em 1 frame por segundo do vídeo. Devolve a lista
    de (segundo, pessoas, espera). A espera é pessoas x tempo de
    atendimento por pessoa."""
    import cv2

    cap = cv2.VideoCapture(str(caminho))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    passo = max(1, int(round(fps)))
    por_segundo, frame_i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_i % passo == 0:
            res = modelo.predict(frame, classes=[0], conf=0.25,
                                 verbose=False)[0]
            n = len(res.boxes)
            por_segundo.append({"t": round(frame_i / fps, 1), "pessoas": n,
                                "espera": round(n * tempo, 1)})
        frame_i += 1
    cap.release()
    return por_segundo


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/videos")
def listar_videos():
    """Vídeos de demonstração que estão em fila/videos/."""
    if not PASTA_VIDEOS.exists():
        return jsonify({"videos": []})
    nomes = sorted(p.name for p in PASTA_VIDEOS.iterdir()
                   if p.suffix.lower() in EXT_VIDEO)
    return jsonify({"videos": nomes})


@app.route("/videos/<nome>")
def servir_video(nome):
    return send_from_directory(str(PASTA_VIDEOS), nome)


@app.route("/classificar", methods=["POST"])
def classificar():
    modo = request.form.get("modo", "ceu")
    foto = request.files.get("foto")
    if foto is None or foto.filename == "":
        return jsonify({"erro": "Nenhuma foto enviada."}), 400

    # Salva o arquivo uma só vez, mantendo a extensão original.
    from werkzeug.utils import secure_filename

    nome = secure_filename(foto.filename).lower()
    caminho = BASE / ("upload_" + nome)
    foto.save(caminho)

    if modo == "fila":
        try:
            tempo = float(request.form.get("tempo", 0.5))
        except ValueError:
            tempo = 0.5
        if tempo <= 0:
            tempo = 0.5
        modelo = carregar_modelo_fila()

        if nome.endswith(EXT_VIDEO):
            por_segundo = contar_video(modelo, caminho, tempo)
            if not por_segundo:
                return jsonify({"erro": "Não consegui ler os frames do vídeo."}), 400
            contagens = [p["pessoas"] for p in por_segundo]
            media = sum(contagens) / len(contagens)
            pico = max(contagens)
            # A mediana é o valor do meio: ela não é puxada pelos picos
            # nem pelas quedas de um segundo só (quando alguém some
            # atrás de outra pessoa), então representa melhor a fila.
            mediana = statistics.median(contagens)
            return jsonify({
                "modo": "fila", "tipo": "video",
                "amostras": len(por_segundo),
                "tempo": tempo,
                "media": round(media, 1), "max": pico,
                "mediana": mediana,
                "espera_media": round(media * tempo, 1),
                "espera_pico": round(pico * tempo, 1),
                "espera_mediana": round(mediana * tempo, 1),
                "por_segundo": por_segundo,
            })

        if not nome.endswith(EXT_FOTO):
            return jsonify({"erro": "Envie uma foto .jpg, .jpeg ou .png, ou um vídeo .mp4, .webm ou .mov."}), 400
        res = modelo.predict(str(caminho), classes=[0], conf=0.25,
                             verbose=False)[0]
        n = len(res.boxes)
        return jsonify({
            "modo": "fila", "tipo": "foto",
            "pessoas": n, "tempo": tempo,
            "espera": round(n * tempo, 1),
            "imagem": foto_anotada_base64(res),
        })

    if not nome.endswith(EXT_FOTO):
        return jsonify({"erro": "Envie uma foto .jpg, .jpeg ou .png."}), 400
    modelo = carregar_modelo_ceu()
    pred = modelo.predict(str(caminho), verbose=False)[0]
    classe = pred.names[int(pred.probs.top1)]
    conf = float(pred.probs.top1conf)
    risco, descricao = RISCO[classe]
    return jsonify({
        "modo": "ceu",
        "classe": classe,
        "confianca": round(conf, 2),
        "risco": risco,
        "descricao": descricao,
    })


if __name__ == "__main__":
    app.run(debug=True)
