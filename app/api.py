# app/api.py
# -----------------------------------------------------------------------------
# API Flask "prédiction de segmentation"
# - Charge 1 seul modèle (le plus performant) au démarrage
# - Expose :
#   * GET  /health           -> ping
#   * POST /predict          -> API "machine-to-machine" (JSON avec images en base64)
#   * GET  /                 -> petite page d'accueil (upload)
#   * POST /upload_predict   -> traite l'upload et affiche directement l'overlay
# -----------------------------------------------------------------------------

from flask import Flask, request, jsonify
from app.inference import load_model, predict_image  # prédiction centralisée ici
from PIL import Image
import base64
from io import BytesIO

app = Flask(__name__)

# limiter la taille d'upload si je veux éviter les gros fichiers (ex: 10 Mo)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# (Optionnel) whitelist d'extensions si besoin :
# ALLOWED_EXT = {".png", ".jpg", ".jpeg"}

# --- 1) Charger un seul modèle au démarrage (évite de recharger à chaque requête) ---
# app/api.py (remplace la ligne MODEL_PATH)
from pathlib import Path
THIS_DIR = Path(__file__).resolve().parent     # .../deploy/app
MODEL_PATH = str(THIS_DIR / "models" / "vgg16_flip" / "model.tflite")
MODEL = load_model(MODEL_PATH)   # chargé une fois -> plus rapide et stable

# --- 2) Healthcheck simple (utile pour monitoring / tests rapides) ---
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

# --- 3) Endpoint API programmatique (curl/Postman/consommation par un autre service) ---
# Entrées :
#   - multipart/form-data avec "file"  (recommandé)
#   - ou JSON {"image_url": "..."}     (pratique pour tester rapidement)
# Sortie :
#   - JSON contenant mask et overlay encodés en base64 (PNG)
@app.route("/predict", methods=["POST"])
def predict():
    # 3.1 Récupération de l'image
    if "file" in request.files:
        # Fichier uploadé
        img = Image.open(request.files["file"]).convert("RGB")
        # (Optionnel) vérifier extension: Path(request.files["file"].filename).suffix.lower() in ALLOWED_EXT
    else:
        # JSON avec image_url
        data = request.get_json(silent=True)
        if not data or "image_url" not in data:
            return jsonify({"error": "No file or image_url provided"}), 400
        from urllib.request import urlopen
        with urlopen(data["image_url"]) as resp:
            img = Image.open(resp).convert("RGB")

    # 3.2 Prédiction -> retourne (mask PIL 'L', overlay PIL 'RGBA'/'RGB')
    mask_img, overlay_img = predict_image(img, MODEL)

    # 3.3 Encodage PNG -> base64 pour retourner dans un JSON portable
    def to_b64(pil_img):
        buf = BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    return jsonify({
        "model": "vgg16_flip",
        "mask_ids_png_b64": to_b64(mask_img),   # masque brut (IDs 0..7)
        "overlay_png_b64":  to_b64(overlay_img) # overlay colorisé (prêt à afficher)
    })

# --- 4) Page d'accueil "humaine" (upload + rendu overlay) ---
# Utile pour la démo : pas besoin d'outil externe, un simple navigateur suffit.
@app.route("/", methods=["GET"])
def index():
    return """
    <html>
    <head>
      <title>Segmentation zones urbaines</title>
      <style>
        body { font-family: system-ui, sans-serif; margin: 24px; }
        .card { max-width: 720px; padding: 16px; border: 1px solid #ddd; border-radius: 8px; }
        .row { margin: 12px 0; }
        .hint { color:#666; font-size: 0.9em; }
        button { padding: 8px 14px; }
      </style>
    </head>
    <body>
      <div class="card">
        <h2>Segmentation zones urbaines</h2>
        <form action="/upload_predict" method="post" enctype="multipart/form-data">
          <div class="row">
            <label>Image (png/jpg) :</label><br/>
            <input type="file" name="file" accept=".png,.jpg,.jpeg" required />
          </div>
          <div class="row">
            <button type="submit">Prédire</button>
          </div>
          <p class="hint">Le serveur renverra l’overlay (image + masque colorisé).</p>
        </form>
      </div>
    </body>
    </html>
    """

# --- 5) Traitement du formulaire d'upload (affiche l'overlay directement dans la page) ---
@app.route("/upload_predict", methods=["POST"])
def upload_predict():
    # 5.1 Vérification de l'upload
    if "file" not in request.files:
        return "Aucun fichier envoyé.", 400
    f = request.files["file"]
    if not f or f.filename == "":
        return "Fichier invalide.", 400
    # (Optionnel) vérifier extension ici aussi

    # 5.2 Lecture image et prédiction
    img = Image.open(f.stream).convert("RGB")
    mask_img, overlay_img = predict_image(img, MODEL)

    # 5.3 Encodage base64 pour afficher inline dans <img src="data:image/png;base64,...">
    def to_b64(pil_img):
        buf = BytesIO(); pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    overlay_b64 = to_b64(overlay_img)
    # On redimensionne l'originale à la même taille que l'overlay pour un affichage côte à côte propre
    orig_b64 = to_b64(img.resize(overlay_img.size))

    # 5.4 HTML résultat (original + overlay)
    return f"""
    <html>
    <head>
      <title>Résultat</title>
      <style>
        body {{ font-family: system-ui, sans-serif; margin:24px; }}
        .grid {{ display:grid; grid-template-columns: 1fr 1fr; gap:16px; }}
        img {{ max-width:100%; height:auto; border:1px solid #ddd; border-radius:8px; }}
        .meta {{ color:#666; font-size:0.9em; margin:4px 0 8px; }}
        a.button {{ display:inline-block; margin-top:14px; padding:8px 14px; border:1px solid #ddd; border-radius:8px; text-decoration:none; }}
      </style>
    </head>
    <body>
      <h2>Résultat</h2>
      <div class="grid">
        <div>
          <div class="meta">Image originale</div>
          <img src="data:image/png;base64,{orig_b64}" />
        </div>
        <div>
          <div class="meta">Overlay (masque colorisé)</div>
          <img src="data:image/png;base64,{overlay_b64}" />
        </div>
      </div>
      <a class="button" href="/">← Retour</a>
    </body>
    </html>
    """


# Point d'entrée local (utile si tu lances "python app/api.py")
if __name__ == "__main__":
    app.run(debug=True)


