# app/inference.py
# ------------------------------------------------------------
# Inférence segmentation 8 classes (Cityscapes → coarse)
# - .keras/.h5 via tf.keras (local)
# - .tflite via tflite-runtime (cloud) ou tf.lite (fallback local)
# - Prétraitement VGG16 "à la main" (RGB->BGR + mean ImageNet)
# - Génération de l'overlay sans dépendre de app.palette
# ------------------------------------------------------------
import os
import numpy as np
from PIL import Image

# Taille d'entraînement (adapter si tu changes)
IMG_H, IMG_W = 256, 512

# Palette RGB pour nos 8 classes
PALETTE_8 = np.array([
    [  0,   0,   0],   # 0 void
    [128,  64, 128],   # 1 flat
    [ 70,  70,  70],   # 2 construction
    [220, 220,   0],   # 3 object
    [107, 142,  35],   # 4 nature
    [ 70, 130, 180],   # 5 sky
    [220,  20,  60],   # 6 human
    [  0,   0, 142],   # 7 vehicle
], dtype=np.uint8)

# Moyenne ImageNet (B, G, R) attendue par VGG16
_IMAGENET_MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype=np.float32)


# ------------------------- Prétraitements -------------------------

def vgg16_preprocess_rgb(arr_rgb_uint8: np.ndarray) -> np.ndarray:
    """RGB uint8 -> BGR float32 centré ImageNet (comme VGG16)."""
    x = arr_rgb_uint8.astype(np.float32)
    x = x[..., ::-1]               # RGB -> BGR
    x -= _IMAGENET_MEAN_BGR        # centrage
    return x

def _preprocess_pil(img: Image.Image, use_vgg: bool = True) -> np.ndarray:
    """Resize + normalisation. Retourne (H,W,3) float32."""
    x = np.asarray(img.resize((IMG_W, IMG_H), Image.BILINEAR))
    if use_vgg:
        x = vgg16_preprocess_rgb(x)
    else:
        x = x.astype(np.float32) / 255.0
    return x

def _mask_to_overlay(orig: Image.Image, mask_ids: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Colorise mask_ids (0..7) et fait un blend sur l'image d'origine."""
    rgb = PALETTE_8[mask_ids]  # (H,W,3)
    rgb = Image.fromarray(rgb.astype(np.uint8), "RGB").resize(orig.size, Image.NEAREST)
    return Image.blend(orig.convert("RGBA"), rgb.convert("RGBA"), alpha)


# -------------------------- TFLite wrapper -------------------------

class TFLiteModel:
    """Wrapper simple pour un Interpreter TFLite."""
    def __init__(self, path: str):
        # 1) Essayer tflite-runtime (léger, recommandé en cloud)
        try:
            import tflite_runtime.interpreter as tflite
            Interpreter = tflite.Interpreter
        except Exception:
            # 2) Fallback TensorFlow : plusieurs variantes selon la version
            import tensorflow as tf
            Interpreter = None
            # a) API publique (souvent dispo)
            if hasattr(tf.lite, "Interpreter"):
                Interpreter = tf.lite.Interpreter
            else:
                # b) Chemin interne classique
                try:
                    from tensorflow.lite.python.interpreter import Interpreter  # type: ignore
                except Exception as e:
                    raise ImportError(
                        "Impossible de trouver un Interpreter TFLite. "
                        "Installe 'tflite-runtime' (cloud) ou assure-toi que ta version "
                        "de TensorFlow inclut tf.lite.Interpreter."
                    ) from e

        self.interp = Interpreter(model_path=path)
        self.interp.allocate_tensors()
        self.in_det  = self.interp.get_input_details()[0]
        self.out_det = self.interp.get_output_details()[0]
        self.in_idx  = self.in_det["index"]
        self.out_idx = self.out_det["index"]

    def predict_logits(self, batch: np.ndarray) -> np.ndarray:
        """
        batch: (1,H,W,3) float32/float16
        return: (1,H,W,8)
        """
        in_dtype = self.in_det.get("dtype", np.float32)
        if in_dtype == np.float16 and batch.dtype != np.float16:
            batch = batch.astype(np.float16)

        self.interp.set_tensor(self.in_idx, batch)
        self.interp.invoke()
        return self.interp.get_tensor(self.out_idx)


# ---------------------------- Loader -----------------------------

def load_model(path: str):
    """
    Charge un modèle selon son extension :
      - .tflite -> ("tflite", TFLiteModel)
      - .keras/.h5 -> ("keras", tf.keras.Model)
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".tflite":
        print(f"[INFO] Chargement du modèle TFLite : {path}")
        return ("tflite", TFLiteModel(path))
    else:
        print(f"[INFO] Chargement du modèle Keras : {path}")
        import tensorflow as tf  # import local (évite dépendance cloud)
        model = tf.keras.models.load_model(path, compile=False)
        return ("keras", model)


# --------------------------- Prédiction ---------------------------

def predict_image(img: Image.Image, model_tuple):
    """
    Entrée : img (PIL RGB)
    Sortie : (mask_img_PIL_en_L, overlay_PIL)
    """
    kind, model = model_tuple

    # Prétraitement identique à l'entraînement (VGG16)
    x = _preprocess_pil(img, use_vgg=True)[None, ...]  # (1,H,W,3)

    if kind == "tflite":
        logits = model.predict_logits(x)                 # (1,H,W,8)
    else:
        # Keras
        import tensorflow as tf
        logits = model(tf.convert_to_tensor(x), training=False).numpy()

    pred_ids = logits.argmax(axis=-1)[0].astype(np.uint8)  # (H,W) 0..7
    mask_img = Image.fromarray(pred_ids, mode="L")
    overlay  = _mask_to_overlay(img, pred_ids, alpha=0.45)
    return mask_img, overlay
