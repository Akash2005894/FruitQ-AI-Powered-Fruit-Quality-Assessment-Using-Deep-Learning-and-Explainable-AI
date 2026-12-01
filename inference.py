"""inference.py — Model inference layer for FruitQ-GradeX.

Decouples all TensorFlow model logic from the Streamlit UI.
Provides a clean API for predictions, Grad-CAM heatmaps,
and batch inference that can be wrapped by Streamlit or FastAPI.
"""

import os
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2

# ---------------------------------------------------------------- constants
IMG_SIZE = (224, 224)
FRUIT_CLASSES = ["apple", "banana", "guava", "orange"]
CONDITION_CLASSES = ["Bad", "Good"]
LAST_CONV_LAYER = "conv2d_29"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "fruit_condition_model.h5")
ENCODER_PATH = os.path.join(os.path.dirname(__file__), "fruit_encoder_classes.npy")


# ---------------------------------------------------------- preprocessing
def preprocess_image(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image to a normalised (1, 224, 224, 3) float32 tensor."""
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def image_to_array(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image to a (224, 224, 3) float32 array in [0, 1]."""
    image = image.convert("RGB").resize(IMG_SIZE)
    return np.array(image, dtype=np.float32) / 255.0


# ----------------------------------------------------------- classifier
class FruitClassifier:
    """Wraps the multi-head CNN model for inference and Grad-CAM.

    Usage
    -----
    >>> clf = FruitClassifier()
    >>> result = clf.predict(pil_image)
    >>> print(result["fruit"], result["quality"])
    """

    def __init__(self, model_path=None):
        path = model_path or MODEL_PATH
        self.model = tf.keras.models.load_model(path, compile=False)

        # Load fruit class labels from encoder file
        if os.path.exists(ENCODER_PATH):
            self.fruit_classes = list(np.load(ENCODER_PATH, allow_pickle=True))
        else:
            self.fruit_classes = FRUIT_CLASSES

        self.condition_classes = CONDITION_CLASSES
        self._last_conv = LAST_CONV_LAYER

    # --------------------------------------------------------- prediction
    def predict(self, image: Image.Image) -> dict:
        """Run both heads on a single image.

        Returns
        -------
        dict
            Keys: fruit, fruit_conf, quality, quality_conf,
                  probs_type (list), probs_quality (list)
        """
        img_array = preprocess_image(image)
        preds = self.model.predict(img_array, verbose=0)
        # preds[0] = fruit head (1, 4), preds[1] = condition head (1, 2)
        p_type = preds[0][0]  # (4,)
        p_quality = preds[1][0]  # (2,)

        fruit_idx = int(np.argmax(p_type))
        quality_idx = int(np.argmax(p_quality))

        return {
            "fruit": self.fruit_classes[fruit_idx],
            "fruit_conf": float(p_type[fruit_idx]),
            "quality": self.condition_classes[quality_idx],
            "quality_conf": float(p_quality[quality_idx]),
            "probs_type": p_type.astype(float).tolist(),
            "probs_quality": p_quality.astype(float).tolist(),
        }

    # ----------------------------------------------------- batch predict
    def predict_batch(self, images: list) -> list:
        """Run inference on a list of PIL Images.

        Returns a list of dicts (same format as predict()).
        """
        if not images:
            return []

        batch = np.concatenate([preprocess_image(img) for img in images], axis=0)
        preds = self.model.predict(batch, verbose=0)

        results = []
        for i in range(len(images)):
            p_type = preds[0][i]
            p_quality = preds[1][i]
            fruit_idx = int(np.argmax(p_type))
            quality_idx = int(np.argmax(p_quality))
            results.append({
                "fruit": self.fruit_classes[fruit_idx],
                "fruit_conf": float(p_type[fruit_idx]),
                "quality": self.condition_classes[quality_idx],
                "quality_conf": float(p_quality[quality_idx]),
                "probs_type": p_type.astype(float).tolist(),
                "probs_quality": p_quality.astype(float).tolist(),
            })
        return results

    # --------------------------------------------------------- Grad-CAM
    def gradcam(self, image: Image.Image, head: str = "fruit") -> tuple:
        """Compute Grad-CAM heatmap for a given head.

        Parameters
        ----------
        image : PIL.Image
        head : str
            'fruit' or 'condition'

        Returns
        -------
        tuple[ndarray, int]
            (heatmap as (H, W) float in [0, 1], predicted class index)
            Returns (None, None) on error.
        """
        img_array = preprocess_image(image)
        output_name = head if head in ("fruit", "condition") else "fruit"

        try:
            conv_layer = self.model.get_layer(self._last_conv)
            grad_model = tf.keras.Model(
                inputs=self.model.inputs,
                outputs=[conv_layer.output, self.model.get_layer(output_name).output],
            )

            img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
            with tf.GradientTape() as tape:
                tape.watch(img_tensor)
                conv_outputs, preds = grad_model(img_tensor)
                pred_index = tf.argmax(preds[0])
                class_channel = preds[:, pred_index]

            grads = tape.gradient(class_channel, conv_outputs)
            if grads is None:
                return None, None

            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)
            heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
            return heatmap.numpy(), int(pred_index)

        except Exception:
            return None, None

    # ------------------------------------------------- predict function
    def make_predict_fn(self, head: str = "fruit"):
        """Return a batch predict function for deletion_score().

        The returned function takes (N, 224, 224, 3) float arrays
        and returns (N, K) probability matrices.
        """
        output_name = head if head in ("fruit", "condition") else "fruit"

        def predict_fn(batch):
            batch = tf.convert_to_tensor(batch, dtype=tf.float32)
            preds = self.model.predict(batch, verbose=0)
            idx = 0 if output_name == "fruit" else 1
            return preds[idx]

        return predict_fn

    # ------------------------------------------------ overlay utilities
    @staticmethod
    def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha=0.4):
        """Overlay a Grad-CAM heatmap on the original image.

        Returns an (H, W, 3) uint8 numpy array ready for display.
        """
        img = np.array(image.convert("RGB").resize(IMG_SIZE))
        hm = cv2.resize(heatmap, IMG_SIZE)
        hm_color = cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_INFERNO)
        hm_color = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)  # match PIL's RGB
        superimposed = (hm_color * alpha + img * (1 - alpha)).clip(0, 255).astype(np.uint8)
        return superimposed
