import json
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import tensorflow as tf

try:
    import gdown  # pyright: ignore[reportMissingImports]  # Optional dependency
except ImportError:
    gdown = None

# Use tf.keras for better compatibility with static analyzers
base_model = tf.keras.applications.MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(128, 128, 3)
)

x = base_model.output
x = tf.keras.layers.GlobalAveragePooling2D()(x)

predictions = tf.keras.layers.Dense(8, activation='softmax')(x)

model = tf.keras.Model(inputs=base_model.input, outputs=predictions)

# Compile the model (optional for inference, but good practice)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_WEIGHTS_FILENAME = 'model_weights.h5'
MODEL_PATH = os.path.join(BASE_DIR, MODEL_WEIGHTS_FILENAME)
WEIGHTS_CANDIDATES = [
    MODEL_PATH,
    os.path.join(BASE_DIR, 'checkpoints', MODEL_WEIGHTS_FILENAME),
    os.path.join(os.getcwd(), MODEL_WEIGHTS_FILENAME),
    os.path.join(os.getcwd(), 'checkpoints', MODEL_WEIGHTS_FILENAME)
]
LABEL_MAPPING_CANDIDATES = [
    os.path.join(BASE_DIR, 'class_indices.json')
]

DEFAULT_CLASSES = [
    "Healthy",
    "Aphids",
    "Whiteflies",
    "Caterpillars",
    "Beetles",
    "Mites",
    "Soil Degradation",
    "Low Soil Moisture"
]

weights_loaded = False
class_mapping_loaded = False
classes = DEFAULT_CLASSES.copy()
weights_path = WEIGHTS_CANDIDATES[0]
label_mapping_path = LABEL_MAPPING_CANDIDATES[0]
load_error = None

def _get_setting(*keys):
    # 1) Environment variables
    for key in keys:
        value = os.getenv(key)
        if value:
            return value

    # 2) Streamlit Cloud secrets (if available)
    try:
        import streamlit as st
        for key in keys:
            if key in st.secrets and st.secrets[key]:
                return str(st.secrets[key])
    except Exception:
        pass

    return None

def _resolve_download_target():
    # Supports both file ID and full URL across common env var names.
    file_id = _get_setting(
        "MODEL_GDRIVE_FILE_ID",
        "MODEL_DRIVE_FILE_ID",
        "GDRIVE_FILE_ID"
    )
    model_url = _get_setting(
        "MODEL_GDRIVE_URL",
        "MODEL_WEIGHTS_URL",
        "MODEL_URL"
    )

    if model_url:
        return model_url
    if file_id:
        return f"https://drive.google.com/uc?id={file_id}"
    return None

if not any(os.path.exists(candidate) for candidate in WEIGHTS_CANDIDATES):
    download_url = _resolve_download_target()
    if download_url:
        if gdown is None:
            load_error = (
                "model_weights.h5 not found locally and gdown is not installed. "
                "Install gdown or add model_weights.h5 manually."
            )
        else:
            try:
                gdown.download(download_url, MODEL_PATH, quiet=False, fuzzy=True)
            except Exception as exc:
                load_error = f"Failed to download weights from Google Drive: {exc}"
    else:
        load_error = (
            "model_weights.h5 not found locally. "
            "Set MODEL_GDRIVE_FILE_ID or MODEL_GDRIVE_URL in Streamlit Secrets or environment."
        )

for candidate in WEIGHTS_CANDIDATES:
    if os.path.exists(candidate):
        weights_path = candidate
        break

for candidate in LABEL_MAPPING_CANDIDATES:
    if os.path.exists(candidate):
        label_mapping_path = candidate
        break

if os.path.exists(weights_path):
    try:
        model.load_weights(weights_path)
        weights_loaded = True
    except Exception as exc:  # pragma: no cover - defensive path for startup diagnostics
        try:
            # Fallback: support full-model .h5 files created via model.save("model_weights.h5")
            model = tf.keras.models.load_model(weights_path)
            weights_loaded = True
            load_error = None
        except Exception as fallback_exc:
            load_error = (
                f'Failed to load weights from {weights_path}: {exc}. '
                f'Full-model fallback failed: {fallback_exc}'
            )

if os.path.exists(label_mapping_path):
    try:
        with open(label_mapping_path, 'r', encoding='utf-8') as f:
            loaded_classes = json.load(f)

        # Backward compatibility in case mapping is stored as class->index dict.
        if isinstance(loaded_classes, dict):
            classes = [name for name, _ in sorted(loaded_classes.items(), key=lambda item: item[1])]
        elif isinstance(loaded_classes, list):
            classes = loaded_classes
        class_mapping_loaded = True
    except Exception as exc:  # pragma: no cover - defensive path for startup diagnostics
        load_error = f'Failed to load class mapping from {label_mapping_path}: {exc}'


def is_model_ready():
    return weights_loaded and class_mapping_loaded


def get_model_status():
    return {
        'ready': is_model_ready(),
        'weights_loaded': weights_loaded,
        'class_mapping_loaded': class_mapping_loaded,
        'weights_path': weights_path,
        'label_mapping_path': label_mapping_path,
        'load_error': load_error
    }


def predict_image(img):
    if not is_model_ready():
        raise RuntimeError(
            'Model is not fully ready. Ensure model_weights.h5 and class_indices.json are available.'
        )

    pred = model.predict(img)
    return classes[np.argmax(pred)]


def predict_with_scores(img, top_k=3):
    if not is_model_ready():
        raise RuntimeError(
            'Model is not fully ready. Ensure model_weights.h5 and class_indices.json are available.'
        )

    pred = model.predict(img, verbose=0)[0]
    top_indices = np.argsort(pred)[::-1][:top_k]
    top_predictions = [
        {"label": classes[idx], "confidence": float(pred[idx])}
        for idx in top_indices
    ]

    return {
        "label": classes[int(np.argmax(pred))],
        "confidence": float(np.max(pred)),
        "top_predictions": top_predictions
    }
