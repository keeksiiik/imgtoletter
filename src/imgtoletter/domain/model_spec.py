"""Input format of the recognition model (digits and Russian letters in one model)."""

MODEL_NAME = "all"
"""Artifact name: the model is stored as ``<model_dir>/all.joblib`` (plus ``all.json``)."""

IMAGE_SIDE = 16
"""Side of the square image fed to the model, in pixels."""

MAX_VALUE = 255.0
"""Maximum pixel intensity of the model's features."""
