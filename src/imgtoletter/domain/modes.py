"""Recognition modes: what kind of symbols a model recognises."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RecognitionMode:
    """Description of one recognition mode.

    Attributes:
        name: Identifier used in the API and in file names.
        title: Human-readable title.
        side: Side of the square image fed to the model, in pixels.
        max_value: Maximum pixel intensity of the model's features.
    """

    name: str
    title: str
    side: int
    max_value: float


DIGITS = RecognitionMode(name="digits", title="Цифры", side=8, max_value=16.0)
LETTERS = RecognitionMode(
    name="letters", title="Русские буквы (заглавные)", side=16, max_value=255.0
)

ALL = RecognitionMode(name="all", title="Цифры и русские буквы", side=16, max_value=255.0)

MODES: dict[str, RecognitionMode] = {m.name: m for m in (ALL, DIGITS, LETTERS)}
