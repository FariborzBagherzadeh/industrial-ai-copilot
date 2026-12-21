import re
import unicodedata


def clean_text(text: str) -> str:
    """Normalize Unicode and whitespace."""

    text = unicodedata.normalize("NFC", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()
