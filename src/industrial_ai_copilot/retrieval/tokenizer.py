import re
import unicodedata

TOKEN_PATTERN = re.compile(r"[^\W_]+(?:[-_./][^\W_]+)*")


def tokenize(text: str) -> list[str]:
    """Convert text into normalized lexical search terms."""

    text = unicodedata.normalize("NFC", text)
    text = text.casefold()

    return TOKEN_PATTERN.findall(text)
