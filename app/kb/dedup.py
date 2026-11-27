import unicodedata


def normalize(value: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFKC", value).casefold()
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def fingerprint(question: str, answer: str) -> tuple[str, str]:
    return normalize(question), normalize(answer)
