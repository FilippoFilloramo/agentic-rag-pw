# src/lib/chunking.py — il testo in chunk di ~chunk_size caratteri, con sovrapposizione
SEPARATORI = (". ", ".\n", "? ", "! ", "\n\n")


def chunk_spans(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """Dove comincia e dove finisce ogni chunk, come posizioni nel testo.

    Il chunking è a lunghezza fissa, con una sola concessione: se nella seconda metà della
    finestra c'è una fine di frase, si taglia lì invece che a metà parola. Non guarda la
    struttura del documento: un articolo lungo finisce in più chunk, e un chunk può
    cominciare in un articolo e finire nel successivo. È il termine di paragone.

    Le posizioni servono a chi deve sapere da quale articolo comincia un chunk.
    """
    if overlap >= chunk_size:
        raise ValueError("la sovrapposizione deve essere minore della lunghezza del chunk")
    if not text.strip():
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            for sep in SEPARATORI:
                idx = text.rfind(sep, start, end)
                if idx > start + chunk_size // 2:
                    end = idx + len(sep)
                    break
        if text[start:end].strip():
            spans.append((start, min(end, len(text))))
        if end >= len(text):
            break
        start = end - overlap
    return spans


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """I chunk come testo, senza gli spazi ai bordi."""
    return [text[a:b].strip() for a, b in chunk_spans(text, chunk_size, overlap)]
