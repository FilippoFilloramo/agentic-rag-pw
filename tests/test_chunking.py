# tests/test_chunking.py — il chunking fisso, e la vista che ne esce sul corpus vero
import pytest

from src.db.models import Document
from src.lib.chunking import chunk_spans, chunk_text
from src.lib.corpus import carica_articoli
from src.services.ingest_service import chunks_fixed
from tests.conftest import PUBBLICO, RISERVATO, copia


def test_un_testo_vuoto_non_produce_chunks():
    assert chunk_text("", 1000, 200) == []
    assert chunk_text("   \n\n  ", 1000, 200) == []


def test_un_testo_corto_e_un_chunk_solo():
    assert chunk_text("Art. 1. Breve.", 1000, 200) == ["Art. 1. Breve."]


def test_i_chunks_non_superano_la_lunghezza_e_si_sovrappongono():
    testo = " ".join(f"Frase numero {i} del decreto di prova." for i in range(400))
    spans = chunk_spans(testo, 300, 60)
    assert len(spans) > 10
    assert all(fine - inizio <= 300 for inizio, fine in spans)
    for (_, fine_prima), (inizio_dopo, _) in zip(spans, spans[1:], strict=False):
        assert inizio_dopo < fine_prima  # la sovrapposizione c'è
    assert spans[-1][1] == len(testo)  # e la fine del testo non si perde


def test_il_chunk_si_chiude_alla_fine_di_una_frase_quando_c_e():
    testo = "a" * 600 + ". " + "b" * 600
    primo = chunk_text(testo, 1000, 200)[0]
    assert primo.endswith(".")


def test_una_sovrapposizione_non_minore_della_lunghezza_e_un_errore():
    with pytest.raises(ValueError):
        chunk_spans("testo", 100, 100)


def test_la_vista_fixed_del_corpus_e_sempre_la_stessa():
    """Il numero dei chunk discende da CHUNK_SIZE e CHUNK_OVERLAP dichiarati, e basta: due
    costruzioni danno gli stessi id e gli stessi testi."""
    articoli = carica_articoli()
    documenti = [
        Document(
            id=a.id,
            sigla=a.sigla,
            ordine=i,
            documento=a.documento,
            eid=a.eid,
            numero=a.numero,
            rubrica=a.rubrica,
            percorso=a.percorso,
            commi=[],
            testo=a.testo,
            visibility="public",
        )
        for i, a in enumerate(articoli)
    ]
    prima = chunks_fixed(documenti, 1000, 200)
    seconda = chunks_fixed(list(reversed(documenti)), 1000, 200)  # l'ordine conta per «ordine»
    assert [(f.id, f.content) for f in prima] == [(f.id, f.content) for f in seconda]
    assert len(prima) == 1881
    assert prima[0].id == "fixed:tub:00000"
    assert all(f.metadata["articoli"] for f in prima)
    # gli abrogati e gli articoli senza testo non entrano
    assert all("ARTICOLO ABROGATO" not in f.content for f in prima)


def test_un_chunk_non_mette_insieme_livelli_diversi():
    chunks = chunks_fixed([copia(PUBBLICO), copia(RISERVATO)], 1000, 200)
    assert [f.visibility for f in chunks] == ["public", "compliance_only"]
    assert "riservata" not in chunks[0].content
