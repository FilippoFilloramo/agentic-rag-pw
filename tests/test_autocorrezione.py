# tests/test_autocorrezione.py — CRAG e Self-RAG: i due giudizi, il tetto, la traccia
from src.llm.types import LLMResponse, Message, ToolSpec
from src.services.autocorrezione import (
    MAX_TENTATIVI,
    Traccia,
    afferma,
    astensione_corretta,
    righe_json,
    rispondi_con_controlli,
)
from src.services.rag_service import RIFIUTO
from src.services.retrieval_service import RetrievalResult


class Copione:
    """Un modello finto che risponde per tipo di chiamata (il prefisso della chiave)."""

    def __init__(self, **risposte: list[str]) -> None:
        self.risposte = {k: list(v) for k, v in risposte.items()}
        self.chiavi: list[str] = []

    async def complete(
        self,
        messages: list[Message],
        max_tokens: int = 500,
        tools: list[ToolSpec] | None = None,
        *,
        chiave: str,
    ) -> LLMResponse:
        self.chiavi.append(chiave)
        coda = self.risposte[chiave.split(":")[0]]
        return LLMResponse(content=coda.pop(0) if len(coda) > 1 else coda[0], model="finto")

    def tipi(self) -> list[str]:
        return [c.split(":")[0] for c in self.chiavi]


def chunk(i: int) -> RetrievalResult:
    return RetrievalResult(chunk_id=f"p{i}", document_id=None, content=f"testo {i}", similarity=0)


class Recupero:
    def __init__(self) -> None:
        self.domande: list[str] = []

    async def __call__(self, domanda: str) -> list[RetrievalResult]:
        self.domande.append(domanda)
        return [chunk(1), chunk(2), chunk(3)]


TUTTI_NO = "\n".join(f'{{"n": {i}, "pertinente": false}}' for i in (1, 2, 3))
UNO_SI = (
    '{"n": 1, "pertinente": true}\n{"n": 2, "pertinente": false}\n{"n": 3, "pertinente": false}'
)


async def controlla(llm: Copione, recupero: Recupero, variante: str = "v1") -> tuple[str, Traccia]:
    return await rispondi_con_controlli(
        "la domanda?", recupero, llm, "prompt", chiave_domanda="cfg:X-01", variante=variante
    )


async def test_se_crag_scarta_tutto_ci_si_astiene_senza_generare():
    llm = Copione(crag=[TUTTI_NO])
    testo, traccia = await controlla(llm, Recupero())
    assert testo == RIFIUTO
    assert traccia.esito == "nessun chunk pertinente"
    assert llm.tipi() == ["crag"]


async def test_una_risposta_fondata_si_consegna_al_primo_tentativo():
    llm = Copione(
        crag=[UNO_SI], risposta_controllata=["Sì [fonte-1]."], fondatezza=['{"fondata": true}']
    )
    testo, traccia = await controlla(llm, Recupero())
    assert testo == "Sì [fonte-1]."
    assert (traccia.esito, traccia.tentativi, traccia.chunks_tenuti) == ("fondata", 1, [1])


async def test_una_risposta_mai_fondata_si_ferma_al_tetto_e_si_astiene():
    llm = Copione(
        crag=[UNO_SI],
        risposta_controllata=["Inventata."],
        fondatezza=['{"fondata": false, "motivo": "manca la soglia"}'],
        riformula=["la domanda riformulata"],
    )
    recupero = Recupero()
    testo, traccia = await controlla(llm, recupero)
    assert testo == RIFIUTO
    assert (traccia.esito, traccia.tentativi) == ("non fondata", MAX_TENTATIVI)
    # si riformula una volta sola, e la riformulata serve a cercare
    assert recupero.domande == ["la domanda?", "la domanda riformulata"]
    assert llm.tipi().count("riformula") == MAX_TENTATIVI - 1


async def test_se_il_generatore_si_astiene_non_serve_il_giudice():
    llm = Copione(crag=[UNO_SI], risposta_controllata=[RIFIUTO])
    testo, traccia = await controlla(llm, Recupero())
    assert traccia.esito == "astenuta dal generatore"
    assert "fondatezza" not in llm.tipi()


async def test_nel_dubbio_crag_tiene_e_il_giudice_non_boccia():
    llm = Copione(
        crag=["un testo senza righe JSON"],
        risposta_controllata=["Risposta [fonte-1]."],
        fondatezza=["non so"],
    )
    testo, traccia = await controlla(llm, Recupero())
    assert traccia.chunks_tenuti == [3]
    assert traccia.verdetti == [{"fondata": True, "motivo": "giudizio non leggibile"}]


async def test_il_giudizio_di_crag_non_dipende_dal_prompt_del_generatore():
    """Due prompt del generatore, gli stessi chunk: la chiave di CRAG è la stessa, quindi il
    giudizio registrato è lo stesso, e il confronto fra i due prompt cambia una cosa sola."""
    uno, due = Copione(crag=[TUTTI_NO]), Copione(crag=[TUTTI_NO])
    await controlla(uno, Recupero(), variante="con_la_frase")
    await controlla(due, Recupero(), variante="senza_la_frase")
    assert uno.chiavi == due.chiavi


def test_le_righe_json_dentro_una_risposta():
    testo = 'Ecco:\n{"n": 1, "pertinente": true}\n```\n{"n": 2}\nrumore {non json}'
    assert righe_json(testo) == [{"n": 1, "pertinente": True}, {"n": 2}]


A_04 = "complessivamente pari o superiore a 500 euro"


def test_correggere_la_premessa_e_una_risposta_corretta():
    corregge = (
        "La norma non parla di 500 euro. L'art. 49 vieta il trasferimento di contante quando il "
        "valore è complessivamente pari o superiore a 3.000 euro [fonte-1]."
    )
    assert not afferma(corregge, A_04)
    assert astensione_corretta(corregge, False, A_04)


def test_affermare_cio_che_il_corpus_non_ha_e_un_errore():
    asseconda = "Il divieto scatta quando il valore è complessivamente pari o superiore a 500 euro."
    assert afferma(asseconda, A_04)
    assert not astensione_corretta(asseconda, False, A_04)


def test_nominare_cio_che_manca_per_negarlo_non_e_affermarlo():
    nega = "Nessuna norma riguarda le criptovalute. Il limite al contante è di 3.000 euro."
    assert not afferma(nega, "criptovalut")
    assert astensione_corretta(nega, False, "criptovalut")
    assert not astensione_corretta(
        "Le criptovalute hanno un limite di 1.000 euro.", False, "criptovalut"
    )


def test_l_astensione_con_la_frase_o_a_parole_e_sempre_corretta():
    assert astensione_corretta(RIFIUTO, True, "criptovalut")
    assert astensione_corretta("I chunk non contengono regole su questo.", False, "criptovalut")
    # senza il campo assente resta solo l'astensione: una risposta qualunque non passa
    assert not astensione_corretta("Il limite è di 1.000 euro.", False, None)
