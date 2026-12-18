# src/llm/registro.py — quello che il modello dal vivo scrive diventa un artefatto del replay
from collections.abc import Callable
from datetime import date
from pathlib import Path

from src.llm.client import LLMProvider
from src.llm.replay import (
    Provenienza,
    RigaArtefatto,
    RispostaRegistrata,
    leggi_file,
    scrivi_artefatti,
)
from src.llm.types import LLMResponse, Message, ToolSpec, impronta_messaggi


class Registratore:
    """Avvolge il modello dal vivo e tiene ogni risposta come riga di data/generati/.

    È il modo in cui chi ha una chiave rigenera gli artefatti con il suo modello: lo stesso
    comando che in replay li legge, con LLM_PROVIDER=openai li scrive, con la chiave stabile,
    i messaggi interi e la provenienza. Da lì il replay restituisce i suoi.
    """

    def __init__(
        self, llm: LLMProvider, prompt_della_chiave: Callable[[str], str], note: str = ""
    ) -> None:
        self.llm = llm
        self.prompt_della_chiave = prompt_della_chiave  # il nome del prompt, per la provenienza
        self.note = note
        self.righe: dict[str, RigaArtefatto] = {}

    async def complete(
        self,
        messages: list[Message],
        max_tokens: int = 500,
        tools: list[ToolSpec] | None = None,
        *,
        chiave: str,
    ) -> LLMResponse:
        gia = self.righe.get(chiave)
        if gia is not None:  # una chiave, una risposta: la seconda richiesta non si rifà
            return LLMResponse(
                content=gia.risposta.content,
                tool_calls=gia.risposta.tool_calls,
                model=gia.provenienza.modello,
            )
        r = await self.llm.complete(messages, max_tokens, tools, chiave=chiave)
        self.righe[chiave] = RigaArtefatto(
            chiave=chiave,
            risposta=RispostaRegistrata(
                content=r.content,
                tool_calls=r.tool_calls,
                tokens_ingresso=r.tokens_ingresso,
                tokens_uscita=r.tokens_uscita,
            ),
            provenienza=Provenienza(
                modello=r.model,
                data=date.today(),
                prompt=self.prompt_della_chiave(chiave),
                impronta_prompt=impronta_messaggi(messages),
                messaggi=messages,
                note=self.note,
            ),
        )
        return r

    def salva(self, file: Path) -> int:
        """Fonde le righe nuove con quelle del file: a parità di chiave vince la nuova."""
        esistenti = {r.chiave: r for r in leggi_file(file)}
        scrivi_artefatti(file, list((esistenti | self.righe).values()))
        return len(self.righe)
