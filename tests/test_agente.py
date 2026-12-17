# tests/test_agente.py — il ciclo dell'agente: strumenti, tetti, nomi inventati, replay a passi
from datetime import date
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel

from src.agents.loop import run_agent
from src.agents.registry import Tool
from src.llm.replay import (
    Provenienza,
    ReplayProvider,
    RigaArtefatto,
    RispostaRegistrata,
    scrivi_artefatti,
)
from src.llm.types import LLMResponse, Message, ToolCall
from tests.finti import ModelloScriptato, risposta_con_strumento


class ArgomentiEco(BaseModel):
    testo: str


def strumento_eco(eseguiti: list[str]) -> Tool:
    async def esegui(args: ArgomentiEco) -> str:
        eseguiti.append(args.testo)
        return f"eco: {args.testo}"

    return Tool(name="eco", description="ripete il testo", args_model=ArgomentiEco, run=esegui)


DOMANDA = [Message(role="user", content="prova")]
FINALE = LLMResponse(content="fatto", model="finto", cost_usd=Decimal("0.001"))


async def test_chiede_lo_strumento_lo_esegue_poi_risponde():
    eseguiti: list[str] = []
    llm = ModelloScriptato([risposta_con_strumento("eco", {"testo": "ciao"}), FINALE])
    run = await run_agent(
        DOMANDA,
        [strumento_eco(eseguiti)],
        llm,
        chiave="agente:T-1",
        max_steps=4,
        budget_usd=Decimal("1"),
    )
    assert (run.stopped_by, run.reply, run.steps) == ("model", "fatto", 2)
    assert eseguiti == ["ciao"]
    assert llm.chiavi == ["agente:T-1:passo-1", "agente:T-1:passo-2"]
    assert llm.strumenti_visti[0] == ["eco"]


async def test_un_nome_inventato_torna_al_modello_come_errore():
    llm = ModelloScriptato([risposta_con_strumento("ecco", {"testo": "x"}), FINALE])
    run = await run_agent(
        DOMANDA, [strumento_eco([])], llm, chiave="a", max_steps=4, budget_usd=Decimal("1")
    )
    assert run.stopped_by == "model"
    assert run.tool_calls == ["ecco"]


async def test_il_tetto_ai_passi_ferma_il_ciclo_senza_una_risposta():
    llm = ModelloScriptato([risposta_con_strumento("eco", {"testo": "x"}) for _ in range(3)])
    run = await run_agent(
        DOMANDA, [strumento_eco([])], llm, chiave="a", max_steps=3, budget_usd=Decimal("1")
    )
    assert run.stopped_by == "max_steps"
    assert run.steps == 3


async def test_il_budget_ferma_il_ciclo_prima_degli_strumenti():
    eseguiti: list[str] = []
    llm = ModelloScriptato([risposta_con_strumento("eco", {"testo": "x"}, costo="0.10")])
    run = await run_agent(
        DOMANDA, [strumento_eco(eseguiti)], llm, chiave="a", max_steps=5, budget_usd=Decimal("0.05")
    )
    assert run.stopped_by == "budget"
    assert eseguiti == []


async def test_una_traiettoria_registrata_si_rigioca_passo_per_passo(tmp_path: Path):
    def riga(passo: int, risposta: RispostaRegistrata) -> RigaArtefatto:
        return RigaArtefatto(
            chiave=f"agente:Q-03:passo-{passo}",
            risposta=risposta,
            provenienza=Provenienza(
                modello="modello-di-prova",
                data=date(2026, 11, 26),
                prompt="agente_v1",
                impronta_prompt="-",
            ),
        )

    chiamata = ToolCall(id="c1", name="eco", arguments='{"testo": "registrato"}')
    scrivi_artefatti(
        tmp_path / "traiettorie.jsonl",
        [
            riga(1, RispostaRegistrata(content="", tool_calls=[chiamata])),
            riga(2, RispostaRegistrata(content="risposta registrata")),
        ],
    )
    eseguiti: list[str] = []
    run = await run_agent(
        DOMANDA,
        [strumento_eco(eseguiti)],
        ReplayProvider(tmp_path),
        chiave="agente:Q-03",
        max_steps=4,
        budget_usd=Decimal("0"),
    )
    assert (run.stopped_by, run.reply) == ("model", "risposta registrata")
    assert eseguiti == ["registrato"]  # lo strumento gira davvero: il replay è del modello
