"""Treinamento e avaliação do GPT — Sprint 5 (Capítulo 5 do livro-texto).

Avaliação quantitativa do modelo pela perda de entropia cruzada (seção 5.1).

O modelo devolve, para cada posição da entrada, ``V`` logits — uma pontuação
para cada token do vocabulário ser o próximo. A tarefa é prever o token
seguinte, que é exatamente o alvo produzido pela janela deslizante da Sprint 2
(a entrada deslocada de uma posição).

A **entropia cruzada** mede o quanto essa previsão erra: para cada posição,
transforma os logits em probabilidades com softmax e toma ``-log`` da
probabilidade atribuída ao token correto. A perda do lote é a média desse valor
sobre todas as ``b · L`` posições::

    logits (b, L, V) -> flatten -> (b·L, V)
    alvos  (b, L)    -> flatten -> (b·L,)
    perda = média( -log softmax(logits)[alvo] )

Um modelo que acerta com certeza tem perda 0. Um modelo que distribui a
probabilidade uniformemente entre os ``V`` tokens tem perda ``ln(V)`` — para o
vocabulário do GPT-2, ``ln(50257) ≈ 10,82``. É perto disso que um modelo recém
inicializado começa.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from geracao import gerar, ids_para_texto, texto_para_ids
from tokenizacao import TokenizadorBPE

__all__ = [
    "perda_do_lote",
    "perda_do_loader",
    "perplexidade",
    "avaliar_modelo",
    "treinar_modelo",
    "fator_da_taxa",
    "gerar_amostra",
    "ConfigTreinamento",
]


def perda_do_lote(
    entrada: torch.Tensor,
    alvo: torch.Tensor,
    modelo: nn.Module,
    dispositivo: torch.device | str,
) -> torch.Tensor:
    """Perda de entropia cruzada de um lote — ``calc_loss_batch`` da seção 5.1.

    ``entrada`` e ``alvo`` têm forma ``(b, L)`` com token IDs. Devolve um tensor
    escalar ainda ligado ao grafo de computação, para que o laço de treinamento
    possa chamar ``backward()`` sobre ele.
    """
    entrada = entrada.to(dispositivo)
    alvo = alvo.to(dispositivo)
    logits = modelo(entrada)  # (b, L, V)
    return F.cross_entropy(logits.flatten(0, 1), alvo.flatten())


def perda_do_loader(
    loader,
    modelo: nn.Module,
    dispositivo: torch.device | str,
    num_lotes: int | None = None,
) -> float:
    """Perda média sobre os lotes de um DataLoader — ``calc_loss_loader`` da seção 5.1.

    Usada para avaliar o modelo nos conjuntos de treinamento e de validação.
    Roda em modo de avaliação (sem dropout) e sem calcular gradientes; o modo
    anterior do modelo é restaurado ao final.

    ``num_lotes`` limita a avaliação aos primeiros lotes, o que torna a
    avaliação periódica durante o treinamento mais barata. Se for maior que o
    número de lotes disponíveis, todos são usados. Um loader vazio devolve
    ``nan``, já que não há média a calcular.
    """
    total_lotes = len(loader)
    if total_lotes == 0:
        return float("nan")
    num_lotes = total_lotes if num_lotes is None else min(num_lotes, total_lotes)

    estava_treinando = modelo.training
    modelo.eval()
    soma = 0.0
    try:
        with torch.no_grad():
            for i, (entrada, alvo) in enumerate(loader):
                if i >= num_lotes:
                    break
                soma += perda_do_lote(entrada, alvo, modelo, dispositivo).item()
    finally:
        modelo.train(estava_treinando)
    return soma / num_lotes


def perplexidade(perda: float | torch.Tensor) -> float:
    """Perplexidade correspondente a uma perda de entropia cruzada — seção 5.1.

    ``perplexidade = exp(perda)``. É a mesma informação da perda, numa escala
    mais fácil de interpretar: o número efetivo de tokens entre os quais o
    modelo está "em dúvida" a cada previsão. Um modelo que espalha a
    probabilidade uniformemente pelo vocabulário tem perplexidade igual a ``V``
    (50.257 no GPT-2); um modelo perfeito tem perplexidade 1.
    """
    return math.exp(float(perda))


# --- Sprint 5: rotina de treinamento (seção 5.2) ------------------------------
def avaliar_modelo(
    modelo: nn.Module,
    loader_treino,
    loader_validacao,
    dispositivo: torch.device | str,
    num_lotes: int | None = None,
) -> tuple[float, float]:
    """Perdas de treinamento e de validação — ``evaluate_model`` da seção 5.2."""
    perda_treino = perda_do_loader(loader_treino, modelo, dispositivo, num_lotes)
    perda_validacao = perda_do_loader(loader_validacao, modelo, dispositivo, num_lotes)
    return perda_treino, perda_validacao


def fator_da_taxa(
    passo: int,
    total_passos: int,
    passos_aquecimento: int = 0,
    decaimento_cosseno: bool = False,
    fracao_minima: float = 0.0,
) -> float:
    """Fração da taxa de aprendizado máxima a usar no ``passo`` — Apêndice D do livro.

    Duas fases, ambas opcionais:

    - **aquecimento linear**: nos primeiros ``passos_aquecimento`` passos a taxa
      sobe em linha reta até a máxima. No começo os pesos da parte nova do
      modelo (ou o estado do otimizador) ainda não estão ajustados, e passos
      grandes desestabilizam o treino;
    - **decaimento cosseno**: depois do aquecimento, a taxa desce pela metade de
      uma onda cosseno, da máxima até ``fracao_minima`` dela no último passo.
      Passos menores no fim permitem ajustes finos em vez de oscilar em torno
      do mínimo.

    Sem aquecimento e sem decaimento devolve sempre 1,0: a taxa constante das
    Sprints 5 e 6.
    """
    if passos_aquecimento > 0 and passo < passos_aquecimento:
        return (passo + 1) / passos_aquecimento
    if not decaimento_cosseno:
        return 1.0
    restantes = max(1, total_passos - passos_aquecimento - 1)
    progresso = min(1.0, (passo - passos_aquecimento) / restantes)
    return fracao_minima + (1.0 - fracao_minima) * 0.5 * (1.0 + math.cos(math.pi * progresso))


def treinar_modelo(
    modelo: nn.Module,
    loader_treino,
    loader_validacao,
    otimizador: torch.optim.Optimizer,
    dispositivo: torch.device | str,
    num_epocas: int,
    frequencia_avaliacao: int = 5,
    lotes_avaliacao: int | None = 5,
    contexto_inicial: str | None = None,
    tokenizador=None,
    tokens_amostra: int = 50,
    passos_aquecimento: int = 0,
    decaimento_cosseno: bool = False,
    fracao_minima: float = 0.0,
    corte_gradiente: float | None = None,
    passos_acumulacao: int = 1,
) -> dict[str, list]:
    """Laço de treinamento do GPT — ``train_model_simple`` da seção 5.2.

    Para cada época e cada lote de treinamento:

    1. ``otimizador.zero_grad()`` — zera os gradientes do passo anterior;
    2. ``perda_do_lote`` — passagem direta e entropia cruzada;
    3. ``perda.backward()`` — retropropagação: gradiente da perda em cada peso;
    4. ``otimizador.step()`` — atualiza os pesos na direção que reduz a perda.

    A cada ``frequencia_avaliacao`` passos, as perdas de treinamento e de
    validação são medidas em ``lotes_avaliacao`` lotes e registradas, junto com
    o número de tokens já vistos — é esse histórico que mostra se o modelo está
    aprendendo e quando começa o sobreajuste.

    Se ``contexto_inicial`` for dado, ao fim de cada época o modelo gera
    ``tokens_amostra`` tokens a partir dele (``gerar_amostra``, greedy). Usar
    sempre o mesmo contexto torna as amostras comparáveis entre épocas.

    Técnicas do Apêndice D, todas desligadas por padrão (com os valores
    padrão o laço é exatamente o da seção 5.2):

    - ``passos_aquecimento``, ``decaimento_cosseno``, ``fracao_minima``: a taxa
      de aprendizado varia ao longo do treino (``fator_da_taxa``). A taxa
      máxima é a que o otimizador tinha ao entrar na função;
    - ``corte_gradiente``: se a norma do gradiente passar desse valor, ele é
      reduzido para essa norma antes da atualização (``clip_grad_norm_``), o
      que impede que um lote atípico dê um passo grande demais;
    - ``passos_acumulacao``: soma os gradientes de ``n`` lotes antes de
      atualizar os pesos. Equivale a treinar com um lote ``n`` vezes maior sem
      gastar a memória dele: a atualização fica menos ruidosa, e há ``n`` vezes
      menos atualizações por época.

    ``passo`` continua contando **lotes**, com ou sem acumulação, para que os
    históricos sejam comparáveis.

    Returns:
        ``{"passo", "epoca", "tokens_vistos", "perda_treino", "perda_validacao",
        "taxa_aprendizado"}``, listas alinhadas, uma entrada por avaliação; e
        ``"amostras"``, uma entrada por época (vazia se não houver
        ``contexto_inicial``).
    """
    if passos_acumulacao < 1:
        raise ValueError("passos_acumulacao deve ser pelo menos 1.")
    historico: dict[str, list] = {
        "passo": [],
        "epoca": [],
        "tokens_vistos": [],
        "perda_treino": [],
        "perda_validacao": [],
        "taxa_aprendizado": [],
        "amostras": [],
    }
    tokens_vistos = 0
    passo = -1
    lotes_por_epoca = len(loader_treino)
    total_passos = num_epocas * lotes_por_epoca
    taxas_maximas = [grupo["lr"] for grupo in otimizador.param_groups]
    treinaveis = [p for p in modelo.parameters() if p.requires_grad]

    for epoca in range(1, num_epocas + 1):
        modelo.train()
        otimizador.zero_grad()
        for indice, (entrada, alvo) in enumerate(loader_treino):
            passo += 1
            fator = fator_da_taxa(passo, total_passos, passos_aquecimento, decaimento_cosseno, fracao_minima)
            for grupo, taxa_maxima in zip(otimizador.param_groups, taxas_maximas):
                grupo["lr"] = taxa_maxima * fator

            perda = perda_do_lote(entrada, alvo, modelo, dispositivo)
            (perda / passos_acumulacao).backward()   # os gradientes dos lotes se somam até a atualização
            tokens_vistos += entrada.numel()

            # Atualiza a cada `passos_acumulacao` lotes e no último lote da época, para não perder o resto.
            if (indice + 1) % passos_acumulacao == 0 or indice + 1 == lotes_por_epoca:
                if corte_gradiente is not None:
                    torch.nn.utils.clip_grad_norm_(treinaveis, max_norm=corte_gradiente)
                otimizador.step()
                otimizador.zero_grad()

            if passo % frequencia_avaliacao == 0:
                perda_treino, perda_validacao = avaliar_modelo(
                    modelo, loader_treino, loader_validacao, dispositivo, lotes_avaliacao
                )
                historico["passo"].append(passo)
                historico["epoca"].append(epoca)
                historico["tokens_vistos"].append(tokens_vistos)
                historico["perda_treino"].append(perda_treino)
                historico["perda_validacao"].append(perda_validacao)
                historico["taxa_aprendizado"].append(otimizador.param_groups[0]["lr"])
                print(
                    f"  época {epoca:>3} | passo {passo:>5} | "
                    f"perda treino {perda_treino:.3f} | perda validação {perda_validacao:.3f}"
                )

        if contexto_inicial is not None:
            amostra = gerar_amostra(
                modelo, contexto_inicial, dispositivo, tokenizador, tokens_amostra
            )
            historico["amostras"].append(amostra)
            print(f"  amostra (época {epoca}): {amostra!r}")
    for grupo, taxa_maxima in zip(otimizador.param_groups, taxas_maximas):
        grupo["lr"] = taxa_maxima                    # devolve o otimizador com a taxa que ele tinha
    return historico


def gerar_amostra(
    modelo: nn.Module,
    contexto_inicial: str,
    dispositivo: torch.device | str,
    tokenizador=None,
    max_novos_tokens: int = 50,
) -> str:
    """Gera texto greedy a partir de ``contexto_inicial`` — ``generate_and_print_sample``.

    Coloca o modelo em ``eval()`` (sem dropout) para gerar e restaura o modo
    anterior ao final, para não interferir no treinamento.
    """
    tokenizador = tokenizador or TokenizadorBPE()
    estava_treinando = modelo.training
    modelo.eval()
    try:
        ids = texto_para_ids(contexto_inicial, tokenizador).to(dispositivo)
        with torch.no_grad():
            saida = gerar(
                modelo, ids, max_novos_tokens=max_novos_tokens,
                tamanho_contexto=modelo.cfg["context_length"], temperatura=0.0,
            )
    finally:
        modelo.train(estava_treinando)
    return ids_para_texto(saida, tokenizador)


# --- Sprint 5: registro da configuração do treinamento -----------------------
@dataclass
class ConfigTreinamento:
    """Parâmetros de um treinamento, registrados para reprodução.

    Os valores padrão são os da seção 5.2 do livro. A configuração da
    arquitetura (``vocab_size``, ``emb_dim``…) fica no dicionário do modelo
    (``config_gpt2``); esta classe guarda o que é do *treinamento*.
    """

    num_epocas: int = 10
    batch_size: int = 2
    max_length: int = 256
    stride: int = 256
    proporcao_treino: float = 0.9
    otimizador: str = "AdamW"
    taxa_aprendizado: float = 4e-4
    weight_decay: float = 0.1
    frequencia_avaliacao: int = 5
    lotes_avaliacao: int = 5
    semente: int = 123
    dispositivo: str = "cpu"
    corpus: str = "sprints/the-verdict.txt"

    def para_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def de_dict(cls, dados: dict) -> "ConfigTreinamento":
        """Reconstrói a configuração, rejeitando campos desconhecidos."""
        conhecidos = {f.name for f in fields(cls)}
        desconhecidos = set(dados) - conhecidos
        if desconhecidos:
            raise ValueError(f"campos desconhecidos: {sorted(desconhecidos)}")
        return cls(**dados)

    def salvar_json(self, caminho: Path | str) -> None:
        Path(caminho).write_text(
            json.dumps(self.para_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def carregar_json(cls, caminho: Path | str) -> "ConfigTreinamento":
        return cls.de_dict(json.loads(Path(caminho).read_text(encoding="utf-8")))

    def criar_otimizador(self, modelo: nn.Module) -> torch.optim.Optimizer:
        """Instancia o otimizador registrado, com a taxa e o weight decay da configuração."""
        classe = getattr(torch.optim, self.otimizador)
        return classe(modelo.parameters(), lr=self.taxa_aprendizado, weight_decay=self.weight_decay)
