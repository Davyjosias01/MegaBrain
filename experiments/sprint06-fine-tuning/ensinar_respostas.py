"""Ensina respostas específicas ao modelo de instruções — extensão da Sprint 6.

Parte de um modelo já ajustado para instruções e faz um fine-tuning curto com
alguns pares pergunta → resposta novos. Depois do treino, é o **modelo** que
gera a resposta, token a token: não há tabela de respostas prontas em lugar
nenhum.

É o mesmo mecanismo do Capítulo 7, aplicado a poucos exemplos:

- cada pergunta é escrita de várias formas (``perguntas``), para o modelo
  associar a resposta ao pedido e não a uma sequência exata de palavras;
- cada forma é repetida ``--repeticoes`` vezes no treino, porque um exemplo
  visto uma vez entre centenas de outros não muda o modelo;
- os exemplos novos são misturados com ``--exemplos-do-livro`` exemplos da
  base original, para o modelo não esquecer o que já sabia.

O que isto é e o que não é: o modelo **memoriza** essas respostas. Ele não
passa a "saber" o assunto — uma pergunta diferente sobre o mesmo tema continua
sem resposta certa. O script mede as duas coisas: se as perguntas ensinadas e
as formas guardadas para teste (``teste``, que não entram no treino) são
respondidas, e se as respostas da base original pioraram.

Arquivo de exemplos (``--exemplos``), em inglês::

    [
      {"perguntas": ["Who are you?", "What is your name?"],
       "teste": ["Tell me who you are."],
       "entrada": "",
       "resposta": "I am MegaBrain, a GPT-2 model built from scratch at UNOESC."}
    ]

Uso, a partir da raiz do repositório::

    uv run python experiments/sprint06-fine-tuning/ensinar_respostas.py
    uv run python experiments/sprint06-fine-tuning/ensinar_respostas.py \
        --modelo modelos/instrucoes-medium.pt --saida modelos/instrucoes-medium-ensinado.pt
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

import torch  # noqa: E402

from checkpoint import carregar_checkpoint, salvar_checkpoint  # noqa: E402
from instrucoes import (  # noqa: E402
    avaliar_respostas,
    correspondencia_exata,
    criar_loaders_instrucoes,
    definir_treinaveis,
    preparar_instrucoes,
    responder,
)
from tokenizacao import TokenizadorBPE  # noqa: E402
from treinamento import treinar_modelo  # noqa: E402

EXEMPLOS_PADRAO = RAIZ / "sprints" / "dados" / "instrucoes" / "respostas-ensinadas-exemplo.json"


def carregar_respostas(caminho: Path) -> list[dict]:
    """Lê e confere o arquivo de respostas a ensinar."""
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    if not isinstance(dados, list) or not dados:
        raise ValueError("o arquivo deve ser uma lista com pelo menos um item.")
    for i, item in enumerate(dados):
        perguntas = item.get("perguntas")
        if not isinstance(perguntas, list) or not perguntas or not all(isinstance(p, str) and p.strip() for p in perguntas):
            raise ValueError(f"item {i}: 'perguntas' deve ser uma lista de textos.")
        if not isinstance(item.get("resposta"), str) or not item["resposta"].strip():
            raise ValueError(f"item {i}: falta a 'resposta'.")
        repetidas = set(map(str.lower, perguntas)) & set(map(str.lower, item.get("teste", [])))
        if repetidas:
            raise ValueError(f"item {i}: perguntas de 'teste' não podem estar em 'perguntas': {sorted(repetidas)}")
    return dados


def montar_treino(respostas: list[dict], livro: list[dict], repeticoes: int, exemplos_do_livro: int, semente: int):
    """Exemplos novos (cada forma da pergunta repetida) misturados a uma amostra da base original."""
    novos = [
        {"instruction": pergunta.strip(), "input": item.get("entrada", "").strip(), "output": item["resposta"].strip()}
        for item in respostas for pergunta in item["perguntas"]
    ]
    sorteio = random.Random(semente)
    amostra = sorteio.sample(livro, min(exemplos_do_livro, len(livro)))
    treino = novos * repeticoes + amostra
    sorteio.shuffle(treino)
    return treino, len(novos), len(amostra)


def medir(modelo, tokenizador, respostas: list[dict], teste_do_livro: list[dict], dispositivo: str) -> dict:
    """Respostas às perguntas ensinadas, às guardadas para teste e a uma amostra da base original."""
    def acertos(campo):
        pares = [(p, item) for item in respostas for p in item.get(campo, [])]
        saidas = [responder(p, modelo, tokenizador, entrada=item.get("entrada", ""), dispositivo=dispositivo,
                            max_novos_tokens=64) for p, item in pares]
        certos = sum(correspondencia_exata(s, item["resposta"]) for s, (_, item) in zip(saidas, pares))
        return certos, len(pares), [(p, s) for (p, _), s in zip(pares, saidas)]

    ensinadas = acertos("perguntas")
    guardadas = acertos("teste")
    do_livro = [responder(e, modelo, tokenizador, dispositivo=dispositivo, max_novos_tokens=48) for e in teste_do_livro]
    return {"ensinadas": ensinadas, "guardadas": guardadas,
            "livro": avaliar_respostas(list(zip(do_livro, [e["output"] for e in teste_do_livro])))}


def relatar(titulo: str, medida: dict) -> None:
    certas, total, _ = medida["ensinadas"]
    print(f"{titulo}")
    print(f"  perguntas ensinadas respondidas como esperado : {certas} de {total}")
    certas, total, respostas = medida["guardadas"]
    if total:
        print(f"  formas guardadas para teste (fora do treino)  : {certas} de {total}")
        for pergunta, resposta in respostas:
            print(f"    {pergunta!r} -> {resposta!r}")
    livro = medida["livro"]
    print(f"  base original ({livro['exemplos']} exemplos de teste)         : "
          f"{livro['correspondencia_exata']:.1%} idênticas, F1 de palavras {livro['f1_de_palavras']:.3f}")


def main(argumentos: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(description="Ensina respostas específicas ao modelo de instruções.")
    a.add_argument("--modelo", default=str(RAIZ / "modelos" / "instrucoes-gpt2.pt"), help="checkpoint de partida")
    a.add_argument("--exemplos", default=str(EXEMPLOS_PADRAO), help="arquivo .json com as respostas a ensinar")
    a.add_argument("--saida", default=None, help="checkpoint gerado (padrão: <modelo>-ensinado.pt)")
    a.add_argument("--repeticoes", type=int, default=5, help="vezes que cada forma da pergunta entra no treino")
    a.add_argument("--exemplos-do-livro", type=int, default=200, help="exemplos da base original misturados")
    a.add_argument("--epocas", type=int, default=2)
    a.add_argument("--blocos", type=int, default=6, help="últimos blocos treináveis; 0 = modelo inteiro")
    a.add_argument("--taxa", type=float, default=5e-5)
    a.add_argument("--lote", type=int, default=8)
    a.add_argument("--teste-do-livro", type=int, default=30, help="exemplos de teste da base original a reavaliar")
    a.add_argument("--semente", type=int, default=123)
    a.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    o = a.parse_args(argumentos)

    partida = Path(o.modelo)
    saida = Path(o.saida) if o.saida else partida.with_name(partida.stem + "-ensinado.pt")
    if saida.resolve() == partida.resolve():
        raise SystemExit("a saída não pode ser o próprio checkpoint de partida.")
    respostas = carregar_respostas(Path(o.exemplos))
    tokenizador = TokenizadorBPE()
    treino_livro, validacao, teste = preparar_instrucoes()
    treino, n_novos, n_livro = montar_treino(respostas, treino_livro, o.repeticoes, o.exemplos_do_livro, o.semente)

    print(f"partida : {partida.name} ({o.dispositivo})")
    modelo, dados = carregar_checkpoint(partida, o.dispositivo)
    treinaveis, total = definir_treinaveis(modelo, o.blocos or None)
    print(f"treino  : {n_novos} formas de pergunta x {o.repeticoes} repetições + {n_livro} exemplos do livro "
          f"= {len(treino)} exemplos, {o.epocas} épocas")
    print(f"modelo  : {treinaveis:,} parâmetros treináveis de {total:,}\n")

    amostra_teste = teste[:o.teste_do_livro]
    antes = medir(modelo, tokenizador, respostas, amostra_teste, o.dispositivo)
    relatar("ANTES", antes)

    torch.manual_seed(o.semente)
    lt, lv, _ = criar_loaders_instrucoes(treino, validacao, teste, tokenizador, batch_size=o.lote,
                                         max_length=modelo.cfg["context_length"], semente=o.semente)
    otimizador = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=o.taxa, weight_decay=0.1)
    inicio = time.perf_counter()
    print()
    historico = treinar_modelo(modelo, lt, lv, otimizador, o.dispositivo, num_epocas=o.epocas,
                               frequencia_avaliacao=max(1, len(lt) // 3), lotes_avaliacao=5,
                               passos_aquecimento=min(10, len(lt) // 2), decaimento_cosseno=True,
                               fracao_minima=0.1, corte_gradiente=1.0)
    print(f"\ntreino em {(time.perf_counter() - inicio) / 60:.1f} min\n")

    modelo.eval()
    depois = medir(modelo, tokenizador, respostas, amostra_teste, o.dispositivo)
    relatar("DEPOIS", depois)

    cfg_treino = dict(dados.get("cfg_treino") or {})
    cfg_treino.update(respostas_ensinadas=Path(o.exemplos).name, partida=partida.name)
    salvar_checkpoint(saida, modelo, cfg_treino=cfg_treino, historico=historico)
    print(f"\nmodelo salvo em {saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
