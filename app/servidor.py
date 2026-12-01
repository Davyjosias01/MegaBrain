"""Página de conversa com o modelo de instruções — extensão da Sprint 6.

Um servidor HTTP mínimo, só com a biblioteca padrão do Python, que:

- carrega um checkpoint do fine-tuning de instruções no nosso ``GPTModel``
  (``checkpoint.carregar_checkpoint``);
- entrega a página ``index.html`` desta pasta;
- responde a ``POST /api/responder`` gerando a resposta **token a token** e
  enviando o texto parcial a cada token, para a página escrever aos poucos.

A geração usa as mesmas peças do projeto: o prompt de ``instrucoes.montar_prompt``
e a seleção de ``geracao.selecionar_proximo_token``. O laço é o de
``geracao.gerar``, reescrito como gerador para poder enviar cada token assim
que ele sai — com temperatura 0, o texto final é igual ao de
``instrucoes.responder``.

Uso, a partir da raiz do repositório::

    uv run python app/servidor.py
    uv run python app/servidor.py --modelo modelos/instrucoes-gpt2.pt --porta 8000

Depois abra http://127.0.0.1:8000 no navegador. O servidor só aceita conexões
da própria máquina.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PASTA_APP = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))

import torch  # noqa: E402

from checkpoint import carregar_checkpoint  # noqa: E402
from geracao import selecionar_proximo_token  # noqa: E402
from instrucoes import ID_PADDING, montar_prompt  # noqa: E402
from tokenizacao import TokenizadorBPE  # noqa: E402

MAX_TOKENS_PERMITIDO = 512
TOP_K = 40                      # usado só quando a temperatura é maior que zero
TAMANHO_MAXIMO_DO_PEDIDO = 64 * 1024


class Assistente:
    """O modelo carregado, o tokenizador e a trava que serializa as gerações."""

    def __init__(self, caminho: Path, dispositivo: str):
        self.caminho = Path(caminho)
        self.dispositivo = dispositivo
        self.modelo, dados = carregar_checkpoint(self.caminho, dispositivo)
        self.tokenizador = TokenizadorBPE()
        self.trava = threading.Lock()   # uma geração por vez: o modelo ocupa a CPU (ou a GPU) inteira
        cfg = self.modelo.cfg
        self.info = {
            "arquivo": self.caminho.name,
            "parametros": sum(p.numel() for p in self.modelo.parameters()),
            "camadas": cfg["n_layers"],
            "dimensao": cfg["emb_dim"],
            "contexto": cfg["context_length"],
            "dispositivo": dispositivo,
            "max_tokens": MAX_TOKENS_PERMITIDO,
            "treino": {k: v for k, v in (dados.get("cfg_treino") or {}).items() if isinstance(v, (str, int, float))},
        }

    @torch.no_grad()
    def gerar_em_fluxo(self, instrucao: str, entrada: str = "", max_tokens: int = 128, temperatura: float = 0.0):
        """Gera a resposta e devolve, a cada token, ``(texto_ate_aqui, motivo)``.

        ``motivo`` é ``None`` enquanto a geração continua e, na última entrega,
        ``"fim"`` (o modelo gerou ``<|endoftext|>``) ou ``"limite"`` (atingiu
        ``max_tokens``).
        """
        ids = self.tokenizador.encode(montar_prompt(instrucao, entrada))
        contexto = self.modelo.cfg["context_length"]
        if len(ids) >= contexto:
            raise ValueError(f"a mensagem tem {len(ids)} tokens e não cabe no contexto de {contexto} do modelo.")
        sequencia = torch.tensor(ids, dtype=torch.long, device=self.dispositivo).unsqueeze(0)
        top_k = TOP_K if temperatura > 0 else None
        gerados: list[int] = []
        motivo = "limite"
        self.modelo.eval()
        for _ in range(max_tokens):
            logits = self.modelo(sequencia[:, -contexto:])[:, -1, :]
            proximo = selecionar_proximo_token(logits, temperatura, top_k)
            if int(proximo) == ID_PADDING:
                motivo = "fim"
                break
            gerados.append(int(proximo))
            sequencia = torch.cat((sequencia, proximo), dim=1)
            # Um caractere acentuado pode ocupar mais de um token: o pedaço incompleto fica de fora até fechar.
            yield self.tokenizador.decode(gerados).rstrip("�"), None
        yield self.tokenizador.decode(gerados).strip(), motivo


def criar_tratador(assistente: Assistente):
    pagina = (PASTA_APP / "index.html").read_bytes()

    class Tratador(BaseHTTPRequestHandler):
        server_version = "MegaBrain"

        def log_message(self, formato, *argumentos):   # uma linha por pedido, sem o endereço do cliente
            print(f"  {self.command} {self.path} -> {argumentos[1] if len(argumentos) > 1 else ''}")

        def _enviar(self, codigo: int, corpo: bytes, tipo: str):
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(corpo)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(corpo)

        def _json(self, codigo: int, dados: dict):
            self._enviar(codigo, json.dumps(dados, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._enviar(200, pagina, "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._json(200, assistente.info)
            else:
                self._json(404, {"erro": "não encontrado"})

        def do_POST(self):
            if self.path != "/api/responder":
                return self._json(404, {"erro": "não encontrado"})
            try:
                tamanho = int(self.headers.get("Content-Length", 0))
                if not 0 < tamanho <= TAMANHO_MAXIMO_DO_PEDIDO:
                    raise ValueError("pedido vazio ou grande demais.")
                pedido = json.loads(self.rfile.read(tamanho).decode("utf-8"))
                instrucao = str(pedido.get("instrucao", "")).strip()
                entrada = str(pedido.get("entrada", "")).strip()
                max_tokens = max(1, min(MAX_TOKENS_PERMITIDO, int(pedido.get("max_tokens", 128))))
                temperatura = max(0.0, min(2.0, float(pedido.get("temperatura", 0.0))))
                if not instrucao:
                    raise ValueError("escreva uma instrução.")
            except (ValueError, TypeError, json.JSONDecodeError) as erro:
                return self._json(400, {"erro": str(erro)})

            if not assistente.trava.acquire(blocking=False):
                return self._json(409, {"erro": "o modelo ainda está respondendo à mensagem anterior."})
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                inicio = time.perf_counter()
                tokens = 0
                try:
                    for texto, motivo in assistente.gerar_em_fluxo(instrucao, entrada, max_tokens, temperatura):
                        linha = {"texto": texto}
                        if motivo is None:
                            tokens += 1
                        else:
                            linha.update(motivo=motivo, tokens=tokens, segundos=round(time.perf_counter() - inicio, 2))
                        self.wfile.write(json.dumps(linha, ensure_ascii=False).encode("utf-8") + b"\n")
                        self.wfile.flush()
                except ValueError as erro:
                    self.wfile.write(json.dumps({"erro": str(erro)}, ensure_ascii=False).encode("utf-8") + b"\n")
                except (BrokenPipeError, ConnectionError):
                    pass                                # a página cancelou: a geração para aqui
            finally:
                assistente.trava.release()

    return Tratador


def main(argumentos: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    analisador = argparse.ArgumentParser(description="Página de conversa com o modelo de instruções.")
    analisador.add_argument("--modelo", default=str(RAIZ / "modelos" / "instrucoes-gpt2.pt"),
                            help="checkpoint do fine-tuning de instruções (padrão: modelos/instrucoes-gpt2.pt)")
    analisador.add_argument("--porta", type=int, default=8000)
    analisador.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    opcoes = analisador.parse_args(argumentos)

    caminho = Path(opcoes.modelo)
    if not caminho.exists():
        print(f"checkpoint não encontrado: {caminho}\n"
              "Treine o modelo (experiments/sprint06-fine-tuning/treinar_instrucoes.py) ou baixe o\n"
              "instrucoes-gpt2.pt do Colab para a pasta modelos/.")
        return 1
    print(f"carregando {caminho.name} em {opcoes.dispositivo}...")
    assistente = Assistente(caminho, opcoes.dispositivo)
    info = assistente.info
    print(f"  {info['parametros']:,} parâmetros, {info['camadas']} blocos, contexto de {info['contexto']} tokens")

    servidor = ThreadingHTTPServer(("127.0.0.1", opcoes.porta), criar_tratador(assistente))
    print(f"página em http://127.0.0.1:{opcoes.porta}  (Ctrl+C para encerrar)")
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nencerrado.")
    finally:
        servidor.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
