# app — página de conversa com o modelo de instruções

Extensão da Sprint 6: uma página web local para conversar com o GPT-2 ajustado para seguir instruções
(`modelos/instrucoes-gpt2.pt`). Não faz parte do enunciado da sprint.

| Arquivo | O que é |
|---|---|
| `servidor.py` | Servidor HTTP feito só com a biblioteca padrão do Python. Carrega o checkpoint no nosso `GPTModel` e gera a resposta token a token |
| `index.html` | A página de chat (HTML, CSS e JavaScript num arquivo só, sem dependências externas) |

## Como usar

A partir da raiz do repositório:

```
uv run python app/servidor.py
```

Depois abra <http://127.0.0.1:8000> no navegador. `Ctrl+C` no terminal encerra o servidor.

Opções:

```
uv run python app/servidor.py --modelo modelos/instrucoes-gpt2.pt --porta 8000 --dispositivo cpu
```

O checkpoint não é versionado. Ele vem de `experiments/sprint06-fine-tuning/treinar_instrucoes.py` ou do
notebook do Colab (baixe o `instrucoes-gpt2.pt` do Drive para a pasta `modelos/`). Qualquer tamanho do GPT-2
funciona: a configuração do modelo está gravada no próprio arquivo.

## O que esperar

- **Escreva em inglês.** É a língua do GPT-2 e dos dados de treino.
- **O modelo não lembra da conversa.** Ele foi treinado com uma instrução por vez (formato Alpaca), então
  cada mensagem é respondida sozinha. A página guarda o histórico só para leitura.
- **"Entrada"** é o texto sobre o qual a instrução age (a frase a reescrever, a palavra a traduzir).
- **Temperatura 0** dá sempre a resposta mais provável; acima de 0, o sorteio usa `top_k = 40`.
- **As respostas têm a forma certa e, muitas vezes, o conteúdo errado**: é o resultado medido na Sprint 6
  (7,5% de respostas idênticas à esperada no conjunto de teste), não um defeito da página.
- O servidor só aceita conexões da própria máquina e atende **uma geração por vez**.

## Como funciona

`POST /api/responder` recebe `{"instrucao", "entrada", "max_tokens", "temperatura"}` e devolve uma linha
JSON por token gerado, com o texto acumulado; a última linha traz o motivo da parada (`fim`, quando o modelo
gerou `<|endoftext|>`, ou `limite`), o número de tokens e o tempo. A página lê essas linhas conforme chegam
e escreve a resposta aos poucos.

A geração reaproveita `instrucoes.montar_prompt` e `geracao.selecionar_proximo_token`. O laço é o de
`geracao.gerar`, reescrito como gerador para entregar cada token assim que ele sai; com temperatura 0, o
texto final é igual ao de `instrucoes.responder`.

`GET /api/info` devolve o nome do arquivo, o número de parâmetros e a configuração do modelo carregado.
