# MegaBrain — Construção de um Large Language Model *From Scratch*

Projeto Integrador da disciplina de **Inteligência Artificial e Sistemas Inteligentes**, do curso de
**Engenharia de Computação** da **Universidade do Oeste de Santa Catarina (UNOESC)** — Campus de Joaçaba.

| | |
|---|---|
| **Componente curricular** | Inteligência Artificial e Sistemas Inteligentes |
| **Professor** | Kleyton Hoffmann |
| **Período letivo** | 2026/2 |
| **Avaliação** | Compõe a nota A1/1 do componente |
| **Referência principal** | RASCHKA, Sebastian. *Build a Large Language Model (From Scratch)*. Manning Publications |

---

## Sobre o projeto

Este repositório acompanha a construção **incremental e do zero** de um Large Language Model (LLM)
baseado na arquitetura *Transformer*, ao longo de todo o semestre letivo.

A premissa central do projeto é **não utilizar modelos prontos nem serviços de API**. Em vez de
consumir um LLM já treinado, cada componente computacional do modelo é implementado, testado e
analisado individualmente — do tokenizador até o laço de treinamento — de modo que o funcionamento
interno de um modelo generativo deixe de ser uma caixa-preta.

O objetivo **não** é produzir um modelo competitivo com sistemas comerciais de larga escala. O modelo
final terá dimensões compatíveis com os recursos computacionais disponíveis, e o valor da entrega está
na compreensão arquitetural, na qualidade da implementação, na experimentação conduzida e na análise
crítica dos resultados obtidos.

O projeto é desenvolvido em dupla, mas parte das avaliações (quizzes e arguição) ocorre individualmente.

### Equipe

| Integrante | GitHub |
|---|---|
| Davy Josias Scheuermann | [@Davyjosias01](https://github.com/Davyjosias01) |
| Lucas Tessari De Giacometi | [@LucasTessari](https://github.com/LucasTessari) |

---

## Objetivos

### Objetivo geral

Compreender os fundamentos computacionais dos modelos de linguagem por meio da implementação
incremental dos principais componentes de uma arquitetura baseada em Transformer.

### Objetivos específicos

Ao final do projeto, espera-se ser capaz de:

- compreender o fluxo completo de desenvolvimento de um modelo de linguagem;
- implementar mecanismos de tokenização e preparação de dados textuais;
- compreender e implementar representações vetoriais e *embeddings*;
- implementar mecanismos de atenção e *self-attention*;
- compreender a arquitetura Transformer utilizada em modelos GPT;
- implementar os principais componentes de uma arquitetura GPT;
- compreender o processo de treinamento de um modelo de linguagem;
- analisar funções de perda e o comportamento do treinamento;
- realizar geração de texto utilizando o modelo desenvolvido;
- compreender estratégias de uso de modelos pré-treinados e *fine-tuning*;
- analisar criticamente resultados, limitações e comportamento do modelo desenvolvido.

---

## Pipeline construído

Cada sprint acrescenta uma etapa ao pipeline abaixo, e os componentes das etapas anteriores são
reaproveitados e integrados às seguintes. Todo o caminho está implementado neste repositório e pode ser
percorrido de ponta a ponta com `uv run python src/demonstracao_pipeline.py`.

```mermaid
flowchart LR
    A[Texto bruto] --> B[Tokenização]
    B --> C[Token IDs]
    C --> D[Embeddings]
    D --> E[Positional<br/>Embeddings]
    E --> F[Multi-Head<br/>Attention]
    F --> G[Transformer<br/>Blocks]
    G --> H[Modelo GPT]
    H --> I[Treinamento]
    I --> J[Geração<br/>de Texto]
    J --> K[Fine-Tuning]
```

---

## Metodologia de desenvolvimento

Toda sprint segue o mesmo ciclo de trabalho, definido pelo componente curricular:

**Leitura → Glossário → Quiz → Implementação → Experimentação → Análise**

1. **Leitura orientada** — leitura prévia dos capítulos indicados, priorizando a compreensão dos
   conceitos, da arquitetura dos algoritmos e das relações entre os componentes do modelo.
2. **Glossário técnico** — registro cumulativo dos termos introduzidos no capítulo. O glossário não é
   uma tradução: cada entrada descreve o significado do termo e sua **função dentro do modelo de
   linguagem**. Detalhes do formato em [`technical-glossary/`](technical-glossary/).
3. **Quiz** — avaliação individual e periódica de compreensão conceitual, podendo cobrir conceitos,
   interpretação de código, parâmetros e operações matemáticas.
4. **Implementação** — atividade prática correspondente ao capítulo. A reprodução literal do código do
   livro ou de repositórios públicos não caracteriza o desenvolvimento da atividade; a implementação
   deve demonstrar domínio dos conceitos.
5. **Experimentação** — variação de parâmetros, configurações ou dados, para observar o impacto sobre
   comportamento, desempenho ou custo computacional.
6. **Análise dos resultados** — interpretação técnica dos resultados, relacionando-os aos conceitos
   estudados. Gráficos e números isolados, sem discussão, não bastam.

---

## Estrutura do repositório

| Diretório | Conteúdo |
|---|---|
| [`src/`](src/) | Código-fonte dos componentes do LLM (tokenizador, embeddings, atenção, blocos Transformer, modelo GPT, treinamento, pesos pré-treinados e fine-tuning) |
| [`app/`](app/) | Extensão: página web local para conversar com o modelo de instruções da Sprint 6 (`uv run python app/servidor.py`) |
| [`notebook/`](notebook/) | Notebooks Jupyter de exploração, demonstração e visualização de cada etapa |
| [`sprints/`](sprints/) | Corpus `the-verdict.txt`, usado desde a Sprint 2, e as bases da Sprint 6 em `sprints/dados/` (spam e instruções) |
| [`technical-glossary/`](technical-glossary/) | Glossário técnico cumulativo, organizado por capítulo |
| [`documentation/`](documentation/) | Material de referência: descrição do projeto, instruções de cada sprint e documentos de apoio |
| [`experiments/`](experiments/) | Experimentos de variação de parâmetros, configurações e dados |
| [`reports/`](reports/) | Relatórios técnicos com a análise dos resultados de cada sprint |
| [`results-by-sprints/`](results-by-sprints/) | Artefatos produzidos em cada sprint: métricas, gráficos, logs e saídas dos modelos |

Cada diretório possui seu próprio `README.md` descrevendo seu propósito e as convenções de organização.

---

## Ambiente de desenvolvimento

### Requisitos

- **[uv](https://docs.astral.sh/uv/)** — gerenciador de dependências e de ambientes do projeto (a partir da Sprint 5)
- **Python 3.12 ou superior** (fixado em 3.14 por `.python-version`; o uv instala se faltar)
- **Git**
- GPU NVIDIA com CUDA é opcional, mas acelera significativamente as sprints de treinamento

### Instalação

```bash
git clone https://github.com/Davyjosias01/MegaBrain.git
```

```bash
uv sync
```

O `uv sync` cria o ambiente `.venv/` e instala exatamente as versões registradas em `uv.lock`, a partir
das dependências declaradas em `pyproject.toml` — inclusive o grupo `dev` (JupyterLab, ipykernel,
nbconvert). No Windows e no Linux o PyTorch vem do índice com **CUDA 12.6**; no macOS, do PyPI.

Os comandos do projeto são executados com `uv run`, sem precisar ativar o ambiente:

```bash
uv run python src/validar_gpt.py
```

```bash
uv run jupyter lab
```

Para adicionar uma dependência, use `uv add <pacote>` (ou `uv add --dev <pacote>`), que atualiza o
`pyproject.toml` e o `uv.lock` juntos.

### Validação do ambiente

O script abaixo confere a versão do Python, a versão do PyTorch, a disponibilidade de CUDA e executa
uma operação com tensores e uma passagem de *autograd*:

```bash
uv run python src/verificar_ambiente.py
```

Se todas as verificações forem aprovadas, o ambiente está pronto para as próximas sprints.

---

## Cronograma

| Data | Sprint | Capítulo | Atividades |
|---|---|---|---|
| 30/07 | Sprint 0 | Preparação | Apresentação do projeto, organização dos grupos, instalação do ambiente (Python, Git, PyTorch) e estruturação do repositório |
| 06/08 | Sprint 1 | Cap. 1 | Introdução aos LLMs. Leitura orientada, glossário, Quiz 1 e mapa conceitual da arquitetura GPT |
| 13/08 | Sprint 1 | Cap. 1 | Discussão técnica, apresentação dos conceitos fundamentais e entrega da Sprint 1 |
| 20/08 | Sprint 2 | Cap. 2 | Tokenização, vocabulário, Token IDs e preparação dos conjuntos de dados |
| 27/08 | Sprint 2 | Cap. 2 | Embeddings, Positional Embeddings, DataLoader, experimentos e entrega da Sprint 2 |
| 03/09 | Sprint 3 | Cap. 3 | Introdução aos mecanismos de *attention* e implementação de *self-attention* |
| 10/09 | Sprint 3 | Cap. 3 | Scaled Dot-Product Attention, Causal Attention e experimentação |
| 17/09 | Sprint 3 | Cap. 3 | Multi-Head Attention, experimentos comparativos e documentação técnica |
| 24/09 | Sprint 3 | Cap. 3 | Integração dos mecanismos de atenção, Quiz 3 e entrega da Sprint 3 |
| 01/10 | — | — | Simpósio das Engenharias (sem entrega) |
| 08/10 | — | — | Avaliação A1/2 — Lógica Fuzzy (sem entrega) |
| 15/10 | Sprint 4 | Cap. 4 | Arquitetura GPT, Transformer Block, Layer Normalization e Feed Forward Network |
| 22/10 | Sprint 4 | Cap. 4 | Residual Connections, integração dos blocos Transformer e construção do modelo GPT |
| 29/10 | Sprint 4 | Cap. 4 | Inferência, geração de texto, experimentos, documentação e entrega da Sprint 4 |
| 05/11 | Sprint 5 | Cap. 5 | Treinamento do modelo, função de perda, otimizadores e ciclo de treinamento |
| 12/11 | Sprint 5 | Cap. 5 | Avaliação do treinamento, geração de texto, experimentos com hiperparâmetros e documentação |
| 19/11 | Sprint 6 | Cap. 6 e 7 | Fine-Tuning, adaptação para tarefas específicas, integração do projeto e preparação da apresentação |
| 26/11 | — | — | Avaliação A1/3 — Redes Neurais (sem entrega) |
| 03/12 | Entrega Final | Projeto completo | Repositório final, glossário consolidado e relatório técnico |

### Situação atual

| Sprint | Situação |
|---|---|
| Sprint 0 — Preparação do ambiente | Concluída |
| Sprint 1 — Capítulo 1 | Concluída |
| Sprint 2 — Capítulo 2 | Concluída |
| Sprint 3 — Capítulo 3 | Concluída |
| Sprint 4 — Capítulo 4 | Concluída |
| Sprint 5 — Capítulo 5 | Concluída |
| Sprint 6 — Capítulos 6 e 7 | Concluída |
| Entrega final | Concluída — [relatório técnico final](reports/relatorio-final.md) e [glossário consolidado](technical-glossary/glossario-consolidado.md) |

As instruções de cada sprint estão em [`documentation/instrucoes-sprints/`](documentation/instrucoes-sprints/).

**Sprint 0 — preparação do ambiente.** Repositório, ambiente validado por
[`src/verificar_ambiente.py`](src/verificar_ambiente.py) e leitura do Apêndice A (PyTorch), com
respostas em [`notebook/sprint01-leitura-cap01-apendice-a.ipynb`](notebook/sprint01-leitura-cap01-apendice-a.ipynb).

**Sprint 1 — introdução aos LLMs.**

| Entregável | Onde |
|---|---|
| Respostas da leitura do Capítulo 1 e do Apêndice A | [`notebook/sprint01-leitura-cap01-apendice-a.ipynb`](notebook/sprint01-leitura-cap01-apendice-a.ipynb) |
| Mapa conceitual da arquitetura GPT | [`reports/sprint01-relatorio.md`](reports/sprint01-relatorio.md) |
| Glossário do Capítulo 1 | [`technical-glossary/capitulo-01.md`](technical-glossary/capitulo-01.md) |

**Sprint 2 — processamento de texto.** Tokenização (expressão regular e BPE), vocabulário e Token IDs,
pares entrada/alvo, DataLoader e embeddings de token e posicionais, com oito experimentos.

| Entregável | Onde |
|---|---|
| Tokenização, vocabulário e Token IDs | [`src/tokenizacao.py`](src/tokenizacao.py) |
| Sequências de treinamento e DataLoader | [`src/dados.py`](src/dados.py) |
| Embeddings de token e posicionais | [`src/embeddings.py`](src/embeddings.py) |
| Validação contra os valores do livro | [`src/validar_dados.py`](src/validar_dados.py) |
| Notebook da leitura, com saídas executadas | [`notebook/sprint02-processamento-de-texto.ipynb`](notebook/sprint02-processamento-de-texto.ipynb) |
| Experimentos | [`experiments/sprint02-texto/`](experiments/sprint02-texto/) |
| Figuras e tabelas | [`results-by-sprints/sprint02/`](results-by-sprints/sprint02/) |
| Análise dos resultados | [`reports/sprint02-relatorio.md`](reports/sprint02-relatorio.md) |
| Glossário do Capítulo 2 | [`technical-glossary/capitulo-02.md`](technical-glossary/capitulo-02.md) |

```bash
python src/validar_dados.py                         # 38 verificações contra o livro
cd experiments/sprint02-texto && python executar_todos.py
```

**Sprint 3 — mecanismos de atenção.** Implementação de self-attention, scaled dot-product attention,
causal attention e multi-head attention, com oito experimentos e visualização das matrizes de
atenção.

| Entregável | Onde |
|---|---|
| Implementação dos quatro mecanismos | [`src/attention.py`](src/attention.py) |
| Validação contra os valores do livro | [`src/validar_atencao.py`](src/validar_atencao.py) |
| Notebook didático | [`notebook/sprint03-mecanismos-de-atencao.ipynb`](notebook/sprint03-mecanismos-de-atencao.ipynb) |
| Experimentos | [`experiments/sprint03-atencao/`](experiments/sprint03-atencao/) |
| Figuras e tabelas | [`results-by-sprints/sprint03/`](results-by-sprints/sprint03/) |
| Análise dos resultados | [`reports/sprint03-relatorio.md`](reports/sprint03-relatorio.md) |
| Glossário do Capítulo 3 | [`technical-glossary/capitulo-03.md`](technical-glossary/capitulo-03.md) |

```bash
python src/validar_atencao.py                       # 28 verificações contra o livro
cd experiments/sprint03-atencao && python executar_todos.py
```

**Sprint 4 — arquitetura GPT.** LayerNorm, GELU, FeedForward e conexões residuais integrados à
Multi-Head Attention da Sprint 3 em um Transformer Block; blocos empilhados em um modelo GPT que produz
logits para o vocabulário; inferência e geração autorregressiva com greedy, temperatura e top-k; oito
experimentos.

| Entregável | Onde |
|---|---|
| 1. Glossário do Capítulo 4 | [`technical-glossary/capitulo-04.md`](technical-glossary/capitulo-04.md) |
| 2. Transformer Block (LayerNorm, GELU, FeedForward, residuais) | `TransformerBlock` em [`src/gpt.py`](src/gpt.py) |
| 3. Modelo GPT | `GPTModel` em [`src/gpt.py`](src/gpt.py) |
| 4. Inferência e geração de texto | [`src/geracao.py`](src/geracao.py) |
| Validação contra os valores do livro | [`src/validar_gpt.py`](src/validar_gpt.py) |
| Notebook didático | [`notebook/sprint04-arquitetura-gpt.ipynb`](notebook/sprint04-arquitetura-gpt.ipynb) |
| 5. Experimentos | [`experiments/sprint04-gpt/`](experiments/sprint04-gpt/) |
| Figuras e tabelas | [`results-by-sprints/sprint04/`](results-by-sprints/sprint04/) |
| Documentação e análise | [`reports/sprint04-relatorio.md`](reports/sprint04-relatorio.md) |

```bash
python src/validar_gpt.py                           # 38 verificações contra o livro
cd experiments/sprint04-gpt && python executar_todos.py
```

**Sprint 5 — treinamento e avaliação.** Perda de entropia cruzada e perplexidade sobre os conjuntos de
treino e validação, laço de treinamento com AdamW, treino do GPT-2 124M (perda de treino 10,99 → 0,83 em
10 épocas, com sobreajuste visível na validação), seis experimentos de treinamento e geração e
salvamento/carregamento de checkpoints. A partir desta sprint, os comandos usam o uv.

| Entregável | Onde |
|---|---|
| 1. Glossário do Capítulo 5 | [`technical-glossary/capitulo-05.md`](technical-glossary/capitulo-05.md) |
| 2. Avaliação (entropia cruzada, perplexidade, treino/validação) | [`src/treinamento.py`](src/treinamento.py), [`src/dados.py`](src/dados.py) |
| 3. Rotina de treinamento | `treinar_modelo` em [`src/treinamento.py`](src/treinamento.py); [`treinar_base.py`](experiments/sprint05-treinamento/treinar_base.py) |
| 4 e 5. Experimentos de treinamento e de geração | [`experiments/sprint05-treinamento/`](experiments/sprint05-treinamento/) |
| 6. Salvamento e carregamento dos pesos | [`src/checkpoint.py`](src/checkpoint.py) — procedimento no [README dos experimentos](experiments/sprint05-treinamento/README.md#salvamento-e-carregamento-dos-pesos) |
| Validação | [`src/validar_treinamento.py`](src/validar_treinamento.py) |
| Notebook didático | [`notebook/sprint05-treinamento.ipynb`](notebook/sprint05-treinamento.ipynb) |
| Perdas, amostras, figuras e tabelas | [`results-by-sprints/sprint05/`](results-by-sprints/sprint05/) |
| 7. Documentação e análise | [`reports/sprint05-relatorio.md`](reports/sprint05-relatorio.md) |

```bash
uv run python src/validar_treinamento.py                       # 27 verificações
```

```bash
uv run python experiments/sprint05-treinamento/treinar_base.py   # treino base + checkpoint
```

```bash
cd experiments/sprint05-treinamento && uv run python executar_todos.py
```

**Sprint 6 — pesos pré-treinados e fine-tuning.** Os pesos do GPT-2 124M publicados pela OpenAI são
carregados no mesmo `GPTModel` da Sprint 4 (perplexidade 58.916 → 41,9 em relação aos pesos aleatórios) e
o modelo é ajustado a duas tarefas: classificar SMS como spam (acurácia no teste 45,4% → 98,1%, F1 0,979)
e responder a instruções (perda de validação 4,10 → 0,78). Tudo executado em CPU.

| Entregável | Onde |
|---|---|
| 1. Glossário dos Capítulos 6 e 7 | [`capitulo-06.md`](technical-glossary/capitulo-06.md), [`capitulo-07.md`](technical-glossary/capitulo-07.md) |
| 2. Carregamento de pesos pré-treinados | [`src/pesos_pretreinados.py`](src/pesos_pretreinados.py) |
| 3. Fine-tuning de classificação | [`src/classificacao.py`](src/classificacao.py); [`treinar_classificador.py`](experiments/sprint06-fine-tuning/treinar_classificador.py) |
| 4. Avaliação do classificador | experimentos 02 a 04 em [`experiments/sprint06-fine-tuning/`](experiments/sprint06-fine-tuning/) |
| 5. Fine-tuning de instruções | [`src/instrucoes.py`](src/instrucoes.py); [`treinar_instrucoes.py`](experiments/sprint06-fine-tuning/treinar_instrucoes.py); experimentos 05 e 06 |
| Validação | [`src/validar_fine_tuning.py`](src/validar_fine_tuning.py) |
| Notebook didático | [`notebook/sprint06-fine-tuning.ipynb`](notebook/sprint06-fine-tuning.ipynb) |
| Curvas, tabelas, respostas geradas e logs | [`results-by-sprints/sprint06/`](results-by-sprints/sprint06/) |
| Documentação e análise | [`reports/sprint06-relatorio.md`](reports/sprint06-relatorio.md) |

```bash
uv run python src/validar_fine_tuning.py                       # 56 verificações
```

```bash
uv run python experiments/sprint06-fine-tuning/treinar_classificador.py   # ~40 min em CPU
```

```bash
uv run python experiments/sprint06-fine-tuning/treinar_instrucoes.py      # ~15 min em CPU
```

**Entrega final.** O pipeline completo — texto, tokens, embeddings, atenção, GPT, treinamento, geração,
pesos pré-treinados e fine-tuning — roda de ponta a ponta com os módulos de `src/`:

```bash
uv run python src/demonstracao_pipeline.py
```

| Entregável | Onde |
|---|---|
| Relatório técnico final | [`reports/relatorio-final.md`](reports/relatorio-final.md) |
| Glossário consolidado (160 termos, Capítulos 1 a 7) | [`technical-glossary/glossario-consolidado.md`](technical-glossary/glossario-consolidado.md) |
| Integração do pipeline | [`src/demonstracao_pipeline.py`](src/demonstracao_pipeline.py) |

---

## Critérios de avaliação

| Critério | Peso |
|---|---|
| Quizzes individuais | 15% |
| Implementações intermediárias e glossários | 25% |
| Modelo LLM integrado | 25% |
| Experimentação e análise dos resultados | 15% |
| Documentação técnica | 10% |
| Apresentação e arguição individual | 10% |

As implementações são avaliadas quanto à **correção técnica**, **compreensão** demonstrada pelos
integrantes, **experimentação** realizada, **análise** dos resultados, **integração** progressiva dos
componentes e qualidade do **glossário**.

### Uso de ferramentas de IA generativa

O componente curricular permite o uso de ferramentas de IA generativa como apoio ao desenvolvimento —
interpretação de erros, documentação, explicação de conceitos e sugestões de implementação. Em
contrapartida, **todo material entregue precisa ser compreendido pelos integrantes**: durante as
arguições o professor pode solicitar que qualquer integrante explique trechos de código, interprete
equações, altere parâmetros do modelo ou execute testes adicionais. A incapacidade de demonstrar
domínio técnico sobre o material entregue reduz a nota individual.

---

## Referência

RASCHKA, Sebastian. **Build a Large Language Model (From Scratch)**. Manning Publications.

O livro é material protegido por direitos autorais e não é versionado neste repositório público: cada
integrante mantém sua própria cópia em `documentation/`, ignorada pelo Git.
