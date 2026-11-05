# Projeto de Churn — Miniprojeto 1 (CIn/UFPE · PBL Machine Learning)

Preparação da base de churn para os miniprojetos seguintes (supervisionado e não supervisionado).
Problema: classificação binária — o cliente cancela nos **60 dias** após a data base?

## Sumário

1. [Visão geral](#1-visão-geral)
2. [Divisão do projeto em fases](#2-divisão-do-projeto-em-fases)
3. [Como rodar](#3-como-rodar)
4. [Estrutura do repositório](#4-estrutura-do-repositório)
5. [Decisões de implementação](#5-decisões-de-implementação)
6. [Explicação do código por arquivo](#6-explicação-do-código-por-arquivo)
7. [Resultados](#7-resultados)
8. [Conceitos explorados](#8-conceitos-explorados)
9. [Limitações e cuidados](#9-limitações-e-cuidados)
10. [Glossário](#10-glossário)

---

## 1. Visão geral

### O problema de negócio

Uma operadora quer agir **antes** do cancelamento. A pergunta é: _dado o perfil atual de um cliente, ele vai cancelar o serviço nos próximos 60 dias?_

Tecnicamente é um problema de **classificação binária**: `churn = 1` (cancelou) ou `churn = 0` (permaneceu). No mercado se fala em "prever" porque se estima uma situação futura, mas o que o modelo faz é classificar.

A métrica que mais importa para o negócio é o **recall** (identificar o maior número possível de clientes que vão cancelar), ponderado pelo custo de agir e pela capacidade da equipe de retenção.

### O que este miniprojeto entrega

Este é o **Miniprojeto 1**. O objetivo não é treinar o modelo final, e sim **preparar a base de dados** que será usada nos miniprojetos seguintes:

| Miniprojeto | Conteúdo |
|---|---|
| **1 (este)** | Análise, tratamento e construção da base de dados |
| 2 | Algoritmos supervisionados (árvore de decisão, MLP, gradient boosting) |
| 3 | Algoritmos não supervisionados (K-means, K-prototypes, DBSCAN) |

**Entregáveis:** (1) apresentação em PPT de 15 minutos; (2) a base de dados transformada; (3) o código no GitHub.

### A base de dados

Arquivo: `data/raw/base_churn_5000_VF2_aluno.xlsx` — base sintética e didática, com falhas inseridas de propósito.

| Coluna | Significado |
|---|---|
| `id_cliente` | Identificador do cliente |
| `data_aquisicao_cliente` | Data em que o cliente entrou |
| `mensalidade_rs` | Valor faturado por mês (R$); pode ter ausentes |
| `data_chamado` | Datas dos chamados de suporte (várias datas separadas por vírgula numa só célula) |
| `atrasos_6m` | Faturas em atraso nos últimos 6 meses (domínio esperado: 0 a 6) |
| `tipo_contrato` | Mensal, Anual ou Bienal |
| `forma_pagamento` | Boleto, Cartão ou Pix |
| `fibra_optica`, `debito_automatico` | Indicadores binários (0/1) |
| `data_ocorrencia_churn` | Data do cancelamento (vazia se o cliente não cancelou) |

A base chega com 5.020 linhas para 5.000 clientes, em formato de **tabela transacional bruta**: não existe a coluna `churn`, nem o tempo de cliente, nem a contagem de chamados. Esses itens precisam ser construídos.

---

## 2. Divisão do projeto em fases

O trabalho foi dividido para que cada fase tenha um resultado verificável e possa ser feita sem a equipe reunida. A ordem respeita o protocolo da disciplina: **Visão de Dados → split → qualidade → tratamento → EDA → transformação** .

| Fase | Conteúdo | Scripts | Saídas principais | Status |
|---|---|---|---|---|
| **1. Construção** | Visão de Dados, alvo `churn`, split 70/30 estratificado, diagnóstico de qualidade (só treino) | `01_visao_dados.py`, `02_auditoria_qualidade.py` | `data/interim/visao_*.csv`, `reports/fase1_*` | **Concluída** |
| **2. Preparação** | Correções temporais, um chamado por cliente/dia, de-para, imputação e EDA (só treino) | `03_preparacao_analise.py` (+ `preparacao.py`) | `data/processed/base_tratada_*.csv`, `reports/fase2/` | **Implementada** |
| **3. Entrega** | Organização final do repositório e apresentação de 15 min | — | Repositório no GitHub, PPT | **Concluída** |

---

## 3. Como rodar

**Requisitos:** Python 3.9 ou superior. Bibliotecas: `pandas`, `numpy`, `scikit-learn`, `scipy`, `openpyxl`, `matplotlib` (ver `requirements.txt`). O código foi testado com pandas 3.x e scikit-learn 1.9.

```bash
# 1. ambiente virtual
python -m venv .venv

# 2. ativar
.venv\Scripts\Activate.ps1        # Windows (PowerShell)
source .venv/bin/activate         # macOS / Linux

# 3. instalar (use python -m pip, veja a nota abaixo)
python -m pip install -r requirements.txt

# 4. rodar o pipeline, sempre a partir da pasta raiz do projeto
python src/01_visao_dados.py          # Fase 1: Visão de Dados + alvo + split 70/30
python src/02_auditoria_qualidade.py  # Fase 1: diagnóstico de qualidade (só treino)
python src/03_preparacao_analise.py   # Fase 2: correções, preenchimento e EDA (só treino)

# 5. testes (opcional)
python -m unittest discover -s tests -v
```

> **Nota (Windows com Python da Microsoft Store):** usar apenas `pip install` pode instalar no Python global em vez do ambiente virtual, e o `python` do ambiente passa a não achar as bibliotecas (`ModuleNotFoundError`). Usar `python -m pip` evita isso.

**Os scripts devem rodar na ordem 01 → 02 → 03**, porque cada um lê o que o anterior gravou:

| Script | Lê | Grava |
|---|---|---|
| `01_visao_dados.py` | `data/raw/base_churn_5000_VF2_aluno.xlsx` | `data/interim/visao_treino.csv`, `visao_teste.csv`, `reports/fase1_log.json`, `reports/fase1_exclusoes.csv` |
| `02_auditoria_qualidade.py` | `data/interim/visao_treino.csv` (o teste **não** é lido), `reports/fase1_log.json` | `reports/fase1_auditoria_*`, `fase1_contrato_*`, `fase1_registros_com_falhas_*` |
| `03_preparacao_analise.py` | base bruta + `data/interim/visao_*.csv` | `data/processed/base_tratada_*.csv`, `reports/fase2/*` |

Os scripts são idempotentes: rodar de novo sobrescreve as saídas com o mesmo resultado (a semente do split é fixa).

**Conferência rápida:** a execução correta mostra 5.020 linhas brutas, 20 duplicatas removidas, 4.990 clientes na visão, treino com 3.493 clientes (1.240 churns) e teste com 1.497 (532 churns). O script 03 termina imprimindo `FASE 2 CONCLUÍDA`.

---

## 4. Estrutura do repositório

```
.
├── README.md
├── requirements.txt
├── src/
│   ├── config.py                  # parâmetros e decisões do projeto
│   ├── 01_visao_dados.py          # Visão de Dados + alvo + split
│   ├── 02_auditoria_qualidade.py  # diagnóstico de qualidade (só treino)
│   ├── 03_preparacao_analise.py   # fase 2: orquestra tratamento, relatórios e EDA
│   └── preparacao.py              # regras de limpeza e preenchimento reutilizáveis
├── data/
│   ├── raw/                       # base bruta (não editar)
│   ├── interim/                   # visao_treino.csv, visao_teste.csv (saída da fase 1)
│   └── processed/                 # base_tratada_*.csv (saída da fase 2)
├── reports/                       # fase1_* preservados; fase2/ contém resultados e figuras
├── tests/                         # testes de contratos temporais e isolamento
└── apresentacao/                  # PPT do miniprojeto
```

Relatórios gerados em `reports/` (Fase 1):

| Arquivo | Conteúdo |
|---|---|
| `fase1_log.json` | Contagens de cada etapa e inconsistências temporais |
| `fase1_exclusoes.csv` | Clientes excluídos da visão e o motivo |
| `fase1_auditoria_treino.json` | Auditoria completa (inventário, dimensões, mecanismo de ausência, contrato) |
| `fase1_auditoria_dimensoes_treino.csv` | As 4 dimensões de qualidade |
| `fase1_contrato_de_dados_treino.csv` | Resultado de cada regra do contrato de dados |
| `fase1_registros_com_falhas_treino.csv` | Cada cliente com falha e as regras violadas |

Relatórios gerados em `reports/fase2/` (Fase 2):

| Arquivo | Conteúdo |
|---|---|
| `LEIA_ME.md` | Resultados, hipóteses e interpretação (gerado pelo script) |
| `parametros_preparacao.json` | Regras e valores de preenchimento aprendidos no treino |
| `dicionario_dados.csv` | Tipo e descrição de cada coluna da base final |
| `alteracoes_valores.csv` | Cada valor alterado (de-para ou preenchimento), com motivo |
| `auditoria_eventos.csv` | Status de cada chamado individual (mantido ou descartado, e por quê) |
| `correcoes_variaveis_derivadas.csv` | Clientes cujo tempo/contagens mudaram em relação à Fase 1 |
| `exclusoes_preservadas.csv` | Os 10 clientes excluídos na Fase 1 |
| `estatistica_descritiva_`, `correlacoes_`, `churn_por_categoria_`, `numericas_por_churn_`, `chamados_por_*`, `qualidade_antes_depois_`, `comparacao_observados_imputados_` `*_treino.csv` | Tabelas da EDA (só treino) |
| `figuras/01…06_*.png` | Seis figuras da EDA |
| `resumo.json`, `manifesto.json` | Números-chave da execução; versões e SHA-256 de entradas e saídas |

---

## 5. Decisões de implementação

### 5.1 Parâmetros do problema

Ficam em `src/config.py`, para o grupo alterar em um só lugar. As regras da Fase 2 estão em `src/preparacao.py` e são registradas com os valores aprendidos em `reports/fase2/parametros_preparacao.json`.

| Decisão | Valor adotado | Justificativa | Alternativa |
|---|---|---|---|
| Data base | 21/09/2026 | Os exemplos da especificação usam essa data, e ela reproduz exatamente os 1.772 churns esperados | — |
| Horizonte | 60 dias | Definido na especificação | 30 ou 90 dias |
| Fim da janela | 20/11/2026 | Data base + 60 dias; o último cancelamento da base é 20/11/2026 | — |
| Churn exatamente na data base | Conta como 1 | Mesmo tratamento do cliente C05 na especificação | — |
| Tempo de cliente | Até a data base | Medir até o cancelamento vazaria o futuro | — |
| Split | 70/30, estratificado, seed 42 | Especificação | 50/25/25 ou k-fold |
| Duplicatas | Removidas antes do split | Evita o mesmo cliente no treino e no teste | — |
| Filtro de maturação | **Desligado** (`MIN_TEMPO_DIAS = 0`) | Mantém a coerência com a especificação; só 14 clientes (0,3%) têm menos de 60 dias de casa, e a janela de desfecho de todos já terminou | Ligar com 60 (a especificação recomenda como forma mais segura) |
| Variáveis de chamados | 30d, 60d, 90d e total | A especificação sugere variáveis derivadas | Manter só a de 90 dias |
| Valores inválidos (Fase 2) | Viram ausência e são preenchidos | Um único caminho de tratamento para ausente e inválido | Excluir o registro |
| Imputação (Fase 2) | Mediana (mensalidade); moda (atrasos, contrato, pagamento) | Preserva o N; parâmetros aprendidos só no treino | `KNNImputer` |

### 5.2 Decisões de código e arquitetura

| Decisão | O que foi feito | Por quê |
|---|---|---|
| **Scripts numerados + módulo compartilhado** | `01`, `02`, `03` são o pipeline em ordem; a lógica reutilizável da Fase 2 vive em `preparacao.py` | Um nome começando com número não pode ser importado em Python (`import 01_visao_dados` é erro de sintaxe); o módulo `preparacao.py` pode ser importado pelos testes e pelos próximos miniprojetos |
| **Fase 2 reconstrói, não edita a Fase 1** | `03` relê a base bruta, recalcula as variáveis temporais e **confere** que IDs, ordem e rótulos batem com `visao_*.csv`; não refaz o sorteio do split | Preserva a Fase 1 como registro auditável e garante que o split continua sendo o mesmo |
| **Por que reconstruir** | A Fase 1 usou meses aproximados (`dias / 30,4375`) e contou chamados repetidos e anteriores à aquisição; a Fase 2 usa meses de calendário e um chamado por cliente/dia | Corrigiu o tempo de 1.696 clientes e removeu 52 chamados anteriores à aquisição e 109 repetições |
| **Prioridade na classificação de um chamado** | Primeiro a data (anterior à aquisição, posterior ao corte), depois a repetição | O funil é exclusivo: cada evento tem um único motivo, e a soma fecha com o total |
| **Inválido vira ausente, ausente vira preenchido** | `sanitizar()` converte e `aplicar_parametros()` preenche | Fluxo único e rastreável; R$ 99 é válido, 99 atrasos não |
| **Parâmetros em JSON, não em modelo serializado** | `ajustar_parametros()` devolve um dict gravado em `parametros_preparacao.json`; `aplicar_parametros()` o consome | Legível e versionável; serve a dados novos sem `churn` |
| **Trava contra regras desatualizadas** | `aplicar_parametros()` recusa um JSON cujas faixas ou domínios divergem do `config.py` | Evita aplicar regras salvas com outro contrato |
| **Indicadores `*_preenchido`** | Uma coluna 0/1 por campo preenchido | Preserva o sinal caso a ausência seja informativa (MNAR) |
| **Desempate da moda** | Menor valor numérico ou primeira categoria em ordem alfabética | Torna o resultado determinístico |
| **Dois tipos de parada** | `bloquear()` (`sys.exit(1)`) na Fase 1; `exigir()` (`ValueError`) na Fase 2 | O primeiro espelha o "bloqueio" do contrato de dados; o segundo permite testar a falha com `assertRaises` |
| **Rastreabilidade total** | Logs de cada valor alterado, de cada evento descartado e `manifesto.json` com SHA-256 | Permite provar que as fontes não foram modificadas e reproduzir a execução |
| **Sem scaler, one-hot, ROS ou seleção** | A Fase 2 só limpa e preenche | Essas transformações devem ser ajustadas dentro de cada divisão de validação cruzada, não antes (ver [limitações](#9-limitações-e-cuidados)) |
| **EDA só no treino** | `analisar()` recebe apenas linhas e eventos do treino; o teste é lido só para aplicar regras e checar integridade | Evita escolher tratamentos olhando o teste |
| **CSV em UTF-8 com BOM** | `encoding='utf-8-sig'`, vírgula e ponto decimal | O Excel reconhece os acentos sem configuração |
| **Gráficos sem tela** | `matplotlib.use('Agg')` | Roda em terminal, CI ou servidor |

---

## 6. Explicação do código por arquivo

Todos os arquivos estão em `src/` (e `tests/`). A ordem abaixo é a ordem de dependência.

```
config.py  ◄── 01_visao_dados.py ──► data/interim/ ──► 02_auditoria_qualidade.py
   ▲                                      │
   └──────────── preparacao.py ◄── 03_preparacao_analise.py ──► data/processed/
                       ▲
                tests/test_preparacao.py
```

### 6.1 [`src/config.py`](src/config.py)

**Papel:** reúne, em um único lugar, os caminhos, as decisões do problema e o dicionário de validação. Todos os outros arquivos fazem `import config as cfg`.

**Seções do código:**

**Caminhos.** A raiz é calculada a partir do próprio arquivo, então os scripts funcionam de qualquer pasta de trabalho:

```python
ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "base_churn_5000_VF2_aluno.xlsx"
```

**Problema.** Data base, horizonte e a janela derivada:

```python
DATA_BASE = pd.Timestamp("2026-09-21")
HORIZONTE_DIAS = 60
DATA_FIM_JANELA = DATA_BASE + pd.Timedelta(days=HORIZONTE_DIAS)  # 20/11/2026
```

`JANELAS_CHAMADOS = (30, 60, 90)` define as janelas das variáveis de chamados e `MIN_TEMPO_DIAS = 0` desliga o filtro de maturação.

**Split.** `TEST_SIZE = 0.30` e `RANDOM_STATE = 42`.

**Dicionário de validação.** É o "inventário de atributos" da especificação em forma executável:

| Constante | Conteúdo | Quem usa |
|---|---|---|
| `COLUNAS_BRUTAS` | Colunas obrigatórias da planilha | `01`, `preparacao.py` |
| `COLUNAS_VISAO` | Colunas da Visão de Dados, na ordem final | `01`, `02`, `preparacao.py` |
| `FAIXAS` | Mínimo e máximo aceitos por variável numérica | `02`, `preparacao.py` |
| `DOMINIOS` | Valores canônicos das categóricas e binárias | `02`, `preparacao.py` |
| `LIMITE_AUSENCIA_MENSALIDADE` | 20% — gatilho de alerta do contrato de dados | `02` |

> `OBRIGATORIAS` está definida, mas nenhum script a consome hoje. Além disso, `preparacao.py` escreve as janelas 30/60/90 diretamente, em vez de ler `JANELAS_CHAMADOS`; alterar essa constante afeta só a Fase 1.

---

### 6.2 [`src/01_visao_dados.py`](src/01_visao_dados.py)

**Papel:** transforma a tabela transacional bruta em uma **Visão de Dados** (uma linha por cliente), cria o alvo `churn` e faz o split treino/teste. Não limpa categorias nem preenche ausentes: isso é Fase 2.

**Funções auxiliares:**

- `bloquear(msg)` imprime `[BLOQUEIO DO PIPELINE]` e encerra com `sys.exit(1)`. É a regra de severidade crítica do contrato de dados.
- `parse_data(serie)` converte para data aceitando `dd/mm/aaaa` e `aaaa-mm-dd` (15 datas de aquisição vieram neste segundo formato):

```python
a = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
b = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
return a.fillna(b)
```

**`main()` em oito passos:**

| # | Passo | O que faz | Detalhe importante |
|---|---|---|---|
| 1 | Leitura e esquema | Lê o Excel e confere `COLUNAS_BRUTAS` | Coluna faltando → bloqueio |
| 2 | Unicidade | `bruta.drop_duplicates()` | **Antes do split**, senão o mesmo cliente cairia em treino e teste. `id_cliente` repetido com conteúdo diferente → bloqueio |
| 3 | Datas | Cria `dt_aquisicao` e `dt_churn` | Data inválida → bloqueio |
| 4 | Chamados | Explode a célula de datas e conta por cliente | Ver abaixo |
| 5 | Tempo de cliente | `tempo_cliente_meses` | Sempre até a data base |
| 6 | População | Remove quem não estava ativo na data base | Gera `fase1_exclusoes.csv` com o motivo |
| 7 | Alvo | Cria `churn` | Ver abaixo |
| 8 | Split | `train_test_split` estratificado | Confere que os conjuntos são disjuntos |

**Passo 4 — chamados.** Uma célula traz várias datas separadas por vírgula. O código separa em um evento por linha com `str.split(",")` + `explode`, descarta eventos posteriores à data base (informação do futuro) e conta por janela de dias:

```python
ev = ev[ev["dt_chamado"] <= cfg.DATA_BASE].copy()
ev["dias_atras"] = (cfg.DATA_BASE - ev["dt_chamado"]).dt.days
...
for w in cfg.JANELAS_CHAMADOS:
    cont[f"chamados_{w}d"] = ev[ev["dias_atras"] < w].groupby("id_cliente").size()
cont = cont.rename(columns={"chamados_90d": "chamados_suporte"})  # variável do dicionário
```

O `reindex(...).fillna(0)` garante que cliente sem chamado receba 0 e não NA. As inconsistências temporais (chamados antes da aquisição ou depois do cancelamento) são apenas **contadas** no log, para a auditoria.

**Passo 5 — tempo de cliente.** Aproximação por dias médios por mês (a Fase 2 a substitui por meses de calendário):

```python
df["tempo_dias"] = (cfg.DATA_BASE - df["dt_aquisicao"]).dt.days
df["tempo_cliente_meses"] = (df["tempo_dias"] / 30.4375).astype(int)
```

**Passo 7 — alvo.** O cancelamento só conta se cair dentro da janela de 60 dias, com a data base incluída. Cancelamentos depois da janela são rotulados 0:

```python
df["churn"] = ((df["dt_churn"] >= cfg.DATA_BASE) & (df["dt_churn"] <= cfg.DATA_FIM_JANELA)).astype(int)
```

**Passo 8 — split.**

```python
treino, teste = train_test_split(
    visao, test_size=cfg.TEST_SIZE, stratify=visao["churn"], random_state=cfg.RANDOM_STATE)
assert set(treino["id_cliente"]).isdisjoint(teste["id_cliente"]), "cliente em treino e teste!"
```

Depois do sorteio, cada partição é ordenada por `id_cliente` (saída estável) e gravada em `data/interim/`. O dicionário `log` acumulado durante o script vira `reports/fase1_log.json`.

**Variáveis da Visão de Dados:**

| Variável | Tipo | Origem |
|---|---|---|
| `id_cliente` | chave | Base bruta (sai dos atributos do modelo) |
| `tempo_cliente_meses` | numérica | Aquisição até a data base |
| `mensalidade_rs` | numérica | Base bruta (ainda sem tratamento) |
| `chamados_suporte` | numérica | Chamados nos 90 dias antes da data base |
| `chamados_30d`, `chamados_60d` | numérica | Variáveis derivadas (especificação) |
| `chamados_totais` | numérica | Todos os chamados até a data base |
| `atrasos_6m` | numérica | Base bruta (ainda sem tratamento) |
| `tipo_contrato`, `forma_pagamento` | categórica | Base bruta (ainda sem de-para) |
| `fibra_optica`, `debito_automatico` | binária | Base bruta |
| `churn` | alvo | Cancelamento nos 60 dias após a data base |

---

### 6.3 [`src/02_auditoria_qualidade.py`](src/02_auditoria_qualidade.py)

**Papel:** diagnóstico de qualidade **só do treino**. Mede e registra falhas; não altera nenhum dado. O teste não é lido.

**`normaliza(txt)`** coloca em minúsculas, tira acentos e remove espaços das pontas. É o que permite reconhecer que `"bienal "`, `"PIX"` e `"cartao"` equivalem a `Bienal`, `Pix` e `Cartão`:

```python
s = unicodedata.normalize("NFKD", str(txt).strip().lower())
return "".join(ch for ch in s if not unicodedata.combining(ch))
```

**`main()` em cinco blocos:**

**1) Violações por atributo.** Constrói o DataFrame `falhas`, com uma coluna booleana por regra (`<coluna>__ausente`, `__fora_da_faixa`, `__nao_canonico`, `__fora_do_dominio`) e uma linha por cliente. É a estrutura central: todo o resto do script lê dela. Três laços tratam três tipos de coluna:

- numéricas (`FAIXAS`): ausente, fora do intervalo e, para `atrasos_6m`, não inteiro;
- categóricas: valor fora do domínio, separando o **recuperável por de-para** (`normaliza(v)` existe no mapa) do irrecuperável;
- binárias e alvo: fora de {0, 1}.

Cada laço também acrescenta um registro ao `inventario` (tipo, regra, contagens, exemplos inválidos).

**2) As quatro dimensões.** Conformidade em % de **registros** (não de células). Completude usa as colunas `__ausente`; Validade usa as demais; Consistência checa a coerência entre as janelas derivadas; Unicidade checa `id_cliente` repetido:

```python
inconsistente = (tr["chamados_30d"] > tr["chamados_60d"]) | (tr["chamados_60d"] > tr["chamados_suporte"]) \
    | (tr["chamados_suporte"] > tr["chamados_totais"])
```

**3) Mini-auditoria por registro.** Junta, para cada cliente com falha, os nomes das regras violadas em uma string separada por `;` → `fase1_registros_com_falhas_treino.csv`.

**4) Mecanismo de ausência da mensalidade.** Compara o churn entre quem tem e quem não tem mensalidade, com qui-quadrado:

```python
p_churn = chi2_contingency(pd.crosstab(aus, tr["churn"]))[1]
```

Também mede a ausência por tipo de contrato. O texto no JSON deixa claro que é uma **pista, não uma conclusão**.

**5) Contrato de dados.** Lista de tuplas `(regra, severidade, resultado)` com `OK`, `ALERTA` ou `BLOQUEIO`. Se alguma regra crítica der `BLOQUEIO`, o script termina com `sys.exit(1)`.

A consistência temporal **dos eventos** (chamados antes da aquisição, depois do churn) não é recalculada aqui: vem do `fase1_log.json`, porque só é visível antes de agregar por cliente. Por isso o script 01 precisa rodar antes.

---

### 6.4 [`src/preparacao.py`](src/preparacao.py)

**Papel:** biblioteca da Fase 2. Contém todas as regras de limpeza e preenchimento, sem efeitos colaterais de disco (exceto `carregar_bruta` e `salvar_json`). Não há modelo preditivo nem ajuste sobre o teste.

**Constantes:**

```python
PREENCHER = ('mensalidade_rs', 'atrasos_6m', 'tipo_contrato', 'forma_pagamento')
CONTAGENS = ('chamados_30d', 'chamados_60d', 'chamados_suporte', 'chamados_totais',
             'chamados_30_59d', 'chamados_60_89d')
```

`PREENCHER` lista os campos que recebem de-para e imputação; `CONTAGENS` são as colunas inteiras e não negativas validadas ao final.

**Funções, na ordem do fluxo:**

| Função | O que faz |
|---|---|
| `exigir(cond, msg)` | Levanta `ValueError` se a condição falhar. É a "trava" usada em todo o módulo e em `03` |
| `parse_datas` | Igual ao `parse_data` da Fase 1 (dois formatos de data) |
| `meses_completos` | Meses de **calendário** entre aquisição e corte |
| `normalizar` | Mesma normalização de texto do `02` |
| `carregar_bruta` | Lê o Excel, remove duplicatas exatas, valida esquema e chave, converte datas |
| `limpar_eventos` | Explode os chamados e classifica cada evento com um motivo |
| `reconstruir` | Recalcula as variáveis temporais de uma partição |
| `sanitizar` | De-para e conversão de inválidos em ausentes |
| `ajustar_parametros` | **Aprende** mediana/moda no treino |
| `aplicar_parametros` | **Aplica** os parâmetros (treino, teste ou dados novos) |
| `validar` | Contratos finais da base tratada |
| `salvar_json` | Grava JSON UTF-8 com `allow_nan=False` |

**`meses_completos`** conta meses pelo calendário e subtrai um mês se o dia do corte ainda não alcançou o dia da aquisição:

```python
return ((corte.year - aquisicao.dt.year) * 12 + corte.month - aquisicao.dt.month
        - (corte.day < aquisicao.dt.day).astype(int)).astype(int)
```

**`limpar_eventos`** atribui **um único motivo** a cada chamado, nesta ordem de prioridade:

```python
e.loc[e.data_chamado < e.aquisicao, 'motivo'] = 'anterior_a_aquisicao'
e.loc[(e.data_chamado > corte) & e.motivo.eq(''), 'motivo'] = 'posterior_ao_corte'
...
e.loc[repetidos.index[repetidos], 'motivo'] = 'repeticao_cliente_dia'
```

Só os eventos que sobreviveram às duas regras de data entram na checagem de repetição. Motivo vazio (`''`) significa "válido e único". A coluna `repeticao_antes_validacao` guarda o que *seria* repetição antes de aplicar as regras de data, para o relatório.

**`reconstruir`** recebe uma partição da Fase 1 e devolve as variáveis recalculadas. Antes, trava se algo estiver fora do esperado: cliente da partição ausente na origem, adquirido após o corte, já cancelado, ou **rótulo diferente do recalculado a partir da origem**:

```python
alvo = ((fonte.cancelamento >= cfg.DATA_BASE) & (fonte.cancelamento <= cfg.DATA_FIM_JANELA)).astype(int)
exigir(np.array_equal(alvo.to_numpy(), particao.churn.to_numpy()), 'Rótulos da fase 1 divergem da origem')
```

As janelas acumuladas usam `dias_atras < janela`; os dois períodos separados são **diferenças** das acumuladas:

```python
out['chamados_30_59d'] = out.chamados_60d - out.chamados_30d
out['chamados_60_89d'] = out.chamados_suporte - out.chamados_60d
```

**`sanitizar`** não estima nada e não olha o alvo. Para cada coluna de `PREENCHER`, registra em um DataFrame `motivos` o que aconteceu:

| Motivo | Quando |
|---|---|
| `ausente_original` | Vazio ou NA |
| `valor_invalido_convertido_em_ausente` | Numérica fora da faixa (ou `atrasos_6m` não inteiro) |
| `categoria_desconhecida_convertida_em_ausente` | Texto que não casa com nenhum valor do domínio, mesmo normalizado |
| `padronizacao_categoria` | Casa após normalizar (ex.: `cartao` → `Cartão`) |

**`ajustar_parametros`** roda `sanitizar` sobre o treino e calcula, só com valores válidos, a mediana da mensalidade e a moda das demais. O desempate é determinístico:

```python
valores[col] = float(s.median()) if col == 'mensalidade_rs' else sorted(s.mode().tolist())[0]
```

O retorno é um dicionário com os valores, as regras temporais, as estratégias, as faixas e os domínios — tudo que `aplicar_parametros` precisa.

**`aplicar_parametros`** recebe qualquer frame (o campo `churn` é opcional). Compara faixas e domínios salvos com o `config.py` atual, sanitiza, cria o indicador `<col>_preenchido`, preenche e devolve também um log com o valor original, o motivo e a ação (`de_para` ou `preenchimento_mediana`/`preenchimento_moda`).

**`validar`** é o contrato da base final: sem NA, `id_cliente` único, sem infinitos, dentro das faixas e domínios, contagens inteiras e não negativas, janelas acumuladas em ordem (`30d ≤ 60d ≤ 90d ≤ total`), períodos coerentes e indicadores 0/1.

---

### 6.5 [`src/03_preparacao_analise.py`](src/03_preparacao_analise.py)

**Papel:** orquestra a Fase 2. Usa as regras de `preparacao.py`, grava as bases tratadas e produz todos os relatórios e a EDA.

**Funções auxiliares:**

| Função | O que faz |
|---|---|
| `csv(frame, path)` | Grava CSV padronizado (UTF-8 com BOM, `float_format='%.10g'`, `\n`) |
| `hash_arquivo(path)` | SHA-256 do conteúdo do arquivo |
| `qualidade(frame, etapa)` | Conta ausentes, inválidos e grafias corrigidas por atributo |
| `figura(nome, fig)` | Salva a figura a 160 dpi e a fecha |
| `analisar(antes, depois, eventos_treino)` | **Toda a EDA**; recebe só dados do treino |
| `dicionario(frame)` | Gera `dicionario_dados.csv` a partir de descrições escritas no código |
| `documentar(r)` | Gera `reports/fase2/LEIA_ME.md` a partir do dicionário `resumo` |

**`main()` — fluxo em ordem:**

1. **Guardas de entrada.** Calcula os hashes das três fontes (base bruta e as duas partições da Fase 1) e confere contagens, ausência de sobreposição e população:

   ```python
   exigir(len(treino) == 3493 and len(teste) == 1497, 'Contagens diferem das partições aprovadas')
   exigir(set(treino.id_cliente).isdisjoint(teste.id_cliente), 'Sobreposição de clientes')
   exigir(set(ativos.id_cliente) == set(treino.id_cliente) | set(teste.id_cliente), 'População difere da fase 1')
   ```

2. **Eventos.** `limpar_eventos` e rotulação de cada evento pela partição do cliente (`treino`, `teste` ou `excluido_fase1`). A coluna `usado_na_base_final` marca o que de fato contribui para a base.
3. **Reconstrução.** `reconstruir` para treino e teste → `antes`.
4. **Aprendizado.** `ajustar_parametros(antes[0])` — **só o treino**.
5. **Aplicação.** Para cada partição, `aplicar_parametros` + `validar` + conferência de que ID, ordem e alvo não mudaram.
6. **Saídas.** Bases tratadas em `data/processed/` e os relatórios de rastreabilidade (`alteracoes_valores`, `auditoria_eventos`, `correcoes_variaveis_derivadas`, `exclusoes_preservadas`, `parametros_preparacao.json`, `dicionario_dados`).
7. **EDA.** `analisar(antes[0], finais[0], eventos do treino)`.
8. **Resumo e documentação.** Monta `resumo`, grava `resumo.json` e chama `documentar`.
9. **Verificação de integridade.** Recalcula os hashes das fontes e exige que sejam idênticos aos do início, provando que nada foi modificado.
10. **Manifesto.** `manifesto.json` com SHA-256 das fontes e das saídas, versão do Python e das bibliotecas.

**`analisar()`** produz, só com o treino:

| Saída | Conteúdo |
|---|---|
| `estatistica_descritiva_treino.csv` | `describe()` das numéricas |
| `comparacao_observados_imputados_treino.csv` | Média, mediana e desvio de observados válidos × imputados × base final |
| `qualidade_antes_depois_treino.csv` | Problemas antes e depois do tratamento |
| `churn_por_categoria_treino.csv` + figura 01 | Taxa de churn por categoria, com `n` e nº de churns |
| Figura 02 | Distribuições, com o efeito do preenchimento |
| `correlacoes_pearson_treino.csv` + figura 03 | Matriz de correlação |
| `numericas_por_churn_treino.csv` + figura 04 | Numéricas por classe (boxplots) |
| `chamados_por_mes_treino.csv`, `chamados_por_periodo_treino.csv` + figura 05 | Chamados no tempo e por período sem sobreposição |
| Figura 06 | Ausentes, inválidos e grafias corrigidas por atributo |

Cada tabela de taxa traz o tamanho amostral, para evitar conclusões sobre grupos pequenos.

> O número de linhas esperado (3.493 e 1.497) está fixo no código como guarda. Se a data base, a semente ou a população mudarem, o script 03 vai parar de propósito: é preciso rodar o 01 de novo e atualizar a guarda.

---

### 6.6 [`tests/test_preparacao.py`](tests/test_preparacao.py)

**Papel:** protege as regras de `preparacao.py` com 9 testes (`unittest`, sem dependências extras). O arquivo adiciona `src/` ao `sys.path` para importar `config` e `preparacao`. A função `amostra()` cria um DataFrame mínimo com valores válidos, grafias fora do padrão e ausentes.

| Teste | O que garante |
|---|---|
| `test_calendario_nao_dias_medios` | Meses são de calendário (resultados `[1, 0, 2, 30]` para datas de borda e para 29/02) |
| `test_limites_e_um_evento_por_dia` | Bordas das janelas (dias 29/30, 59/60, 89/90), descarte de evento futuro e anterior à aquisição, repetição contada uma vez; `[2, 4, 6, 7, 2, 2]` |
| `test_prioridade_data_sobre_duplicata` | Evento duplicado e antes da aquisição recebe o motivo de **data**, não o de repetição |
| `test_99_reais_valido_99_atrasos_invalido` | R$ 99 passa, 99 atrasos vira ausente |
| `test_moda_empate_e_parametros_salvos_sem_alvo` | Desempate da moda; `aplicar_parametros` funciona sem `churn` e não altera o JSON |
| `test_alvo_e_teste_nao_influenciam_ajuste` | Trocar o alvo ou os valores do teste **não muda** os parâmetros aprendidos |
| `test_falha_sem_valores_validos` | Sem nenhum valor válido para aprender, levanta erro |
| `test_categoria_desconhecida_e_fracionario` | Categoria desconhecida e atraso `1.5` viram ausentes e são preenchidos |
| `test_bloqueia_rotulo_divergente` | `reconstruir` recusa um rótulo que não bate com a origem |

Comando: `python -m unittest discover -s tests -v`. Não há testes automatizados para os scripts `01` e `02`; eles são conferidos pelos números da seção [Como rodar](#3-como-rodar).

---

## 7. Resultados

### 7.1 Fase 1 — funil da base

| Etapa | Quantidade |
|---|---|
| Linhas brutas | 5.020 |
| Duplicatas exatas removidas | 20 |
| Clientes únicos | 5.000 |
| Excluídos (cancelamento anterior à data base) | 10 |
| **Clientes na Visão de Dados** | **4.990** |
| Com churn na janela de 60 dias | 1.772 (35,5%) |

Os 10 excluídos têm cancelamento em janeiro de 2020, anterior à própria data de aquisição, o que também é uma inconsistência temporal.

### 7.2 Fase 1 — split

| Conjunto | Clientes | Churn | Prevalência |
|---|---|---|---|
| Treino (70%) | 3.493 | 1.240 | 35,50% |
| Teste (30%) | 1.497 | 532 | 35,54% |

Nenhum cliente aparece nos dois conjuntos. A prevalência foi preservada.

### 7.3 Conferência com as especificações

As especificações do professor reporta 1.240 churns no treino e 532 no teste, **os mesmos valores obtidos aqui**. Isso valida a escolha da data base (21/09/2026) e da janela de 60 dias.

O total de clientes é diferente: as especificações usam N = 5.020 (3.514 treino e 1.506 teste), e nós temos 4.990. A diferença de 30 clientes corresponde às 20 duplicatas exatas removidas mais os 10 clientes com cancelamento anterior à data base. Os clientes sem churn são 3.248 na especificação e 3.218 aqui (a mesma diferença de 30).

### 7.4 Fase 1 — diagnóstico de qualidade (treino, n = 3.493)

| Dimensão | Conformidade | Registros com falha |
|---|---|---|
| Completude | 95,91% | 143 |
| Validade | 96,42% | 125 |
| Consistência | 100,00% | 0 |
| Unicidade (`id_cliente`) | 100,00% | 0 |

No total, **267 registros** têm ao menos uma falha (lista em `reports/fase1_registros_com_falhas_treino.csv`).

**Ausentes:** `mensalidade_rs` 85 · `atrasos_6m` 30 · `tipo_contrato` 16 · `forma_pagamento` 13.

**Fora da faixa:**

| Variável | Casos | Valores encontrados | Faixa esperada |
|---|---|---|---|
| `mensalidade_rs` | 6 | −85 e 9.999 | R$ 10 a R$ 500 |
| `atrasos_6m` | 6 | 99 | 0 a 6 |

**Valores não canônicos** (todos recuperáveis por de-para):

| Coluna | Registros | Variações |
|---|---|---|
| `tipo_contrato` | 57 | `mensal` (26), `anual` (19), `bienal ` com espaço no fim (12) |
| `forma_pagamento` | 57 | `cartao` (29), `boleto` (17), `PIX` (11) |

O caso `bienal ` mostra que o de-para precisa remover espaços, além de ajustar caixa e acentos.

**Mecanismo de ausência da mensalidade** (2,43% de ausentes):

| | Churn |
|---|---|
| Mensalidade ausente | 38,82% |
| Mensalidade presente | 35,42% |
| p-valor (qui-quadrado) | 0,5936 |

A diferença não é estatisticamente significativa, o que é **compatível com MCAR**. É uma pista, não uma prova: com 85 casos, o teste tem pouco poder.

**Consistência temporal** (medida por evento, na consolidação, na base toda): 52 chamados anteriores à data de aquisição e 31 posteriores ao cancelamento. Foram registrados e tratados na Fase 2, porque a agregação por cliente não os revela.

**Contrato de dados:** esquema OK, alvo OK, taxa de ausência OK (2,43% contra o limite de 20%), duplicatas OK. Único alerta: valores não canônicos (114 registros), a corrigir por de-para.

### 7.5 Fase 2 — principais números

| Item | Resultado |
|---|---|
| Eventos de chamado após deduplicar linhas | 8.597 |
| Válidos e únicos | 8.436 |
| Descartados por serem anteriores à aquisição | 52 |
| Descartados por repetição no mesmo cliente/dia | 109 |
| Clientes com `tempo_cliente_meses` corrigido | 1.696 |
| Valores de preenchimento (treino) | mensalidade R$ 85,65 (mediana) · atrasos 1 · contrato Mensal · pagamento Boleto (moda) |
| Preenchidos no treino | mensalidade 91 · atrasos 36 · contrato 16 · pagamento 13 |
| Colunas da base final | as 13 da Visão + `chamados_30_59d`, `chamados_60_89d` + 4 indicadores `*_preenchido` |

Os 31 chamados posteriores ao cancelamento pertencem aos 10 clientes excluídos na Fase 1, então não chegam à base final.

**Achados descritivos do treino tratado** (descrevem a base, não o desempenho de um modelo):

| Item | Valor |
|---|---|
| Churn na amostra | 35,5% |
| Churn por contrato | Mensal 47,7% · Anual 23,9% · Bienal 15,2% |
| Correlação com churn | `chamados_suporte` +0,236 · `atrasos_6m` +0,226 · `mensalidade_rs` +0,165 · `tempo_cliente_meses` −0,247 |

Interpretação completa em `reports/fase2/LEIA_ME.md`.

---

## 8. Conceitos explorados

### 8.1 Formulação do problema

- **Horizonte de previsão (X = 60 dias):** o prazo em que o cancelamento é observado depois da "foto" do cliente. Costuma ser 30, 60 ou 90 dias, conforme o negócio.
- **Data base (data de corte):** o dia da "foto" do cliente. Tudo que entra como atributo deve ser conhecido **até** essa data. O desfecho (cancelou ou não) é observado **depois** dela.
- **Janela de observação × janela de desfecho:** o passado (de onde saem os atributos) e os 60 dias seguintes (de onde sai o rótulo).
- **Granularidade:** a unidade de análise. Aqui, **um cliente por linha**, numa foto no tempo, e não uma transação ou um evento.
- **Visão de Dados ("tabelão"):** a tabela única, com uma linha por unidade de análise e todas as informações consolidadas, construída a partir de várias fontes e eventos _(especificação)_.
- **Viés da janela de observação (maturação):** um cliente com poucos dias de casa não pode ser rotulado como "não churn" só porque ainda não houve tempo de ele cancelar. A especificação recomenda (a) filtrar quem não tem o tempo mínimo de casa, (b) criar um modelo separado de _early churn_, ou (c) buscar outras alternativas _(especificação, "Abordagens Recomendadas")_.

### 8.2 Vazamento de dados (data leakage)

É o conceito mais importante do projeto. **Vazamento** acontece quando informação que não estaria disponível na hora da decisão (ou informação do conjunto de teste) contamina o treinamento. O resultado é uma avaliação otimista e falsa _(especificação, Módulo 1)_.

As cinco diretrizes da disciplina:

1. **Dividir antes de pré-processar:** o split vem antes de qualquer imputação, escala ou codificação.
2. **`.fit()` só no treino:** médias, medianas, desvios e dicionários de categorias são aprendidos apenas nas linhas de treino.
3. **Só `.transform()` no teste:** teste, validação e dados novos recebem as regras salvas, sem recalcular estatísticas.
4. **Encapsular em `Pipeline` / `ColumnTransformer`:** garante que o fluxo seja idêntico em treino, teste e produção.
5. **Partição temporal (out-of-time):** em dados com tempo, o treino deve anteceder o teste.

Formas de vazamento tratadas neste projeto:

| Risco | Como foi evitado |
|---|---|
| Estatísticas do teste influenciando o treino | Split feito antes de auditoria, imputação e EDA |
| Mesmo cliente no treino e no teste | Duplicatas exatas removidas antes do split; verificação explícita de interseção de IDs |
| Usar a data do cancelamento como atributo | `data_ocorrencia_churn` só serve para criar o alvo; não entra nas variáveis |
| Tempo de cliente calculado até o cancelamento | Tempo medido **sempre até a data base** |
| Chamados posteriores à data base | Eventos depois da data base são descartados (neste dataset, nenhum) |
| Identificador decorado pelo modelo | `id_cliente` sai do espaço de atributos |

### 8.3 Divisão treino/teste (especificação)

- **Split 70/30 estratificado:** 70% para treino e 30% para teste, preservando a proporção de churn nos dois lados. Sem estratificar, a prevalência pode mudar e distorcer a avaliação.
- **`random_state=42`:** fixa o sorteio para o grupo todo obter o mesmo split (reprodutibilidade e auditabilidade).
- **Teste "cego":** o conjunto de teste simula a produção e não é usado em nenhuma decisão de tratamento.
- **Alternativas apresentadas:** divisão 50/25/25 (treino, validação, teste) e validação cruzada k-fold.

### 8.4 Qualidade de dados (especificação)

**Inventário de atributos:** documento que registra, para cada coluna, tipo, faixa válida, obrigatoriedade e comportamento esperado.

**As 4 dimensões formais de qualidade**, medidas em % de registros conformes:

| Dimensão | Pergunta |
|---|---|
| **Completude** | Os dados necessários estão preenchidos (sem NA)? |
| **Validade** | Respeitam tipo, faixa e domínio? |
| **Consistência** | As colunas são coerentes entre si (ex.: cancelamento depois da aquisição)? |
| **Unicidade** | Há duplicatas na chave primária? |

**Domínio categórico e valores não canônicos:** o domínio é o conjunto fechado de valores válidos de uma coluna (ex.: `{Mensal, Anual, Bienal}`). Um valor não canônico tem o mesmo significado, mas grafia fora do padrão (`mensal`, `cartao`, `PIX`). Corrige-se com um dicionário **de-para**, preservando o valor original em log.

**Chave primária:** a especificação define `id_cliente + data_corte` (o cliente mais a "foto" no tempo). Como há uma única data base, na prática a unicidade se verifica em `id_cliente`.

**Contrato de dados:** regras executáveis que disparam **alerta** ou **bloqueio** do pipeline:

| Regra | Gatilho | Ação | Severidade |
|---|---|---|---|
| Validação de esquema | Falta coluna obrigatória ou tipo diverge | Bloqueia | Crítica |
| Validação do alvo | `churn` fora de {0,1} ou com NA | Bloqueia | Crítica |
| Taxa de ausência | Mensalidade com mais de 20% de NA | Alerta + imputação | Alta |
| Domínio categórico | Valores não canônicos | De-para + log | Média |
| Duplicatas de chave | Chave repetida na partição | Mantém o mais recente + alerta | Alta |

### 8.5 Dados ausentes (especificação)

**Mecanismos**:

- **MCAR** (_Missing Completely at Random_): a ausência é puro acaso, independente de qualquer variável.
- **MAR** (_Missing at Random_): a ausência se explica por outras colunas observadas.
- **MNAR** (_Missing Not at Random_): a ausência depende do próprio valor que faltou. É o caso mais perigoso, e pede um **indicador binário de ausência** além da imputação.

**Estratégias**:

| Estratégia | Vantagem | Risco |
|---|---|---|
| Excluir registros | Simples | Reduz a amostra e enviesa se não for MCAR |
| Imputação simples (mediana/moda) | Preserva o N, estável | Reduz a variância, atenua correlações |
| Imputação por modelo (`KNNImputer`) | Preserva a estrutura multivariada | Mais complexa; risco de vazamento se ajustada antes do split |
| Indicador de ausência | Preserva o sinal de MNAR | Cria uma coluna a mais |

Regra mandatória: o parâmetro da imputação (mediana, vizinhos) é aprendido **só no treino**.

### 8.6 Seleção de atributos (especificação)

- **Irrelevantes:** sem relação com o alvo (ex.: `id_cliente`); eliminar.
- **Redundantes:** duplicam informação de outro atributo (multicolinearidade); manter o mais estável e interpretável.
- **Ruído e erro de rótulo:** registros duplicados com rótulos conflitantes ou erro no alvo; investigar na origem.
- A especificação recomenda manter um _benchmark_ com todas as variáveis antes de descartar preditores.

### 8.7 Análise exploratória e engenharia de atributos (especificação)

- **Correlação de Pearson** de cada variável numérica com o `churn`. Na especificação, as de maior associação foram chamados (+0,258), atrasos (+0,221), mensalidade (+0,159) e tempo de cliente (−0,220).
- **Discretização (_binning_):** transformar variável contínua em faixas. Bins ajustados à curva de risco (_optimal binning_, _WoE_, _target encoding_) superaram cortes arbitrários: a correlação da mensalidade subiu de 0,159 para 0,187.
- **Atributos combinados:** regras que juntam variáveis, como o "combo de risco triplo" (tempo ≤ 18 meses, chamados ≥ 2 e atrasos ≥ 1), com correlação +0,242.
- **Perfis de churn:** regras extraídas de uma árvore de decisão, por exemplo contrato mensal com muitos chamados.

> Os valores acima são os da especificação (dataset VF3). Os da nossa base foram recalculados na Fase 2 (seção 7.5) e diferem.

### 8.8 Transformações e balanceamento (especificação)

- **`StandardScaler`:** padroniza as numéricas (média 0, desvio 1), aprendendo média e desvio no treino.
- **One-Hot Encoding:** transforma categorias em colunas binárias, com `handle_unknown='ignore'` para não quebrar em produção diante de categorias novas.
- **Balanceamento por Random Over-Sampling (ROS):** replica exemplos da classe minoritária. Aplicado **só no treino**. Na especificação, elevou o recall de 48,5% para 60,3% à custa de mais falsos positivos.

Nenhum deles é aplicado neste miniprojeto; ficam como contexto para os seguintes.

### 8.9 Avaliação de modelos (contexto para o Miniprojeto 2)

Não são usados no Miniprojeto 1, mas explicam por que a base precisa ser preparada com cuidado:

- **Matriz de confusão:** VP, VN, FP e FN. Em churn, o falso negativo (perder o cliente sem agir) custa mais que o falso positivo (oferta desnecessária).
- **Acurácia, precisão, recall, F1:** a acurácia engana em bases desbalanceadas; precisão mede a eficiência do orçamento de retenção; recall mede a cobertura dos cancelamentos reais.
- **AUROC:** capacidade do modelo de ordenar o risco, independente do limiar de decisão.
- **KS2:** distância máxima entre as distribuições acumuladas dos scores de churn e não-churn.
- **Limiar de decisão:** por padrão 0,50; pode ser reduzido (ex.: 0,30) para aumentar o recall conforme a capacidade operacional.

---

## 9. Limitações e cuidados

- **Base sintética e didática.** As falhas foram inseridas de propósito; em dados reais o diagnóstico teria de ser mais amplo.
- **Uma única data base.** O split é aleatório e estratificado sobre uma só "foto". Não há validação temporal (out-of-time) nesta base, o que seria o ideal com várias fotos ao longo do tempo.
- **Teste de ausência com pouco poder.** Com 85 mensalidades ausentes no treino, o p-valor de 0,59 não descarta um mecanismo MAR ou MNAR.
- **Atrasos sem data.** `atrasos_6m` vem pronto, sem datas de atraso; por isso não foi possível criar janelas de atraso (30, 60, 90 dias) como a especificação ilustra.
- **Inconsistências temporais de chamados:** na Fase 1 foram registrados 52 eventos anteriores à aquisição e 31 posteriores ao cancelamento. A Fase 2 descarta os anteriores à aquisição; os 31 posteriores ao cancelamento pertencem aos 10 clientes já excluídos. Repetições por cliente/dia são removidas depois da validação temporal.
- **`chamados_totais` é igual a `chamados_suporte`** no treino tratado (nenhum cliente difere): é candidata a variável redundante nos próximos miniprojetos.
- **Os números da EDA da especificação são de outro dataset (VF3)** e não devem ser copiados.
- **Nunca olhar o teste** para decidir tratamento, limiar de corte ou seleção de variáveis.
- **Para o Miniprojeto 2 (validação cruzada):** preencher novamente dentro de cada divisão, a partir dos valores anteriores à imputação (`reconstruir` + `ajustar_parametros` por dobra). Usar o treino já imputado para ajustar cada divisão pode contaminar a validação.
- **Dados novos:** `aplicar_parametros(frame, parametros)` trata dados já consolidados, sem exigir `churn`. Para refazer as variáveis temporais, use `reconstruir` com a origem e as partições.
- **Excel:** os CSVs finais usam UTF-8 com BOM, vírgula como separador e ponto decimal. Se a configuração regional não reconhecer, importe escolhendo esses parâmetros.

---

## 10. Glossário

| Termo | Significado |
|---|---|
| **Churn** | Cancelamento do serviço pelo cliente |
| **Data base** | Dia da "foto" do cliente; define o que é passado e o que é desfecho |
| **Janela de desfecho** | Os 60 dias após a data base, em que o cancelamento é observado |
| **Visão de Dados / tabelão** | Tabela única, uma linha por cliente, com tudo consolidado |
| **Granularidade** | Nível de detalhe da unidade de análise (aqui, o cliente) |
| **Data leakage** | Informação indevida (futuro ou teste) contaminando o treino |
| **Split estratificado** | Divisão que preserva a proporção das classes nos dois conjuntos |
| **De-para** | Dicionário que converte valores não canônicos para o padrão |
| **Domínio categórico** | Conjunto fechado de valores válidos de uma coluna |
| **MCAR / MAR / MNAR** | Mecanismos de ausência: aleatório total, aleatório condicional, não aleatório |
| **Imputação** | Preenchimento de valores ausentes |
| **Contrato de dados** | Regras executáveis que geram alerta ou bloqueio do pipeline |
| **Maturação** | Tempo mínimo de casa para que o desfecho do cliente seja confiável |
| **ROS** | Random Over-Sampling: replicação da classe minoritária no treino |
| **Recall** | Fração dos cancelamentos reais que o modelo captura |
| **AUROC / KS2** | Medidas de capacidade do modelo de separar clientes que cancelam dos que ficam |
