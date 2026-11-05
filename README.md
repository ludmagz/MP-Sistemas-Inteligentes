# Projeto de Churn — Miniprojeto 1 (CIn/UFPE · PBL Machine Learning)

Preparação da base de churn para os miniprojetos seguintes (supervisionado e não supervisionado).
Problema: classificação binária — o cliente cancela nos **60 dias** após a data base?

## Como rodar

```bash
pip install -r requirements.txt
python src/01_visao_dados.py        # Visão de Dados + split 70/30
python src/02_auditoria_qualidade.py  # diagnóstico de qualidade (só treino)
python src/03_preparacao_analise.py   # fase 2: correções, preenchimento e EDA (só treino)
```

A base bruta fica em `data/raw/base_churn_5000_VF2_aluno.xlsx`.


## Sumário

1. [Visão geral](#1-visão-geral)
2. [Conceitos explorados](#2-conceitos-explorados)
3. [Divisão do trabalho em 3 fases](#3-divisão-do-trabalho-em-3-fases)
4. [Fase 1 — o que foi feito](#4-fase-1--o-que-foi-feito)
5. [Fase 1 — resultados](#5-fase-1--resultados)
6. [Decisões de projeto](#6-decisões-de-projeto)
7. [Fase 2 implementada e Fase 3 pendente](#7-fase-2-implementada-e-fase-3-pendente)
8. [Como reproduzir](#8-como-reproduzir)
9. [Estrutura do repositório](#9-estrutura-do-repositório)
10. [Limitações e cuidados](#10-limitações-e-cuidados)
11. [Glossário](#11-glossário)
12. [Referências](#12-referências)

---

## 1. Visão geral

### O problema de negócio

Uma operadora quer agir **antes** do cancelamento. A pergunta é: _dado o perfil atual de um cliente, ele vai cancelar o serviço nos próximos 60 dias?_ _(Aula 1, slide 3)_

Tecnicamente é um problema de **classificação binária**: `churn = 1` (cancelou) ou `churn = 0` (permaneceu). No mercado se fala em "prever" porque se estima uma situação futura, mas o que o modelo faz é classificar _(Aula 1, slide 8)_.

A métrica que mais importa para o negócio é o **recall** (identificar o maior número possível de clientes que vão cancelar), ponderado pelo custo de agir e pela capacidade da equipe de retenção _(Aula 1, slide 8)_.

### O que este miniprojeto entrega

Este é o **Miniprojeto 1**. O objetivo não é treinar o modelo final, e sim **preparar a base de dados** que será usada nos miniprojetos seguintes:

| Miniprojeto | Conteúdo |
|---|---|
| **1 (este)** | Análise, tratamento e construção da base de dados |
| 2 | Algoritmos supervisionados (árvore de decisão, MLP, gradient boosting) |
| 3 | Algoritmos não supervisionados (K-means, K-prototypes, DBSCAN) |

**Entregáveis:** (1) apresentação em PPT de 15 minutos, enviada **apenas pelo Classroom** (não por e-mail); (2) a base de dados transformada; (3) o código no GitHub.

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

## 2. Conceitos explorados

### 2.1 Formulação do problema (Aula 1)

- **Horizonte de previsão (X = 60 dias):** o prazo em que o cancelamento é observado depois da "foto" do cliente. Costuma ser 30, 60 ou 90 dias, conforme o negócio _(Aula 1, slide 8)_.
- **Data base (data de corte):** o dia da "foto" do cliente. Tudo que entra como atributo deve ser conhecido **até** essa data. O desfecho (cancelou ou não) é observado **depois** dela.
- **Janela de observação × janela de desfecho:** o passado (de onde saem os atributos) e os 60 dias seguintes (de onde sai o rótulo).
- **Granularidade:** a unidade de análise. Aqui, **um cliente por linha**, numa foto no tempo, e não uma transação ou um evento _(Aula 1, slide 10)_.
- **Visão de Dados ("tabelão"):** a tabela única, com uma linha por unidade de análise e todas as informações consolidadas, construída a partir de várias fontes e eventos _(Aula 1)_.
- **Viés da janela de observação (maturação):** um cliente com poucos dias de casa não pode ser rotulado como "não churn" só porque ainda não houve tempo de ele cancelar. A aula recomenda (a) filtrar quem não tem o tempo mínimo de casa, (b) criar um modelo separado de _early churn_, ou (c) buscar outras alternativas _(Aula 1, "Abordagens Recomendadas")_.

### 2.2 Vazamento de dados (data leakage)

É o conceito mais importante do projeto. **Vazamento** acontece quando informação que não estaria disponível na hora da decisão (ou informação do conjunto de teste) contamina o treinamento. O resultado é uma avaliação otimista e falsa _(Aula 3, Módulo 1)_.

As cinco diretrizes da disciplina _(Aula 2, slide 17)_:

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

### 2.3 Divisão treino/teste (Aula 3)

- **Split 70/30 estratificado:** 70% para treino e 30% para teste, preservando a proporção de churn nos dois lados. Sem estratificar, a prevalência pode mudar e distorcer a avaliação.
- **`random_state=42`:** fixa o sorteio para o grupo todo obter o mesmo split (reprodutibilidade e auditabilidade).
- **Teste "cego":** o conjunto de teste simula a produção e não é usado em nenhuma decisão de tratamento.
- **Alternativas apresentadas:** divisão 50/25/25 (treino, validação, teste) e validação cruzada k-fold.

### 2.4 Qualidade de dados (Aula 2)

**Inventário de atributos:** documento que registra, para cada coluna, tipo, faixa válida, obrigatoriedade e comportamento esperado _(Aula 2, slide 4)_.

**As 4 dimensões formais de qualidade** _(Aula 2, slides 6 e 15)_, medidas em % de registros conformes:

| Dimensão | Pergunta |
|---|---|
| **Completude** | Os dados necessários estão preenchidos (sem NA)? |
| **Validade** | Respeitam tipo, faixa e domínio? |
| **Consistência** | As colunas são coerentes entre si (ex.: cancelamento depois da aquisição)? |
| **Unicidade** | Há duplicatas na chave primária? |

**Domínio categórico e valores não canônicos:** o domínio é o conjunto fechado de valores válidos de uma coluna (ex.: `{Mensal, Anual, Bienal}`). Um valor não canônico tem o mesmo significado, mas grafia fora do padrão (`mensal`, `cartao`, `PIX`). Corrige-se com um dicionário **de-para**, preservando o valor original em log _(Aula 2, slides 7 e 13)_.

**Chave primária:** a aula define `id_cliente + data_corte` (o cliente mais a "foto" no tempo) _(Aula 2, slide 15)_. Como há uma única data base, na prática a unicidade se verifica em `id_cliente`.

**Contrato de dados:** regras executáveis que disparam **alerta** ou **bloqueio** do pipeline _(Aula 2, slides 12 e 18)_:

| Regra | Gatilho | Ação | Severidade |
|---|---|---|---|
| Validação de esquema | Falta coluna obrigatória ou tipo diverge | Bloqueia | Crítica |
| Validação do alvo | `churn` fora de {0,1} ou com NA | Bloqueia | Crítica |
| Taxa de ausência | Mensalidade com mais de 20% de NA | Alerta + imputação | Alta |
| Domínio categórico | Valores não canônicos | De-para + log | Média |
| Duplicatas de chave | Chave repetida na partição | Mantém o mais recente + alerta | Alta |

### 2.5 Dados ausentes (Aula 2)

**Mecanismos** _(Aula 2, slide 9)_:

- **MCAR** (_Missing Completely at Random_): a ausência é puro acaso, independente de qualquer variável.
- **MAR** (_Missing at Random_): a ausência se explica por outras colunas observadas.
- **MNAR** (_Missing Not at Random_): a ausência depende do próprio valor que faltou. É o caso mais perigoso, e pede um **indicador binário de ausência** além da imputação.

**Estratégias** _(Aula 2, slide 10)_:

| Estratégia | Vantagem | Risco |
|---|---|---|
| Excluir registros | Simples | Reduz a amostra e enviesa se não for MCAR |
| Imputação simples (mediana/moda) | Preserva o N, estável | Reduz a variância, atenua correlações |
| Imputação por modelo (`KNNImputer`) | Preserva a estrutura multivariada | Mais complexa; risco de vazamento se ajustada antes do split |
| Indicador de ausência | Preserva o sinal de MNAR | Cria uma coluna a mais |

Regra mandatória: o parâmetro da imputação (mediana, vizinhos) é aprendido **só no treino** _(Aula 2, slides 8 e 10)_.

### 2.6 Seleção de atributos (Aula 2, slide 11)

- **Irrelevantes:** sem relação com o alvo (ex.: `id_cliente`); eliminar.
- **Redundantes:** duplicam informação de outro atributo (multicolinearidade); manter o mais estável e interpretável.
- **Ruído e erro de rótulo:** registros duplicados com rótulos conflitantes ou erro no alvo; investigar na origem.
- A aula recomenda manter um _benchmark_ com todas as variáveis antes de descartar preditores.

### 2.7 Análise exploratória e engenharia de atributos (Aula 3)

- **Correlação de Pearson** de cada variável numérica com o `churn`. Na Aula 3, as de maior associação foram chamados (+0,258), atrasos (+0,221), mensalidade (+0,159) e tempo de cliente (−0,220).
- **Discretização (_binning_):** transformar variável contínua em faixas. Bins ajustados à curva de risco (_optimal binning_, _WoE_, _target encoding_) superaram cortes arbitrários: a correlação da mensalidade subiu de 0,159 para 0,187.
- **Atributos combinados:** regras que juntam variáveis, como o "combo de risco triplo" (tempo ≤ 18 meses, chamados ≥ 2 e atrasos ≥ 1), com correlação +0,242.
- **Perfis de churn:** regras extraídas de uma árvore de decisão, por exemplo contrato mensal com muitos chamados.

> Os valores acima são os da Aula 3 (dataset VF3). Os da nossa base devem ser recalculados na Fase 2 e podem diferir.

### 2.8 Transformações e balanceamento (Aula 3)

- **`StandardScaler`:** padroniza as numéricas (média 0, desvio 1), aprendendo média e desvio no treino.
- **-Hot EncodingOne:** transforma categorias em colunas binárias, com `handle_unknown='ignore'` para não quebrar em produção diante de categorias novas.
- **Balanceamento por Random Over-Sampling (ROS):** replica exemplos da classe minoritária. Aplicado **só no treino**. Na Aula 3, elevou o recall de 48,5% para 60,3% à custa de mais falsos positivos.

### 2.9 Avaliação de modelos (contexto para o Miniprojeto 2)

Não são usados na Fase 1, mas explicam por que a base precisa ser preparada com cuidado:

- **Matriz de confusão:** VP, VN, FP e FN. Em churn, o falso negativo (perder o cliente sem agir) custa mais que o falso positivo (oferta desnecessária).
- **Acurácia, precisão, recall, F1:** a acurácia engana em bases desbalanceadas; precisão mede a eficiência do orçamento de retenção; recall mede a cobertura dos cancelamentos reais.
- **AUROC:** capacidade do modelo de ordenar o risco, independente do limiar de decisão.
- **KS2:** distância máxima entre as distribuições acumuladas dos scores de churn e não-churn.
- **Limiar de decisão:** por padrão 0,50; pode ser reduzido (ex.: 0,30) para aumentar o recall conforme a capacidade operacional.

---

## 3. Divisão do trabalho em 3 fases

O trabalho foi dividido para que cada fase tenha um resultado verificável e possa ser feita sem a equipe reunida. A ordem respeita o protocolo da disciplina: **Visão de Dados → split → qualidade → tratamento → EDA → transformação** _(Aula 3, "Alerta temporal")_.

| Fase | Conteúdo | Saídas principais | Status |
|---|---|---|---|
| **1. Construção** | Visão de Dados, alvo `churn`, split 70/30 estratificado, diagnóstico de qualidade (só treino) | `visao_treino.csv`, `visao_teste.csv`, relatórios de auditoria | **Concluída** |
| **2. Preparação** | Correções temporais, um chamado por cliente/dia, de-para, imputação e EDA no treino | Bases tratadas, regras e parâmetros em JSON, gráficos e tabelas | **Implementada** |
| **3. Entrega** | Organização final do repositório e apresentação de 15 min | Repositório no GitHub, PPT | A fazer |

**Por que o diagnóstico de qualidade está na Fase 1 e o tratamento na Fase 2:** o diagnóstico apenas mede e registra falhas, sem alterar dados, e já respeita o isolamento do teste. O tratamento modifica dados e aprende estatísticas, então depende de decisões do grupo.

---

## 4. Fase 1 — o que foi feito

Implementada em dois scripts: `src/01_visao_dados.py` e `src/02_auditoria_qualidade.py`, com todos os parâmetros em `src/config.py`.

### 4.1 `01_visao_dados.py` — Visão de Dados e split

Passo a passo:

1. **Leitura e validação de esquema.** Se faltar coluna obrigatória, o pipeline é bloqueado.
2. **Remoção de duplicatas exatas**, antes do split. Se existisse o mesmo `id_cliente` com conteúdo diferente, o pipeline seria bloqueado (conflito insolúvel).
3. **Interpretação das datas.** Aceita `dd/mm/aaaa` (padrão) e `aaaa-mm-dd` (15 datas de aquisição vieram assim).
4. **Tratamento dos chamados.** A célula `data_chamado` traz várias datas separadas por vírgula. O script separa cada data em um evento e conta por cliente:
   - `chamados_suporte`: últimos 90 dias antes da data base (variável do dicionário);
   - `chamados_30d` e `chamados_60d`: janelas menores;
   - `chamados_totais`: todos os chamados até a data base.
5. **Tempo de cliente.** `tempo_cliente_meses` = meses completos entre a aquisição e a **data base**.
6. **População.** Ficam os clientes ativos na data base. Quem cancelou antes dela sai (como C02, C07 e C10 no exemplo da Aula 1). Há também a regra para clientes adquiridos depois da data base (nenhum caso nesta base) e o filtro de maturação opcional.
7. **Alvo.** `churn = 1` se a data de cancelamento está entre a data base (inclusive) e o fim da janela de 60 dias; caso contrário, 0.
8. **Split.** `train_test_split(test_size=0.30, stratify=churn, random_state=42)`, com verificação de que nenhum cliente está nos dois conjuntos.
9. **Saídas.** Treino e teste em CSV, log de contagens e lista de clientes excluídos com o motivo.

### 4.2 `02_auditoria_qualidade.py` — diagnóstico (só treino)

O teste **não é lido**. Nenhum dado é alterado. O script produz:

1. **Inventário por atributo:** ausentes, fora da faixa, fora do domínio, valores não canônicos, e quantos deles o de-para recupera.
2. **As 4 dimensões**, em % de registros conformes.
3. **Mini-auditoria por registro:** lista de cada cliente com as regras que violou.
4. **Pista sobre o mecanismo de ausência** da mensalidade: taxa de ausência, churn entre ausentes e presentes, e teste qui-quadrado.
5. **Contrato de dados:** cada regra com resultado OK, ALERTA ou BLOQUEIO.

### 4.3 Variáveis geradas na Visão de Dados

| Variável | Tipo | Origem |
|---|---|---|
| `id_cliente` | chave | Base bruta (sai dos atributos do modelo) |
| `tempo_cliente_meses` | numérica | Aquisição até a data base |
| `mensalidade_rs` | numérica | Base bruta (ainda sem tratamento) |
| `chamados_suporte` | numérica | Chamados nos 90 dias antes da data base |
| `chamados_30d`, `chamados_60d` | numérica | Variáveis derivadas (Aula 1) |
| `chamados_totais` | numérica | Todos os chamados até a data base |
| `atrasos_6m` | numérica | Base bruta (ainda sem tratamento) |
| `tipo_contrato`, `forma_pagamento` | categórica | Base bruta (ainda sem de-para) |
| `fibra_optica`, `debito_automatico` | binária | Base bruta |
| `churn` | alvo | Cancelamento nos 60 dias após a data base |

---

## 5. Fase 1 — resultados

### 5.1 Funil da base

| Etapa | Quantidade |
|---|---|
| Linhas brutas | 5.020 |
| Duplicatas exatas removidas | 20 |
| Clientes únicos | 5.000 |
| Excluídos (cancelamento anterior à data base) | 10 |
| **Clientes na Visão de Dados** | **4.990** |
| Com churn na janela de 60 dias | 1.772 (35,5%) |

Os 10 excluídos têm cancelamento em janeiro de 2020, anterior à própria data de aquisição, o que também é uma inconsistência temporal.

### 5.2 Split

| Conjunto | Clientes | Churn | Prevalência |
|---|---|---|---|
| Treino (70%) | 3.493 | 1.240 | 35,50% |
| Teste (30%) | 1.497 | 532 | 35,54% |

Nenhum cliente aparece nos dois conjuntos. A prevalência foi preservada.

### 5.3 Conferência com a Aula 3

A Aula 3 reporta 1.240 churns no treino e 532 no teste, **os mesmos valores obtidos aqui**. Isso valida a escolha da data base (21/09/2026) e da janela de 60 dias.

O total de clientes é diferente: a aula usa N = 5.020 (3.514 treino e 1.506 teste), e nós temos 4.990. A diferença de 30 clientes corresponde às 20 duplicatas exatas removidas mais os 10 clientes com cancelamento anterior à data base. Os clientes sem churn são 3.248 na aula e 3.218 aqui (a mesma diferença de 30).

### 5.4 Diagnóstico de qualidade (treino, n = 3.493)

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

**Consistência temporal** (medida por evento, na consolidação, na base toda): 52 chamados anteriores à data de aquisição e 31 posteriores ao cancelamento. Foram registrados e ficam para decisão na Fase 2, porque a agregação por cliente não os revela.

**Contrato de dados:** esquema OK, alvo OK, taxa de ausência OK (2,43% contra o limite de 20%), duplicatas OK. Único alerta: valores não canônicos (114 registros), a corrigir por de-para.

### 5.5 Observações para a Fase 2

- `chamados_totais` é praticamente igual a `chamados_suporte` (médias de 1,71 nos dois no treino), porque quase todos os chamados caem nos últimos 90 dias. É candidata a **variável redundante**.
- 14 clientes têm menos de 60 dias de casa (ver decisão sobre maturação abaixo).

---

## 6. Decisões de projeto

Os parâmetros da fase 1 ficam em `src/config.py`. As regras da fase 2 estão em `src/preparacao.py` e são registradas com os valores aprendidos em `reports/fase2/parametros_preparacao.json`.

| Decisão | Valor adotado | Justificativa | Alternativa |
|---|---|---|---|
| Data base | 21/09/2026 | Os exemplos da Aula 1 usam essa data, e ela reproduz exatamente os 1.772 churns da Aula 3 | — |
| Horizonte | 60 dias | Definido na Aula 1 | 30 ou 90 dias |
| Fim da janela | 20/11/2026 | Data base + 60 dias; o último cancelamento da base é 20/11/2026 | — |
| Churn exatamente na data base | Conta como 1 | Mesmo tratamento do cliente C05 no slide da Aula 1 | — |
| Tempo de cliente | Até a data base | Medir até o cancelamento vazaria o futuro | — |
| Split | 70/30, estratificado, seed 42 | Aula 3 | 50/25/25 ou k-fold |
| Duplicatas | Removidas antes do split | Evita o mesmo cliente no treino e no teste | — |
| Filtro de maturação | **Desligado** (`MIN_TEMPO_DIAS = 0`) | Mantém a coerência com a Aula 3; só 14 clientes (0,3%) têm menos de 60 dias de casa, e a janela de desfecho de todos já terminou | Ligar com 60 (Aula 1 recomenda como forma mais segura) |
| Variáveis de chamados | 30d, 60d, 90d e total | Aula 1 sugere variáveis derivadas | Manter só a de 90 dias |

**Decisões fechadas na Fase 2:** filtro de maturação desligado; mensalidades fora de [10,500] e atrasos não inteiros ou fora de [0,6] viram ausências; imputação por mediana da mensalidade e moda dos atrasos/categorias, aprendidas só no treino. Chamados anteriores à aquisição ou posteriores ao corte são descartados; repetições no mesmo cliente/dia contam uma vez. Não há balanceamento nem treinamento de modelos neste miniprojeto.

---

## 7. Fase 2 implementada e Fase 3 pendente

### Fase 2 — Preparação

Implementada em `src/03_preparacao_analise.py`, com regras reutilizáveis em `src/preparacao.py`.
Todas as estatísticas de preenchimento são aprendidas **só no treino**. Nenhum preditor é treinado.

1. **Preservação:** lê a base original e as partições da fase 1, sem alterá-las. Não refaz o sorteio. Confere IDs, ordem, população e rótulos.
2. **Reconstrução:** meses completos de calendário; descarta chamados anteriores à aquisição e posteriores ao corte; depois remove repetições por cliente/dia. O total representa apenas o histórico disponível.
3. **De-para e erros:** padroniza categorias; mensalidades fora de [10,500] e atrasos não inteiros ou fora de [0,6] viram ausências. R$ 99 é válido; 99 atrasos não.
4. **Imputação:** mediana para mensalidade e moda para atrasos, contrato e pagamento. Empates usam menor valor numérico ou primeira categoria alfabética. Cada campo tem indicador `*_preenchido`; logs preservam valores originais, motivos e resultados.
5. **EDA só no treino:** estatísticas descritivas, distribuições observadas versus preenchidas, taxas por grupo com tamanho amostral, correlações, boxplots por churn e chamados por mês/período. Não se selecionam variáveis usando o teste.
6. **Janelas:** 0–29, 0–59 e 0–89 dias acumulados. Duas novas colunas representam 30–59 e 60–89 dias por diferenças. Um dia com vários chamados conta uma vez.
7. **Saídas:** `data/processed/base_tratada_treino.csv` e `base_tratada_teste.csv`, com as mesmas unidades originais e quatro indicadores de preenchimento; relatórios em `reports/fase2/`.

Não há StandardScaler, One-Hot, ROS, cortes supervisionados nem seleção de atributos. Esses conceitos aparecem no resumo das aulas como contexto dos miniprojetos seguintes.
As regras e os valores de preenchimento são persistidos em `reports/fase2/parametros_preparacao.json`.
Para novos dados consolidados: `aplicar_parametros(frame, parametros)`; a função não exige churn.
Os arquivos finais usam CSV UTF-8 com BOM, vírgula como separador e ponto decimal. No Excel, importe escolhendo esses parâmetros se a configuração regional não reconhecer automaticamente.

Consulte `reports/fase2/LEIA_ME.md` para resultados, hipóteses e interpretação. O dicionário, as alterações de valores, correções de atributos, auditoria de cada evento e exclusões preservadas ficam na mesma pasta, junto a seis figuras e tabelas. `manifesto.json` registra versões e hashes SHA-256 das entradas e saídas.

**Importante para os próximos projetos:** durante validação cruzada, preencher novamente dentro de cada divisão, a partir dos valores anteriores à imputação. Usar todo o treino já imputado para ajustar cada divisão pode contaminar a validação.

**Verificação:** `python -m unittest discover -s tests -v`. A execução também valida ausência de nulos/infinitos, domínios, integridade dos IDs/rótulos, ordem e coerência das contagens.

### Fase 3 — Entrega

1. **Repositório no GitHub:** README final, `requirements.txt`, estrutura limpa, código executável de ponta a ponta.
2. **Apresentação de 15 minutos** (PPT), enviada pelo Classroom. Roteiro sugerido: problema e conceitos → Visão de Dados e alvo → split e prevenção de vazamento → auditoria de qualidade → tratamentos → EDA → base final → decisões, limitações e próximos passos.

---

## 8. Como reproduzir

Requisitos: **Python 3.9 ou superior**. Bibliotecas: `pandas`, `numpy`, `scikit-learn`, `scipy`, `openpyxl`, `matplotlib` (ver `requirements.txt`). O código foi testado com pandas 3.x e scikit-learn 1.9.

```bash
# 1. ambiente virtual
python -m venv .venv

# 2. ativar
.venv\Scripts\Activate.ps1        # Windows (PowerShell)
source .venv/bin/activate         # macOS / Linux

# 3. instalar (use python -m pip, veja a nota abaixo)
python -m pip install -r requirements.txt

# 4. rodar a Fase 1, a partir da pasta raiz do projeto
python src/01_visao_dados.py
python src/02_auditoria_qualidade.py
python src/03_preparacao_analise.py
```

> **Nota (Windows com Python da Microsoft Store):** usar apenas `pip install` pode instalar no Python global em vez do ambiente virtual, e o `python` do ambiente passa a não achar as bibliotecas (`ModuleNotFoundError`). Usar `python -m pip` evita isso.

**Conferência rápida:** a execução correta mostra 5.020 linhas brutas, 20 duplicatas removidas, 4.990 clientes na visão, treino com 3.493 clientes (1.240 churns) e teste com 1.497 (532 churns).

---

## 9. Estrutura do repositório

```
.
├── README.md
├── requirements.txt
├── src/
│   ├── config.py                  # parâmetros e decisões do projeto
│   ├── 01_visao_dados.py          # Visão de Dados + alvo + split
│   ├── 02_auditoria_qualidade.py  # diagnóstico de qualidade (só treino)
│   ├── 03_preparacao_analise.py   # fase 2: tratamento, relatórios e EDA
│   └── preparacao.py             # regras de limpeza e preenchimento reutilizáveis
├── data/
│   ├── raw/                       # base bruta (não editar)
│   ├── interim/                   # visao_treino.csv, visao_teste.csv
│   └── processed/                 # base transformada (Fase 2)
├── reports/                       # fase 1 preservada; fase2/ contém resultados e figuras
└── tests/                         # testes de contratos temporais e isolamento
```

Relatórios gerados em `reports/`:

| Arquivo | Conteúdo |
|---|---|
| `fase1_log.json` | Contagens de cada etapa e inconsistências temporais |
| `fase1_exclusoes.csv` | Clientes excluídos da visão e o motivo |
| `fase1_auditoria_treino.json` | Auditoria completa (inventário, dimensões, mecanismo de ausência, contrato) |
| `fase1_auditoria_dimensoes_treino.csv` | As 4 dimensões de qualidade |
| `fase1_contrato_de_dados_treino.csv` | Resultado de cada regra do contrato de dados |
| `fase1_registros_com_falhas_treino.csv` | Cada cliente com falha e as regras violadas |

---

## 10. Limitações e cuidados

- **Base sintética e didática.** As falhas foram inseridas de propósito; em dados reais o diagnóstico teria de ser mais amplo.
- **Uma única data base.** O split é aleatório e estratificado sobre uma só "foto". Não há validação temporal (out-of-time) nesta base, o que seria o ideal com várias fotos ao longo do tempo.
- **Teste de ausência com pouco poder.** Com 85 mensalidades ausentes no treino, o p-valor de 0,59 não descarta um mecanismo MAR ou MNAR.
- **Atrasos sem data.** `atrasos_6m` vem pronto, sem datas de atraso; por isso não foi possível criar janelas de atraso (30, 60, 90 dias) como a Aula 1 ilustra.
- **Inconsistências temporais de chamados:** na fase 1 foram registrados 52 eventos anteriores à aquisição e 31 posteriores ao cancelamento. A fase 2 descarta os anteriores à aquisição; os 31 posteriores ao cancelamento pertencem aos 10 clientes já excluídos. Repetições por cliente/dia são removidas depois da validação temporal.
- **Os números da EDA da Aula 3 são de outro dataset (VF3)** e não devem ser copiados: precisam ser recalculados na nossa base.
- **Nunca olhar o teste** para decidir tratamento, limiar de corte ou seleção de variáveis.

---

## 11. Glossário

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

---

## 12. Referências

- **Aula 1 — Entendimento do Problema e dos Dados** (Germano Vasconcelos, CIn/UFPE): formulação do problema, dicionário da base, granularidade, Visão de Dados, viés da janela de observação.
- **Aula 2 — Checagem, Análise de Qualidade e Consistência dos Dados:** inventário, dimensões de qualidade, mecanismos de ausência, imputação, contrato de dados, protocolo anti-vazamento.
- **Aula 3 — Preparação Final dos Dados, Modelagem com Árvore de Decisão e Avaliação de Desempenho:** split 70/30, hiperparâmetros, métricas, balanceamento, discretização e correlação.
