# Fase 2 — resultados e interpretação

Base de treino: **3493 clientes**, com 1240 churns.
Base de teste: **1497 clientes**, com 532 churns.
IDs, ordem e rótulos preservados; nenhum cliente compartilhado. Nenhum modelo foi treinado.

## Limpeza de eventos e tempo

Dos 8597 eventos originais após deduplicar linhas:
- anterior_a_aquisicao: 52
- repeticao_cliente_dia: 109
- valido_unico: 8436

Havia 109 repetições excedentes antes da validação temporal.
As causas são exclusivas no funil: primeiro datas inválidas temporalmente, depois repetições no mesmo dia.
Os eventos de clientes excluídos na fase 1 não entram na base final, mesmo se válidos por data.
Consulte auditoria_eventos.csv para o status de cada evento e exclusoes_preservadas.csv para as 10 exclusões.
O mês aproximado foi substituído por mês completo de calendário em 1696 clientes.

## Preenchimento

Parâmetros calculados apenas nos valores válidos do treino:
- mensalidade_rs: 85.65
- atrasos_6m: 1
- tipo_contrato: Mensal
- forma_pagamento: Boleto

Preenchimentos no treino (ausências originais mais valores invalidados):
- mensalidade_rs: 91
- atrasos_6m: 36
- tipo_contrato: 16
- forma_pagamento: 13

Os quatro indicadores *_preenchido distinguem valor observado de valor estimado.
Não se usou churn para preencher. Mediana/moda preservam clientes, mas podem reduzir a variabilidade.
Os valores 99 de mensalidade são válidos; 99 atrasos violam o domínio de 0 a 6.
As categorias foram padronizadas antes do cálculo da moda; empate segue ordem crescente.

## Como ler as análises

Todas as tabelas e seis figuras da EDA usam apenas o treino. O teste foi lido para aplicar regras
e verificar integridade, não para escolher tratamentos ou produzir conclusões exploratórias.
Dados observados válidos e imputados são comparados em tabela e nas distribuições.
Taxas por grupo incluem n e número de churns. Correlações não demonstram causalidade e não
foram usadas para eliminar atributos. Variáveis constantes têm correlação indefinida (campo vazio/n.a.).
Janelas acumuladas: 0–29, 0–59 e 0–89 dias antes de 21/09/2026.
Períodos separados: 0–29, 30–59 e 60–89; os dois últimos são diferenças das acumuladas.
Essas contagens medem dias com pelo menos um chamado, pela regra de deduplicação adotada.
chamados_totais significa total **no histórico disponível**, não todo o histórico de vida do cliente.

## Achados descritivos no treino tratado

- Churn na amostra: 35.5%.
- Contrato Anual: 23.9% de churn.
- Contrato Bienal: 15.2% de churn.
- Contrato Mensal: 47.7% de churn.
- Correlação de tempo_cliente_meses com churn: -0.247.
- Correlação de mensalidade_rs com churn: 0.165.
- Correlação de atrasos_6m com churn: 0.226.
- Correlação de chamados_suporte com churn: 0.236.
- Clientes com total de chamados diferente da janela de 90 dias: 0.

Esses valores descrevem a base sintética tratada; não representam desempenho preditivo.
As contagens acumuladas são sobrepostas e estruturalmente correlacionadas; não são evidências
independentes. As duas colunas de períodos separados ajudam a examinar essa sobreposição.

## Hipóteses e limites

- Acompanhamento completo até 20/11/2026 na base sintética.
- Ausência de chamados significa nenhum evento registrado.
- Um chamado por cliente por dia; repetições são duplicatas.
- Filtro de maturação desligado; não há validação temporal com uma única fotografia.
- A presença de datas de desfecho futuras em relação ao dia de execução pertence ao cenário didático;
  não demonstra observação real já concluída nessa data.
- A consistência de 100% reportada na fase 1 verificava janelas agregadas, não os eventos de origem.
- Sem StandardScaler, One-Hot, balanceamento, seleção supervisionada ou treinamento de preditores.
- Os próximos projetos devem usar o mesmo isolamento e reajustar preenchimentos dentro de cada
  divisão de validação cruzada a partir dos dados anteriores à imputação, não dos CSVs já imputados.

## Reprodução

Na raiz do repositório: `python src/03_preparacao_analise.py`.
Pré-requisito: arquivos interim e base bruta da fase 1. O script não altera nenhum deles.
Parâmetros e regras estão em parametros_preparacao.json. Para novos dados já consolidados,
use aplicar_parametros(frame, parametros) de preparacao.py; churn é opcional nessa função.
Para refazer as variáveis temporais, use reconstruir com a origem e as partições preservadas.
manifesto.json registra versões e SHA-256 das entradas e das saídas.
Testes: `python -m unittest discover -s tests -v`.
