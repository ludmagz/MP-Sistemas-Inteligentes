# Análises complementares no treino

Reproduzir com `python src/04_analises_complementares.py`, a partir da raiz do repositório e com as dependências de `requirements.txt` instaladas. Não usa o teste, não altera as bases e não treina modelos.

- `pagamento_contingencia_taxas.png`: tabela de contingência (percentuais dentro de cada pagamento e contagens) e taxas de churn com intervalos de Wilson de 95%.
- `violinos_tempo_mensalidade.png`: distribuições por churn, com medianas e tamanhos dos grupos. A largura representa densidade relativa dentro de cada grupo, não o número de clientes. A mensalidade usa somente valores observados, para que a imputação não crie uma concentração artificial na mediana.
- Os CSVs contêm as contagens, taxas, intervalos e resumos dos violinos. `resumo.json` inclui o hash da entrada, V de Cramér, qui-quadrado, p-valor e uma análise de sensibilidade que exclui pagamentos imputados.

As taxas de churn de Boleto, Cartão e Pix são 35,96%, 34,24% e 36,48%. A diferença máxima é 2,24 pontos percentuais e V de Cramér é 0,0197, indicando associação marginal fraca nesta amostra. Isso não comprova irrelevância em combinação com outras características nem um efeito causal. Os intervalos descrevem a incerteza sob hipótese binomial; a base é sintética e não representa uma amostra demonstrada de uma população real.

No violino, as medianas do tempo de cliente são 24 meses sem churn e 17 meses com churn. Para mensalidades observadas, são R$ 80,895 e R$ 91,19. As distribuições se sobrepõem: são comparações descritivas, sem conclusão causal.

Os artefatos desta pasta são separados dos da fase 2 para preservar o manifesto anterior. Executar o script novamente deve produzir os mesmos PNGs, CSVs e JSON no mesmo ambiente.
