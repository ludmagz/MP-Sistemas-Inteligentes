"""EDA complementar só no treino. Uso: python src/04_analises_complementares.py.

Usa tabela de contingência pagamento x churn e violinos de variáveis numéricas.
As saídas ficam separadas para preservar os artefatos e o manifesto da fase 2.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENTRADA = ROOT / 'data/processed/base_tratada_treino.csv'
SAIDA = ROOT / 'reports/analises_complementares'
RED, DARK = '#db1e2f', '#231f20'


def wilson(sucessos, total):
    """Intervalo de Wilson de 95% para proporções binomiais (análise descritiva)."""
    z = 1.959963984540054
    p = sucessos / total
    den = 1 + z*z/total
    centro = (p + z*z/(2*total)) / den
    margem = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total)) / den
    return centro-margem, centro+margem


def main():
    fonte_hash = hashlib.sha256(ENTRADA.read_bytes()).hexdigest()
    tr = pd.read_csv(ENTRADA)
    if tr.id_cliente.isna().any() or not tr.id_cliente.is_unique or not tr.churn.isin([0, 1]).all():
        raise ValueError('Identificador ou alvo inválido no treino')
    SAIDA.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 17,
                         'axes.spines.top': False, 'axes.spines.right': False})
    ordem = ['Boleto', 'Cartão', 'Pix']
    cont = pd.crosstab(tr.forma_pagamento, tr.churn).reindex(index=ordem, columns=[0, 1], fill_value=0)
    if int(cont.to_numpy().sum()) != len(tr):
        raise ValueError('Categoria de pagamento não reconhecida')
    pct = cont.div(cont.sum(axis=1), axis=0)
    # Independência em tabela 3 x 2, sem correção de continuidade.
    # Com 2 graus de liberdade, a cauda qui-quadrado é exp(-chi2/2).
    frequencias = cont.to_numpy(dtype=float)
    esperados = np.outer(frequencias.sum(axis=1), frequencias.sum(axis=0))/frequencias.sum()
    if (esperados <= 0).any():
        raise ValueError('A tabela precisa conter as duas classes e os três pagamentos')
    chi2 = float(np.sum((frequencias-esperados)**2/esperados))
    dof = (cont.shape[0]-1)*(cont.shape[1]-1)
    assert dof == 2
    p = float(np.exp(-chi2/2))
    v = float(np.sqrt(chi2/(len(tr)*min(cont.shape[0]-1, cont.shape[1]-1))))
    taxas = cont.rename(columns={0: 'sem_churn', 1: 'com_churn'}).copy()
    taxas['n'] = taxas.sem_churn + taxas.com_churn
    taxas['taxa_churn'] = taxas.com_churn/taxas.n
    intervalos = np.array([wilson(row.com_churn, row.n) for row in taxas.itertuples()])
    taxas['ic95_inferior'], taxas['ic95_superior'] = intervalos[:, 0], intervalos[:, 1]
    taxas.reset_index().to_csv(SAIDA/'pagamento_churn.csv', index=False, encoding='utf-8-sig')
    pct.rename(columns={0: 'sem_churn_pct', 1: 'com_churn_pct'}).mul(100).reset_index().to_csv(
        SAIDA/'pagamento_churn_percentuais.csv', index=False, encoding='utf-8-sig')
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), layout='constrained', gridspec_kw={'width_ratios': [1.05, 1.2]})
    ax = axes[0]
    ax.imshow(pct.to_numpy(), cmap='Reds', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks([0, 1], ['Sem churn', 'Com churn'])
    ax.set_yticks(range(3), ordem)
    ax.set_title('Contingência: proporção em cada pagamento', fontsize=17, pad=12)
    for i in range(3):
        for j in range(2):
            valor = pct.iloc[i, j]
            label = f'{valor*100:.1f}%'.replace('.', ',')+f'\nn = {cont.iloc[i,j]:,}'.replace(',', '.')
            ax.text(j, i, label, ha='center', va='center', fontsize=18, color='white' if valor>.55 else DARK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax = axes[1]
    rates = taxas.taxa_churn.to_numpy()
    erros = np.array([rates-intervalos[:, 0], intervalos[:, 1]-rates])*100
    bars = ax.bar(ordem, rates*100, color=RED, width=.55, yerr=erros, capsize=5, error_kw={'linewidth': 1.4})
    ax.axhline(tr.churn.mean()*100, color=DARK, linestyle='--', linewidth=1.3,
               label=f'Treino: {tr.churn.mean()*100:.1f}%'.replace('.', ','))
    ax.set_ylim(0, 55)
    ax.set_yticks([0, 10, 20, 30, 40, 50], [f'{x}%' for x in [0, 10, 20, 30, 40, 50]])
    ax.set_title('Churn por pagamento e IC de 95%', fontsize=17, pad=12)
    for bar, n, rate in zip(bars, taxas.n, rates):
        ax.text(bar.get_x()+bar.get_width()/2, rate*100+6,
                f'{rate*100:.1f}%'.replace('.', ','), ha='center', fontsize=19, fontweight='bold')
        ax.text(bar.get_x()+bar.get_width()/2, 2, f'n = {n:,}'.replace(',', '.'), ha='center', fontsize=14, color='white')
    ax.legend(loc='upper right', fontsize=13, frameon=False)
    fig.savefig(SAIDA/'pagamento_contingencia_taxas.png', dpi=180, facecolor='white')
    plt.close(fig)

    # Sensibilidade: a moda de pagamento não deve ser confundida com evidência observada.
    observados = tr.loc[tr.forma_pagamento_preenchido.eq(0)]
    obs = pd.crosstab(observados.forma_pagamento, observados.churn).reindex(index=ordem, columns=[0, 1], fill_value=0)
    obs_rates = obs[1]/obs.sum(axis=1)
    obs_rates.rename('taxa_churn').reset_index().to_csv(SAIDA/'pagamento_observado_sensibilidade.csv', index=False, encoding='utf-8-sig')

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), layout='constrained')
    resumos = []
    for ax, col, titulo, unidade in zip(axes,
        ['tempo_cliente_meses', 'mensalidade_rs'],
        ['Tempo de cliente', 'Mensalidade observada'],
        ['Meses completos', 'R$ por mês']):
        dados = tr if col=='tempo_cliente_meses' else tr.loc[tr.mensalidade_rs_preenchido.eq(0)]
        grupos = [dados.loc[dados.churn.eq(y), col].to_numpy() for y in (0, 1)]
        viol = ax.violinplot(grupos, positions=[1, 2], widths=.72, showmedians=True, showextrema=False, points=150)
        for body, cor in zip(viol['bodies'], [DARK, RED]):
            body.set_facecolor(cor)
            body.set_edgecolor(cor)
            body.set_alpha(.75)
        viol['cmedians'].set_color('white')
        viol['cmedians'].set_linewidth(2.3)
        ax.set_xticks([1, 2], [f'Sem churn\nn = {len(grupos[0]):,}'.replace(',', '.'), f'Com churn\nn = {len(grupos[1]):,}'.replace(',', '.')])
        ax.set(title=titulo, ylabel=unidade, xlim=(.4, 2.6))
        ax.grid(axis='y', alpha=.15)
        for y, g in enumerate(grupos):
            med = float(np.median(g))
            resumos.append({'atributo': col, 'churn': y, 'n': len(g), 'mediana': med,
                            'q25': float(np.quantile(g, .25)), 'q75': float(np.quantile(g, .75))})
            ax.annotate(f'Mediana {med:.2f}'.replace('.', ','), (y+1, med), xytext=(15, 8),
                        textcoords='offset points', fontsize=12,
                        bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .85})
    fig.savefig(SAIDA/'violinos_tempo_mensalidade.png', dpi=180, facecolor='white')
    plt.close(fig)
    pd.DataFrame(resumos).to_csv(SAIDA/'violinos_resumo.csv', index=False, encoding='utf-8-sig')
    resumo = {'n_treino': len(tr), 'chi2_pagamento_churn': float(chi2), 'graus_liberdade': int(dof),
              'p_valor': float(p), 'cramers_v': v, 'menor_frequencia_esperada': float(esperados.min()),
              'diferenca_maxima_taxas_pp': float((rates.max()-rates.min())*100),
              'taxas': taxas.taxa_churn.to_dict(), 'taxas_somente_observados': obs_rates.to_dict(),
              'violinos': resumos, 'fonte_sha256': fonte_hash,
              'interpretacao': 'Associação marginal fraca entre pagamento e churn nesta amostra; não prova irrelevância preditiva ou efeito causal.'}
    (SAIDA/'resumo.json').write_text(json.dumps(resumo, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    assert hashlib.sha256(ENTRADA.read_bytes()).hexdigest()==fonte_hash
    assert all(0 <= a <= rate <= b <= 1 for (a, b), rate in zip(intervalos, rates))
    assert int(taxas.com_churn.sum())==int(tr.churn.sum())
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


if __name__=='__main__':
    main()
