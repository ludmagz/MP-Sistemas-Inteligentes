"""Fase 2: python src/03_preparacao_analise.py. Preserva raw, interim e relatórios da fase 1."""
import hashlib
import importlib.metadata
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as cfg
from preparacao import (PREENCHER, CONTAGENS, ajustar_parametros, aplicar_parametros,
                        carregar_bruta, exigir, limpar_eventos, reconstruir, sanitizar,
                        salvar_json, validar)

REPORT = cfg.REPORTS / 'fase2'
FIG = REPORT / 'figuras'


def csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.10g', lineterminator='\n')


def hash_arquivo(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def qualidade(frame, etapa):
    limpo, motivos = sanitizar(frame)
    out = []
    for col in PREENCHER:
        m = motivos[col]
        out.append({'etapa': etapa, 'atributo': col, 'n_clientes': len(frame),
                    'ausentes_originais': int(m.eq('ausente_original').sum()),
                    'invalidos': int(m.str.contains('convertid').sum()),
                    'categorias_nao_canonicas': int(m.eq('padronizacao_categoria').sum()),
                    'sem_valor_valido': int(limpo[col].isna().sum())})
    return pd.DataFrame(out)


def figura(nome, fig):
    fig.savefig(FIG / nome, dpi=160, facecolor='white', metadata={'Software': 'Churn - Fase 2'})
    plt.close(fig)


def analisar(antes, depois, eventos_treino):
    """Única função de EDA: recebe somente linhas e eventos do treino."""
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    validos, _ = sanitizar(antes)
    numericas = ['tempo_cliente_meses', 'mensalidade_rs', 'atrasos_6m', *CONTAGENS]
    csv(depois[numericas].describe().T.rename_axis('atributo').reset_index(), REPORT / 'estatistica_descritiva_treino.csv')
    comparacao = []
    for col in PREENCHER[:2]:
        for grupo, s in [('observados_validos', validos[col].dropna()),
                         ('imputados', depois.loc[depois[col + '_preenchido'].eq(1), col]),
                         ('base_final', depois[col])]:
            comparacao.append({'atributo': col, 'grupo': grupo, 'n': len(s), 'media': s.mean(),
                               'mediana': s.median(), 'desvio': s.std(), 'min': s.min(), 'max': s.max()})
    csv(pd.DataFrame(comparacao), REPORT / 'comparacao_observados_imputados_treino.csv')
    q = pd.concat([qualidade(antes, 'antes'), qualidade(depois, 'depois')], ignore_index=True)
    csv(q, REPORT / 'qualidade_antes_depois_treino.csv')
    tabelas = []
    categorias = ['tipo_contrato', 'forma_pagamento', 'fibra_optica', 'debito_automatico']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for col, ax in zip(categorias, axes.flat):
        t = depois.groupby(col, dropna=False).churn.agg(n='size', churns='sum', taxa='mean').reset_index()
        t['atributo'] = col
        t = t.rename(columns={col: 'grupo'})
        tabelas.append(t)
        bars = ax.bar(t.grupo.astype(str), t.taxa * 100, color='#277a8c')
        ax.set(title=col, ylabel='Clientes com churn (%)', ylim=(0, 100))
        for bar, n in zip(bars, t.n):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+2, f'n={n}', ha='center')
    fig.suptitle('Churn por perfil — somente treino; associação não implica causalidade')
    figura('01_churn_por_perfil.png', fig)
    csv(pd.concat(tabelas, ignore_index=True), REPORT / 'churn_por_categoria_treino.csv')

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for col, ax in zip(['tempo_cliente_meses', 'mensalidade_rs', 'atrasos_6m', 'chamados_suporte'], axes.flat):
        if col in PREENCHER:
            v = validos[col].dropna()
            bins = np.arange(-.5, 7.5, 1) if col == 'atrasos_6m' else np.histogram_bin_edges(depois[col], bins=25)
            ax.hist([v, depois[col]], bins=bins, label=['Observados válidos', 'Após preenchimento'],
                    color=['#b2ccd0', '#277a8c'], histtype='step', linewidth=1.8)
        else:
            ax.hist(depois[col], bins=20, color='#277a8c')
        ax.set(title=col, ylabel='Clientes (treino)', xlabel='Valor na unidade original')
        if col in PREENCHER:
            ax.legend(fontsize=8)
    fig.suptitle('Distribuições e efeito do preenchimento')
    figura('02_distribuicoes.png', fig)

    corr_cols = numericas + ['fibra_optica', 'debito_automatico', 'churn']
    corr = depois[corr_cols].corr()
    csv(corr.rename_axis('atributo').reset_index(), REPORT / 'correlacoes_pearson_treino.csv')
    fig, ax = plt.subplots(figsize=(12, 10), layout='constrained')
    im = ax.imshow(corr.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=65, ha='right')
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f'{v:.2f}' if pd.notna(v) else 'n.a.', ha='center', va='center',
                    color='white' if abs(v) > .6 else 'black', fontsize=7)
    ax.set_title('Correlação de Pearson — treino após tratamento')
    fig.colorbar(im, ax=ax, shrink=.7)
    figura('03_correlacoes.png', fig)

    # Relações numéricas com o alvo: contagens, média e desvio por classe, sem modelo.
    agrupadas = depois.groupby('churn')[numericas].agg(['count', 'mean', 'std', 'median'])
    agrupadas.columns = ['__'.join(c) for c in agrupadas.columns]
    csv(agrupadas.reset_index(), REPORT / 'numericas_por_churn_treino.csv')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for col, ax in zip(['tempo_cliente_meses', 'mensalidade_rs', 'atrasos_6m', 'chamados_suporte'], axes.flat):
        grupos = [depois.loc[depois.churn.eq(y), col] for y in (0, 1)]
        ax.boxplot(grupos)
        ax.set_xticks([1, 2], [f'Sem churn\nn={len(grupos[0])}', f'Com churn\nn={len(grupos[1])}'])
        ax.set(title=col, ylabel='Unidade original')
    fig.suptitle('Distribuições por desfecho — somente treino')
    figura('04_numericas_por_churn.png', fig)

    e = eventos_treino.copy()
    e['mes'] = e.data_chamado.dt.strftime('%Y-%m')
    e['situacao'] = e.motivo.replace('', 'mantido')
    mensal = e.groupby(['mes', 'situacao']).size().rename('eventos').reset_index()
    csv(mensal, REPORT / 'chamados_por_mes_treino.csv')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    tabela = mensal.pivot(index='mes', columns='situacao', values='eventos').fillna(0)
    if not tabela.empty:
        tabela.plot.bar(stacked=True, ax=axes[0], colormap='Set2', rot=30)
    axes[0].set(title='Eventos registrados por mês e tratamento', ylabel='Eventos (treino)', xlabel='Mês')
    periodos = ['chamados_30d', 'chamados_30_59d', 'chamados_60_89d']
    pt = pd.DataFrame({'periodo_dias_antes_do_corte': ['0–29', '30–59', '60–89'],
                       'chamados': [int(depois[c].sum()) for c in periodos],
                       'n_clientes_treino': len(depois)})
    csv(pt, REPORT / 'chamados_por_periodo_treino.csv')
    bars = axes[1].bar(pt.periodo_dias_antes_do_corte, pt.chamados, color='#277a8c')
    axes[1].bar_label(bars)
    axes[1].set(title='Períodos sem sobreposição — eventos válidos únicos', ylabel='Chamados (treino)', xlabel='Dias antes de 21/09/2026')
    figura('05_chamados_no_tempo.png', fig)

    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    qa = q[q.etapa.eq('antes')]
    x = np.arange(len(qa))
    for i, (col, label, color) in enumerate([('ausentes_originais', 'Ausentes', '#b2ccd0'),
                                            ('invalidos', 'Inválidos', '#d7744b'),
                                            ('categorias_nao_canonicas', 'Grafias corrigidas', '#277a8c')]):
        ax.bar(x + (i-1)*.25, qa[col], width=.25, label=label, color=color)
    ax.set_xticks(x, qa.atributo)
    ax.set(ylabel='Ocorrências no treino', title='Qualidade antes do tratamento — zero ocorrências restantes após tratar')
    ax.legend()
    figura('06_qualidade.png', fig)


def dicionario(frame):
    descricoes = {
        'id_cliente': 'Chave preservada da fase 1; não é atributo para previsão.',
        'tempo_cliente_meses': 'Meses completos de calendário entre aquisição e 21/09/2026.',
        'mensalidade_rs': 'Mensalidade em reais; domínio [10,500]; mediana do treino quando preenchida.',
        'atrasos_6m': 'Número inteiro de faturas atrasadas em 6 meses, [0,6]; moda do treino.',
        'tipo_contrato': 'Mensal, Anual ou Bienal; moda do treino para ausência/desconhecida.',
        'forma_pagamento': 'Boleto, Cartão ou Pix; moda do treino para ausência/desconhecida.',
        'fibra_optica': 'Indicador original de fibra, 0 ou 1.',
        'debito_automatico': 'Indicador original de débito automático, 0 ou 1.',
        'churn': '1 se cancelamento entre 21/09/2026 e 20/11/2026, inclusive; 0 caso contrário.',
        'chamados_30d': 'Dias com chamado entre 0 e 29 dias antes do corte.',
        'chamados_60d': 'Dias com chamado entre 0 e 59 dias antes do corte (acumulado).',
        'chamados_suporte': 'Dias com chamado entre 0 e 89 dias antes do corte (acumulado).',
        'chamados_totais': 'Dias com chamado no histórico disponível, da aquisição até o corte; não é histórico vitalício comprovado.',
        'chamados_30_59d': 'chamados_60d menos chamados_30d: período de 30 a 59 dias antes do corte.',
        'chamados_60_89d': 'chamados_suporte menos chamados_60d: período de 60 a 89 dias antes do corte.'}
    for c in PREENCHER:
        descricoes[c + '_preenchido'] = f'1 se {c} era ausente ou inválido e foi preenchido; 0 se observado válido.'
    return pd.DataFrame([{'coluna': c, 'tipo': str(frame[c].dtype), 'descricao': descricoes[c]} for c in frame])


def main():
    fontes = [cfg.RAW_FILE, cfg.INTERIM / 'visao_treino.csv', cfg.INTERIM / 'visao_teste.csv']
    hashes = {str(p.relative_to(cfg.ROOT)): hash_arquivo(p) for p in fontes}
    treino, teste = [pd.read_csv(p) for p in fontes[1:]]
    exigir(len(treino) == 3493 and len(teste) == 1497, 'Contagens diferem das partições aprovadas')
    exigir(set(treino.id_cliente).isdisjoint(teste.id_cliente), 'Sobreposição de clientes')
    bruta = carregar_bruta()
    ativos = bruta[(bruta.aquisicao <= cfg.DATA_BASE) & (bruta.cancelamento.isna() | (bruta.cancelamento >= cfg.DATA_BASE))]
    exigir(cfg.MIN_TEMPO_DIAS == 0, 'Este protocolo mantém o filtro de maturação desligado')
    exigir(set(ativos.id_cliente) == set(treino.id_cliente) | set(teste.id_cliente), 'População difere da fase 1')
    eventos = limpar_eventos(bruta, cfg.DATA_BASE)
    rotulos = dict.fromkeys(treino.id_cliente, 'treino')
    rotulos.update(dict.fromkeys(teste.id_cliente, 'teste'))
    eventos['particao'] = eventos.id_cliente.map(rotulos).fillna('excluido_fase1')
    eventos['usado_na_base_final'] = eventos.motivo.eq('') & eventos.particao.ne('excluido_fase1')
    antes = [reconstruir(p, bruta, eventos) for p in (treino, teste)]
    parametros = ajustar_parametros(antes[0])
    finais, logs = [], []
    for nome, antigo, novo in zip(('treino', 'teste'), (treino, teste), antes):
        final, log = aplicar_parametros(novo, parametros, nome)
        validar(final)
        exigir(final.id_cliente.equals(antigo.id_cliente) and final.churn.equals(antigo.churn), 'ID, ordem ou alvo alterado')
        finais.append(final)
        logs.append(log)
    exigir(list(finais[0]) == list(finais[1]), 'Esquemas diferentes nas saídas')
    for p in (cfg.PROCESSED, REPORT, FIG):
        p.mkdir(parents=True, exist_ok=True)
    for nome, frame in zip(('treino', 'teste'), finais):
        csv(frame, cfg.PROCESSED / f'base_tratada_{nome}.csv')
    csv(pd.concat(logs, ignore_index=True), REPORT / 'alteracoes_valores.csv')
    csv(eventos[['id_cliente', 'particao', 'valor_original', 'data_chamado', 'motivo',
                 'repeticao_antes_validacao', 'usado_na_base_final']], REPORT / 'auditoria_eventos.csv')
    correcoes = []
    for nome, velho, novo in zip(('treino', 'teste'), (treino, teste), antes):
        for col in ['tempo_cliente_meses', 'chamados_30d', 'chamados_60d', 'chamados_suporte', 'chamados_totais']:
            for idx in velho.index[velho[col].ne(novo[col])]:
                correcoes.append({'particao': nome, 'id_cliente': velho.at[idx, 'id_cliente'], 'coluna': col,
                                  'valor_original': velho.at[idx, col], 'valor_final': novo.at[idx, col],
                                  'motivo': 'meses_calendario' if col == 'tempo_cliente_meses' else 'eventos_validos_unicos_por_dia'})
    csv(pd.DataFrame(correcoes), REPORT / 'correcoes_variaveis_derivadas.csv')
    excluidos = bruta[~bruta.id_cliente.isin(ativos.id_cliente)].copy()
    excluidos['motivo'] = np.where(excluidos.cancelamento < excluidos.aquisicao,
                                   'cancelamento_anterior_a_aquisicao_e_ao_corte', 'fora_da_populacao_da_fase1')
    csv(excluidos[['id_cliente', 'data_aquisicao_cliente', 'data_ocorrencia_churn', 'motivo']], REPORT / 'exclusoes_preservadas.csv')
    salvar_json(REPORT / 'parametros_preparacao.json', parametros)
    csv(dicionario(finais[0]), REPORT / 'dicionario_dados.csv')
    analisar(antes[0], finais[0], eventos[eventos.particao.eq('treino')])
    resumo = {'data_base': str(cfg.DATA_BASE.date()), 'fim_janela': str(cfg.DATA_FIM_JANELA.date()),
              'treino': {'n': len(finais[0]), 'churn': int(finais[0].churn.sum())},
              'teste': {'n': len(finais[1]), 'churn': int(finais[1].churn.sum())},
              'eventos_brutos_apos_deduplicar_linhas': len(eventos),
              'repeticoes_antes_validacao_temporal': int(eventos.repeticao_antes_validacao.sum()),
              'eventos_por_motivo': eventos.motivo.replace('', 'valido_unico').value_counts().sort_index().to_dict(),
              'eventos_usados_por_particao': eventos[eventos.usado_na_base_final].particao.value_counts().sort_index().to_dict(),
              'eventos_descartados_treino': eventos[(eventos.particao == 'treino') & eventos.motivo.ne('')].motivo.value_counts().sort_index().to_dict(),
              'parametros_treino': parametros['valores'],
              'preenchimentos_treino': {c: int(finais[0][c + '_preenchido'].sum()) for c in PREENCHER},
              'meses_corrigidos': sum(r['coluna'] == 'tempo_cliente_meses' for r in correcoes),
              'analise_treino': {
                  'prevalencia_churn': float(finais[0].churn.mean()),
                  'taxa_churn_por_contrato': finais[0].groupby('tipo_contrato').churn.mean().to_dict(),
                  'correlacao_com_churn': finais[0][['tempo_cliente_meses', 'mensalidade_rs',
                                                   'atrasos_6m', 'chamados_suporte', 'churn']].corr()['churn'].drop('churn').to_dict(),
                  'clientes_com_total_diferente_de_90d': int(finais[0].chamados_totais.ne(finais[0].chamados_suporte).sum())},
              'validacoes': {'ids_ordem_alvo_preservados': True, 'sem_sobreposicao': True,
                             'sem_ausencias_invalidos_infinitos': True, 'estatisticas_apenas_treino': True},
              'hipoteses': ['Acompanhamento completo até 20/11/2026 na base sintética.',
                           'Ausência de chamados significa nenhum evento registrado.',
                           'Um chamado por cliente por dia; repetições são duplicatas.',
                           'Filtro de maturação desligado; não há validação temporal com uma única fotografia.']}
    salvar_json(REPORT / 'resumo.json', resumo)
    documentar(resumo)
    exigir(hashes == {str(p.relative_to(cfg.ROOT)): hash_arquivo(p) for p in fontes}, 'Uma fonte foi modificada')
    saidas = sorted(list(cfg.PROCESSED.glob('base_tratada_*.csv')) +
                    [p for p in REPORT.rglob('*') if p.is_file() and p.name != 'manifesto.json'])
    manifesto = {'fontes_sha256': hashes, 'saidas_sha256': {str(p.relative_to(cfg.ROOT)): hash_arquivo(p) for p in saidas},
                 'python': platform.python_version(),
                 'dependencias': {lib: importlib.metadata.version(lib) for lib in ('pandas', 'numpy', 'openpyxl', 'matplotlib')}}
    salvar_json(REPORT / 'manifesto.json', manifesto)
    print('FASE 2 CONCLUÍDA')
    print(f'Treino: {len(finais[0])}; teste: {len(finais[1])}; colunas: {len(finais[0].columns)}')
    print('Preenchimento aprendido no treino:', parametros['valores'])
    print('Eventos por motivo:', resumo['eventos_por_motivo'])
    print('Relatórios:', REPORT)


def documentar(r):
    texto = f'''# Fase 2 — resultados e interpretação

Base de treino: **{r['treino']['n']} clientes**, com {r['treino']['churn']} churns.
Base de teste: **{r['teste']['n']} clientes**, com {r['teste']['churn']} churns.
IDs, ordem e rótulos preservados; nenhum cliente compartilhado. Nenhum modelo foi treinado.

## Limpeza de eventos e tempo

Dos {r['eventos_brutos_apos_deduplicar_linhas']} eventos originais após deduplicar linhas:
{chr(10).join('- ' + k + ': ' + str(v) for k, v in r['eventos_por_motivo'].items())}

Havia {r['repeticoes_antes_validacao_temporal']} repetições excedentes antes da validação temporal.
As causas são exclusivas no funil: primeiro datas inválidas temporalmente, depois repetições no mesmo dia.
Os eventos de clientes excluídos na fase 1 não entram na base final, mesmo se válidos por data.
Consulte auditoria_eventos.csv para o status de cada evento e exclusoes_preservadas.csv para as 10 exclusões.
O mês aproximado foi substituído por mês completo de calendário em {r['meses_corrigidos']} clientes.

## Preenchimento

Parâmetros calculados apenas nos valores válidos do treino:
{chr(10).join('- ' + k + ': ' + str(v) for k, v in r['parametros_treino'].items())}

Preenchimentos no treino (ausências originais mais valores invalidados):
{chr(10).join('- ' + k + ': ' + str(v) for k, v in r['preenchimentos_treino'].items())}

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

- Churn na amostra: {r['analise_treino']['prevalencia_churn']:.1%}.
{chr(10).join('- Contrato ' + k + ': ' + format(v, '.1%') + ' de churn.' for k, v in r['analise_treino']['taxa_churn_por_contrato'].items())}
{chr(10).join('- Correlação de ' + k + ' com churn: ' + format(v, '.3f') + '.' for k, v in r['analise_treino']['correlacao_com_churn'].items())}
- Clientes com total de chamados diferente da janela de 90 dias: {r['analise_treino']['clientes_com_total_diferente_de_90d']}.

Esses valores descrevem a base sintética tratada; não representam desempenho preditivo.
As contagens acumuladas são sobrepostas e estruturalmente correlacionadas; não são evidências
independentes. As duas colunas de períodos separados ajudam a examinar essa sobreposição.

## Hipóteses e limites

{chr(10).join('- ' + h for h in r['hipoteses'])}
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
'''
    (REPORT / 'LEIA_ME.md').write_text(texto, encoding='utf-8')


if __name__ == '__main__':
    main()
