"""Regras da fase 2. Nenhum modelo preditivo e nenhum ajuste sobre o teste."""
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg

PREENCHER = ('mensalidade_rs', 'atrasos_6m', 'tipo_contrato', 'forma_pagamento')
CONTAGENS = ('chamados_30d', 'chamados_60d', 'chamados_suporte', 'chamados_totais',
             'chamados_30_59d', 'chamados_60_89d')


def exigir(condicao, mensagem):
    if not condicao:
        raise ValueError(mensagem)


def parse_datas(serie):
    s = serie.astype('string').str.strip()
    return pd.to_datetime(s, format='%d/%m/%Y', errors='coerce').fillna(
        pd.to_datetime(s, format='%Y-%m-%d', errors='coerce'))


def meses_completos(aquisicao, corte):
    return ((corte.year - aquisicao.dt.year) * 12 + corte.month - aquisicao.dt.month
            - (corte.day < aquisicao.dt.day).astype(int)).astype(int)


def normalizar(valor):
    s = unicodedata.normalize('NFKD', str(valor).strip().lower())
    return ''.join(c for c in s if not unicodedata.combining(c))


def carregar_bruta():
    b = pd.read_excel(cfg.RAW_FILE)
    exigir(set(cfg.COLUNAS_BRUTAS) <= set(b), 'Esquema incompleto na base bruta')
    b = b[cfg.COLUNAS_BRUTAS].drop_duplicates().reset_index(drop=True)
    exigir(b.id_cliente.notna().all() and b.id_cliente.is_unique, 'IDs ausentes ou conflitantes na origem')
    b['aquisicao'] = parse_datas(b.data_aquisicao_cliente)
    b['cancelamento'] = parse_datas(b.data_ocorrencia_churn)
    exigir(b.aquisicao.notna().all(), 'Aquisição inválida')
    exigir((b.data_ocorrencia_churn.isna() | b.cancelamento.notna()).all(), 'Cancelamento não interpretável')
    return b


def limpar_eventos(bruta, corte):
    e = bruta[['id_cliente', 'data_chamado', 'aquisicao']].dropna(subset=['data_chamado']).copy()
    e['valor_original'] = e.data_chamado.astype(str).str.split(',')
    e = e.explode('valor_original').reset_index(drop=True)
    e['data_chamado'] = parse_datas(e.valor_original)
    exigir(e.data_chamado.notna().all(), 'Data de chamado não interpretável')
    e['repeticao_antes_validacao'] = e.duplicated(['id_cliente', 'data_chamado'])
    e['motivo'] = ''
    e.loc[e.data_chamado < e.aquisicao, 'motivo'] = 'anterior_a_aquisicao'
    e.loc[(e.data_chamado > corte) & e.motivo.eq(''), 'motivo'] = 'posterior_ao_corte'
    validos = e.motivo.eq('')
    repetidos = e.loc[validos].duplicated(['id_cliente', 'data_chamado'])
    e.loc[repetidos.index[repetidos], 'motivo'] = 'repeticao_cliente_dia'
    e['dias_atras'] = (corte - e.data_chamado).dt.days
    return e


def reconstruir(particao, bruta, eventos):
    exigir(set(cfg.COLUNAS_VISAO) <= set(particao), 'Partição sem as colunas da fase 1')
    exigir(particao.id_cliente.notna().all() and particao.id_cliente.is_unique, 'ID ausente ou repetido na partição')
    exigir(set(particao.id_cliente) <= set(bruta.id_cliente), 'Cliente da partição ausente na origem')
    fonte = bruta.set_index('id_cliente').loc[particao.id_cliente].reset_index()
    exigir((fonte.aquisicao <= cfg.DATA_BASE).all(), 'Cliente adquirido após o corte na partição')
    exigir((fonte.cancelamento.isna() | (fonte.cancelamento >= cfg.DATA_BASE)).all(),
           'Cliente já cancelado na partição')
    alvo = ((fonte.cancelamento >= cfg.DATA_BASE) & (fonte.cancelamento <= cfg.DATA_FIM_JANELA)).astype(int)
    exigir(np.array_equal(alvo.to_numpy(), particao.churn.to_numpy()), 'Rótulos da fase 1 divergem da origem')
    out = fonte[['id_cliente', 'mensalidade_rs', 'atrasos_6m', 'tipo_contrato',
                 'forma_pagamento', 'fibra_optica', 'debito_automatico']].copy()
    out['tempo_cliente_meses'] = meses_completos(fonte.aquisicao, cfg.DATA_BASE)
    bons = eventos[eventos.motivo.eq('') & eventos.id_cliente.isin(particao.id_cliente)]
    total = bons.groupby('id_cliente').size()
    out['chamados_totais'] = out.id_cliente.map(total).fillna(0).astype(int)
    for janela, col in ((30, 'chamados_30d'), (60, 'chamados_60d'), (90, 'chamados_suporte')):
        contagem = bons[bons.dias_atras < janela].groupby('id_cliente').size()
        out[col] = out.id_cliente.map(contagem).fillna(0).astype(int)
    out['churn'] = particao.churn.to_numpy()
    out['chamados_30_59d'] = out.chamados_60d - out.chamados_30d
    out['chamados_60_89d'] = out.chamados_suporte - out.chamados_60d
    return out[cfg.COLUNAS_VISAO + ['chamados_30_59d', 'chamados_60_89d']]


def sanitizar(frame):
    """Limpeza por contrato fixo; não estima parâmetros nem consulta o alvo."""
    out = frame.copy()
    motivos = pd.DataFrame('', index=out.index, columns=PREENCHER)
    for col in PREENCHER:
        ausente = out[col].isna() | out[col].astype('string').str.strip().eq('').fillna(False)
        motivos.loc[ausente, col] = 'ausente_original'
        if col in ('mensalidade_rs', 'atrasos_6m'):
            v = pd.to_numeric(out[col], errors='coerce')
            lo, hi = cfg.FAIXAS[col]
            valido = v.between(lo, hi) & np.isfinite(v)
            if col == 'atrasos_6m':
                valido &= v.mod(1).eq(0)
            motivos.loc[~ausente & ~valido, col] = 'valor_invalido_convertido_em_ausente'
            out[col] = v.where(valido)
        else:
            mapa = {normalizar(v): v for v in sorted(cfg.DOMINIOS[col])}
            canon = out[col].map(lambda v: mapa.get(normalizar(v)) if pd.notna(v) else None)
            motivos.loc[~ausente & canon.isna(), col] = 'categoria_desconhecida_convertida_em_ausente'
            motivos.loc[~ausente & canon.notna() & out[col].ne(canon), col] = 'padronizacao_categoria'
            out[col] = canon
    return out, motivos


def ajustar_parametros(treino):
    limpo, _ = sanitizar(treino)
    valores = {}
    for col in PREENCHER:
        s = limpo[col].dropna()
        exigir(len(s) > 0, f'Nenhum valor válido no treino para {col}')
        valores[col] = float(s.median()) if col == 'mensalidade_rs' else sorted(s.mode().tolist())[0]
    valores['atrasos_6m'] = int(valores['atrasos_6m'])
    return {'versao': 1, 'aprendido_em': 'treino', 'n_treino': len(treino), 'valores': valores,
            'regras_temporais': {'data_base': str(cfg.DATA_BASE.date()),
                                'fim_janela_churn': str(cfg.DATA_FIM_JANELA.date()),
                                'horizonte_dias': cfg.HORIZONTE_DIAS,
                                'chamados': 'aquisição <= evento <= corte; um evento por cliente/dia',
                                'janelas_dias_atras': {'30d': [0, 29], '60d': [0, 59], '90d': [0, 89]},
                                'tempo_cliente': 'meses completos de calendário', 'min_tempo_dias': 0},
            'estrategias': {c: 'mediana' if c == 'mensalidade_rs' else 'moda' for c in PREENCHER},
            'desempate_moda': 'menor valor numérico ou primeira categoria em ordem alfabética',
            'faixas': {c: list(cfg.FAIXAS[c]) for c in ('mensalidade_rs', 'atrasos_6m')},
            'dominios': {c: sorted(cfg.DOMINIOS[c]) for c in ('tipo_contrato', 'forma_pagamento')}}


def aplicar_parametros(frame, parametros, particao='novos_dados'):
    """Pode receber atributos sem churn. JSON e esta função substituem um modelo serializado."""
    exigir(parametros['faixas'] == {c: list(cfg.FAIXAS[c]) for c in ('mensalidade_rs', 'atrasos_6m')},
           'Faixas atuais divergem das regras salvas')
    exigir(parametros['dominios'] == {c: sorted(cfg.DOMINIOS[c]) for c in ('tipo_contrato', 'forma_pagamento')},
           'Domínios atuais divergem das regras salvas')
    out, motivos = sanitizar(frame)
    logs = []
    for col in PREENCHER:
        faltante = out[col].isna()
        out[col + '_preenchido'] = faltante.astype(int)
        out[col] = out[col].fillna(parametros['valores'][col])
        for idx in motivos.index[motivos[col].ne('')]:
            logs.append({'particao': particao, 'id_cliente': frame.at[idx, 'id_cliente'], 'coluna': col,
                         'valor_original': frame.at[idx, col], 'motivo': motivos.at[idx, col],
                         'acao': 'preenchimento_' + parametros['estrategias'][col] if faltante.at[idx] else 'de_para',
                         'valor_final': out.at[idx, col]})
    out['atrasos_6m'] = out.atrasos_6m.astype(int)
    return out, pd.DataFrame(logs, columns=['particao', 'id_cliente', 'coluna', 'valor_original', 'motivo', 'acao', 'valor_final'])


def validar(frame):
    exigir(not frame.isna().any().any(), 'Ausência na base final')
    exigir(frame.id_cliente.is_unique, 'Cliente repetido na base final')
    numericas = frame.select_dtypes(include='number')
    exigir(np.isfinite(numericas.to_numpy()).all(), 'Valor infinito na base final')
    for col, (lo, hi) in cfg.FAIXAS.items():
        exigir(frame[col].between(lo, hi).all(), f'Faixa inválida: {col}')
    for col, dominio in cfg.DOMINIOS.items():
        if col in frame:
            exigir(frame[col].isin(dominio).all(), f'Domínio inválido: {col}')
    for col in ('tempo_cliente_meses', 'atrasos_6m') + CONTAGENS:
        exigir((frame[col].ge(0) & frame[col].mod(1).eq(0)).all(), f'Contagem inválida: {col}')
    exigir((frame.chamados_30d <= frame.chamados_60d).all()
           and (frame.chamados_60d <= frame.chamados_suporte).all()
           and (frame.chamados_suporte <= frame.chamados_totais).all(), 'Janelas incoerentes')
    exigir((frame.chamados_30_59d == frame.chamados_60d - frame.chamados_30d).all()
           and (frame.chamados_60_89d == frame.chamados_suporte - frame.chamados_60d).all(), 'Períodos incoerentes')
    for col in PREENCHER:
        exigir(frame[col + '_preenchido'].isin([0, 1]).all(), 'Indicador inválido')


def salvar_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
