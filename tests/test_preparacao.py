"""Contratos temporais, imputação sem alvo e isolamento do teste."""
import json
from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import config as cfg
from preparacao import (ajustar_parametros, aplicar_parametros, limpar_eventos,
                        meses_completos, reconstruir, sanitizar, validar)


def amostra():
    return pd.DataFrame({'id_cliente': ['A', 'B', 'C', 'D'],
                         'mensalidade_rs': [50., 99., 100., None],
                         'atrasos_6m': [0., 1., 1., None],
                         'tipo_contrato': ['mensal', 'Anual', 'Mensal', None],
                         'forma_pagamento': ['cartao', 'Pix', 'Cartão', None]})


class PreparacaoTest(unittest.TestCase):
    def test_calendario_nao_dias_medios(self):
        a = pd.to_datetime(pd.Series(['2026-08-21', '2026-08-22', '2026-07-21', '2024-02-29']))
        self.assertEqual(meses_completos(a, cfg.DATA_BASE).tolist(), [1, 0, 2, 30])

    def test_limites_e_um_evento_por_dia(self):
        corte = cfg.DATA_BASE
        datas = [(corte - pd.Timedelta(days=d)).strftime('%d/%m/%Y') for d in (0, 29, 30, 59, 60, 89, 90)]
        datas += [datas[0], '22/09/2026', '01/01/2019']
        b = pd.DataFrame({'id_cliente': ['A'], 'data_chamado': [', '.join(datas)],
                          'aquisicao': [pd.Timestamp('2020-01-01')], 'cancelamento': [pd.NaT],
                          'mensalidade_rs': [99.], 'atrasos_6m': [0], 'tipo_contrato': ['Mensal'],
                          'forma_pagamento': ['Pix'], 'fibra_optica': [1], 'debito_automatico': [0]})
        ev = limpar_eventos(b, corte)
        self.assertEqual(ev.motivo.value_counts().to_dict(),
                         {'': 7, 'repeticao_cliente_dia': 1, 'posterior_ao_corte': 1, 'anterior_a_aquisicao': 1})
        p = pd.DataFrame({c: [0] for c in cfg.COLUNAS_VISAO})
        p['id_cliente'] = 'A'
        out = reconstruir(p, b, ev)
        self.assertEqual(out[['chamados_30d', 'chamados_60d', 'chamados_suporte', 'chamados_totais',
                              'chamados_30_59d', 'chamados_60_89d']].iloc[0].tolist(), [2, 4, 6, 7, 2, 2])

    def test_prioridade_data_sobre_duplicata(self):
        b = pd.DataFrame({'id_cliente': ['A'], 'data_chamado': ['01/01/2019, 01/01/2019'],
                          'aquisicao': [pd.Timestamp('2020-01-01')]})
        ev = limpar_eventos(b, cfg.DATA_BASE)
        self.assertEqual(ev.motivo.tolist(), ['anterior_a_aquisicao'] * 2)
        self.assertEqual(int(ev.repeticao_antes_validacao.sum()), 1)

    def test_99_reais_valido_99_atrasos_invalido(self):
        a = amostra()
        a.loc[1, 'atrasos_6m'] = 99
        a.loc[2, 'mensalidade_rs'] = 9999
        s, r = sanitizar(a)
        self.assertEqual(s.loc[1, 'mensalidade_rs'], 99)
        self.assertTrue(pd.isna(s.loc[1, 'atrasos_6m']))
        self.assertTrue(pd.isna(s.loc[2, 'mensalidade_rs']))
        self.assertEqual(r.loc[1, 'atrasos_6m'], 'valor_invalido_convertido_em_ausente')

    def test_moda_empate_e_parametros_salvos_sem_alvo(self):
        a = amostra()
        a['atrasos_6m'] = [2, 1, 2, 1]
        a['tipo_contrato'] = ['Mensal', 'Anual', 'Mensal', 'Anual']
        p = ajustar_parametros(a)
        self.assertEqual(p['valores']['atrasos_6m'], 1)
        self.assertEqual(p['valores']['tipo_contrato'], 'Anual')
        novo = amostra().iloc[[3]].reset_index(drop=True)
        antes = json.dumps(p, sort_keys=True)
        x, log = aplicar_parametros(novo, json.loads(antes))
        self.assertEqual(x.loc[0, 'atrasos_6m'], 1)
        self.assertEqual(x.loc[0, 'mensalidade_rs'], 99)
        self.assertEqual(int(x.filter(like='_preenchido').sum(axis=1).iloc[0]), 4)
        self.assertEqual(len(log), 4)
        self.assertEqual(json.dumps(p, sort_keys=True), antes)

    def test_alvo_e_teste_nao_influenciam_ajuste(self):
        a = amostra()
        a['churn'] = [0, 1, 0, 1]
        p = ajustar_parametros(a)
        a['churn'] = 1 - a.churn
        self.assertEqual(p, ajustar_parametros(a))
        teste = amostra()
        teste['mensalidade_rs'] = 500
        aplicar_parametros(teste, p)
        self.assertEqual(p, ajustar_parametros(a))
        teste['mensalidade_rs'] = None
        x, _ = aplicar_parametros(teste, p)
        self.assertTrue(x.mensalidade_rs.eq(99).all())

    def test_falha_sem_valores_validos(self):
        a = amostra()
        a['atrasos_6m'] = 99
        with self.assertRaisesRegex(ValueError, 'Nenhum valor válido'):
            ajustar_parametros(a)

    def test_categoria_desconhecida_e_fracionario(self):
        p = ajustar_parametros(amostra())
        a = amostra().iloc[[0]].reset_index(drop=True)
        a.loc[0, 'tipo_contrato'] = 'Outro'
        a.loc[0, 'atrasos_6m'] = 1.5
        out, log = aplicar_parametros(a, p)
        self.assertEqual(out.loc[0, 'tipo_contrato'], 'Mensal')
        self.assertEqual(out.loc[0, 'atrasos_6m'], 1)
        self.assertTrue(log.motivo.str.contains('convertid').sum() == 2)

    def test_bloqueia_rotulo_divergente(self):
        b = pd.DataFrame({'id_cliente': ['A'], 'data_chamado': [None],
                          'aquisicao': [pd.Timestamp('2020-01-01')], 'cancelamento': [pd.NaT]})
        p = pd.DataFrame({c: [0] for c in cfg.COLUNAS_VISAO})
        p['id_cliente'], p['churn'] = 'A', 1
        with self.assertRaisesRegex(ValueError, 'Rótulos'):
            reconstruir(p, b, limpar_eventos(b, cfg.DATA_BASE))


if __name__ == '__main__':
    unittest.main()
