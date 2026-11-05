"""Parâmetros centrais do projeto de churn (CIn/UFPE - PBL Machine Learning).

Tudo que é decisão de projeto fica aqui, para o grupo poder alterar em um só lugar.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "base_churn_5000_VF2_aluno.xlsx"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

# --- Problema (Aula 1, slides 3-9) -------------------------------------------------
# "Foto" do cliente na data base; o desfecho é observado nos 60 dias seguintes.
DATA_BASE = pd.Timestamp("2026-09-21")
HORIZONTE_DIAS = 60
DATA_FIM_JANELA = DATA_BASE + pd.Timedelta(days=HORIZONTE_DIAS)  # 20/11/2026

# Janelas (em dias) para as variáveis derivadas de chamados (Aula 1, "variáveis derivadas").
# A de 90 dias é a variável do dicionário (chamados_suporte).
JANELAS_CHAMADOS = (30, 60, 90)

# Filtro de maturação (Aula 1, "Abordagens Recomendadas"). 0 = não filtra.
# Use 60 para excluir clientes com menos de 60 dias de casa na data base.
MIN_TEMPO_DIAS = 0

# --- Split (Aula 3, Módulo 1) ------------------------------------------------------
TEST_SIZE = 0.30
RANDOM_STATE = 42

# --- Dicionário de validação (Aula 2, slide 4) ------------------------------------
COLUNAS_BRUTAS = [
    "id_cliente", "data_aquisicao_cliente", "mensalidade_rs", "data_chamado",
    "atrasos_6m", "tipo_contrato", "forma_pagamento", "fibra_optica",
    "debito_automatico", "data_ocorrencia_churn",
]

COLUNAS_VISAO = [
    "id_cliente", "tempo_cliente_meses", "mensalidade_rs",
    "chamados_suporte", "chamados_30d", "chamados_60d", "chamados_totais",
    "atrasos_6m", "tipo_contrato", "forma_pagamento",
    "fibra_optica", "debito_automatico", "churn",
]

FAIXAS = {  # (mínimo, máximo) aceitos
    "tempo_cliente_meses": (0, 120),
    "mensalidade_rs": (10.0, 500.0),
    "chamados_suporte": (0, 50),
    "atrasos_6m": (0, 6),
}
DOMINIOS = {
    "tipo_contrato": {"Mensal", "Anual", "Bienal"},
    "forma_pagamento": {"Boleto", "Cartão", "Pix"},
    "fibra_optica": {0, 1},
    "debito_automatico": {0, 1},
    "churn": {0, 1},
}
# Colunas com ausência permitida pelo dicionário (mensalidade tem NA intencional)
OBRIGATORIAS = [c for c in COLUNAS_VISAO if c not in ("id_cliente", "mensalidade_rs")]
LIMITE_AUSENCIA_MENSALIDADE = 0.20  # contrato de dados (Aula 2, slide 12)
