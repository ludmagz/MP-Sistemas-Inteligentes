"""FASE 1 / passo 1 - Construção da Visão de Dados ("tabelão") e split treino/teste.

Ordem exigida pela Aula 3 (alerta temporal) e pela Aula 2 (slide 17):
    base bruta -> Visão de Dados (1 linha por cliente) -> SPLIT 70/30 -> (só depois) auditoria,
    tratamento, EDA e transformações.

Aqui NÃO há limpeza de categorias, imputação nem tratamento de outliers: isso é Fase 2 e
é feito depois do split, com estatísticas aprendidas só no treino.

Uso:  python src/01_visao_dados.py
"""
import json
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

import config as cfg


def bloquear(msg: str) -> None:
    """Regra de severidade crítica do contrato de dados (Aula 2, slide 12): interrompe o pipeline."""
    print(f"[BLOQUEIO DO PIPELINE] {msg}")
    sys.exit(1)


def parse_data(serie: pd.Series) -> pd.Series:
    """Converte para datetime aceitando dd/mm/aaaa (padrão) e aaaa-mm-dd (formato fora do padrão)."""
    s = serie.astype("string").str.strip()
    a = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    b = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    return a.fillna(b)


def main() -> None:
    cfg.INTERIM.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS.mkdir(parents=True, exist_ok=True)
    log: dict = {"data_base": str(cfg.DATA_BASE.date()), "horizonte_dias": cfg.HORIZONTE_DIAS,
                 "fim_janela": str(cfg.DATA_FIM_JANELA.date()), "min_tempo_dias": cfg.MIN_TEMPO_DIAS}

    # 1) Leitura + validação de esquema (bloqueio se faltar coluna obrigatória)
    bruta = pd.read_excel(cfg.RAW_FILE)
    faltando = [c for c in cfg.COLUNAS_BRUTAS if c not in bruta.columns]
    if faltando:
        bloquear(f"colunas obrigatórias ausentes: {faltando}")
    log["linhas_brutas"] = len(bruta)

    # 2) Unicidade da chave: duplicatas EXATAS são removidas ANTES do split, senão o mesmo
    #    cliente poderia cair em treino e teste (vazamento). id repetido com conteúdo
    #    diferente seria conflito insolúvel (Aula 2, slide 11) -> bloqueia.
    n_dup = int(bruta.duplicated().sum())
    df = bruta.drop_duplicates().reset_index(drop=True)
    if df["id_cliente"].duplicated().any():
        bloquear("id_cliente repetido com conteúdo divergente; investigar na origem")
    log["duplicatas_exatas_removidas"] = n_dup
    log["clientes_unicos"] = len(df)

    # 3) Datas
    df["dt_aquisicao"] = parse_data(df["data_aquisicao_cliente"])
    df["dt_churn"] = parse_data(df["data_ocorrencia_churn"])
    n_aq_iso = int(df["data_aquisicao_cliente"].astype("string").str.match(r"^\d{4}-\d{2}-\d{2}").sum())
    if df["dt_aquisicao"].isna().any():
        bloquear("data_aquisicao_cliente inválida ou ausente")
    if (df["data_ocorrencia_churn"].notna() & df["dt_churn"].isna()).any():
        bloquear("data_ocorrencia_churn presente mas não interpretável")
    log["aquisicao_formato_fora_do_padrao"] = n_aq_iso

    # 4) Chamados: uma célula traz várias datas separadas por vírgula -> explode e conta por cliente
    ev = (df[["id_cliente", "data_chamado", "dt_aquisicao", "dt_churn"]].dropna(subset=["data_chamado"])
          .assign(dt_chamado=lambda d: d["data_chamado"].str.split(","))
          .explode("dt_chamado"))
    ev["dt_chamado"] = parse_data(ev["dt_chamado"])
    if ev["dt_chamado"].isna().any():
        bloquear("data_chamado com data não interpretável")
    log["eventos_chamado"] = len(ev)
    # Eventos posteriores à data base seriam informação do futuro (leakage): descartados.
    n_pos = int((ev["dt_chamado"] > cfg.DATA_BASE).sum())
    ev = ev[ev["dt_chamado"] <= cfg.DATA_BASE].copy()
    ev["dias_atras"] = (cfg.DATA_BASE - ev["dt_chamado"]).dt.days
    log["chamados_apos_data_base_descartados"] = n_pos
    # Inconsistências temporais registradas para a auditoria (Aula 2: dimensão Consistência)
    log["chamados_antes_da_aquisicao"] = int((ev["dt_chamado"] < ev["dt_aquisicao"]).sum())
    log["chamados_apos_churn"] = int((ev["dt_chamado"] > ev["dt_churn"]).sum())

    cont = pd.DataFrame({"chamados_totais": ev.groupby("id_cliente").size()})
    for w in cfg.JANELAS_CHAMADOS:
        cont[f"chamados_{w}d"] = ev[ev["dias_atras"] < w].groupby("id_cliente").size()
    cont = cont.reindex(df["id_cliente"]).fillna(0).astype(int)
    cont = cont.rename(columns={"chamados_90d": "chamados_suporte"})  # variável do dicionário
    df = df.merge(cont, left_on="id_cliente", right_index=True, how="left")

    # 5) Tempo de cliente medido SEMPRE até a data base (nunca até a data do churn: seria vazamento)
    df["tempo_dias"] = (cfg.DATA_BASE - df["dt_aquisicao"]).dt.days
    df["tempo_cliente_meses"] = (df["tempo_dias"] / 30.4375).astype(int)  # meses completos

    # 6) População: quem estava ATIVO na data base (Aula 1, base didática "Tratada")
    motivo = pd.Series("", index=df.index)
    motivo[df["dt_churn"] < cfg.DATA_BASE] = "churn_anterior_a_data_base"
    motivo[(df["dt_aquisicao"] > cfg.DATA_BASE) & (motivo == "")] = "adquirido_apos_data_base"
    if cfg.MIN_TEMPO_DIAS > 0:
        motivo[(df["tempo_dias"] < cfg.MIN_TEMPO_DIAS) & (motivo == "")] = "tempo_de_casa_insuficiente"
    exclusoes = df.loc[motivo != "", ["id_cliente", "data_aquisicao_cliente", "data_ocorrencia_churn"]].assign(
        motivo=motivo[motivo != ""])
    exclusoes.to_csv(cfg.REPORTS / "fase1_exclusoes.csv", index=False)
    log["excluidos_por_motivo"] = exclusoes["motivo"].value_counts().to_dict()
    df = df[motivo == ""].copy()
    log["clientes_na_visao"] = len(df)
    log["clientes_com_menos_de_60d_na_visao"] = int((df["tempo_dias"] < 60).sum())

    # 7) Alvo: cancelamento efetivo nos 60 dias APÓS a data base (churn em DATA_BASE conta como 1,
    #    como no cliente C05 do slide da Aula 1)
    df["churn"] = ((df["dt_churn"] >= cfg.DATA_BASE) & (df["dt_churn"] <= cfg.DATA_FIM_JANELA)).astype(int)
    log["churn_apos_fim_da_janela_rotulado_0"] = int((df["dt_churn"] > cfg.DATA_FIM_JANELA).sum())

    visao = df[cfg.COLUNAS_VISAO].reset_index(drop=True)
    if visao["churn"].isna().any() or not set(visao["churn"].unique()) <= {0, 1}:
        bloquear("alvo churn fora de {0,1} ou com NA")

    # 8) SPLIT 70/30 estratificado, random_state=42 (Aula 3, Módulo 1)
    treino, teste = train_test_split(
        visao, test_size=cfg.TEST_SIZE, stratify=visao["churn"], random_state=cfg.RANDOM_STATE)
    treino = treino.sort_values("id_cliente").reset_index(drop=True)
    teste = teste.sort_values("id_cliente").reset_index(drop=True)
    assert set(treino["id_cliente"]).isdisjoint(teste["id_cliente"]), "cliente em treino e teste!"

    treino.to_csv(cfg.INTERIM / "visao_treino.csv", index=False)
    teste.to_csv(cfg.INTERIM / "visao_teste.csv", index=False)
    log["treino"] = {"n": len(treino), "churn": int(treino["churn"].sum()),
                     "prevalencia": round(float(treino["churn"].mean()), 4)}
    log["teste"] = {"n": len(teste), "churn": int(teste["churn"].sum()),
                    "prevalencia": round(float(teste["churn"].mean()), 4)}
    (cfg.REPORTS / "fase1_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(log, indent=2, ensure_ascii=False))
    print(f"\nSalvo em {cfg.INTERIM} (visao_treino.csv, visao_teste.csv) e {cfg.REPORTS}")


if __name__ == "__main__":
    main()
