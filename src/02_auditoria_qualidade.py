"""FASE 1 / passo 2 - Auditoria de qualidade (DIAGNÓSTICO apenas, sobre o TREINO).

Segue a Aula 2: inventário de atributos, 4 dimensões de qualidade (completude, validade,
consistência, unicidade), mini-auditoria por registro e contrato de dados (alerta/bloqueio).
O teste NÃO é lido aqui (Aula 3: o teste fica cego). Nada é corrigido nesta etapa; os
tratamentos entram na Fase 2.

Uso:  python src/02_auditoria_qualidade.py
"""
import json
import sys
import unicodedata

import pandas as pd

import config as cfg


def normaliza(txt) -> str:
    """minúsculas, sem acento e sem espaços nas pontas (para achar equivalências do de-para)."""
    s = unicodedata.normalize("NFKD", str(txt).strip().lower())
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def main() -> None:
    cfg.REPORTS.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(cfg.INTERIM / "visao_treino.csv")
    n = len(tr)

    # ---- 1) Violações por atributo (validade) e ausências (completude) ------------------
    falhas = pd.DataFrame(index=tr.index)          # True = registro viola a regra daquela coluna
    inventario = []
    nao_canonicos = {}

    for col, (lo, hi) in cfg.FAIXAS.items():
        ausente = tr[col].isna()
        fora = ~ausente & ~tr[col].between(lo, hi)
        if col == "atrasos_6m":                       # inteiro entre 0 e 6
            fora |= ~ausente & (tr[col] % 1 != 0)
        falhas[f"{col}__ausente"], falhas[f"{col}__fora_da_faixa"] = ausente, fora
        exemplos = sorted(tr.loc[fora, col].unique().tolist())[:6]
        inventario.append({"atributo": col, "tipo": "numérica", "regra": f"[{lo}, {hi}]",
                           "n_ausentes": int(ausente.sum()), "n_fora_da_faixa": int(fora.sum()),
                           "exemplos_invalidos": exemplos})

    for col in ("tipo_contrato", "forma_pagamento"):
        canon = cfg.DOMINIOS[col]
        mapa_norm = {normaliza(v): v for v in canon}
        ausente = tr[col].isna()
        invalido = ~ausente & ~tr[col].isin(canon)
        recuperavel = invalido & tr[col].map(lambda v: normaliza(v) in mapa_norm)
        irrecuperavel = invalido & ~recuperavel
        falhas[f"{col}__ausente"], falhas[f"{col}__nao_canonico"] = ausente, invalido
        nao_canonicos[col] = tr.loc[invalido, col].value_counts().to_dict()
        inventario.append({"atributo": col, "tipo": "categórica", "regra": sorted(canon),
                           "n_ausentes": int(ausente.sum()), "n_nao_canonicos": int(invalido.sum()),
                           "n_recuperaveis_por_de_para": int(recuperavel.sum()),
                           "n_irrecuperaveis": int(irrecuperavel.sum()),
                           "valores_nao_canonicos": nao_canonicos[col]})

    for col in ("fibra_optica", "debito_automatico", "churn"):
        ausente = tr[col].isna()
        invalido = ~ausente & ~tr[col].isin(cfg.DOMINIOS[col])
        falhas[f"{col}__ausente"], falhas[f"{col}__fora_do_dominio"] = ausente, invalido
        inventario.append({"atributo": col, "tipo": "binária", "regra": "{0, 1}",
                           "n_ausentes": int(ausente.sum()), "n_fora_do_dominio": int(invalido.sum())})

    # ---- 2) As quatro dimensões (conformidade em % de REGISTROS, como no slide 6) -------
    c_ausente = [c for c in falhas if c.endswith("__ausente")]
    c_valid = [c for c in falhas if not c.endswith("__ausente")]
    tem_aus, tem_inv = falhas[c_ausente].any(axis=1), falhas[c_valid].any(axis=1)
    inconsistente = (tr["chamados_30d"] > tr["chamados_60d"]) | (tr["chamados_60d"] > tr["chamados_suporte"]) \
        | (tr["chamados_suporte"] > tr["chamados_totais"])        # coerência entre colunas derivadas
    dims = pd.DataFrame([
        {"dimensao": "Completude", "conformidade_pct": round(100 * (1 - tem_aus.mean()), 2), "registros_com_falha": int(tem_aus.sum())},
        {"dimensao": "Validade", "conformidade_pct": round(100 * (1 - tem_inv.mean()), 2), "registros_com_falha": int(tem_inv.sum())},
        {"dimensao": "Consistência", "conformidade_pct": round(100 * (1 - inconsistente.mean()), 2), "registros_com_falha": int(inconsistente.sum())},
        {"dimensao": "Unicidade (id_cliente)", "conformidade_pct": round(100 * (1 - tr["id_cliente"].duplicated().mean()), 2),
         "registros_com_falha": int(tr["id_cliente"].duplicated().sum())},
    ])
    dims.to_csv(cfg.REPORTS / "fase1_auditoria_dimensoes_treino.csv", index=False)

    # ---- 3) Mini-auditoria: registro -> regras violadas ----------------------------------
    reg = falhas.copy()
    reg.insert(0, "id_cliente", tr["id_cliente"])
    reg["falhas"] = falhas.apply(lambda r: ";".join(c for c in falhas if r[c]), axis=1)
    reg = reg.loc[reg["falhas"] != "", ["id_cliente", "falhas"]]
    reg.to_csv(cfg.REPORTS / "fase1_registros_com_falhas_treino.csv", index=False)

    # ---- 4) Pista sobre o mecanismo de ausência (MCAR/MAR/MNAR) em mensalidade ------------
    from scipy.stats import chi2_contingency
    aus = tr["mensalidade_rs"].isna()
    p_churn = chi2_contingency(pd.crosstab(aus, tr["churn"]))[1]
    contrato_norm = tr["tipo_contrato"].map(lambda v: normaliza(v) if pd.notna(v) else "(ausente)")
    mecanismo = {
        "taxa_ausencia_mensalidade_pct": round(100 * aus.mean(), 2),
        "churn_pct_quando_ausente": round(100 * tr.loc[aus, "churn"].mean(), 2),
        "churn_pct_quando_presente": round(100 * tr.loc[~aus, "churn"].mean(), 2),
        "p_valor_qui_quadrado_ausencia_x_churn": round(float(p_churn), 4),
        "ausencia_por_tipo_contrato_pct": (tr.assign(aus=aus, ctr=contrato_norm).groupby("ctr")["aus"]
                                           .mean().mul(100).round(2).to_dict()),
        "obs": ("Pista, não conclusão: p-valor baixo (< 0,05) indicaria que a ausência se associa ao churn "
                "(MAR/MNAR -> considerar indicador de ausência); p-valor alto é compatível com MCAR."),
    }
    # Consistência temporal medida na consolidação (nível de evento, antes de agregar por cliente)
    log1 = json.loads((cfg.REPORTS / "fase1_log.json").read_text(encoding="utf-8"))
    consist_temporal = {"chamados_antes_da_aquisicao": log1["chamados_antes_da_aquisicao"],
                        "chamados_apos_churn": log1["chamados_apos_churn"],
                        "churn_anterior_a_data_base_excluidos": log1["excluidos_por_motivo"].get("churn_anterior_a_data_base", 0)}

    # ---- 5) Contrato de dados (Aula 2, slide 12): alerta ou bloqueio ----------------------
    contrato = []
    esquema_ok = all(c in tr.columns for c in cfg.COLUNAS_VISAO)
    contrato.append(("Validação de Esquema", "Crítica", "OK" if esquema_ok else "BLOQUEIO"))
    alvo_ok = (not tr["churn"].isna().any()) and set(tr["churn"].unique()) <= {0, 1}
    contrato.append(("Validação do Alvo", "Crítica", "OK" if alvo_ok else "BLOQUEIO"))
    taxa = aus.mean()
    contrato.append((f"Taxa de Ausência (mensalidade > {cfg.LIMITE_AUSENCIA_MENSALIDADE:.0%})", "Alta",
                     "ALERTA" if taxa > cfg.LIMITE_AUSENCIA_MENSALIDADE else "OK"))
    nc = sum(falhas[c].sum() for c in falhas if c.endswith("__nao_canonico"))
    contrato.append(("Domínio Categórico (valores não canônicos)", "Média", f"ALERTA: aplicar de-para ({int(nc)} registros)" if nc else "OK"))
    contrato.append(("Duplicatas de Chave", "Alta", "OK" if not tr["id_cliente"].duplicated().any() else "ALERTA"))
    contrato = pd.DataFrame(contrato, columns=["regra", "severidade", "resultado"])
    contrato.to_csv(cfg.REPORTS / "fase1_contrato_de_dados_treino.csv", index=False)

    saida = {"n_treino": n, "inventario": inventario, "dimensoes": dims.to_dict("records"),
             "consistencia_temporal_eventos_toda_a_base": consist_temporal,
             "mecanismo_ausencia_mensalidade": mecanismo, "contrato": contrato.to_dict("records")}
    (cfg.REPORTS / "fase1_auditoria_treino.json").write_text(json.dumps(saida, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"AUDITORIA DO TREINO (n={n})\n")
    print(dims.to_string(index=False), "\n")
    print(pd.DataFrame(inventario).drop(columns=["regra"]).fillna("").to_string(index=False), "\n")
    print("Consistência temporal (eventos, base toda, medida na consolidação):",
          json.dumps(consist_temporal, ensure_ascii=False), "\n")
    print(json.dumps(mecanismo, indent=2, ensure_ascii=False), "\n")
    print(contrato.to_string(index=False))
    print(f"\n{len(reg)} registros com ao menos uma falha -> reports/fase1_registros_com_falhas_treino.csv")
    if (contrato["resultado"] == "BLOQUEIO").any():
        print("[BLOQUEIO DO PIPELINE] regra crítica violada")
        sys.exit(1)


if __name__ == "__main__":
    main()
