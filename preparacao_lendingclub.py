# -*- coding: utf-8 -*-
"""
Modelo de Risco de Crédito - Preparação da base Lending Club (base principal)

Base: Kaggle wordsforthewise/lending-club (empréstimos concedidos 2007-2018)
Saída: dados_lendingclub/lendingclub_base.csv  (valores monetários em R$)

Só entram variáveis CONHECIDAS NO MOMENTO DO PEDIDO (modelo de concessão):
  - NÃO entram: taxa de juros, grade, parcela (decisões do credor);
    pagamentos, recuperações, FICO posterior (acontecem depois da concessão);
    estado, CEP, cargo (identificação / risco de discriminação geográfica).

Filtros:
  - pedidos individuais (pedidos conjuntos somam a renda de duas pessoas)
  - contratos encerrados: Fully Paid -> 0 | Charged Off / Default -> 1
  - safras maduras: prazo do contrato terminado até dez/2018; sem isso os
    contratos recentes "bons" ainda não tiveram tempo de virar calote
"""

# %% Configuração
import os
import time

import numpy as np
import pandas as pd

PASTA_LC = r"C:\Users\ltvia\.cache\kagglehub\datasets\wordsforthewise\lending-club\versions\3"
# Aceita o CSV descompactado ou o .gz original
CANDIDATOS = [
    os.path.join(PASTA_LC, "accepted_2007_to_2018q4.csv", "accepted_2007_to_2018Q4.csv"),
    os.path.join(PASTA_LC, "accepted_2007_to_2018Q4.csv.gz"),
]
PASTA_SAIDA = "dados_lendingclub"
ARQ_SAIDA = os.path.join(PASTA_SAIDA, "lendingclub_base.csv")
DATA_CORTE = pd.Timestamp("2018-12-31")

# Mesma convenção de moeda do projeto
try:
    from preprocessamento_credito import TAXA_CAMBIO
except ImportError:
    TAXA_CAMBIO = 5.70

COLUNAS_ORIGEM = [
    # identificação do contrato e alvo
    "loan_status", "issue_d", "application_type",
    # proposta
    "loan_amnt", "term", "purpose",
    # cliente
    "annual_inc", "emp_length", "home_ownership",
    # bureau / histórico de crédito
    "fico_range_low", "fico_range_high", "dti", "earliest_cr_line", "inq_last_6mths",
    "delinq_2yrs", "pub_rec", "pub_rec_bankruptcies", "revol_util", "revol_bal",
    "open_acc", "total_acc", "mort_acc",
]

STATUS = {
    "Fully Paid": 0,
    "Does not meet the credit policy. Status:Fully Paid": 0,
    "Charged Off": 1,
    "Default": 1,
    "Does not meet the credit policy. Status:Charged Off": 1,
}

FINALIDADE = {
    "debt_consolidation": "QUITACAO_DIVIDAS",
    "credit_card": "CARTAO_CREDITO",
    "home_improvement": "REFORMA",
    "major_purchase": "COMPRA_BEM",
    "car": "VEICULO",
    "small_business": "NEGOCIO_PROPRIO",
    "medical": "SAUDE",
    "house": "IMOVEL",
    "moving": "MUDANCA",
    "vacation": "VIAGEM",
    "wedding": "CASAMENTO",
}  # demais (other, renewable_energy, educational) -> OUTROS

MORADIA = {"RENT": "ALUGUEL", "MORTGAGE": "FINANCIADO", "OWN": "PROPRIO"}  # demais -> ALUGUEL


# %% Funções
def _n(v):
    return f"{v:,}".replace(",", ".")


def ler(caminho, tamanho_bloco=250_000):
    """Lê em blocos, filtrando cada um (a base completa não cabe em memória
    de uma vez em máquinas com pouca RAM)."""
    t0 = time.time()
    print(f"Lendo {caminho}\n  ({len(COLUNAS_ORIGEM)} de 151 colunas, em blocos)...")
    blocos, lidas = [], 0
    for bloco in pd.read_csv(caminho, usecols=COLUNAS_ORIGEM, chunksize=tamanho_bloco,
                             dtype={"term": str, "emp_length": str, "revol_util": str}):
        lidas += len(bloco)
        bloco = bloco[bloco["loan_status"].isin(STATUS)]
        blocos.append(bloco)
    df = pd.concat(blocos, ignore_index=True)
    print(f"  {_n(lidas)} linhas lidas | {_n(len(df))} encerradas | {time.time() - t0:.0f}s")
    df.attrs["lidas"] = lidas
    return df


def preparar(lc, verbose=True):
    etapas = {"lidas": lc.attrs.get("lidas", len(lc))}
    lc = lc.dropna(subset=["loan_amnt", "annual_inc", "loan_status"])

    lc = lc[lc["application_type"].fillna("Individual").str.strip().str.lower() == "individual"]

    lc = lc[lc["loan_status"].isin(STATUS)]
    etapas["individuais encerrados"] = len(lc)

    emissao = pd.to_datetime(lc["issue_d"], format="%b-%Y", errors="coerce")
    prazo = lc["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    fim = emissao + pd.to_timedelta(prazo * 30.44, unit="D")
    ok = (fim <= DATA_CORTE) & emissao.notna()
    lc, emissao, prazo = lc[ok], emissao[ok], prazo[ok]
    etapas["safras maduras"] = len(lc)

    lc = lc[lc["annual_inc"] > 0]
    etapas["renda > 0"] = len(lc)

    inicio = pd.to_datetime(lc["earliest_cr_line"], format="%b-%Y", errors="coerce")
    emp = lc["emp_length"].astype("string").str.strip()
    emp_anos = emp.str.extract(r"(\d+)")[0].astype(float)
    emp_anos[emp.str.startswith("<", na=False)] = 0.0

    renda = lc["annual_inc"].astype(float)
    valor = lc["loan_amnt"].astype(float)
    dti = lc["dti"].astype(float)
    dti = dti.where((dti >= 0) & (dti <= 100))  # valores negativos ou 999 = inválidos

    out = pd.DataFrame({
        "inadimplente": lc["loan_status"].map(STATUS).astype(int),
        "ano_emissao": emissao.dt.year,
        # proposta
        "valor_emprestimo": (valor * TAXA_CAMBIO).round(2),
        "prazo_meses": prazo.astype(int),
        "finalidade": lc["purpose"].map(FINALIDADE).fillna("OUTROS"),
        # cliente
        "renda_anual": (renda * TAXA_CAMBIO).round(2),
        "emprestimo_renda": (valor / renda).round(4),
        "tempo_emprego": emp_anos.clip(upper=10),
        "moradia": lc["home_ownership"].map(MORADIA).fillna("ALUGUEL"),
        # bureau
        "score_credito": (lc["fico_range_low"] + lc["fico_range_high"]) / 2,
        "dti": dti,
        "historico_credito_anos": np.floor((emissao - inicio).dt.days / 365.25),
        "consultas_6m": lc["inq_last_6mths"],
        "atrasos_2a": lc["delinq_2yrs"],
        "registros_negativos": lc["pub_rec"],
        "falencias": lc["pub_rec_bankruptcies"],
        "uso_rotativo": lc["revol_util"].astype(str).str.rstrip("%").replace("nan", np.nan).astype(float),
        "saldo_rotativo": (lc["revol_bal"] * TAXA_CAMBIO).round(2),
        "linhas_abertas": lc["open_acc"],
        "linhas_total": lc["total_acc"],
        "financiamentos_imob": lc["mort_acc"],
    }, index=lc.index)
    out = out[out["historico_credito_anos"].notna() & (out["historico_credito_anos"] >= 0)]
    etapas["histórico válido"] = len(out)

    if verbose:
        print("FILTROS")
        for k, v in etapas.items():
            print(f"  {k:<22} {v:>10,}".replace(",", "."))
    return out.reset_index(drop=True)


# %% Execução
if __name__ == "__main__":
    caminho = next((c for c in CANDIDATOS if os.path.exists(c)), None)
    if caminho is None:
        raise FileNotFoundError(f"Base Lending Club não encontrada em {PASTA_LC}")
    base = preparar(ler(caminho))
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    base.to_csv(ARQ_SAIDA, index=False)
    print(f"\n{_n(len(base))} contratos | inadimplência {base['inadimplente'].mean():.1%} | "
          f"valores em R$ (taxa {TAXA_CAMBIO})")
    print(f"Salvo em {ARQ_SAIDA}")
