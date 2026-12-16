# -*- coding: utf-8 -*-
"""
Modelo de Risco de Crédito - Análise descritiva da base Lending Club

Pré-requisito: preparacao_lendingclub.py (gera dados_lendingclub/lendingclub_base.csv)
Gráficos salvos em resultados_lendingclub/eda/
"""

# %% Imports
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ARQ = os.path.join("dados_lendingclub", "lendingclub_base.csv")
PASTA_GRAF = os.path.join("resultados_lendingclub", "eda")
os.makedirs(PASTA_GRAF, exist_ok=True)
ALVO = "inadimplente"

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

df = pd.read_csv(ARQ)
NUM = ["valor_emprestimo", "renda_anual", "emprestimo_renda", "tempo_emprego", "score_credito",
       "dti", "historico_credito_anos", "consultas_6m", "atrasos_2a", "registros_negativos",
       "falencias", "uso_rotativo", "saldo_rotativo", "linhas_abertas", "linhas_total",
       "financiamentos_imob"]
CAT = ["prazo_meses", "finalidade", "moradia"]


def titulo(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# %% 1. Estrutura
titulo("1. ESTRUTURA")
print(f"Contratos: {len(df):,} | variáveis: {len(NUM) + len(CAT)} "
      f"({len(NUM)} numéricas, {len(CAT)} categóricas)".replace(",", "."))
print(f"Duplicatas: {df.duplicated().sum()}")
aus = df[NUM + CAT].isna().agg(["sum", "mean"]).T
aus = aus[aus["sum"] > 0]
aus.columns = ["ausentes", "%"]
aus["%"] = (aus["%"] * 100).round(2)
aus["inadimpl_%_ausentes"] = [(df.loc[df[c].isna(), ALVO].mean() * 100).round(1) for c in aus.index]
print("\nValores ausentes (e inadimplência entre eles; média geral "
      f"{df[ALVO].mean() * 100:.1f}%):")
print(aus.to_string())


# %% 2. Variável-alvo
titulo("2. INADIMPLÊNCIA")
print(f"Geral: {df[ALVO].mean():.2%} ({df[ALVO].sum():,} inadimplentes)".replace(",", "."))
safra = df.groupby("ano_emissao")[ALVO].agg(["size", "mean"])
safra["mean"] = (safra["mean"] * 100).round(1)
print("\nPor safra (ano de emissão):")
print(safra.rename(columns={"size": "contratos", "mean": "inadimpl_%"}).T.to_string())


# %% 3. Numéricas
titulo("3. VARIÁVEIS NUMÉRICAS")
desc = df[NUM].describe(percentiles=[.01, .25, .5, .75, .99]).T
desc = desc[["mean", "min", "1%", "25%", "50%", "75%", "99%", "max"]]
print(desc.round(2).to_string())

print("\nMediana por classe e poder de separação (AUC da variável sozinha):")
linhas = []
for c in NUM:
    m = df[c].notna()
    auc = roc_auc_score(df.loc[m, ALVO], df.loc[m, c])
    linhas.append({"variavel": c,
                   "mediana_bons": df.loc[df[ALVO] == 0, c].median(),
                   "mediana_maus": df.loc[df[ALVO] == 1, c].median(),
                   "AUC_isolada": max(auc, 1 - auc),
                   "direcao": "maior = mais risco" if auc > 0.5 else "maior = menos risco"})
sep = pd.DataFrame(linhas).sort_values("AUC_isolada", ascending=False)
print(sep.round(3).to_string(index=False))

print("\nInadimplência (%) por quintil:")
quint = {}
for c in NUM:
    q = pd.qcut(df[c], 5, duplicates="drop")
    t = df.groupby(q, observed=True)[ALVO].mean() * 100
    quint[c] = list(t.round(1)) + [np.nan] * (5 - len(t))
print(pd.DataFrame(quint, index=[f"Q{i}" for i in range(1, 6)]).T.to_string())


# %% 4. Categóricas
titulo("4. VARIÁVEIS CATEGÓRICAS")
for c in CAT:
    t = df.groupby(c)[ALVO].agg(["size", "mean"]).sort_values("size", ascending=False)
    t["%_base"] = (t["size"] / len(df) * 100).round(1)
    t["inadimpl_%"] = (t["mean"] * 100).round(1)
    print(f"\n{c}")
    print(t[["size", "%_base", "inadimpl_%"]].rename(columns={"size": "contratos"}).to_string())

print("\nContagens de eventos negativos (0 vs 1+):")
for c in ["consultas_6m", "atrasos_2a", "registros_negativos", "falencias"]:
    g = df.groupby(np.where(df[c] > 0, "1+", "0"))[ALVO].agg(["size", "mean"])
    print(f"  {c:<22} " + " | ".join(f"{k}: {v['size'] / len(df):5.1%} da base, "
                                       f"inadimpl {v['mean']:.1%}" for k, v in g.iterrows()))


# %% 5. Score de crédito
titulo("5. SCORE DE CRÉDITO (FICO)")
faixas = pd.cut(df["score_credito"], [600, 660, 680, 700, 720, 740, 760, 800, 850])
t = df.groupby(faixas, observed=True)[ALVO].agg(["size", "mean"])
t["%_base"] = (t["size"] / len(df) * 100).round(1)
t["inadimpl_%"] = (t["mean"] * 100).round(1)
print(t[["size", "%_base", "inadimpl_%"]].rename(columns={"size": "contratos"}).to_string())


# %% 6. Correlações fortes
titulo("6. CORRELAÇÕES (Spearman, |r| >= 0,5)")
corr = df[NUM].corr(method="spearman")
pares = [(a, b, corr.loc[a, b]) for i, a in enumerate(NUM) for b in NUM[i + 1:]
         if abs(corr.loc[a, b]) >= 0.5]
for a, b, r in sorted(pares, key=lambda x: -abs(x[2])):
    print(f"  {a:<24} x {b:<24} {r:+.2f}")


# %% 7. Gráficos
cores = {0: "#4c78a8", 1: "#e45756"}
fig, eixos = plt.subplots(3, 4, figsize=(20, 13))
graf = ["score_credito", "dti", "emprestimo_renda", "renda_anual", "uso_rotativo",
        "consultas_6m", "historico_credito_anos", "valor_emprestimo"]
for ax, c in zip(eixos.ravel()[:8], graf):
    lim = df[c].quantile(0.99)
    for k in (0, 1):
        v = df.loc[(df[ALVO] == k) & (df[c] <= lim), c].dropna()
        ax.hist(v, bins=40, density=True, alpha=0.55, color=cores[k],
                label="pagou" if k == 0 else "inadimpliu")
    ax.set_title(c)
    ax.legend()
for ax, c in zip(eixos.ravel()[8:], ["prazo_meses", "moradia", "finalidade", "ano_emissao"]):
    t = df.groupby(c)[ALVO].mean().sort_values() * 100
    t.plot.barh(ax=ax, color="#4c78a8")
    ax.axvline(df[ALVO].mean() * 100, color="black", linestyle="--", linewidth=1)
    ax.set_title(f"Inadimplência (%) por {c}")
plt.tight_layout()
plt.savefig(os.path.join(PASTA_GRAF, "visao_geral.png"), dpi=110)
plt.show()
print(f"\nGráfico salvo em {PASTA_GRAF}/visao_geral.png")
