# -*- coding: utf-8 -*-
"""
Modelo de Risco de Crédito - Calibração e escolha do limiar de corte

Pré-requisito: rodar otimizacao_credito.py (gera resultados_credito/modelo_final.joblib)

O que este script faz:
  1. Gera probabilidades "fora da amostra" (out-of-fold) no TREINO com
     validação cruzada: é nelas que o limiar é escolhido (o teste não é usado)
  2. Verifica a calibração: a probabilidade prevista bate com a taxa real?
  3. Compara limiares por três critérios:
       - KS máximo (melhor separação estatística)
       - Lucro esperado (premissas de margem e perda abaixo)
       - Tabela de políticas: aprovação, inadimplência dos aprovados, recall...
  4. Aplica o limiar escolhido UMA vez no teste e salva o resultado

Regra de decisão: probabilidade de inadimplência >= limiar -> NEGA o crédito
"""

# %% Imports e configuração
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from preprocessamento_credito import ALVO, MOEDA

MOEDA_TXT = "R$" if MOEDA == "BRL" else "US$"

PASTA_DADOS = "dados_credito"
PASTA_RESULTADOS = "resultados_credito"
N_FOLDS = 5
# O limiar é escolhido com probabilidades out-of-fold numa amostra do treino
# (5 modelos completos na base inteira levariam muito tempo). None = treino todo.
AMOSTRA_LIMIAR = 200_000
SEED = 42

# ---------------------------------------------------------------------------
# PREMISSAS FINANCEIRAS (ILUSTRATIVAS - devem vir da área de negócio)
# Para cada empréstimo aprovado:
#   - se o cliente paga:      ganho = MARGEM * valor do empréstimo
#   - se o cliente não paga:  perda = LGD    * valor do empréstimo
# MARGEM: lucro líquido do contrato (juros - custo de captação - custos)
# LGD (Loss Given Default): fração do valor perdida após a recuperação
# Com MARGEM=0,10 e LGD=0,60, um mau pagador apaga o lucro de 6 bons.
# ---------------------------------------------------------------------------
MARGEM = 0.10
LGD = 0.60

# Critério usado como limiar final: "lucro" ou "ks"
CRITERIO_FINAL = "lucro"

GRADE_LIMIARES = np.round(np.arange(0.05, 0.96, 0.01), 2)


# %% Dados e modelo
treino = pd.read_csv(os.path.join(PASTA_DADOS, "treino.csv"))
teste = pd.read_csv(os.path.join(PASTA_DADOS, "teste.csv"))
if AMOSTRA_LIMIAR and len(treino) > AMOSTRA_LIMIAR:
    treino, _ = train_test_split(treino, train_size=AMOSTRA_LIMIAR, stratify=treino[ALVO],
                                 random_state=SEED)
X_treino, y_treino = treino.drop(columns=[ALVO]), treino[ALVO].values
X_teste, y_teste = teste.drop(columns=[ALVO]), teste[ALVO].values

modelo = joblib.load(os.path.join(PASTA_RESULTADOS, "modelo_final.joblib"))
print(f"Modelo: {type(modelo.named_steps['modelo']).__name__}")


# %% Probabilidades out-of-fold no treino
cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
prob_oof = cross_val_predict(clone(modelo), X_treino, y_treino, cv=cv,
                             method="predict_proba")[:, 1]
prob_teste = modelo.predict_proba(X_teste)[:, 1]
print(f"AUC out-of-fold (treino): {roc_auc_score(y_treino, prob_oof):.4f}")
print(f"AUC teste:                {roc_auc_score(y_teste, prob_teste):.4f}")


# %% 1. Calibração por decil de probabilidade
def tabela_calibracao(y, prob, n=10):
    df = pd.DataFrame({"y": y, "prob": prob})
    df["decil"] = pd.qcut(df["prob"], n, labels=False, duplicates="drop") + 1
    t = df.groupby("decil").agg(
        n=("y", "size"),
        prob_media=("prob", "mean"),
        taxa_real=("y", "mean"),
    )
    t["diferenca_pp"] = (t["prob_media"] - t["taxa_real"]) * 100
    return t


print("\nCALIBRAÇÃO (out-of-fold): probabilidade prevista vs taxa real por decil")
print(tabela_calibracao(y_treino, prob_oof).round(3).to_string())
print(f"Brier out-of-fold: {brier_score_loss(y_treino, prob_oof):.4f} | "
      f"teste: {brier_score_loss(y_teste, prob_teste):.4f}")
print(f"Taxa média prevista {prob_oof.mean():.3f} vs real {y_treino.mean():.3f}")


# %% 2. Tabela de políticas por limiar
def avaliar_limiar(y, prob, valor, limiar):
    nega = prob >= limiar
    aprova = ~nega
    bons_aprov = aprova & (y == 0)
    maus_aprov = aprova & (y == 1)
    lucro = MARGEM * valor[bons_aprov].sum() - LGD * valor[maus_aprov].sum()
    return {
        "limiar": limiar,
        "taxa_aprovacao": aprova.mean(),
        "inadimpl_aprovados": y[aprova].mean() if aprova.any() else np.nan,
        "recall_maus_negados": nega[y == 1].mean(),        # maus barrados
        "bons_negados": nega[y == 0].mean(),               # bons perdidos
        "precisao_negados": y[nega].mean() if nega.any() else np.nan,
        "lucro": lucro,
    }


valor_treino = X_treino["valor_emprestimo"].values
politicas = pd.DataFrame([avaliar_limiar(y_treino, prob_oof, valor_treino, l)
                          for l in GRADE_LIMIARES])

# Referências: aprovar todo mundo e o lucro máximo
lucro_aprovar_tudo = MARGEM * valor_treino[y_treino == 0].sum() - LGD * valor_treino[y_treino == 1].sum()
politicas["lucro_vs_aprovar_tudo"] = politicas["lucro"] - lucro_aprovar_tudo

fpr, tpr, cortes = roc_curve(y_treino, prob_oof)
limiar_ks = float(cortes[np.argmax(tpr - fpr)])
limiar_lucro = float(politicas.loc[politicas["lucro"].idxmax(), "limiar"])

print("\nPOLÍTICAS POR LIMIAR (out-of-fold, treino)")
mostrar = politicas[politicas["limiar"].isin(np.round(np.arange(0.1, 0.91, 0.05), 2))]
fmt = mostrar.copy()
for c in ["taxa_aprovacao", "inadimpl_aprovados", "recall_maus_negados",
          "bons_negados", "precisao_negados"]:
    fmt[c] = (fmt[c] * 100).round(1)
fmt["lucro"] = (fmt["lucro"] / 1e6).round(2)
fmt["lucro_vs_aprovar_tudo"] = (fmt["lucro_vs_aprovar_tudo"] / 1e6).round(2)
print(f"(percentuais em %, lucro em milhões de {MOEDA_TXT})")
print(fmt.to_string(index=False))

print(f"\nAprovar todos: inadimplência {y_treino.mean():.1%}, "
      f"lucro {MOEDA_TXT} {lucro_aprovar_tudo / 1e6:.2f} milhões")
print(f"Limiar de KS máximo:    {limiar_ks:.3f}")
print(f"Limiar de lucro máximo: {limiar_lucro:.2f} "
      f"(MARGEM={MARGEM:.0%}, LGD={LGD:.0%})")
print(f"Ponto de equilíbrio teórico: MARGEM/(MARGEM+LGD) = {MARGEM / (MARGEM + LGD):.3f} "
      "(coincide com o ótimo se as probabilidades estiverem calibradas)")


# %% 3. Sensibilidade do limiar às premissas financeiras
print("\nLIMIAR ÓTIMO PARA OUTRAS PREMISSAS (linhas: MARGEM, colunas: LGD)")
sens = {}
for m in [0.05, 0.10, 0.15, 0.20]:
    linha = {}
    for lgd in [0.40, 0.60, 0.80, 1.00]:
        lucros = [m * valor_treino[(prob_oof < l) & (y_treino == 0)].sum()
                  - lgd * valor_treino[(prob_oof < l) & (y_treino == 1)].sum()
                  for l in GRADE_LIMIARES]
        linha[f"LGD {lgd:.0%}"] = GRADE_LIMIARES[int(np.argmax(lucros))]
    sens[f"MARGEM {m:.0%}"] = linha
print(pd.DataFrame(sens).T.to_string())


# %% 4. Aplicação única no teste
limiar_final = limiar_lucro if CRITERIO_FINAL == "lucro" else limiar_ks
r = avaliar_limiar(y_teste, prob_teste, X_teste["valor_emprestimo"].values, limiar_final)
y_pred = (prob_teste >= limiar_final).astype(int)
tn, fp, fn, tp = confusion_matrix(y_teste, y_pred).ravel()

print("\n" + "=" * 60)
print(f"TESTE com limiar {limiar_final:.3f} (critério: {CRITERIO_FINAL})")
print("=" * 60)
print(f"Taxa de aprovação:               {r['taxa_aprovacao']:.1%}")
print(f"Inadimplência entre aprovados:   {r['inadimpl_aprovados']:.1%} "
      f"(base: {y_teste.mean():.1%})")
print(f"Maus barrados (Recall classe 1): {recall_score(y_teste, y_pred):.1%}")
print(f"Precisão entre negados:          {precision_score(y_teste, y_pred):.1%}")
print(f"Bons negados:                    {r['bons_negados']:.1%}")
print(f"\nMatriz de confusão (linhas = real, colunas = decisão)")
print(pd.DataFrame([[tn, fp], [fn, tp]],
                   index=["Real: bom (0)", "Real: mau (1)"],
                   columns=["Aprova", "Nega"]).to_string())

with open(os.path.join(PASTA_RESULTADOS, "limiar.json"), "w", encoding="utf-8") as f:
    json.dump({"limiar": limiar_final, "criterio": CRITERIO_FINAL,
               "limiar_ks": limiar_ks, "limiar_lucro": limiar_lucro,
               "MARGEM": MARGEM, "LGD": LGD}, f, indent=2)
politicas.to_csv(os.path.join(PASTA_RESULTADOS, "politicas_limiar.csv"), index=False)
print(f"\nSalvo: limiar.json e politicas_limiar.csv em ./{PASTA_RESULTADOS}/")


# %% 5. Gráficos
fig, ax = plt.subplots(1, 3, figsize=(18, 5))

# Calibração
for y, p, nome in [(y_treino, prob_oof, "out-of-fold"), (y_teste, prob_teste, "teste")]:
    frac, media = calibration_curve(y, p, n_bins=10, strategy="quantile")
    ax[0].plot(media, frac, marker="o", label=nome)
ax[0].plot([0, 1], [0, 1], "--", color="grey", label="calibração perfeita")
ax[0].set(title="Curva de calibração", xlabel="Probabilidade prevista",
          ylabel="Taxa real de inadimplência")
ax[0].legend()

# Distribuição dos scores
ax[1].hist(prob_oof[y_treino == 0], bins=50, alpha=0.6, density=True, label="bons (0)")
ax[1].hist(prob_oof[y_treino == 1], bins=50, alpha=0.6, density=True, label="maus (1)")
ax[1].axvline(limiar_final, color="black", linestyle="--", label=f"limiar {limiar_final:.2f}")
ax[1].set(title="Distribuição das probabilidades (out-of-fold)",
          xlabel="Probabilidade de inadimplência", ylabel="Densidade")
ax[1].legend()

# Lucro e aprovação por limiar
ax[2].plot(politicas["limiar"], politicas["lucro"] / 1e6, color="black", label="lucro")
ax[2].axvline(limiar_lucro, color="black", linestyle="--")
ax[2].axvline(limiar_ks, color="grey", linestyle=":", label=f"KS máx ({limiar_ks:.2f})")
ax[2].set(title=f"Lucro por limiar (MARGEM {MARGEM:.0%}, LGD {LGD:.0%})",
          xlabel="Limiar (nega se prob >= limiar)", ylabel=f"Lucro ({MOEDA_TXT} milhões)")
ax2b = ax[2].twinx()
ax2b.plot(politicas["limiar"], politicas["taxa_aprovacao"] * 100, alpha=0.5,
          label="taxa de aprovação")
ax2b.set_ylabel("Taxa de aprovação (%)")
ax[2].legend(loc="lower right")

plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, "limiar_calibracao.png"), dpi=120)
plt.show()
