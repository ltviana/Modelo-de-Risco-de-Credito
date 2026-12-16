# -*- coding: utf-8 -*-
"""
Modelo de Risco de Crédito - Modelagem (rodada base, sem otimização)

Pré-requisito: rodar preprocessamento_credito.py antes (gera dados_credito/).

O que este script faz:
  1. Lê treino.csv e teste.csv
  2. Para cada cenário (com e sem as variáveis do credor: grade e juros)
     treina Logística, Árvore de Decisão, Random Forest, HistGradientBoosting
     e, se instalados, XGBoost e LightGBM
  3. Validação cruzada estratificada (5 folds) no treino: AUC, Gini, KS
  4. Ajuste final no treino inteiro e avaliação no teste
  5. Coeficientes da logística (odds ratio), importância das variáveis,
     curvas ROC e tabela de resultados salva em CSV

Os pré-processadores ficam DENTRO do Pipeline: em cada fold a imputação e a
escala são reajustadas só com os dados de treino daquele fold.
"""

# %% Imports e configuração
import os
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from preprocessamento_credito import (
    ALVO,
    construir_preprocessador_arvores,
    construir_preprocessador_logistica,
)

warnings.filterwarnings("ignore", category=UserWarning)

PASTA_DADOS = "dados_credito"
PASTA_RESULTADOS = "resultados_credito"

# Base Lending Club, modelo de concessão (um único cenário)
CENARIOS = [False]
NOME_CENARIO = "lendingclub"
# Comparação rápida numa amostra estratificada do treino (o Random Forest na
# base inteira é lento). O teste continua completo. None = treino inteiro.
AMOSTRA_TREINO = 200_000

N_FOLDS = 5
SEMENTE = 42
LIMIAR = 0.5  # corte provisório para Recall/Precisão; será otimizado depois

# XGBoost/LightGBM na GPU. Com ~26 mil linhas a CPU já é rápida;
# a GPU compensa mais na etapa de otimização de hiperparâmetros.
USAR_GPU = False

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
    print("xgboost não instalado: modelo ignorado (pip install xgboost)")

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None
    print("lightgbm não instalado: modelo ignorado (pip install lightgbm)")


# %% Métricas
def ks_score(y_true, y_prob):
    """KS = maior distância entre as distribuições acumuladas de bons e maus."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def metricas(y_true, y_prob, limiar=LIMIAR):
    auc = roc_auc_score(y_true, y_prob)
    y_pred = (y_prob >= limiar).astype(int)
    return {
        "AUC": auc,
        "Gini": 2 * auc - 1,
        "KS": ks_score(y_true, y_prob),
        "Recall_1": recall_score(y_true, y_pred),
        "Precisao_1": precision_score(y_true, y_pred, zero_division=0),
        "Brier": brier_score_loss(y_true, y_prob),
    }


def ks_scorer(estimador, X, y):
    return ks_score(y, estimador.predict_proba(X)[:, 1])


# %% Modelos
def modelos_disponiveis():
    """Retorna {nome: (estimador, tipo_de_preprocessamento)}."""
    modelos = {
        "Logistica": (
            LogisticRegression(max_iter=2000),
            "logistica",
        ),
        "Arvore_Decisao": (
            DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=SEMENTE),
            "arvores",
        ),
        "Random_Forest": (
            RandomForestClassifier(
                n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=SEMENTE
            ),
            "arvores",
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=500, random_state=SEMENTE
            ),
            "arvores",
        ),
    }
    if XGBClassifier is not None:
        modelos["XGBoost"] = (
            XGBClassifier(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                device="cuda" if USAR_GPU else "cpu",
                eval_metric="auc",
                random_state=SEMENTE,
            ),
            "arvores",
        )
    if LGBMClassifier is not None:
        modelos["LightGBM"] = (
            LGBMClassifier(
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                device_type="gpu" if USAR_GPU else "cpu",
                random_state=SEMENTE,
                verbose=-1,
            ),
            "arvores",
        )
    return modelos


def montar_pipeline(estimador, tipo, incluir_vars_credor):
    if tipo == "logistica":
        prep = construir_preprocessador_logistica()
    else:
        prep = construir_preprocessador_arvores()
    return Pipeline([("prep", prep), ("modelo", estimador)])


# %% Leitura dos dados
treino = pd.read_csv(os.path.join(PASTA_DADOS, "treino.csv"))
teste = pd.read_csv(os.path.join(PASTA_DADOS, "teste.csv"))
if AMOSTRA_TREINO and len(treino) > AMOSTRA_TREINO:
    treino, _ = train_test_split(treino, train_size=AMOSTRA_TREINO, stratify=treino[ALVO],
                                 random_state=SEMENTE)
X_treino, y_treino = treino.drop(columns=[ALVO]), treino[ALVO]
X_teste, y_teste = teste.drop(columns=[ALVO]), teste[ALVO]
print(f"Treino: {X_treino.shape} | Teste: {X_teste.shape}")

os.makedirs(PASTA_RESULTADOS, exist_ok=True)


# %% Validação cruzada + avaliação no teste
cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEMENTE)
resultados = []
probs_teste = {}       # (cenário, modelo) -> probabilidades no teste
pipelines_finais = {}  # (cenário, modelo) -> pipeline ajustado no treino todo

for incluir in CENARIOS:
    cenario = NOME_CENARIO
    print("\n" + "=" * 70)
    print(f"CENÁRIO: {cenario}")
    print("=" * 70)

    for nome, (estimador, tipo) in modelos_disponiveis().items():
        t0 = time.time()
        pipe = montar_pipeline(estimador, tipo, incluir)

        cv_res = cross_validate(
            pipe, X_treino, y_treino, cv=cv, n_jobs=1,
            scoring={"AUC": "roc_auc", "KS": ks_scorer},
        )
        auc_cv = cv_res["test_AUC"]
        ks_cv = cv_res["test_KS"]

        pipe.fit(X_treino, y_treino)
        prob = pipe.predict_proba(X_teste)[:, 1]
        m_teste = metricas(y_teste, prob)

        probs_teste[(cenario, nome)] = prob
        pipelines_finais[(cenario, nome)] = pipe

        resultados.append({
            "cenario": cenario,
            "modelo": nome,
            "AUC_cv": auc_cv.mean(),
            "AUC_cv_dp": auc_cv.std(),
            "KS_cv": ks_cv.mean(),
            **{f"{k}_teste": v for k, v in m_teste.items()},
            "tempo_s": time.time() - t0,
        })
        print(f"{nome:<22} AUC cv {auc_cv.mean():.4f} ± {auc_cv.std():.4f} | "
              f"AUC teste {m_teste['AUC']:.4f} | KS teste {m_teste['KS']:.4f} | "
              f"{time.time() - t0:.0f}s")

df_res = pd.DataFrame(resultados)
df_res.to_csv(os.path.join(PASTA_RESULTADOS, "comparacao_modelos.csv"), index=False)


# %% Tabela resumo
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
colunas = ["cenario", "modelo", "AUC_cv", "AUC_cv_dp", "AUC_teste", "Gini_teste",
           "KS_teste", "Recall_1_teste", "Precisao_1_teste", "Brier_teste"]
print("\nRESUMO (ordenado por AUC na validação cruzada)")
print(df_res[colunas].sort_values(["cenario", "AUC_cv"], ascending=[True, False])
      .round(4).to_string(index=False))


# %% Coeficientes da logística (odds ratio)
for incluir in CENARIOS:
    cenario = NOME_CENARIO
    pipe = pipelines_finais[(cenario, "Logistica")]
    nomes = pipe.named_steps["prep"].get_feature_names_out()
    coefs = pipe.named_steps["modelo"].coef_[0]
    tabela = pd.DataFrame({
        "variavel": nomes,
        "coeficiente": coefs,
        "odds_ratio": np.exp(coefs),
    }).sort_values("coeficiente", key=np.abs, ascending=False)
    tabela.to_csv(os.path.join(PASTA_RESULTADOS, f"coeficientes_logistica_{cenario}.csv"),
                  index=False)
    print(f"\nLogística ({cenario}) - numéricas padronizadas: odds ratio por 1 desvio-padrão")
    print(tabela.round(3).to_string(index=False))


# %% Importância das variáveis (Random Forest)
for incluir in CENARIOS:
    cenario = NOME_CENARIO
    pipe = pipelines_finais[(cenario, "Random_Forest")]
    nomes = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["modelo"].feature_importances_, index=nomes)
    imp = imp.sort_values(ascending=False)
    print(f"\nRandom Forest ({cenario}) - 10 variáveis mais importantes")
    print(imp.head(10).round(4).to_string())


# %% Curvas ROC no teste
fig, eixos = plt.subplots(1, len(CENARIOS), figsize=(7 * len(CENARIOS), 6))
eixos = np.atleast_1d(eixos)
for ax, incluir in zip(eixos, CENARIOS):
    cenario = NOME_CENARIO
    for (cen, nome), prob in probs_teste.items():
        if cen != cenario:
            continue
        fpr, tpr, _ = roc_curve(y_teste, prob)
        ax.plot(fpr, tpr, label=f"{nome} (AUC {roc_auc_score(y_teste, prob):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.set_title(f"Curva ROC - teste ({cenario.replace('_', ' ')})")
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos (Recall)")
    ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, "curvas_roc.png"), dpi=120)
plt.show()

print(f"\nResultados salvos em ./{PASTA_RESULTADOS}/")
