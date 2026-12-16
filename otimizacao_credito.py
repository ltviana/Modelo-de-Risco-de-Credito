# -*- coding: utf-8 -*-
"""
Modelo de Risco de Crédito - Otimização de hiperparâmetros (Optuna)
Base: Lending Club | modelo de CONCESSÃO (só variáveis conhecidas no pedido)

Pré-requisitos:
  - rodar preprocessamento_credito.py (gera dados_credito/)
  - pip install optuna lightgbm xgboost

O que este script faz:
  1. Otimiza LightGBM e XGBoost com o MESMO número de tentativas e os MESMOS
     folds, maximizando o AUC médio da validação cruzada (5 folds) no treino
  2. Interrompe cedo (pruning) tentativas ruins após os primeiros folds
  3. Escolhe o vencedor pelo AUC da validação cruzada (o teste não é usado
     para escolher nada, só para a avaliação final)
  4. Reajusta os dois no treino inteiro, avalia no teste e salva o vencedor

A busca roda numa AMOSTRA estratificada do treino (AMOSTRA_OTIMIZACAO), para
caber num tempo razoável; o modelo final é treinado com o treino COMPLETO.

Os estudos ficam gravados em SQLite: se o Spyder fechar ou você interromper,
rodar de novo continua de onde parou (até completar N_TENTATIVAS).
"""

# %% Imports e configuração
import json
import os
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.metrics import (
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from preprocessamento_credito import ALVO, construir_preprocessador_arvores

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

PASTA_DADOS = "dados_credito"
PASTA_RESULTADOS = "resultados_credito"

N_TENTATIVAS = 100           # por modelo
AMOSTRA_OTIMIZACAO = 200_000 # contratos usados na busca (None = treino inteiro)
N_FOLDS = 5
SEED = 42
LIMIAR = 0.5                 # provisório; o corte será otimizado na próxima etapa

# XGBoost na GPU (CUDA). O LightGBM fica na CPU (a versão do pip não usa CUDA).
USAR_GPU_XGB = True

# Para recomeçar um estudo do zero, apague resultados_credito/optuna_credito.db
ARMAZENAMENTO = f"sqlite:///{PASTA_RESULTADOS}/optuna_credito.db"


# %% Dados e folds
treino = pd.read_csv(os.path.join(PASTA_DADOS, "treino.csv"))
teste = pd.read_csv(os.path.join(PASTA_DADOS, "teste.csv"))
X_treino, y_treino = treino.drop(columns=[ALVO]), treino[ALVO]
X_teste, y_teste = teste.drop(columns=[ALVO]), teste[ALVO]

os.makedirs(PASTA_RESULTADOS, exist_ok=True)

# Amostra estratificada para a busca de hiperparâmetros
if AMOSTRA_OTIMIZACAO and len(X_treino) > AMOSTRA_OTIMIZACAO:
    X_busca, _, y_busca, _ = train_test_split(X_treino, y_treino, train_size=AMOSTRA_OTIMIZACAO,
                                              stratify=y_treino, random_state=SEED)
else:
    X_busca, y_busca = X_treino, y_treino
X_busca, y_busca = X_busca.reset_index(drop=True), y_busca.reset_index(drop=True)

cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
FOLDS = list(cv.split(X_busca, y_busca))

# O pré-processamento das árvores é só imputação + dummies: ajustamos uma vez
# por fold e reaproveitamos em todas as tentativas (bem mais rápido, e sem
# vazamento, pois cada fold usa apenas o seu próprio treino).
DADOS_FOLDS = []
for idx_tr, idx_va in FOLDS:
    prep = construir_preprocessador_arvores()
    Xtr = prep.fit_transform(X_busca.iloc[idx_tr])
    Xva = prep.transform(X_busca.iloc[idx_va])
    DADOS_FOLDS.append((Xtr, y_busca.iloc[idx_tr].values, Xva, y_busca.iloc[idx_va].values))

print(f"Treino: {X_treino.shape} | Teste: {X_teste.shape} | "
      f"Busca: {len(X_busca):,} contratos | Folds: {N_FOLDS}".replace(",", "."))
print(f"Variáveis após pré-processamento: {DADOS_FOLDS[0][0].shape[1]}")


# %% Espaços de busca
def params_lightgbm(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }


def params_xgboost(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "tree_method": "hist",
        "device": "cuda" if USAR_GPU_XGB else "cpu",
        "eval_metric": "auc",
        "random_state": SEED,
    }


MODELOS = {
    "LightGBM": (LGBMClassifier, params_lightgbm),
    "XGBoost": (XGBClassifier, params_xgboost),
}

# Parâmetros fixos (não sugeridos pelo Optuna) para reconstruir o modelo final
FIXOS = {
    "LightGBM": {"subsample_freq": 1, "random_state": SEED, "n_jobs": -1, "verbose": -1},
    "XGBoost": {"tree_method": "hist", "device": "cuda" if USAR_GPU_XGB else "cpu",
                "eval_metric": "auc", "random_state": SEED},
}


# %% Função objetivo com pruning por fold
def criar_objetivo(classe, gerar_params):
    def objetivo(trial):
        params = gerar_params(trial)
        aucs = []
        for i, (Xtr, ytr, Xva, yva) in enumerate(DADOS_FOLDS):
            modelo = classe(**params)
            modelo.fit(Xtr, ytr)
            aucs.append(roc_auc_score(yva, modelo.predict_proba(Xva)[:, 1]))
            # Reporta a média parcial; o pruner corta tentativas abaixo da mediana
            trial.report(float(np.mean(aucs)), step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("auc_dp", float(np.std(aucs)))
        return float(np.mean(aucs))
    return objetivo


def callback_progresso(study, trial):
    concluidas = len([t for t in study.trials if t.state.is_finished()])
    if concluidas % 10 == 0:
        print(f"  {concluidas:>4} tentativas | melhor AUC cv: {study.best_value:.4f}")


# %% Otimização
estudos = {}
for nome, (classe, gerar_params) in MODELOS.items():
    estudo = optuna.create_study(
        study_name=f"{nome}_lendingclub",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        # Só começa a podar após 10 tentativas completas e a partir do 2º fold
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
        storage=ARMAZENAMENTO,
        load_if_exists=True,
    )
    feitas = len([t for t in estudo.trials if t.state.is_finished()])
    faltam = max(0, N_TENTATIVAS - feitas)
    print(f"\n{nome}: {feitas} tentativas já feitas, executando mais {faltam}")
    t0 = time.time()
    if faltam:
        estudo.optimize(criar_objetivo(classe, gerar_params), n_trials=faltam,
                        callbacks=[callback_progresso])
    podadas = len([t for t in estudo.trials if t.state == optuna.trial.TrialState.PRUNED])
    print(f"{nome}: melhor AUC cv {estudo.best_value:.4f} "
          f"± {estudo.best_trial.user_attrs.get('auc_dp', float('nan')):.4f} | "
          f"{podadas} podadas | {time.time() - t0:.0f}s")
    estudos[nome] = estudo


# %% Comparação com a rodada base (parâmetros padrão)
arq_base = os.path.join(PASTA_RESULTADOS, "comparacao_modelos.csv")
base = {}
if os.path.exists(arq_base):
    df_base = pd.read_csv(arq_base)
    if "cenario" in df_base.columns:  # só a rodada da Lending Club (ignora a laotse)
        df_base = df_base[df_base["cenario"] == "lendingclub"]
        base = dict(zip(df_base["modelo"], df_base["AUC_cv"]))

print("\nAUC na validação cruzada: padrão vs otimizado")
for nome, estudo in estudos.items():
    antes = base.get(nome, float("nan"))
    print(f"  {nome:<10} padrão {antes:.4f} -> otimizado {estudo.best_value:.4f} "
          f"({(estudo.best_value - antes) * 100:+.2f} pontos)")


# %% Métricas
def ks_score(y_true, y_prob):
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


# %% Modelos finais: treino inteiro -> teste
finais, linhas = {}, []
for nome, (classe, _) in MODELOS.items():
    params = {**estudos[nome].best_params, **FIXOS[nome]}
    pipe = Pipeline([
        ("prep", construir_preprocessador_arvores()),
        ("modelo", classe(**params)),
    ])
    pipe.fit(X_treino, y_treino)
    prob = pipe.predict_proba(X_teste)[:, 1]
    finais[nome] = (pipe, prob)
    linhas.append({"modelo": nome, "AUC_cv": estudos[nome].best_value,
                   **{f"{k}_teste": v for k, v in metricas(y_teste, prob).items()}})

df_final = pd.DataFrame(linhas)
print("\nMODELOS OTIMIZADOS - avaliação no teste")
print(df_final.round(4).to_string(index=False))
df_final.to_csv(os.path.join(PASTA_RESULTADOS, "modelos_otimizados.csv"), index=False)


# %% Escolha do vencedor (pelo AUC da validação cruzada, não pelo teste)
vencedor = max(estudos, key=lambda n: estudos[n].best_value)
pipe_vencedor = finais[vencedor][0]
print(f"\nVencedor (AUC cv): {vencedor}")

joblib.dump(pipe_vencedor, os.path.join(PASTA_RESULTADOS, "modelo_final.joblib"))
# Metadados: a aplicação confere a moeda antes de usar o modelo
import preprocessamento_credito as _prep
with open(os.path.join(PASTA_RESULTADOS, "modelo_info.json"), "w", encoding="utf-8") as f:
    json.dump({"algoritmo": vencedor, "base": "lendingclub",
               "moeda": _prep.MOEDA, "taxa_cambio": _prep.TAXA_CAMBIO,
               "variaveis_excluidas": _prep.VARIAVEIS_EXCLUIDAS,
               "faixas_treino": _prep.faixas_treino(X_treino)}, f, indent=2, ensure_ascii=False)
with open(os.path.join(PASTA_RESULTADOS, "melhores_parametros.json"), "w", encoding="utf-8") as f:
    json.dump({n: {**e.best_params, "AUC_cv": e.best_value} for n, e in estudos.items()},
              f, indent=2, ensure_ascii=False)
print(f"Modelo salvo em ./{PASTA_RESULTADOS}/modelo_final.joblib")
print("Parâmetros salvos em melhores_parametros.json")


# %% Gráficos: histórico da otimização e importância dos hiperparâmetros
fig, eixos = plt.subplots(1, len(estudos), figsize=(7 * len(estudos), 5), sharey=True)
for ax, (nome, estudo) in zip(np.atleast_1d(eixos), estudos.items()):
    completas = [t for t in estudo.trials if t.state == optuna.trial.TrialState.COMPLETE]
    valores = [t.value for t in completas]
    ax.scatter([t.number for t in completas], valores, s=12, alpha=0.6, label="tentativa")
    ax.plot([t.number for t in completas], np.maximum.accumulate(valores),
            color="black", label="melhor até aqui")
    if nome in base:
        ax.axhline(base[nome], color="grey", linestyle="--", label="parâmetros padrão")
    ax.set_title(f"{nome} - histórico da otimização")
    ax.set_xlabel("Tentativa")
    ax.set_ylabel("AUC (validação cruzada)")
    ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, "historico_optuna.png"), dpi=120)
plt.show()

for nome, estudo in estudos.items():
    try:
        imp = optuna.importance.get_param_importances(estudo)
        print(f"\n{nome} - importância dos hiperparâmetros")
        for p, v in imp.items():
            print(f"  {p:<20} {v:.3f}")
    except Exception as erro:  # requer tentativas completas suficientes
        print(f"{nome}: importância indisponível ({erro})")
