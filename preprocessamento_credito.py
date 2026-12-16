# -*- coding: utf-8 -*-
"""
Modelo de Risco de Crédito - Limpeza e Pré-processamento
Base principal: Lending Club (empréstimos pessoais reais, safras 2007-2015)

Pré-requisito: preparacao_lendingclub.py (gera dados_lendingclub/lendingclub_base.csv)

Organização:
  1. Carga e limpeza (regras fixas, linha a linha -> sem vazamento)
  2. Transformador de winsorização (aprende só com o treino)
  3. Construtores de pré-processamento: Regressão Logística e Árvores
  4. Bloco principal: limpa, separa treino/teste estratificado, valida e salva

Os pré-processadores entram DENTRO do Pipeline junto com o modelo, para que a
validação cruzada reajuste imputação/escala em cada fold (evita vazamento).
"""

# %% Imports e configuração
import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ARQ_BASE = os.path.join("dados_lendingclub", "lendingclub_base.csv")
PASTA_SAIDA = "dados_credito"

# Moeda: a base original está em US$; a preparação converte para R$ por esta
# taxa (dólar comercial a R$ 5,70 em 04/12/2026). Proporções não mudam.
MOEDA = "BRL"
TAXA_CAMBIO = 5.70

ALVO = "inadimplente"
TAMANHO_TESTE = 0.20
SEED = 42

# Tempo de emprego limitado em 10 anos ("10 ou mais"), como na Lending Club
LIMITE_EMPREGO = 10
# Uso do rotativo acima do limite existe (estouro), mas valores muito altos
# são raros e instáveis
LIMITE_USO_ROTATIVO = 150.0

# Variáveis que podem ser retiradas do modelo (valem para todos os scripts)
VARIAVEIS_EXCLUIDAS = []

# Variáveis do modelo
NUMERICAS = [
    "valor_emprestimo", "renda_anual", "emprestimo_renda", "prazo_60",
    "tempo_emprego", "emprego_ausente",
    "score_credito", "dti", "historico_credito_anos", "consultas_6m", "atrasos_2a",
    "registros_negativos", "uso_rotativo", "linhas_abertas", "linhas_total",
    "financiamentos_imob",
]
CATEGORICAS = ["finalidade", "moradia"]
# Na logística, renda e valor entram em log (cauda longa)
LOG_LOGISTICA = {"valor_emprestimo": "log_valor_emprestimo", "renda_anual": "log_renda_anual"}

# Fora do modelo (decisão registrada):
#  - falencias: 0,83 de correlação com registros_negativos (mesma informação)
#  - saldo_rotativo: redundante com uso_rotativo e exigiria mais um valor em R$
#  - ano_emissao: só serve para análise de safra


# %% 1. Carga e limpeza
def carregar_base(caminho=ARQ_BASE):
    if not os.path.exists(caminho):
        raise FileNotFoundError(f"{caminho} não encontrado. Rode preparacao_lendingclub.py antes.")
    return pd.read_csv(caminho)


def limpar_base(df, verbose=True):
    """Regras determinísticas linha a linha (podem rodar antes do split)."""
    n0 = len(df)
    df = df.drop_duplicates().copy()
    n_dup = n0 - len(df)
    # Linhas abertas não podem superar o total de linhas
    incoerente = df["linhas_abertas"] > df["linhas_total"]
    df = df[~incoerente].copy()
    df["tempo_emprego"] = df["tempo_emprego"].clip(upper=LIMITE_EMPREGO)
    df["uso_rotativo"] = df["uso_rotativo"].clip(upper=LIMITE_USO_ROTATIVO)
    df = df.reset_index(drop=True)
    if verbose:
        print(f"Linhas originais:              {n0:>8,}".replace(",", "."))
        print(f"Duplicatas removidas:          {n_dup:>8,}".replace(",", "."))
        print(f"Linhas abertas > total remov.: {int(incoerente.sum()):>8,}".replace(",", "."))
        print(f"Linhas finais:                 {len(df):>8,}".replace(",", "."))
    return df


def criar_variaveis(df):
    """Variáveis derivadas linha a linha (sem estatísticas da base).
    Usada também pela aplicação, para transformar cada proposta."""
    df = df.copy()
    df["emprestimo_renda"] = df["valor_emprestimo"] / df["renda_anual"]
    df["prazo_60"] = (df["prazo_meses"] == 60).astype(int)
    df["emprego_ausente"] = df["tempo_emprego"].isna().astype(int)
    for orig, novo in LOG_LOGISTICA.items():
        df[novo] = np.log1p(df[orig])
    return df


# %% 2. Transformador customizado
class Winsorizador(BaseEstimator, TransformerMixin):
    """Limita cada coluna numérica aos percentis [inferior, superior] do treino."""

    def __init__(self, inferior=0.01, superior=0.99):
        self.inferior = inferior
        self.superior = superior

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lim_inf_ = np.nanquantile(X, self.inferior, axis=0)
        self.lim_sup_ = np.nanquantile(X, self.superior, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lim_inf_, self.lim_sup_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


# %% 3. Construtores de pré-processamento
def listas_variaveis(excluir=None):
    excluir = set(VARIAVEIS_EXCLUIDAS if excluir is None else excluir)
    num = [c for c in NUMERICAS if c not in excluir]
    cat = [c for c in CATEGORICAS if c not in excluir]
    num_log = [LOG_LOGISTICA.get(c, c) for c in num]
    return num, num_log, cat


def construir_preprocessador_arvores(excluir=None):
    """Árvores: só imputação (mediana) e dummies; sem escala, log ou winsorização."""
    num, _, cat = listas_variaveis(excluir)
    return Pipeline([("colunas", ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), num),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)],
        remainder="drop", verbose_feature_names_out=False))])


def construir_preprocessador_logistica(excluir=None):
    """Logística: mediana -> winsorização P1-P99 -> padronização; dummies com drop."""
    _, num, cat = listas_variaveis(excluir)
    num_pipe = Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("winsorizar", Winsorizador(0.01, 0.99)),
        ("escalar", StandardScaler()),
    ])
    return Pipeline([("colunas", ColumnTransformer(
        [("num", num_pipe, num),
         ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat)],
        remainder="drop", verbose_feature_names_out=False))])


def faixas_treino(X, p_inf=0.005, p_sup=0.995):
    """Faixa observada (P0,5-P99,5) de cada variável numérica; a aplicação
    avisa quando uma proposta sai dela."""
    cols = [c for c in NUMERICAS if c in X.columns and c not in ("prazo_60", "emprego_ausente")]
    return {c: [float(X[c].quantile(p_inf)), float(X[c].quantile(p_sup))] for c in cols}


# %% 4. Execução: limpeza, split, validação e salvamento
if __name__ == "__main__":
    print("=" * 60 + "\nLIMPEZA\n" + "=" * 60)
    print(f"Moeda: {MOEDA} (taxa {TAXA_CAMBIO} por US$, aplicada na preparação)")
    df = criar_variaveis(limpar_base(carregar_base()))

    X, y = df.drop(columns=[ALVO]), df[ALVO]
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=TAMANHO_TESTE, stratify=y, random_state=SEED)

    print("\n" + "=" * 60 + "\nSPLIT ESTRATIFICADO\n" + "=" * 60)
    print(f"Treino: {len(X_treino):>8,} | inadimplência {y_treino.mean():.2%}".replace(",", "."))
    print(f"Teste:  {len(X_teste):>8,} | inadimplência {y_teste.mean():.2%}".replace(",", "."))

    print("\n" + "=" * 60 + "\nVALIDAÇÃO DOS PRÉ-PROCESSADORES\n" + "=" * 60)
    for nome, construtor in [("Regressão Logística", construir_preprocessador_logistica),
                             ("Árvores", construir_preprocessador_arvores)]:
        prep = construtor()
        Xt_tr = prep.fit_transform(X_treino)
        Xt_te = prep.transform(X_teste)
        print(f"\n{nome}: {Xt_tr.shape[1]} variáveis | NaN restantes: "
              f"treino={int(np.isnan(Xt_tr).sum())} teste={int(np.isnan(Xt_te).sum())}")
        print("  " + ", ".join(prep.get_feature_names_out()))

    os.makedirs(PASTA_SAIDA, exist_ok=True)
    X_treino.assign(**{ALVO: y_treino}).to_csv(os.path.join(PASTA_SAIDA, "treino.csv"), index=False)
    X_teste.assign(**{ALVO: y_teste}).to_csv(os.path.join(PASTA_SAIDA, "teste.csv"), index=False)
    print(f"\nArquivos salvos em ./{PASTA_SAIDA}/ (treino.csv, teste.csv)")
