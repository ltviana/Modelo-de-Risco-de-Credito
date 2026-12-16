# -*- coding: utf-8 -*-
"""
Modelo de Risco de Crédito - Explicação do modelo com SHAP

Pré-requisitos:
  - rodar otimizacao_credito.py e limiar_credito.py
    (geram resultados_credito/modelo_final.joblib e limiar.json)
  - pip install shap

O que este script faz:
  1. Visão geral: quais variáveis mais pesam no risco e em que direção
  2. Dependência: como o risco muda ao longo de cada variável numérica
  3. Coerência: confere se o modelo aprendeu relações que fazem sentido
  4. Visão por cliente: por que cada pedido foi aprovado ou negado
     (motivos de recusa, os "reason codes" exigidos em crédito)

Como ler os valores SHAP:
  - Estão na escala de log-odds (a escala "interna" do modelo). Somando o
    valor base com as contribuições de todas as variáveis, obtém-se o
    log-odds do cliente, que vira probabilidade por 1 / (1 + exp(-x)).
  - Contribuição positiva AUMENTA o risco; negativa DIMINUI.
"""

# %% Imports e configuração
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from preprocessamento_credito import ALVO, MOEDA

MOEDA_TXT = "R$" if MOEDA == "BRL" else "US$"

PASTA_DADOS = "dados_credito"
PASTA_RESULTADOS = "resultados_credito"
PASTA_GRAFICOS = os.path.join(PASTA_RESULTADOS, "shap")
N_MOTIVOS = 3  # motivos de recusa por cliente

os.makedirs(PASTA_GRAFICOS, exist_ok=True)

# Nomes legíveis para relatórios e motivos de recusa
ROTULOS = {
    "valor_emprestimo": "Valor do empréstimo",
    "renda_anual": "Renda anual",
    "emprestimo_renda": "Empréstimo / renda anual",
    "prazo_60": "Prazo de 60 meses",
    "tempo_emprego": "Tempo de emprego (anos)",
    "emprego_ausente": "Tempo de emprego não informado",
    "score_credito": "Score de crédito",
    "dti": "Dívidas / renda (DTI)",
    "historico_credito_anos": "Histórico de crédito (anos)",
    "consultas_6m": "Consultas nos últimos 6 meses",
    "atrasos_2a": "Atrasos 30+ dias (2 anos)",
    "registros_negativos": "Registros negativos",
    "uso_rotativo": "Uso do limite rotativo",
    "linhas_abertas": "Linhas de crédito abertas",
    "linhas_total": "Linhas de crédito (total)",
    "financiamentos_imob": "Financiamentos imobiliários",
}
PREFIXOS_CATEGORICOS = {
    "moradia_": "Moradia",
    "finalidade_": "Finalidade",
}

# Direção esperada pela teoria de crédito: +1 = valor maior aumenta o risco
DIRECAO_ESPERADA = {
    "score_credito": -1,
    "dti": +1,
    "emprestimo_renda": +1,
    "renda_anual": -1,
    "consultas_6m": +1,
    "uso_rotativo": +1,
    "historico_credito_anos": -1,
    "registros_negativos": +1,
    "atrasos_2a": +1,
    "prazo_60": +1,
    "financiamentos_imob": -1,
}

# SHAP e gráficos numa amostra do teste (o teste completo tem ~135 mil contratos)
AMOSTRA_SHAP = 20_000


def grupo_da_variavel(nome):
    """Agrupa as dummies na variável original (ex.: finalidade_SAUDE -> Finalidade)."""
    for prefixo, rotulo in PREFIXOS_CATEGORICOS.items():
        if nome.startswith(prefixo):
            return rotulo
    return ROTULOS.get(nome, nome)


def descrever(nome, valor):
    """Texto legível de uma variável e do seu valor para um cliente."""
    for prefixo, rotulo in PREFIXOS_CATEGORICOS.items():
        if nome.startswith(prefixo):
            categoria = nome[len(prefixo):]
            return f"{rotulo}: {categoria}" if valor >= 0.5 else f"{rotulo}: não é {categoria}"
    rotulo = ROTULOS.get(nome, nome)
    if nome in ("prazo_60", "emprego_ausente"):
        return f"{rotulo}: {'sim' if valor >= 0.5 else 'não'}"
    if nome == "emprestimo_renda":
        return f"{rotulo}: {valor:.0%}"
    if nome in ("dti", "uso_rotativo"):
        return f"{rotulo}: {valor:.0f}%"
    if nome in ("renda_anual", "valor_emprestimo"):
        return f"{rotulo}: {MOEDA_TXT} {valor:,.0f}".replace(",", ".")
    if nome == "tempo_emprego" and valor >= 10:
        return f"{rotulo}: 10 ou mais"
    return f"{rotulo}: {valor:g}"


# %% Dados, modelo e limiar
teste = pd.read_csv(os.path.join(PASTA_DADOS, "teste.csv"))
if AMOSTRA_SHAP and len(teste) > AMOSTRA_SHAP:
    teste = teste.sample(AMOSTRA_SHAP, random_state=42).reset_index(drop=True)
X_teste, y_teste = teste.drop(columns=[ALVO]), teste[ALVO].values

modelo = joblib.load(os.path.join(PASTA_RESULTADOS, "modelo_final.joblib"))
with open(os.path.join(PASTA_RESULTADOS, "limiar.json"), encoding="utf-8") as f:
    LIMIAR = json.load(f)["limiar"]

prep = modelo.named_steps["prep"]
classificador = modelo.named_steps["modelo"]

# SHAP explica o classificador sobre os dados JÁ pré-processados
nomes = list(prep.get_feature_names_out())
X_t = pd.DataFrame(prep.transform(X_teste), columns=nomes)
prob = modelo.predict_proba(X_teste)[:, 1]
nega = prob >= LIMIAR

print(f"Modelo: {type(classificador).__name__} | limiar {LIMIAR} | "
      f"{len(X_t)} clientes de teste | {len(nomes)} variáveis")


# %% Cálculo dos valores SHAP (TreeSHAP exato)
explicador = shap.TreeExplainer(classificador)
explicacao = explicador(X_t)

# Algumas versões devolvem uma matriz por classe: fica só a classe 1 (inadimplência)
if explicacao.values.ndim == 3:
    explicacao = explicacao[:, :, 1]

valores = explicacao.values                         # (clientes, variáveis)
base = float(np.atleast_1d(explicacao.base_values)[0])

# Conferência: base + soma das contribuições deve reproduzir a probabilidade
prob_shap = 1 / (1 + np.exp(-(base + valores.sum(axis=1))))
print(f"Valor base: {base:.3f} log-odds = {1 / (1 + np.exp(-base)):.1%} de risco médio")
print(f"Diferença máxima entre probabilidade do modelo e reconstruída pelo SHAP: "
      f"{np.abs(prob_shap - prob).max():.2e}")


# %% 1. Visão geral: importância média
importancia = pd.DataFrame({
    "variavel": nomes,
    "grupo": [grupo_da_variavel(n) for n in nomes],
    "shap_medio_abs": np.abs(valores).mean(axis=0),
})
por_grupo = (importancia.groupby("grupo")["shap_medio_abs"].sum()
             .sort_values(ascending=False))
por_grupo_pct = por_grupo / por_grupo.sum()

print("\nIMPORTÂNCIA POR VARIÁVEL ORIGINAL (dummies somadas)")
print(pd.DataFrame({"SHAP médio |abs|": por_grupo.round(3),
                    "participação": (por_grupo_pct * 100).round(1).astype(str) + "%"})
      .to_string())
importancia.sort_values("shap_medio_abs", ascending=False).to_csv(
    os.path.join(PASTA_RESULTADOS, "importancia_shap.csv"), index=False)

# Beeswarm: cada ponto é um cliente; cor = valor da variável
plt.figure()
shap.plots.beeswarm(explicacao, max_display=15, show=False)
plt.title("Impacto de cada variável no risco (teste)")
plt.tight_layout()
plt.savefig(os.path.join(PASTA_GRAFICOS, "beeswarm.png"), dpi=120, bbox_inches="tight")
plt.show()

# Barras por variável original
fig, ax = plt.subplots(figsize=(8, 5))
por_grupo.sort_values().plot.barh(ax=ax)
ax.set(title="Importância média por variável (|SHAP|, log-odds)", xlabel="|SHAP| médio")
plt.tight_layout()
plt.savefig(os.path.join(PASTA_GRAFICOS, "importancia_por_variavel.png"), dpi=120)
plt.show()


# %% 2. Dependência: como o risco muda ao longo das variáveis numéricas
numericas = [n for n in ["score_credito", "dti", "emprestimo_renda", "renda_anual",
                         "uso_rotativo", "historico_credito_anos"]
             if n in nomes]
fig, eixos = plt.subplots(2, 3, figsize=(18, 10))
for ax, n in zip(eixos.ravel(), numericas):
    x = X_t[n].values
    # Renda e valor: corta o 1% superior só no gráfico, para não achatar o eixo
    lim = np.quantile(x, 0.99) if n in ("renda_anual", "valor_emprestimo") else x.max()
    m = x <= lim
    ax.scatter(x[m], valores[m, nomes.index(n)], s=4, alpha=0.3,
               c=X_t["score_credito"].values[m], cmap="coolwarm_r")
    ax.axhline(0, color="grey", linewidth=1)
    ax.set(title=ROTULOS.get(n, n), xlabel="valor da variável",
           ylabel="SHAP (log-odds)")
fig.suptitle("Dependência: efeito de cada variável no risco "
             "(cor = score de crédito: vermelho baixo, azul alto)")
plt.tight_layout()
plt.savefig(os.path.join(PASTA_GRAFICOS, "dependencia.png"), dpi=120)
plt.show()


# %% 3. Coerência: o modelo segue a direção esperada?
linhas = []
for n, esperado in DIRECAO_ESPERADA.items():
    if n not in nomes:
        continue
    rho = pd.Series(X_t[n].values).corr(pd.Series(valores[:, nomes.index(n)]),
                                        method="spearman")
    observado = int(np.sign(rho)) if abs(rho) > 0.05 else 0
    linhas.append({
        "variavel": ROTULOS.get(n, n),
        "esperado": "aumenta risco" if esperado > 0 else "reduz risco",
        "correlacao_valor_vs_shap": round(rho, 3),
        "situacao": ("OK" if observado == esperado
                     else "sem efeito claro" if observado == 0 else "INVERTIDO - investigar"),
    })
print("\nCOERÊNCIA: valor maior da variável -> efeito no risco")
print(pd.DataFrame(linhas).to_string(index=False))


# %% 4. Visão por cliente: motivos da decisão
# Para os motivos, as dummies de uma mesma variável são somadas e descritas
# pela categoria real do cliente (ex.: "Moradia: RENT" em vez de
# "Moradia: não é MORTGAGE" + "Moradia: não é OWN").
# Mesma informação vista de outro ângulo: vira um só motivo
SINONIMOS = {}
GRUPOS = {}
for j, n in enumerate(nomes):
    chave = next((pref for pref in PREFIXOS_CATEGORICOS if n.startswith(pref)), n)
    chave = SINONIMOS.get(chave, chave)
    GRUPOS.setdefault(chave, []).append(j)
CHAVES = list(GRUPOS)
valores_grupo = np.column_stack([valores[:, GRUPOS[c]].sum(axis=1) for c in CHAVES])


def descrever_grupo(i, chave):
    colunas = GRUPOS[chave]
    if chave in PREFIXOS_CATEGORICOS:
        ativa = max(colunas, key=lambda j: X_t.iloc[i, j])  # dummy igual a 1
        return f"{PREFIXOS_CATEGORICOS[chave]}: {nomes[ativa][len(chave):]}"
    return descrever(chave, X_t.iloc[i, colunas[0]])


def motivos_cliente(i, n=N_MOTIVOS, sinal=+1):
    """Top-n variáveis que mais empurram o risco na direção 'sinal' (+1 aumenta)."""
    contrib = valores_grupo[i] * sinal
    ordem = np.argsort(-contrib)
    return [(descrever_grupo(i, CHAVES[k]), valores_grupo[i, k])
            for k in ordem[:n] if contrib[k] > 0]


def explicar_cliente(i):
    decisao = "NEGADO" if nega[i] else "APROVADO"
    real = "inadimpliu" if y_teste[i] == 1 else "pagou"
    print(f"\nCliente {i}: risco {prob[i]:.1%} -> {decisao} (limiar {LIMIAR:.0%}) | real: {real}")
    print("  Aumentam o risco:")
    for texto, v in motivos_cliente(i, 4, +1):
        print(f"    + {v:5.2f}  {texto}")
    print("  Reduzem o risco:")
    for texto, v in motivos_cliente(i, 3, -1):
        print(f"    {v:6.2f}  {texto}")


# Exemplos: o negado mais arriscado, um negado perto do limiar e um aprovado típico
idx_negados = np.where(nega)[0]
idx_aprov = np.where(~nega)[0]
exemplos = {
    "negado_alto_risco": idx_negados[np.argmax(prob[idx_negados])],
    "negado_no_limite": idx_negados[np.argmin(prob[idx_negados])],
    "aprovado_tipico": idx_aprov[np.argmin(np.abs(prob[idx_aprov] - np.median(prob[idx_aprov])))],
}
print("\n" + "=" * 70)
print("EXEMPLOS DE DECISÕES")
print("=" * 70)
for rotulo, i in exemplos.items():
    print(f"\n[{rotulo}]", end="")
    explicar_cliente(i)
    plt.figure()
    shap.plots.waterfall(explicacao[i], max_display=10, show=False)
    plt.title(f"{rotulo}: risco {prob[i]:.1%}")
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_GRAFICOS, f"cliente_{rotulo}.png"), dpi=120,
                bbox_inches="tight")
    plt.show()


# %% 5. Motivos de recusa para todos os negados do teste
registros = []
for i in idx_negados:
    motivos = motivos_cliente(i)
    registro = {"indice_teste": i, "prob_inadimplencia": round(prob[i], 4),
                "real": int(y_teste[i])}
    for k in range(N_MOTIVOS):
        registro[f"motivo_{k + 1}"] = motivos[k][0] if k < len(motivos) else ""
    registros.append(registro)
df_motivos = pd.DataFrame(registros).sort_values("prob_inadimplencia", ascending=False)
df_motivos.to_csv(os.path.join(PASTA_RESULTADOS, "motivos_recusa.csv"),
                  index=False, encoding="utf-8-sig")

# Motivo principal mais frequente, agrupado pela variável original
principal = df_motivos["motivo_1"].str.split(":").str[0].value_counts(normalize=True)
print(f"\nMOTIVO PRINCIPAL DE RECUSA ({len(df_motivos)} negados no teste)")
print((principal * 100).round(1).astype(str).add("%").to_string())

print(f"\nSalvo em ./{PASTA_RESULTADOS}/: importancia_shap.csv, motivos_recusa.csv "
      f"e gráficos em shap/")
