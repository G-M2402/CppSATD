import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# 1. Configuracao e Reprodutibilidade (Secao 8)
rng = np.random.default_rng(2026)
os.makedirs("dados/limpos", exist_ok=True)
os.makedirs("figuras", exist_ok=True)

# 2. Carregamento dos dados brutos
ARQUIVO_ENTRADA = "dados/brutos/manual_annotations.csv"
df = pd.read_csv(ARQUIVO_ENTRADA)
total_bruto = len(df)

# 3. Limpeza e Derivacao das Variaveis (VI e VD)
df_limpo = df.dropna(subset=["commenttext", "manual_annotation"]).copy()
removidos_nulos = total_bruto - len(df_limpo)

df_limpo["annotation"] = df_limpo["manual_annotation"].astype(str).str.strip().str.upper()
df_limpo["commenttext"] = df_limpo["commenttext"].astype(str).str.strip()

# Remove eventuais comentarios vazios apos strip()
df_limpo = df_limpo[df_limpo["commenttext"].str.len() > 0].copy()
removidos_vazios = (total_bruto - removidos_nulos) - len(df_limpo)

# Calcula a VD definida no Protocolo: comprimento em caracteres (apos strip)
df_limpo["comment_len_chars"] = df_limpo["commenttext"].str.len()

print("=== FLUXO DE LIMPEZA E DISTRIBUIÇÃO DAS CATEGORIAS (Secao 9) ===")
print(f"Total de registros brutos em manual_annotations.csv: {total_bruto}")
print(f"Removidos por valores nulos (commenttext/manual_annotation): {removidos_nulos}")
print(f"Removidos por texto vazio após strip(): {removidos_vazios}")
print(f"Total de registros válidos: {len(df_limpo)}\n")
print("Contagem por categoria (annotation):")
print(df_limpo["annotation"].value_counts().to_string(), "\n")

# Filtra os dois niveis definidos no Protocolo (DESIGN/CODE vs. DEFECT)
grupo_a_nome = "DESIGN/CODE"
grupo_b_nome = "DEFECT"

df_estudo = df_limpo[df_limpo["annotation"].isin([grupo_a_nome, grupo_b_nome])].copy()
df_estudo.to_csv("dados/limpos/dados_limpos.csv", index=False)

g_a = df_estudo[df_estudo["annotation"] == grupo_a_nome]["comment_len_chars"].to_numpy()
g_b = df_estudo[df_estudo["annotation"] == grupo_b_nome]["comment_len_chars"].to_numpy()

# 4. Estatistica Descritiva e Verificacao de Pressupostos (Semanas 6, 9 e 10)
def resumo_descritivo(arr, nome):
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    skew_val = stats.skew(arr)
    _, p_norm = stats.normaltest(arr)
    return {
        "Grupo (VI)": nome,
        "n": len(arr),
        "Média": np.mean(arr),
        "DP": np.std(arr, ddof=1),
        "Mediana": med,
        "IQR (Q75-Q25)": q75 - q25,
        "Mín": np.min(arr),
        "Máx": np.max(arr),
        "Assimetria": skew_val,
        "p-normalidade (K2)": p_norm,
    }

tabela_desc = pd.DataFrame([
    resumo_descritivo(g_a, grupo_a_nome),
    resumo_descritivo(g_b, grupo_b_nome)
])
print("=== ESTATÍSTICA DESCRITIVA E PRESSUPOSTOS (VD: Caracteres) ===")
print(tabela_desc.to_string(index=False), "\n")

# 5. Testes de Hipotese (Semanas 9 e 10)
# Teste Previsto: Welch's t-test bilateral (alpha = 0.05)
t_stat, p_welch = stats.ttest_ind(g_a, g_b, equal_var=False, alternative="two-sided")

# Teste Alternativo Nao Parametrico: Mann-Whitney U bilateral
u_stat, p_mw = stats.mannwhitneyu(g_a, g_b, alternative="two-sided")

# 6. Tamanho de Efeito e Intervalo de Confianca 95% (Semana 9)
n1, n2 = len(g_a), len(g_b)
s1, s2 = np.var(g_a, ddof=1), np.var(g_b, ddof=1)
s_pooled = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
cohen_d = (np.mean(g_a) - np.mean(g_b)) / s_pooled

# Cliff's delta (tamanho de efeito nao parametrico derivado de U)
cliffs_delta = (2 * u_stat) / (n1 * n2) - 1

# IC 95% para diferenca de medias (Welch)
diff_medias = np.mean(g_a) - np.mean(g_b)
se_diff = np.sqrt(s1 / n1 + s2 / n2)
df_welch = (s1 / n1 + s2 / n2)**2 / ((s1 / n1)**2 / (n1 - 1) + (s2 / n2)**2 / (n2 - 1))
ic_low, ic_high = stats.t.interval(0.95, df=df_welch, loc=diff_medias, scale=se_diff)

# IC 95% via Bootstrap para diferenca de medianas (semente fixa 2026)
boot_diffs = []
for _ in range(2000):
    b_a = rng.choice(g_a, size=n1, replace=True)
    b_b = rng.choice(g_b, size=n2, replace=True)
    boot_diffs.append(np.median(b_a) - np.median(b_b))
ic_med_low, ic_med_high = np.percentile(boot_diffs, [2.5, 97.5])

print("=== RESULTADOS INFERENCIAIS (alpha = 0.05) ===")
print(f"Welch's t-test: t = {t_stat:.4f}, p-valor = {p_welch:.4e}")
print(f"Diferença de médias ({grupo_a_nome} - {grupo_b_nome}): {diff_medias:.2f} caracteres")
print(f"IC 95% (diferença de médias): [{ic_low:.2f}, {ic_high:.2f}]")
print(f"Tamanho de efeito (d de Cohen): {cohen_d:.4f}\n")

print(f"Mann-Whitney U: U = {u_stat:.1f}, p-valor = {p_mw:.4e}")
print(f"Diferença de medianas ({grupo_a_nome} - {grupo_b_nome}): {np.median(g_a) - np.median(g_b):.2f} caracteres")
print(f"IC 95% Bootstrap (diferença de medianas): [{ic_med_low:.2f}, {ic_med_high:.2f}]")
print(f"Tamanho de efeito não paramétrico (Cliff's delta): {cliffs_delta:.4f}\n")

# 7. Figura para o Artigo (Secao 5 e Secao 9)
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
ax.boxplot(
    [g_a, g_b],
    tick_labels=[f"{grupo_a_nome}\n(n = {n1})", f"{grupo_b_nome}\n(n = {n2})"],
    showfliers=False,
    patch_artist=True,
    boxprops=dict(facecolor="#4C72B0", alpha=0.75),
    medianprops=dict(color="black", linewidth=1.5)
)
ax.set_ylabel("Comprimento do comentário (caracteres)")
ax.set_xlabel("Categoria de Dívida Técnica Auto-Admitida (SATD)")
ax.set_title("Distribuição do comprimento dos comentários por tipo de SATD\n(outliers além de 1,5 × IQR omitidos para visualização)")
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("figuras/figura1_boxplot_satd.png")
print("Figura salva com sucesso em: figuras/figura1_boxplot_satd.png")