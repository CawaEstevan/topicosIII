import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from matplotlib.backends.backend_pdf import PdfPages

# Autor: Carlos Eduardo Torquato Rodrigues
# Atividade: Análise de clusterização com KMeans - Dataset de crédito

# 1. Carregar dados
df = pd.read_csv('credito.csv')

# Remover colunas que não serão usadas na clusterização (ZipCode e Approved)
X = df.drop(columns=['ZipCode', 'Approved'])

# 2. Codificar variáveis categóricas
categoricas = X.select_dtypes(include=['object']).columns
for col in categoricas:
    X[col] = LabelEncoder().fit_transform(X[col])

# 3. Padronizar os dados
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Determinar melhor número de clusters (k de 2 a 10)
inercias = []
silhuetas = []
k_range = range(2, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inercias.append(kmeans.inertia_)
    silhuetas.append(silhouette_score(X_scaled, kmeans.labels_))

melhor_k = k_range[np.argmax(silhuetas)]
print(f"Melhor número de clusters (k): {melhor_k}")
print(f"Coeficiente de silhueta correspondente: {max(silhuetas):.3f}")

# 5. Executar KMeans com o melhor k
kmeans_final = KMeans(n_clusters=melhor_k, random_state=42, n_init=10)
clusters = kmeans_final.fit_predict(X_scaled)
df['Cluster'] = clusters

# 6. Características de cada grupo
# Médias das variáveis numéricas (todas agora são numéricas após encoding)
medias_cluster = X.groupby(clusters).mean().round(2)

# Moda das variáveis categóricas originais (para interpretação)
categoricas_originais = df[categoricas].copy()
categoricas_originais['Cluster'] = clusters
modas_cluster = categoricas_originais.groupby('Cluster').agg(lambda x: x.mode()[0] if not x.mode().empty else 'N/A')

print("\n--- Características médias por grupo (valores numéricos) ---")
print(medias_cluster)
print("\n--- Características categóricas predominantes por grupo ---")
print(modas_cluster)

# 7. Renda média por grupo
renda_media = df.groupby('Cluster')['Income'].mean().round(2)
print("\n--- Renda média por grupo ---")
for cluster, renda in renda_media.items():
    print(f"Cluster {cluster}: R$ {renda:.2f}")

# 8. Gerar relatório PDF
with PdfPages('analise_kmeans_credito.pdf') as pdf:
    # Página de título com nome do aluno
    fig_titulo, ax_titulo = plt.subplots(figsize=(8, 6))
    ax_titulo.axis('off')
    ax_titulo.text(0.5, 0.6, "Análise de Clusterização com KMeans", fontsize=16, ha='center', fontweight='bold')
    ax_titulo.text(0.5, 0.4, "Dataset: credito.csv", fontsize=12, ha='center')
    ax_titulo.text(0.5, 0.3, f"Aluno: Carlos Eduardo Torquato Rodrigues", fontsize=12, ha='center')
    ax_titulo.text(0.5, 0.2, "Disciplina: Tópicos Especiais III", fontsize=12, ha='center')
    pdf.savefig(fig_titulo)
    plt.close(fig_titulo)

    # Gráficos de escolha do k
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(k_range, inercias, marker='o')
    ax1.set_title('Método do Cotovelo')
    ax1.set_xlabel('Número de clusters (k)')
    ax1.set_ylabel('Inércia')
    ax2.plot(k_range, silhuetas, marker='s', color='green')
    ax2.set_title('Coeficiente de Silhueta')
    ax2.set_xlabel('Número de clusters (k)')
    ax2.set_ylabel('Silhueta')
    fig1.suptitle(f'Determinação do Melhor k (escolhido = {melhor_k})')
    pdf.savefig(fig1)
    plt.close(fig1)

    # Tabela de médias numéricas
    fig2, ax = plt.subplots(figsize=(12, 4))
    ax.axis('tight')
    ax.axis('off')
    table_data = medias_cluster.reset_index().values.tolist()
    colunas = ['Cluster'] + list(medias_cluster.columns)
    ax.table(cellText=table_data, colLabels=colunas, loc='center')
    ax.set_title('Médias das variáveis numéricas por cluster')
    pdf.savefig(fig2)
    plt.close(fig2)

    # Tabela de modas categóricas
    fig3, ax = plt.subplots(figsize=(10, 3))
    ax.axis('tight')
    ax.axis('off')
    cat_data = modas_cluster.reset_index().values.tolist()
    col_cat = ['Cluster'] + list(modas_cluster.columns)
    ax.table(cellText=cat_data, colLabels=col_cat, loc='center')
    ax.set_title('Categorias predominantes por cluster')
    pdf.savefig(fig3)
    plt.close(fig3)

    # Gráfico da renda média
    fig4, ax = plt.subplots(figsize=(6, 4))
    renda_media.plot(kind='bar', ax=ax, color='skyblue', edgecolor='black')
    ax.set_title('Renda Média por Cluster')
    ax.set_xlabel('Cluster')
    ax.set_ylabel('Renda (unidades monetárias)')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    for i, v in enumerate(renda_media):
        ax.text(i, v + 0.05, f'{v:.0f}', ha='center', fontweight='bold')
    pdf.savefig(fig4)
    plt.close(fig4)

    # Página de descrição textual
    fig5, ax = plt.subplots(figsize=(8, 6))
    ax.axis('off')
    descricao = f"Análise de Clusterização - KMeans\n\nAluno: Carlos Eduardo Torquato Rodrigues\n\nMelhor número de grupos: {melhor_k}\n\nCaracterísticas de cada grupo:\n\n"
    for c in range(melhor_k):
        descricao += f"Cluster {c}:\n"
        descricao += f"  - Renda média: R$ {renda_media[c]:.2f}\n"
        descricao += f"  - Idade média: {medias_cluster.loc[c, 'Age']:.1f} anos\n"
        descricao += f"  - Dívida média: {medias_cluster.loc[c, 'Debt']:.2f}\n"
        descricao += f"  - Setor predominante: {modas_cluster.loc[c, 'Industry']}\n"
        descricao += f"  - Etnia predominante: {modas_cluster.loc[c, 'Ethnicity']}\n"
        descricao += f"  - Cidadania: {modas_cluster.loc[c, 'Citizen']}\n"
        descricao += f"  - Tempo médio de emprego: {medias_cluster.loc[c, 'YearsEmployed']:.2f} anos\n"
        descricao += f"  - Possui emprego atual: {'Sim' if medias_cluster.loc[c, 'Employed'] > 0.5 else 'Não'}\n"
        descricao += f"  - Histórico de inadimplência: {'Sim' if medias_cluster.loc[c, 'PriorDefault'] > 0.5 else 'Não'}\n"
        descricao += "\n"
    descricao += "Observação: Os clusters foram formados principalmente por diferenças de renda, endividamento, setor de atuação e histórico de crédito."
    ax.text(0.1, 0.9, descricao, transform=ax.transAxes, fontsize=10, verticalalignment='top', family='monospace')
    pdf.savefig(fig5)
    plt.close(fig5)

print("\nRelatório PDF gerado: analise_kmeans_credito.pdf")