#!/usr/bin/env python3
"""
pca_wine_analysis.py

Script reproducible para:
 - Cargar 'wine-quality.csv'
 - Preprocesar datos (imputación, encoding opcional, escalado)
 - Aplicar PCA (por umbral de varianza o número fijo de componentes)
 - Guardar resultados: proyecciones (PCs), loadings (cargas), y gráficos

Uso:
  python pca_wine_analysis.py --input wine-quality.csv
Opciones:
  --threshold 0.90    : elegir el número de componentes que expliquen al menos 90% (por defecto 0.90)
  --n-components N    : forzar N componentes (si se especifica, ignora threshold)
  --outdir pca_outputs : carpeta salida (por defecto 'pca_outputs')
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import os

def load_data(path):
    """Cargar CSV a DataFrame"""
    df = pd.read_csv(path)
    return df

def preprocess(df):
    """
    Preprocesamiento básico:
     - Separar numéricas y categóricas
     - Imputar numéricas con la media si hay NaNs
     - Codificar categóricas con get_dummies (drop_first=True)
    Retorna X (features), y (label si existe 'quality')
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    # Imputar numéricos
    imputer = SimpleImputer(strategy="mean")
    df_num = pd.DataFrame(imputer.fit_transform(df[num_cols]), columns=num_cols)

    # Codificar categóricas si existen
    if cat_cols:
        df_cat = pd.get_dummies(df[cat_cols], drop_first=True)
        X = pd.concat([df_num, df_cat], axis=1)
    else:
        X = df_num.copy()

    # Separar etiqueta 'quality' si existe (no incluirla en X para PCA)
    y = None
    if 'quality' in X.columns:
        y = X['quality'].copy()
        X = X.drop(columns=['quality'])
    elif 'quality' in df.columns and 'quality' not in X.columns:
        # si original tenía quality como no-numérica
        y = df['quality']
        # X ya está bien (numéricas + dummies)
    return X, y

def scale_features(X):
    """Escalado con StandardScaler (media 0, varianza 1)"""
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    return X_scaled, scaler

def select_n_components(X_scaled, threshold=0.90, forced_n=None):
    """
    Determinar número de componentes:
      - Si forced_n especificado, usarlo
      - Si no, seleccionar mínimo número de componentes que expliquen al menos `threshold` varianza
    """
    pca_full = PCA()
    pca_full.fit(X_scaled)
    explained = pca_full.explained_variance_ratio_
    cum_explained = np.cumsum(explained)

    if forced_n is not None:
        n_components = min(forced_n, X_scaled.shape[1])
    else:
        idx = int(np.searchsorted(cum_explained, threshold) + 1)
        n_components = min(idx, X_scaled.shape[1])
    return n_components, explained, cum_explained

def run_pca(X_scaled, n_components):
    pca = PCA(n_components=n_components)
    X_pcs = pca.fit_transform(X_scaled)
    return pca, X_pcs

def save_outputs(outdir, pca, X_pcs, X_scaled, explained, cum_explained, df_original, y):
    """Guardar archivos: CSVs, gráficos PNG"""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # 1) Guardar proyecciones (PCs)
    pcs_df = pd.DataFrame(X_pcs, columns=[f"PC{i+1}" for i in range(X_pcs.shape[1])])
    pcs_df.to_csv(outdir / "pcs.csv", index=False)

    # 2) Guardar explained variance
    ev_df = pd.DataFrame({
        "PC": [f"PC{i+1}" for i in range(len(explained))],
        "explained_variance_ratio": explained,
        "explained_variance_ratio_cumulative": cum_explained
    })
    ev_df.to_csv(outdir / "explained_variance.csv", index=False)

    # 3) Guardar loadings (cargas) por componente
    loadings = pd.DataFrame(pca.components_.T, index=X_scaled.columns, columns=[f"PC{i+1}" for i in range(pca.n_components_)])
    loadings.to_csv(outdir / "loadings.csv")

    # 4) Graficar Scree plot (varianza por componente)
    plt.figure(figsize=(8,5))
    components = np.arange(1, len(explained)+1)
    plt.plot(components, explained, marker='o', linestyle='-')
    plt.xlabel("Componente Principal")
    plt.ylabel("Varianza Explicada (proporción)")
    plt.title("Scree plot: Varianza explicada por cada componente")
    plt.grid(True)
    plt.savefig(outdir / "scree_plot.png", bbox_inches='tight', dpi=150)
    plt.close()

    # 5) Varianza acumulada
    plt.figure(figsize=(8,5))
    plt.plot(components, cum_explained, marker='o', linestyle='-')
    plt.xlabel("Número de Componentes")
    plt.ylabel("Varianza Explicada Acumulada")
    plt.title("Varianza explicada acumulada por PCA")
    plt.axhline(y=cum_explained[min(len(cum_explained)-1, pca.n_components_-1)], color='r', linestyle='--', label=f'{int(100*cum_explained[pca.n_components_-1])}% acumulada con {pca.n_components_} PCs')
    plt.legend()
    plt.grid(True)
    plt.savefig(outdir / "cumulative_variance.png", bbox_inches='tight', dpi=150)
    plt.close()

    # 6) Scatter PC1 vs PC2 (si hay 2 o más componentes)
    if X_pcs.shape[1] >= 2:
        plt.figure(figsize=(8,6))
        if y is not None:
            # si y es numérico, usar colormap; si no, asignar paleta por categorias
            try:
                sc = plt.scatter(X_pcs[:,0], X_pcs[:,1], c=y, cmap='viridis', alpha=0.8)
                plt.colorbar(sc, label='quality')
            except Exception:
                sns.scatterplot(x=X_pcs[:,0], y=X_pcs[:,1], hue=y, palette='tab10', alpha=0.8, legend='brief')
        else:
            plt.scatter(X_pcs[:,0], X_pcs[:,1], alpha=0.8)
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title("Proyección en PC1 vs PC2")
        plt.grid(True)
        plt.savefig(outdir / "pc1_vs_pc2.png", bbox_inches='tight', dpi=150)
        plt.close()

        # 7) Biplot aproximado con flechas de loadings
        loadings_2d = pca.components_.T[:, :2]
        plt.figure(figsize=(10,8))
        plt.scatter(X_pcs[:,0], X_pcs[:,1], alpha=0.2)
        feature_names = X_scaled.columns.tolist()
        # escala para hacer visibles las flechas
        arrow_scale = np.max(np.abs(X_pcs[:, :2])) * 0.7
        for i, fname in enumerate(feature_names):
            plt.arrow(0, 0, loadings_2d[i,0]*arrow_scale, loadings_2d[i,1]*arrow_scale,
                      head_width=0.05*arrow_scale, head_length=0.05*arrow_scale, linewidth=0.8)
            plt.text(loadings_2d[i,0]*arrow_scale*1.05, loadings_2d[i,1]*arrow_scale*1.05, fname, fontsize=8)
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title("Biplot aproximado: cargas de variables en PC1 y PC2")
        plt.grid(True)
        plt.savefig(outdir / "biplot.png", bbox_inches='tight', dpi=150)
        plt.close()

    print(f"Archivos guardados en: {outdir.resolve()}")

def main():
    parser = argparse.ArgumentParser(description="PCA analysis for wine-quality.csv")
    parser.add_argument("--input", required=True, help="Ruta al CSV (ej: wine-quality.csv)")
    parser.add_argument("--threshold", type=float, default=0.90, help="Umbral varianza acumulada (ej: 0.90)")
    parser.add_argument("--n-components", type=int, default=None, help="Forzar número de componentes (opcional)")
    parser.add_argument("--outdir", default="pca_outputs", help="Carpeta para resultados")
    args = parser.parse_args()

    # 1) Cargar datos
    df = load_data(args.input)
    print("Shape del dataset:", df.shape)
    print("Columnas:", df.columns.tolist())

    # 2) Preprocesamiento
    X, y = preprocess(df)
    print("Features usados para PCA:", X.shape)

    # 3) Escalado
    X_scaled, scaler = scale_features(X)

    # 4) Selección n componentes
    n_components, explained, cum_explained = select_n_components(X_scaled, threshold=args.threshold, forced_n=args.n_components)
    print(f"Número de componentes seleccionado: {n_components}")

    # 5) Ejecutar PCA
    pca, X_pcs = run_pca(X_scaled, n_components)

    # 6) Guardar outputs
    save_outputs(args.outdir, pca, X_pcs, X_scaled, explained, cum_explained, df, y)

if __name__ == "__main__":
    main()
