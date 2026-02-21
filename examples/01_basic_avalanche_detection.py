#!/usr/bin/env python3
"""
Exemplo 1: Detecção Básica de Avalanches Neuronais
====================================================

Este script demonstra os conceitos fundamentais da detecção de avalanches usando
a abordagem de grafos espaço-temporais implementada no GraphAvalanche.

CONCEITOS-CHAVE:
--------------
1. Avalanche = componente conectado em um grafo espaço-temporal G(V,E)
2. Vértices V = pares (nó_i, tempo_t) onde atividade > threshold
3. Arestas E conectam pares espacialmente adjacentes e temporalmente contíguos

DIFERENÇA CRÍTICA vs método clássico:
O método clássico (Shriki et al. 2013) usa apenas conectividade temporal,
mesclando ativações simultâneas mas espacialmente desconectadas em "mega-avalanches"
artificiais. A abordagem de grafos com adjacência estrutural resolve isso.

ESTRUTURA DE DADOS ESPERADA:
---------------------------
examples/subjects/
├── sub-001/
│   ├── fmri/
│   │   └── timeseries_schaefer100.npy  # (100, T) - parcellated rs-fMRI
│   └── dmri/
│       └── sc_schaefer100_sift2.npy    # (100, 100) - structural connectivity
├── sub-002/
│   ├── fmri/...
│   └── dmri/...
...

AUTOR: GraphAvalanche Examples
DATA: 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Assumindo que graphavalanche está instalado ou no PYTHONPATH
try:
    from graphavalanche import (
        detect_avalanches,
        adjacency_from_sc,
        adjacency_from_distance,
        adjacency_full,
    )
except ImportError:
    print("ERRO: graphavalanche não encontrado. Instale com:")
    print("  pip install graphavalanche")
    print("ou adicione ao PYTHONPATH se estiver usando instalação local")
    sys.exit(1)


# =============================================================================
# CONFIGURAÇÕES
# =============================================================================

SUBJECTS_DIR = Path(__file__).parent / "subjects"
SUBJECT_ID = "sub-001"  # Modifique para processar outro sujeito
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def load_subject_data(subject_id: str):
    """
    Carrega timeseries de fMRI e matriz de conectividade estrutural.
    
    Returns:
    --------
    timeseries : (N, T) array
        Séries temporais parcellated (N ROIs, T timepoints)
    sc : (N, N) array
        Matriz de conectividade estrutural (SIFT2-filtered streamline counts)
    """
    sub_dir = SUBJECTS_DIR / subject_id
    
    # Caminhos dos arquivos
    ts_file = sub_dir / "fmri" / "timeseries_schaefer100.npy"
    sc_file = sub_dir / "dmri" / "sc_schaefer100_sift2.npy"
    
    # Validação
    if not ts_file.exists():
        raise FileNotFoundError(
            f"Timeseries não encontrada: {ts_file}\n"
            f"Certifique-se de que os dados estão em {SUBJECTS_DIR}"
        )
    if not sc_file.exists():
        raise FileNotFoundError(f"SC matrix não encontrada: {sc_file}")
    
    # Carregar
    timeseries = np.load(ts_file)
    sc = np.load(sc_file)
    
    print(f"✓ Dados carregados:")
    print(f"  - Timeseries: {timeseries.shape} (N={timeseries.shape[0]}, T={timeseries.shape[1]})")
    print(f"  - SC matrix: {sc.shape}")
    print(f"  - SC density: {(sc > 0).sum() / sc.size:.3f}")
    
    return timeseries, sc


def compare_adjacency_methods(timeseries, sc, coords=None):
    """
    Demonstra como diferentes definições de adjacência espacial afetam
    a detecção de avalanches.
    
    TIPOS DE ADJACÊNCIA SUPORTADOS:
    -------------------------------
    1. Structural connectivity: usa tractografia (SIFT2) - RECOMENDADO para fMRI
    2. Distance-based: k-d tree com threshold de distância Euclidiana
    3. Full connectivity: recupera o método clássico (todos conectados a todos)
    
    DICA: A adjacência estrutural produz avalanches mais biologicamente plausíveis
    porque respeita a arquitetura de white matter do sujeito.
    """
    print("\n" + "="*70)
    print("COMPARAÇÃO DE MÉTODOS DE ADJACÊNCIA ESPACIAL")
    print("="*70)
    
    # Parâmetros de detecção (iguais para todos os métodos)
    threshold_value = 1.0  # z-score threshold
    event_type = "above_threshold"  # outras opções: "threshold_crossing", "local_peak"
    
    results = {}
    
    # -------------------------------------------------------------------------
    # MÉTODO 1: Adjacência Estrutural (SC > 0)
    # -------------------------------------------------------------------------
    print("\n1. ADJACÊNCIA ESTRUTURAL (recomendado)")
    print("-" * 70)
    
    # Converter SC para adjacência binária
    # DICA: adjacency_from_sc aceita threshold opcional para filtrar conexões fracas
    adj_sc = adjacency_from_sc(sc, threshold=0)  # threshold=0 usa todas as conexões
    
    catalog_sc = detect_avalanches(
        timeseries,
        adj_sc,
        threshold_method="zscore",
        threshold_value=threshold_value,
        event_type=event_type,
        verbose=True,
    )
    results["structural"] = catalog_sc
    
    # -------------------------------------------------------------------------
    # MÉTODO 2: Full Connectivity (método clássico)
    # -------------------------------------------------------------------------
    print("\n2. FULL CONNECTIVITY (método clássico - Shriki 2013)")
    print("-" * 70)
    
    n_nodes = timeseries.shape[0]
    adj_full = adjacency_full(n_nodes)
    
    catalog_full = detect_avalanches(
        timeseries,
        adj_full,
        threshold_method="zscore",
        threshold_value=threshold_value,
        event_type=event_type,
        verbose=True,
    )
    results["full"] = catalog_full
    
    # -------------------------------------------------------------------------
    # MÉTODO 3: Distance-based (se coordenadas disponíveis)
    # -------------------------------------------------------------------------
    if coords is not None:
        print("\n3. ADJACÊNCIA POR DISTÂNCIA")
        print("-" * 70)
        
        # DICA: distance_threshold em mm - ajuste conforme parcellation
        # Para Schaefer-100: ~30-50mm é razoável
        adj_dist = adjacency_from_distance(coords, distance_threshold=40.0)
        
        catalog_dist = detect_avalanches(
            timeseries,
            adj_dist,
            threshold_method="zscore",
            threshold_value=threshold_value,
            event_type=event_type,
            verbose=True,
        )
        results["distance"] = catalog_dist
    
    # -------------------------------------------------------------------------
    # COMPARAÇÃO DE RESULTADOS
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("RESUMO COMPARATIVO")
    print("="*70)
    print(f"{'Método':<20} {'N Avalanches':<15} {'Tamanho Médio':<15} {'Duração Média'}")
    print("-" * 70)
    
    for method, cat in results.items():
        print(f"{method:<20} {cat.n_avalanches:<15} "
              f"{cat.sizes.mean():.2f} ± {cat.sizes.std():.2f}  "
              f"{cat.durations.mean():.2f} ± {cat.durations.std():.2f}")
    
    return results


def visualize_avalanche_distributions(results, save_path=None):
    """
    Visualiza distribuições de tamanho e duração para diferentes métodos.
    
    INTERPRETAÇÃO:
    -------------
    - Power-law em P(S): assinatura de criticality
    - Full connectivity tende a inflar tamanhos médios (mega-avalanches artificiais)
    - SC-based adjacency produz distribuições mais próximas do esperado teoricamente
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = {
        "structural": "#2980B9",
        "full": "#E74C3C",
        "distance": "#F39C12",
    }
    
    # Distribuição de tamanhos
    ax = axes[0]
    for method, catalog in results.items():
        # Histogram em escala log
        bins = np.logspace(np.log10(catalog.sizes.min()),
                          np.log10(catalog.sizes.max()), 30)
        counts, edges = np.histogram(catalog.sizes, bins=bins, density=True)
        centers = np.sqrt(edges[:-1] * edges[1:])
        ax.scatter(centers, counts, label=method, alpha=0.7, 
                  color=colors.get(method, "gray"), s=50)
    
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Avalanche Size S")
    ax.set_ylabel("P(S)")
    ax.set_title("Distribuição de Tamanhos")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Distribuição de durações
    ax = axes[1]
    for method, catalog in results.items():
        bins = np.arange(catalog.durations.min(), catalog.durations.max() + 1)
        counts, edges = np.histogram(catalog.durations, bins=bins, density=True)
        centers = edges[:-1] + 0.5
        ax.scatter(centers, counts, label=method, alpha=0.7,
                  color=colors.get(method, "gray"), s=50)
    
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Duration D (TRs)")
    ax.set_ylabel("P(D)")
    ax.set_title("Distribuição de Durações")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"\n✓ Figura salva: {save_path}")
    
    plt.show()


def explore_avalanche_catalog(catalog):
    """
    Explora a estrutura de dados AvalancheCatalog.
    
    ESTRUTURA DO CATALOG:
    --------------------
    - catalog.avalanches: lista de objetos Avalanche individuais
    - catalog.sizes: array (n_avalanches,) com tamanhos
    - catalog.durations: array (n_avalanches,) com durações
    - catalog.spatial_extents: número de ROIs únicas por avalanche
    - catalog.threshold: threshold usado na detecção
    
    DICA: Cada Avalanche individual contém:
    - temporal_profile: atividade em cada timestep
    - node_ids: quais ROIs foram ativadas
    - active_nodes_per_step: detalhes temporais (usado para branching ratio)
    """
    print("\n" + "="*70)
    print("EXPLORANDO O CATALOG DE AVALANCHES")
    print("="*70)
    
    print(f"\nNúmero total de avalanches: {catalog.n_avalanches}")
    print(f"Threshold usado: {catalog.threshold:.3f}")
    
    # Estatísticas descritivas
    print("\nESTATÍSTICAS:")
    print(f"  Tamanho:  {catalog.sizes.mean():.2f} ± {catalog.sizes.std():.2f} "
          f"(range: {catalog.sizes.min()}-{catalog.sizes.max()})")
    print(f"  Duração:  {catalog.durations.mean():.2f} ± {catalog.durations.std():.2f} "
          f"(range: {catalog.durations.min()}-{catalog.durations.max()})")
    print(f"  Extensão espacial: {catalog.spatial_extents.mean():.2f} ± "
          f"{catalog.spatial_extents.std():.2f}")
    
    # Exemplo: inspecionar a maior avalanche
    largest_idx = np.argmax(catalog.sizes)
    largest = catalog.avalanches[largest_idx]
    
    print(f"\nMAIOR AVALANCHE (ID={largest.avalanche_id}):")
    print(f"  Tamanho: {largest.size}")
    print(f"  Duração: {largest.duration} TRs")
    print(f"  Tempo inicial: TR {largest.t_start}")
    print(f"  Extensão espacial: {largest.spatial_extent} ROIs")
    print(f"  ROIs ativadas: {largest.node_ids[:10]}..." if len(largest.node_ids) > 10 
          else f"  ROIs ativadas: {largest.node_ids}")
    print(f"  Perfil temporal: {largest.temporal_profile}")
    
    # Correlação tamanho-duração
    from scipy.stats import pearsonr
    r, p = pearsonr(catalog.sizes, catalog.durations)
    print(f"\nCORRELAÇÃO TAMANHO-DURAÇÃO: r={r:.3f}, p={p:.3e}")
    print("  (Esperado em sistemas críticos: scaling power-law ⟨S⟩ ~ D^γ)")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Pipeline completo de análise básica."""
    
    print("="*70)
    print("GRAPHAVALANCHE - EXEMPLO 1: DETECÇÃO BÁSICA")
    print("="*70)
    
    # Carregar dados
    print(f"\nCarregando dados do sujeito: {SUBJECT_ID}")
    timeseries, sc = load_subject_data(SUBJECT_ID)
    
    # Comparar métodos de adjacência
    results = compare_adjacency_methods(timeseries, sc)
    
    # Explorar catalog detalhadamente
    explore_avalanche_catalog(results["structural"])
    
    # Visualizar distribuições
    viz_path = OUTPUT_DIR / f"{SUBJECT_ID}_avalanche_distributions.png"
    visualize_avalanche_distributions(results, save_path=viz_path)
    
    print("\n" + "="*70)
    print("ANÁLISE CONCLUÍDA")
    print("="*70)
    print(f"Outputs salvos em: {OUTPUT_DIR}")
    
    # PRÓXIMOS PASSOS sugeridos:
    print("\nPRÓXIMOS PASSOS:")
    print("1. Rode o exemplo 02_full_criticality_analysis.py para análise completa")
    print("2. Experimente diferentes event_types: 'threshold_crossing', 'local_peak'")
    print("3. Varie threshold_value (0.5, 1.0, 1.5, 2.0) para ver sensibilidade")
    print("4. Se tiver coordenadas ROI, teste adjacência por distância")


if __name__ == "__main__":
    main()
