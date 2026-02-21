#!/usr/bin/env python3
"""
Exemplo 4: Testes de Surrogates para Validação de Criticidade
=============================================================

Demonstra uso de dados surrogates para validar que as assinaturas de
criticidade não são artefatos de autocorrelação temporal ou propriedades
estatísticas triviais dos dados.

FRAMEWORK TEÓRICO:
-----------------
Touboul & Destexhe (2010) mostraram que thresholding de processos estocásticos
pode produzir power-laws aparentes SEM criticidade genuína. Surrogates
preservam propriedades específicas dos dados enquanto destroem estrutura
crítica, permitindo testar hipóteses nulas específicas.

TIPOS DE SURROGATES:
-------------------
1. PHASE-SHUFFLED (Prichard & Theiler 1994):
   - Preserva: power spectrum (autocorrelação)
   - Destrói: cross-correlations entre ROIs
   - H₀: avalanches surgem de autocorrelação linear

2. MULTIVARIATE PHASE:
   - Preserva: cross-spectra (dinâmica linear multivariada)
   - Destrói: phase relationships, estrutura não-linear
   - H₀: dinâmica além de linear multivariate é irrelevante

3. IAAFT (Schreiber & Schmitz 2000):
   - Preserva: power spectrum + amplitude distribution
   - Destrói: phase coupling
   - H₀: processo Gaussiano linear + nonlinearity estática

4. CIRCULAR TIME-SHIFT:
   - Preserva: estrutura temporal within-ROI
   - Destrói: sincronização inter-regional
   - H₀: não há coordenação temporal entre regiões

INTERPRETAÇÃO:
-------------
Se dados reais têm σ significativamente > σ_surrogates (p < 0.01),
isso indica que a criticidade não é artefato das propriedades preservadas.

RECOMENDAÇÃO:
------------
≥ 1,000 surrogates para α=0.05
≥ 5,000 surrogates para α=0.01 (Nichols & Holmes 2002)

AUTOR: GraphAvalanche Examples
DATA: 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from tqdm import tqdm

try:
    from graphavalanche import adjacency_from_sc
    from graphavalanche.clinical import subject_criticality_profile
    from graphavalanche.surrogates import (
        generate_phase_surrogates,
        generate_multivariate_phase_surrogates,
        generate_iaaft_surrogates,
        generate_circular_shift_surrogates,
        compare_with_surrogates,
    )
    from graphavalanche.viz import plot_surrogate_comparison
except ImportError:
    print("ERRO: graphavalanche não encontrado. Instale com:")
    print("  pip install graphavalanche")
    sys.exit(1)


# =============================================================================
# CONFIGURAÇÕES
# =============================================================================

SUBJECTS_DIR = Path(__file__).parent / "subjects"
SUBJECT_ID = "sub-001"
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Parâmetros de surrogates
N_SURROGATES = 100  # Use 1000+ para publicação
SEED = 42

# Parâmetros de detecção
THRESHOLD = 1.0
EVENT_TYPE = "above_threshold"


# =============================================================================
# FUNÇÕES DE ANÁLISE
# =============================================================================

def load_subject_data(subject_id: str):
    """Carrega dados de um sujeito."""
    sub_dir = SUBJECTS_DIR / subject_id
    
    ts_file = sub_dir / "fmri" / "timeseries_schaefer100.npy"
    sc_file = sub_dir / "dmri" / "sc_schaefer100_sift2.npy"
    
    if not ts_file.exists() or not sc_file.exists():
        raise FileNotFoundError(f"Dados não encontrados para {subject_id}")
    
    timeseries = np.load(ts_file)
    sc = np.load(sc_file)
    
    return timeseries, sc


def analyze_real_data(timeseries, adj, subject_id: str):
    """
    Analisa dados reais e retorna perfil de criticidade.
    
    Returns:
    --------
    profile : dict com métricas de criticidade dos dados reais
    """
    print("="*70)
    print("ANÁLISE DOS DADOS REAIS")
    print("="*70)
    
    profile = subject_criticality_profile(
        timeseries=timeseries,
        spatial_adjacency=adj,
        subject_id=subject_id,
        threshold_value=THRESHOLD,
        event_type=EVENT_TYPE,
        compute_mr=True,
        verbose=True,
    )
    
    return profile


def generate_and_analyze_surrogates(
    timeseries,
    adj,
    surrogate_type: str,
    n_surrogates: int = 100,
    seed: int = 42,
):
    """
    Gera surrogates e computa métricas de criticidade para cada um.
    
    Parameters:
    ----------
    timeseries : (N, T) array
    adj : (N, N) adjacency matrix
    surrogate_type : str
        "phase", "multivariate_phase", "iaaft", "circular_shift"
    
    Returns:
    --------
    surrogate_metrics : dict
        Arrays com distribuições de métricas dos surrogates
    """
    print(f"\n{'='*70}")
    print(f"GERANDO {n_surrogates} SURROGATES: {surrogate_type.upper()}")
    print("="*70)
    
    # Gerar surrogates
    print("\nGerando surrogates...")
    
    if surrogate_type == "phase":
        surrogates = generate_phase_surrogates(timeseries, n_surrogates, seed)
    elif surrogate_type == "multivariate_phase":
        surrogates = generate_multivariate_phase_surrogates(timeseries, n_surrogates, seed)
    elif surrogate_type == "iaaft":
        surrogates = generate_iaaft_surrogates(timeseries, n_surrogates, seed)
    elif surrogate_type == "circular_shift":
        surrogates = generate_circular_shift_surrogates(timeseries, n_surrogates, seed)
    else:
        raise ValueError(f"Tipo de surrogate desconhecido: {surrogate_type}")
    
    print(f"✓ Surrogates gerados: {surrogates.shape}")
    
    # Analisar cada surrogate
    print(f"\nAnalisando {n_surrogates} surrogates...")
    
    surrogate_metrics = {
        "tau": [],
        "alpha": [],
        "gamma_fit": [],
        "sigma_conv": [],
        "sigma_mr": [],
        "n_avalanches": [],
    }
    
    for i in tqdm(range(n_surrogates), desc="Processando surrogates"):
        try:
            # Detectar avalanches no surrogate
            from graphavalanche import detect_avalanches
            
            catalog = detect_avalanches(
                surrogates[i],
                adj,
                threshold_method="zscore",
                threshold_value=THRESHOLD,
                event_type=EVENT_TYPE,
                verbose=False,
            )
            
            # Se temos avalanches suficientes, computar métricas
            if catalog.n_avalanches >= 10:
                from graphavalanche.powerlaw import fit_powerlaw_discrete
                from graphavalanche.criticality import (
                    compute_branching_ratio,
                    compute_branching_ratio_mr,
                    fit_size_duration_scaling,
                )
                
                # Expoentes
                fit_s = fit_powerlaw_discrete(catalog.sizes)
                fit_d = fit_powerlaw_discrete(catalog.durations)
                
                # Scaling
                scaling = fit_size_duration_scaling(catalog.sizes, catalog.durations)
                
                # Branching
                branching = compute_branching_ratio(catalog)
                mr = compute_branching_ratio_mr(surrogates[i])
                
                # Armazenar
                surrogate_metrics["tau"].append(fit_s.exponent)
                surrogate_metrics["alpha"].append(fit_d.exponent)
                surrogate_metrics["gamma_fit"].append(scaling["gamma"])
                surrogate_metrics["sigma_conv"].append(branching["sigma"])
                surrogate_metrics["sigma_mr"].append(mr["m_hat"])
                surrogate_metrics["n_avalanches"].append(catalog.n_avalanches)
            
        except Exception as e:
            # Silenciosamente pula surrogates problemáticos
            continue
    
    # Converter para arrays
    for key in surrogate_metrics:
        surrogate_metrics[key] = np.array(surrogate_metrics[key])
    
    n_successful = len(surrogate_metrics["tau"])
    print(f"\n✓ {n_successful}/{n_surrogates} surrogates analisados com sucesso")
    
    return surrogate_metrics


def compare_real_vs_surrogates(real_profile, surrogate_metrics, surrogate_type: str):
    """
    Compara métricas dos dados reais vs surrogates.
    
    TESTES ESTATÍSTICOS:
    -------------------
    - p-value: proporção de surrogates com métrica >= real
    - z-score: (real - mean_surr) / std_surr
    
    INTERPRETAÇÃO:
    -------------
    - p < 0.01: evidência forte de que real ≠ surrogates
    - z > 2.576: real está >99th percentile dos surrogates
    - Se σ_real >> σ_surrogates: criticidade não é artefato
    """
    print("\n" + "="*70)
    print(f"COMPARAÇÃO: REAL vs {surrogate_type.upper()} SURROGATES")
    print("="*70)
    
    metrics = [
        ("tau", "τ (Size Exponent)"),
        ("alpha", "α (Duration Exponent)"),
        ("gamma_fit", "γ (Scaling Exponent)"),
        ("sigma_conv", "σ_conv (Branching Ratio)"),
        ("sigma_mr", "σ_MR (Branching Ratio)"),
    ]
    
    print(f"\n{'Metric':<25} {'Real':<12} {'Surr Mean±SD':<20} {'p-value':<12} {'z-score':<10}")
    print("-" * 85)
    
    results = {}
    
    for metric_key, metric_label in metrics:
        if metric_key not in real_profile or metric_key not in surrogate_metrics:
            continue
        
        real_val = real_profile[metric_key]
        surr_vals = surrogate_metrics[metric_key]
        
        if len(surr_vals) == 0:
            continue
        
        # Estatísticas
        surr_mean = surr_vals.mean()
        surr_std = surr_vals.std()
        
        # p-value (two-tailed)
        p_value = np.sum(np.abs(surr_vals - surr_mean) >= np.abs(real_val - surr_mean)) / len(surr_vals)
        
        # z-score
        z_score = (real_val - surr_mean) / surr_std if surr_std > 0 else np.nan
        
        # Formatação
        real_str = f"{real_val:.3f}"
        surr_str = f"{surr_mean:.3f} ± {surr_std:.3f}"
        p_str = f"{p_value:.4f}"
        z_str = f"{z_score:.3f}" if not np.isnan(z_score) else "N/A"
        
        # Significância
        sig = ""
        if p_value < 0.001:
            sig = "***"
        elif p_value < 0.01:
            sig = "**"
        elif p_value < 0.05:
            sig = "*"
        
        print(f"{metric_label:<25} {real_str:<12} {surr_str:<20} {p_str:<12} {z_str:<10} {sig}")
        
        # Armazenar resultados
        results[metric_key] = {
            "real": real_val,
            "surr_mean": surr_mean,
            "surr_std": surr_std,
            "p_value": p_value,
            "z_score": z_score,
            "surr_distribution": surr_vals,
        }
    
    print("\n* p < 0.05, ** p < 0.01, *** p < 0.001")
    print("z-score: |z| > 1.96 (p<0.05), |z| > 2.576 (p<0.01)")
    
    return results


def visualize_surrogate_comparison(real_profile, surrogate_results, surrogate_types):
    """
    Visualiza comparação entre dados reais e múltiplos tipos de surrogates.
    
    FIGURAS:
    -------
    1. Histogramas de distribuições de surrogates com linha vertical para real
    2. Boxplots comparando métricas across surrogate types
    """
    n_types = len(surrogate_types)
    
    # 1. Histogramas para cada tipo de surrogate
    fig, axes = plt.subplots(n_types, 2, figsize=(14, 4*n_types))
    if n_types == 1:
        axes = axes.reshape(1, -1)
    
    for idx, surr_type in enumerate(surrogate_types):
        results = surrogate_results[surr_type]
        
        # σ_MR
        ax = axes[idx, 0]
        if "sigma_mr" in results:
            surr_vals = results["sigma_mr"]["surr_distribution"]
            real_val = results["sigma_mr"]["real"]
            p_val = results["sigma_mr"]["p_value"]
            
            ax.hist(surr_vals, bins=30, alpha=0.7, color="#3498DB", edgecolor="white")
            ax.axvline(real_val, color="#E74C3C", linewidth=3, label=f"Real (p={p_val:.3f})")
            ax.axvline(1.0, color="black", linestyle="--", linewidth=2, alpha=0.5, label="Critical")
            ax.set_xlabel("σ_MR (Branching Ratio)")
            ax.set_ylabel("Frequency")
            ax.set_title(f"{surr_type.upper()}: σ_MR Distribution")
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # τ (tau)
        ax = axes[idx, 1]
        if "tau" in results:
            surr_vals = results["tau"]["surr_distribution"]
            real_val = results["tau"]["real"]
            p_val = results["tau"]["p_value"]
            
            ax.hist(surr_vals, bins=30, alpha=0.7, color="#9B59B6", edgecolor="white")
            ax.axvline(real_val, color="#E74C3C", linewidth=3, label=f"Real (p={p_val:.3f})")
            ax.set_xlabel("τ (Size Exponent)")
            ax.set_ylabel("Frequency")
            ax.set_title(f"{surr_type.upper()}: τ Distribution")
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = OUTPUT_DIR / f"{SUBJECT_ID}_surrogate_comparison_histograms.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\n✓ Histogramas salvos: {output_path}")
    plt.close()
    
    # 2. Boxplot comparando tipos de surrogates
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    metrics = ["sigma_mr", "tau"]
    titles = ["σ_MR (Branching Ratio)", "τ (Size Exponent)"]
    
    for ax, metric, title in zip(axes, metrics, titles):
        data_to_plot = []
        labels = []
        
        for surr_type in surrogate_types:
            if metric in surrogate_results[surr_type]:
                data_to_plot.append(surrogate_results[surr_type][metric]["surr_distribution"])
                labels.append(surr_type)
        
        if data_to_plot:
            bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True,
                           showmeans=True, meanline=True)
            
            # Colorir boxes
            colors = ["#3498DB", "#E74C3C", "#F39C12", "#27AE60"]
            for patch, color in zip(bp['boxes'], colors[:len(bp['boxes'])]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            # Linha para valor real
            if metric in real_profile:
                ax.axhline(real_profile[metric], color="black", linewidth=2.5,
                          linestyle="--", label="Real Data")
            
            # Linha crítica para σ_MR
            if metric == "sigma_mr":
                ax.axhline(1.0, color="red", linewidth=2, linestyle=":",
                          alpha=0.7, label="Critical")
            
            ax.set_ylabel(title)
            ax.set_title(f"{title} Across Surrogate Types")
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
            ax.set_xticklabels(labels, rotation=45, ha='right')
    
    plt.tight_layout()
    
    output_path = OUTPUT_DIR / f"{SUBJECT_ID}_surrogate_comparison_boxplots.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✓ Boxplots salvos: {output_path}")
    plt.close()


def save_surrogate_results(real_profile, surrogate_results):
    """
    Salva resultados de surrogates para análises posteriores.
    """
    output_file = OUTPUT_DIR / f"{SUBJECT_ID}_surrogate_analysis.npz"
    
    # Preparar dados
    save_dict = {
        "subject_id": SUBJECT_ID,
        "n_surrogates": N_SURROGATES,
        "real_sigma_mr": real_profile.get("sigma_mr", np.nan),
        "real_tau": real_profile.get("tau", np.nan),
        "real_alpha": real_profile.get("alpha", np.nan),
    }
    
    # Adicionar resultados de cada tipo de surrogate
    for surr_type, results in surrogate_results.items():
        for metric_key, metric_dict in results.items():
            save_dict[f"{surr_type}_{metric_key}_mean"] = metric_dict["surr_mean"]
            save_dict[f"{surr_type}_{metric_key}_std"] = metric_dict["surr_std"]
            save_dict[f"{surr_type}_{metric_key}_p_value"] = metric_dict["p_value"]
            save_dict[f"{surr_type}_{metric_key}_z_score"] = metric_dict["z_score"]
    
    np.savez(output_file, **save_dict)
    print(f"\n✓ Resultados salvos: {output_file}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Pipeline completo de análise com surrogates."""
    
    print("="*70)
    print("GRAPHAVALANCHE - EXEMPLO 4: TESTES DE SURROGATES")
    print("="*70)
    
    # Carregar dados
    print(f"\nCarregando dados: {SUBJECT_ID}")
    timeseries, sc = load_subject_data(SUBJECT_ID)
    adj = adjacency_from_sc(sc, threshold=0)
    
    # Analisar dados reais
    real_profile = analyze_real_data(timeseries, adj, SUBJECT_ID)
    
    # Tipos de surrogates a testar
    # NOTA: Para análise completa, use todos os 4 tipos
    # Aqui usamos apenas 2 para demonstração (mais rápido)
    surrogate_types = [
        "phase",              # H₀: autocorrelação linear
        "multivariate_phase", # H₀: dinâmica linear multivariada
        # "iaaft",            # H₀: Gaussian + static nonlinearity
        # "circular_shift",   # H₀: no inter-regional sync
    ]
    
    surrogate_results = {}
    
    # Gerar e analisar cada tipo de surrogate
    for surr_type in surrogate_types:
        surrogate_metrics = generate_and_analyze_surrogates(
            timeseries,
            adj,
            surr_type,
            n_surrogates=N_SURROGATES,
            seed=SEED,
        )
        
        # Comparar com dados reais
        comparison = compare_real_vs_surrogates(real_profile, surrogate_metrics, surr_type)
        
        surrogate_results[surr_type] = comparison
    
    # Visualizar
    visualize_surrogate_comparison(real_profile, surrogate_results, surrogate_types)
    
    # Salvar resultados
    save_surrogate_results(real_profile, surrogate_results)
    
    print("\n" + "="*70)
    print("ANÁLISE DE SURROGATES CONCLUÍDA")
    print("="*70)
    print(f"Outputs salvos em: {OUTPUT_DIR}")
    
    # INTERPRETAÇÃO GERAL
    print("\nINTERPRETAÇÃO:")
    print("- Se σ_real >> σ_surrogates (p < 0.01): criticidade genuína")
    print("- Se σ_real ≈ σ_surrogates: pode ser artefato de autocorrelação")
    print("- Phase surrogates são o teste mais conservador")
    print("- IAAFT é o mais stringent (preserva mais propriedades)")
    
    print("\nRECOMENDAÇÕES:")
    print("1. Use ≥ 1,000 surrogates para publicação (aqui usamos apenas 100)")
    print("2. Teste múltiplos tipos de surrogates para diferentes H₀")
    print("3. Combine com análise de threshold sensitivity (exemplo 05)")
    print("4. Documente todos os parâmetros para reprodutibilidade")


if __name__ == "__main__":
    main()
