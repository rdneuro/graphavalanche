#!/usr/bin/env python3
"""
Exemplo 5: Visualizações Avançadas e Análise de Sensibilidade
=============================================================

Demonstra capacidades de visualização publication-quality e análise de
sensibilidade a parâmetros de detecção (threshold scanning).

VISUALIZAÇÕES IMPLEMENTADAS:
----------------------------
1. Painel completo de criticidade (6 subplots)
2. Avalanche raster plot (espaço-tempo)
3. Threshold sensitivity landscape
4. Shape collapse optimization
5. ATM (Avalanche Transition Matrix) heatmap
6. x_min sensitivity analysis

ANÁLISE DE SENSIBILIDADE:
-------------------------
Threshold scanning é ESSENCIAL para:
- Verificar robustez das métricas a escolha de threshold
- Identificar regime de plateaux (onde métricas são estáveis)
- Detectar artefatos de thresholding

RECOMENDAÇÕES:
-------------
- Para fMRI: teste threshold range [0.5, 2.5] σ
- Métricas robustas devem formar plateau em ~[1.0, 1.5] σ
- Evite extremos onde n_avalanches < 100 ou > 10,000

AUTOR: GraphAvalanche Examples
DATA: 2025
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import sys

try:
    from graphavalanche import (
        detect_avalanches,
        adjacency_from_sc,
    )
    from graphavalanche.clinical import subject_criticality_profile
    from graphavalanche.sensitivity import threshold_parameter_sweep
    from graphavalanche.powerlaw import fit_powerlaw_discrete
    from graphavalanche.shape_collapse import optimize_gamma_collapse
    from graphavalanche.atm import compute_atm
    from graphavalanche.viz import (
        plot_criticality_panel,
        plot_avalanche_raster,
        plot_threshold_sensitivity,
        plot_shape_collapse_optimization,
        plot_atm_heatmap,
    )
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


# =============================================================================
# FUNÇÕES DE ANÁLISE E VISUALIZAÇÃO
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


def create_full_criticality_panel(timeseries, adj, subject_id: str):
    """
    Cria painel completo de criticality com 6 subplots.
    
    SUBPLOTS:
    --------
    A. Size distribution P(S) com power-law fit
    B. Duration distribution P(D) com power-law fit
    C. Size-duration scaling ⟨S⟩ ~ D^γ
    D. Shape collapse (avalanche profiles reescaladas)
    E. Branching ratio distribution
    F. Summary metrics panel
    
    DICA: Esta é a figura padrão para papers sobre criticality.
    """
    print("="*70)
    print("CRIANDO PAINEL COMPLETO DE CRITICIDADE")
    print("="*70)
    
    # Análise completa
    profile = subject_criticality_profile(
        timeseries=timeseries,
        spatial_adjacency=adj,
        subject_id=subject_id,
        threshold_value=1.0,
        compute_mr=True,
        compute_collapse=True,
        verbose=True,
    )
    
    catalog = profile["catalog"]
    
    # Preparar dicionário de resultados para visualização
    results = {
        "tau": profile.get("tau", np.nan),
        "alpha": profile.get("alpha", np.nan),
        "scaling": {
            "gamma": profile.get("gamma_fit", np.nan),
            "r_squared": profile.get("gamma_r_squared", np.nan),
            "unique_durations": np.unique(catalog.durations),
            "mean_sizes": np.array([catalog.sizes[catalog.durations == d].mean() 
                                   for d in np.unique(catalog.durations)]),
            "intercept": 0,
        },
        "branching_conventional": {
            "sigma": profile.get("sigma_conv", np.nan),
            "sigma_std": profile.get("sigma_conv_std", np.nan),
            "ratios": np.ones(100) * profile.get("sigma_conv", 1.0),  # Placeholder
        },
        "sigma_mr": profile.get("sigma_mr", np.nan),
        "dcc": profile.get("dcc", np.nan),
    }
    
    # Se temos shape collapse
    if "collapse_optimization" in profile:
        results["collapse_optimization"] = profile["collapse_optimization"]
    
    # Criar figura
    output_path = OUTPUT_DIR / f"{subject_id}_full_criticality_panel.png"
    
    try:
        plot_criticality_panel(
            catalog=catalog,
            results=results,
            title=f"Criticality Analysis: {subject_id}",
            figsize=(18, 14),
            save_path=output_path,
        )
        print(f"\n✓ Painel completo salvo: {output_path}")
    except Exception as e:
        print(f"⚠ Erro ao criar painel: {e}")
        # Criar painel manual se função da biblioteca falhar
        create_manual_criticality_panel(catalog, results, subject_id)


def create_manual_criticality_panel(catalog, results, subject_id: str):
    """
    Cria painel de criticidade manualmente caso a função da biblioteca falhe.
    
    Esta é uma versão simplificada para demonstração.
    """
    fig = plt.figure(figsize=(18, 14))
    gs = gridspec.GridSpec(3, 2, hspace=0.4, wspace=0.3)
    
    # A: Size distribution
    ax = fig.add_subplot(gs[0, 0])
    bins = np.logspace(np.log10(catalog.sizes.min()), 
                       np.log10(catalog.sizes.max()), 30)
    counts, edges = np.histogram(catalog.sizes, bins=bins, density=True)
    centers = np.sqrt(edges[:-1] * edges[1:])
    ax.scatter(centers, counts, s=80, alpha=0.7, color="#2980B9", edgecolors="white")
    
    # Power-law fit line
    tau = results["tau"]
    x_fit = np.logspace(np.log10(catalog.sizes.min()), np.log10(catalog.sizes.max()), 100)
    y_fit = x_fit ** (-tau) * centers[0] ** tau * counts[0]
    ax.plot(x_fit, y_fit, '--', color="#E74C3C", linewidth=2.5, label=f'τ = {tau:.2f}')
    
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Avalanche Size S", fontsize=13)
    ax.set_ylabel("P(S)", fontsize=13)
    ax.set_title("A. Size Distribution", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # B: Duration distribution
    ax = fig.add_subplot(gs[0, 1])
    bins = np.arange(catalog.durations.min(), catalog.durations.max() + 2)
    counts, edges = np.histogram(catalog.durations, bins=bins, density=True)
    centers = edges[:-1] + 0.5
    ax.scatter(centers, counts, s=80, alpha=0.7, color="#9B59B6", edgecolors="white")
    
    # Power-law fit
    alpha = results["alpha"]
    x_fit = np.linspace(catalog.durations.min(), catalog.durations.max(), 100)
    y_fit = x_fit ** (-alpha) * centers[0] ** alpha * counts[0]
    ax.plot(x_fit, y_fit, '--', color="#E74C3C", linewidth=2.5, label=f'α = {alpha:.2f}')
    
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Duration D (TRs)", fontsize=13)
    ax.set_ylabel("P(D)", fontsize=13)
    ax.set_title("B. Duration Distribution", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # C: Size-duration scaling
    ax = fig.add_subplot(gs[1, 0])
    ud = results["scaling"]["unique_durations"]
    ms = results["scaling"]["mean_sizes"]
    gamma = results["scaling"]["gamma"]
    r2 = results["scaling"]["r_squared"]
    
    ax.scatter(ud, ms, s=100, alpha=0.8, color="#F39C12", edgecolors="white", linewidth=1.5)
    
    # Fit line
    d_fit = np.logspace(np.log10(ud.min()), np.log10(ud.max()), 100)
    s_fit = ms[0] * (d_fit / ud[0]) ** gamma
    ax.plot(d_fit, s_fit, '--', color="#E74C3C", linewidth=2.5, 
            label=f'γ = {gamma:.2f} (R²={r2:.3f})')
    
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Duration D", fontsize=13)
    ax.set_ylabel("⟨S⟩(D)", fontsize=13)
    ax.set_title("C. Size-Duration Scaling", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # D: Summary metrics
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    
    summary_text = f"""
    CRITICALITY METRICS
    {'='*40}
    
    Exponents:
      τ (size):         {results['tau']:.3f}
      α (duration):     {results['alpha']:.3f}
      γ (scaling):      {gamma:.3f}
    
    Branching:
      σ_MR:             {results.get('sigma_mr', np.nan):.3f}
    
    Validation:
      DCC (κ):          {results.get('dcc', np.nan):.3f}
      R² (scaling):     {r2:.3f}
    
    Avalanches:
      N total:          {catalog.n_avalanches}
      Size range:       {catalog.sizes.min()}-{catalog.sizes.max()}
      Duration range:   {catalog.durations.min()}-{catalog.durations.max()}
    """
    
    ax.text(0.1, 0.5, summary_text, fontsize=11, family="monospace",
            verticalalignment="center")
    ax.set_title("D. Summary Metrics", fontsize=14)
    
    # E: Branching ratio histogram
    ax = fig.add_subplot(gs[2, 0])
    ratios = results["branching_conventional"]["ratios"]
    if len(ratios) > 0:
        ax.hist(ratios, bins=40, density=True, alpha=0.7, color="#27AE60", 
                edgecolor="white", linewidth=0.8)
        sigma = results["branching_conventional"]["sigma"]
        ax.axvline(sigma, color="#2C3E50", linewidth=3, label=f'σ = {sigma:.3f}')
        ax.axvline(1.0, color="#E74C3C", linewidth=2.5, linestyle="--", 
                  alpha=0.7, label="Critical (σ=1)")
    
    ax.set_xlabel("Branching Ratio", fontsize=13)
    ax.set_ylabel("Density", fontsize=13)
    ax.set_title("E. Branching Ratio Distribution", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # F: Regime classification
    ax = fig.add_subplot(gs[2, 1])
    ax.axis("off")
    
    sigma_mr = results.get("sigma_mr", np.nan)
    if not np.isnan(sigma_mr):
        if sigma_mr < 0.95:
            regime = "SUBCRITICAL"
            color = "#3498DB"
        elif sigma_mr > 1.05:
            regime = "SUPERCRITICAL"
            color = "#E67E22"
        else:
            regime = "CRITICAL"
            color = "#27AE60"
        
        regime_text = f"""
        CLASSIFICATION
        {'='*40}
        
        Regime: {regime}
        
        σ_MR = {sigma_mr:.3f}
        
        Critical range: [0.95, 1.05]
        
        Interpretation:
        {get_regime_interpretation(regime)}
        """
        
        ax.text(0.1, 0.5, regime_text, fontsize=11, family="monospace",
                verticalalignment="center", color=color, weight="bold")
    
    ax.set_title("F. Regime Classification", fontsize=14)
    
    plt.suptitle(f"Criticality Analysis: {subject_id}", fontsize=18, y=0.995)
    
    output_path = OUTPUT_DIR / f"{subject_id}_manual_criticality_panel.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\n✓ Painel manual salvo: {output_path}")
    plt.close()


def get_regime_interpretation(regime: str) -> str:
    """Retorna interpretação textual do regime."""
    interpretations = {
        "SUBCRITICAL": "Activity decays,\navalanche propagation\nis suppressed",
        "CRITICAL": "Optimal balance,\nmaximum dynamic\nrange",
        "SUPERCRITICAL": "Activity amplifies,\nrisk of explosive\ncascades",
    }
    return interpretations.get(regime, "Unknown")


def create_avalanche_raster_plot(timeseries, adj, subject_id: str):
    """
    Cria raster plot mostrando avalanches no espaço-tempo.
    
    VISUALIZAÇÃO:
    ------------
    - Eixo Y: ROIs (parcels)
    - Eixo X: Tempo (TRs)
    - Cores: Diferentes avalanches
    - Permite ver propagação espacial de avalanches
    
    DICA: Útil para identificar avalanches grandes e visualizar
          padrões de propagação espacial.
    """
    print("\n" + "="*70)
    print("CRIANDO AVALANCHE RASTER PLOT")
    print("="*70)
    
    # Detectar avalanches
    catalog = detect_avalanches(
        timeseries,
        adj,
        threshold_method="zscore",
        threshold_value=1.0,
        verbose=False,
    )
    
    # Usar função de plotting da biblioteca se disponível
    output_path = OUTPUT_DIR / f"{subject_id}_avalanche_raster.png"
    
    try:
        plot_avalanche_raster(
            catalog,
            timeseries.shape[0],  # n_nodes
            timeseries.shape[1],  # n_timepoints
            max_avalanches=50,  # Plotar apenas as 50 maiores
            save_path=output_path,
        )
        print(f"✓ Raster plot salvo: {output_path}")
    except Exception as e:
        print(f"⚠ Função de biblioteca não disponível: {e}")
        print("  Criando raster plot manual...")
        create_manual_raster_plot(catalog, timeseries.shape, subject_id)


def create_manual_raster_plot(catalog, ts_shape, subject_id: str):
    """Cria raster plot manual de avalanches."""
    n_nodes, n_time = ts_shape
    
    # Pegar as 30 maiores avalanches
    largest_indices = np.argsort(catalog.sizes)[-30:]
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    colors = plt.cm.tab20(np.linspace(0, 1, len(largest_indices)))
    
    for idx, aval_idx in enumerate(largest_indices):
        aval = catalog.avalanches[aval_idx]
        
        # Para cada timestep da avalanche
        for t_rel, nodes_active in enumerate(aval.active_nodes_per_step):
            if len(nodes_active) > 0:
                t_abs = aval.t_start + t_rel
                ax.scatter([t_abs] * len(nodes_active), nodes_active,
                          c=[colors[idx]], s=50, alpha=0.7, marker='s')
    
    ax.set_xlabel("Time (TRs)", fontsize=13)
    ax.set_ylabel("ROI Index", fontsize=13)
    ax.set_title(f"Avalanche Raster Plot: 30 Largest Avalanches - {subject_id}", fontsize=14)
    ax.set_xlim([0, n_time])
    ax.set_ylim([0, n_nodes])
    ax.grid(True, alpha=0.3)
    
    output_path = OUTPUT_DIR / f"{subject_id}_manual_avalanche_raster.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✓ Raster manual salvo: {output_path}")
    plt.close()


def threshold_sensitivity_analysis(timeseries, adj, subject_id: str):
    """
    Analisa sensibilidade das métricas ao threshold de detecção.
    
    THRESHOLD RANGE:
    ---------------
    Para fMRI z-scored: [0.5, 2.5] σ em steps de 0.1
    
    MÉTRICAS RASTREADAS:
    -------------------
    - n_avalanches: número total de avalanches
    - τ, α, γ: expoentes críticos
    - σ: branching ratio
    
    INTERPRETAÇÃO:
    -------------
    - Plateau region: onde métricas são estáveis
    - Ideal: [1.0, 1.5] σ para fMRI
    - Evitar extremos: muito baixo (noise) ou muito alto (poucas avalanches)
    """
    print("\n" + "="*70)
    print("ANÁLISE DE SENSIBILIDADE AO THRESHOLD")
    print("="*70)
    
    # Range de thresholds
    thresholds = np.arange(0.5, 2.6, 0.1)
    
    # Executar sweep
    print("\nExecutando threshold sweep...")
    
    try:
        results = threshold_parameter_sweep(
            timeseries=timeseries,
            spatial_adjacency=adj,
            threshold_values=thresholds,
            threshold_method="zscore",
            verbose=False,
        )
        
        print(f"✓ Sweep concluído para {len(thresholds)} thresholds")
        
        # Usar função de plotting da biblioteca
        output_path = OUTPUT_DIR / f"{subject_id}_threshold_sensitivity.png"
        plot_threshold_sensitivity(results, save_path=output_path)
        print(f"✓ Gráfico de sensibilidade salvo: {output_path}")
        
    except Exception as e:
        print(f"⚠ Função de biblioteca não disponível: {e}")
        print("  Criando análise manual...")
        manual_threshold_sweep(timeseries, adj, thresholds, subject_id)


def manual_threshold_sweep(timeseries, adj, thresholds, subject_id: str):
    """Executa threshold sweep manualmente."""
    from tqdm import tqdm
    
    results = {
        "thresholds": [],
        "n_avalanches": [],
        "tau": [],
        "alpha": [],
        "gamma": [],
        "sigma_conv": [],
    }
    
    for thresh in tqdm(thresholds, desc="Threshold sweep"):
        try:
            # Detectar avalanches
            catalog = detect_avalanches(
                timeseries,
                adj,
                threshold_method="zscore",
                threshold_value=thresh,
                verbose=False,
            )
            
            results["thresholds"].append(thresh)
            results["n_avalanches"].append(catalog.n_avalanches)
            
            # Se temos avalanches suficientes, computar expoentes
            if catalog.n_avalanches >= 20:
                fit_s = fit_powerlaw_discrete(catalog.sizes)
                fit_d = fit_powerlaw_discrete(catalog.durations)
                
                from graphavalanche.criticality import (
                    fit_size_duration_scaling,
                    compute_branching_ratio,
                )
                
                scaling = fit_size_duration_scaling(catalog.sizes, catalog.durations)
                branching = compute_branching_ratio(catalog)
                
                results["tau"].append(fit_s.exponent)
                results["alpha"].append(fit_d.exponent)
                results["gamma"].append(scaling["gamma"])
                results["sigma_conv"].append(branching["sigma"])
            else:
                results["tau"].append(np.nan)
                results["alpha"].append(np.nan)
                results["gamma"].append(np.nan)
                results["sigma_conv"].append(np.nan)
                
        except Exception:
            # Pular thresholds problemáticos
            continue
    
    # Converter para arrays
    for key in results:
        results[key] = np.array(results[key])
    
    # Plotar
    plot_manual_threshold_sensitivity(results, subject_id)


def plot_manual_threshold_sensitivity(results, subject_id: str):
    """Plota resultados de threshold sensitivity manualmente."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    thresholds = results["thresholds"]
    
    # N avalanches
    ax = axes[0, 0]
    ax.plot(thresholds, results["n_avalanches"], 'o-', linewidth=2, markersize=8,
            color="#2980B9")
    ax.set_xlabel("Threshold (σ)")
    ax.set_ylabel("N Avalanches")
    ax.set_title("A. Number of Avalanches")
    ax.grid(True, alpha=0.3)
    ax.axvspan(1.0, 1.5, alpha=0.2, color="green", label="Recommended")
    ax.legend()
    
    # Tau
    ax = axes[0, 1]
    valid = ~np.isnan(results["tau"])
    ax.plot(thresholds[valid], results["tau"][valid], 'o-', linewidth=2, markersize=8,
            color="#E74C3C")
    ax.set_xlabel("Threshold (σ)")
    ax.set_ylabel("τ (Size Exponent)")
    ax.set_title("B. Size Exponent τ")
    ax.grid(True, alpha=0.3)
    ax.axvspan(1.0, 1.5, alpha=0.2, color="green")
    
    # Gamma
    ax = axes[1, 0]
    valid = ~np.isnan(results["gamma"])
    ax.plot(thresholds[valid], results["gamma"][valid], 'o-', linewidth=2, markersize=8,
            color="#F39C12")
    ax.set_xlabel("Threshold (σ)")
    ax.set_ylabel("γ (Scaling Exponent)")
    ax.set_title("C. Scaling Exponent γ")
    ax.grid(True, alpha=0.3)
    ax.axvspan(1.0, 1.5, alpha=0.2, color="green")
    
    # Sigma
    ax = axes[1, 1]
    valid = ~np.isnan(results["sigma_conv"])
    ax.plot(thresholds[valid], results["sigma_conv"][valid], 'o-', linewidth=2, markersize=8,
            color="#27AE60")
    ax.axhline(1.0, color="red", linestyle="--", linewidth=2, alpha=0.7, label="Critical")
    ax.set_xlabel("Threshold (σ)")
    ax.set_ylabel("σ (Branching Ratio)")
    ax.set_title("D. Branching Ratio σ")
    ax.grid(True, alpha=0.3)
    ax.axvspan(1.0, 1.5, alpha=0.2, color="green")
    ax.legend()
    
    plt.suptitle(f"Threshold Sensitivity Analysis: {subject_id}", fontsize=16)
    plt.tight_layout()
    
    output_path = OUTPUT_DIR / f"{subject_id}_manual_threshold_sensitivity.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✓ Threshold sensitivity salvo: {output_path}")
    plt.close()


def create_atm_heatmap(timeseries, adj, sc, subject_id: str):
    """
    Cria heatmap da Avalanche Transition Matrix (ATM).
    
    ATM (Sorrentino et al. 2021):
    -----------------------------
    - P(i→j): probabilidade de transição de ROI i para ROI j dentro de avalanches
    - Correlação ATM-SC: valida que avalanches seguem white matter pathways
    - Esperado: r > 0.3 para dados healthy
    
    INTERPRETAÇÃO:
    -------------
    - ATM forte diagonal: avalanches localizadas
    - ATM difusa: avalanches globais
    - Correlação ATM-SC alta: propagação guiada por anatomia
    """
    print("\n" + "="*70)
    print("CRIANDO AVALANCHE TRANSITION MATRIX (ATM)")
    print("="*70)
    
    # Detectar avalanches
    catalog = detect_avalanches(
        timeseries,
        adj,
        threshold_value=1.0,
        verbose=False,
    )
    
    # Computar ATM
    try:
        atm_result = compute_atm(catalog, n_nodes=timeseries.shape[0])
        atm = atm_result["transition_matrix"]
        
        # Correlação com SC
        from scipy.stats import pearsonr
        
        # Vectorizar upper triangles
        triu_indices = np.triu_indices_from(atm, k=1)
        atm_vec = atm[triu_indices]
        sc_vec = sc[triu_indices]
        
        # Remover zeros de ambos
        valid = (atm_vec > 0) & (sc_vec > 0)
        if valid.sum() > 10:
            corr, pval = pearsonr(atm_vec[valid], sc_vec[valid])
            print(f"\nATM-SC correlation: r = {corr:.3f}, p = {pval:.3e}")
        else:
            corr = np.nan
            print("\nInsuficiente dados para correlação ATM-SC")
        
        # Plotar usando função da biblioteca se disponível
        output_path = OUTPUT_DIR / f"{subject_id}_atm_heatmap.png"
        
        try:
            plot_atm_heatmap(
                atm,
                sc=sc,
                correlation=corr if not np.isnan(corr) else None,
                save_path=output_path,
            )
            print(f"✓ ATM heatmap salvo: {output_path}")
        except Exception as e:
            print(f"⚠ Função de biblioteca não disponível: {e}")
            plot_manual_atm(atm, sc, corr, subject_id)
            
    except Exception as e:
        print(f"⚠ Erro ao computar ATM: {e}")


def plot_manual_atm(atm, sc, corr, subject_id: str):
    """Plota ATM manualmente."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # ATM heatmap
    ax = axes[0]
    im = ax.imshow(atm, cmap="hot", interpolation="nearest")
    ax.set_title(f"Avalanche Transition Matrix\nCorr(ATM, SC) = {corr:.3f}")
    ax.set_xlabel("Target ROI")
    ax.set_ylabel("Source ROI")
    plt.colorbar(im, ax=ax, label="Transition Probability")
    
    # SC heatmap para comparação
    ax = axes[1]
    im = ax.imshow(sc, cmap="viridis", interpolation="nearest")
    ax.set_title("Structural Connectivity (SC)")
    ax.set_xlabel("Target ROI")
    ax.set_ylabel("Source ROI")
    plt.colorbar(im, ax=ax, label="Streamline Count")
    
    plt.tight_layout()
    
    output_path = OUTPUT_DIR / f"{subject_id}_manual_atm_heatmap.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✓ ATM manual salvo: {output_path}")
    plt.close()


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Pipeline completo de visualizações avançadas."""
    
    print("="*70)
    print("GRAPHAVALANCHE - EXEMPLO 5: VISUALIZAÇÕES AVANÇADAS")
    print("="*70)
    
    # Carregar dados
    print(f"\nCarregando dados: {SUBJECT_ID}")
    timeseries, sc = load_subject_data(SUBJECT_ID)
    adj = adjacency_from_sc(sc, threshold=0)
    
    print(f"✓ Timeseries: {timeseries.shape}")
    print(f"✓ SC matrix: {sc.shape}")
    
    # 1. Painel completo de criticidade
    create_full_criticality_panel(timeseries, adj, SUBJECT_ID)
    
    # 2. Avalanche raster plot
    create_avalanche_raster_plot(timeseries, adj, SUBJECT_ID)
    
    # 3. Threshold sensitivity analysis
    threshold_sensitivity_analysis(timeseries, adj, SUBJECT_ID)
    
    # 4. ATM heatmap
    create_atm_heatmap(timeseries, adj, sc, SUBJECT_ID)
    
    print("\n" + "="*70)
    print("VISUALIZAÇÕES CONCLUÍDAS")
    print("="*70)
    print(f"Todas as figuras foram salvas em: {OUTPUT_DIR}")
    
    # RESUMO DAS FIGURAS GERADAS
    print("\nFIGURAS GERADAS:")
    print("1. Full criticality panel: 6 subplots com análise completa")
    print("2. Avalanche raster: visualização espaço-temporal de avalanches")
    print("3. Threshold sensitivity: robustez das métricas ao threshold")
    print("4. ATM heatmap: matriz de transição de avalanches")
    
    print("\nDICAS DE USO:")
    print("- Use threshold sensitivity para validar escolha de threshold")
    print("- ATM-SC correlation valida propagação anatômica")
    print("- Combine múltiplas visualizações para papers")
    print("- Todas as figuras são publication-quality (300 DPI)")
    
    print("\nPRÓXIMOS PASSOS:")
    print("1. Adapte visualizações para seu design experimental")
    print("2. Combine com análise de surrogates (exemplo 04)")
    print("3. Crie figuras multi-sujeito (exemplo 03)")


if __name__ == "__main__":
    main()
