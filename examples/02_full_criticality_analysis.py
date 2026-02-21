#!/usr/bin/env python3
"""
Exemplo 2: Análise Completa de Criticidade
==========================================

Pipeline completo para mapear um sujeito individual no espectro
subcrítico-crítico-supercrítico usando todos os expoentes críticos
e branching ratio.

FRAMEWORK TEÓRICO:
-----------------
Sistemas críticos exibem:
1. Power-law distributions: P(S) ~ S^(-τ), P(D) ~ D^(-α)
2. Size-duration scaling: ⟨S⟩ ~ D^γ
3. Exponent relation (crackling noise): γ = (α-1)/(τ-1)
4. Branching ratio: σ ≈ 1
5. Shape collapse: avalanches com diferentes durações colapsam quando
   reescaladas por S/D^γ vs t/D

MÉTRICAS CLÍNICAS:
-----------------
- σ < 1: subcritical (epilepsy baseline, DOC)
- σ ≈ 1: critical (healthy resting state)
- σ > 1: supercritical (epilepsy ictal, seizures)

Ver: Wilting & Priesemann (2018), Tagliazucchi et al. (2016)

AUTOR: GraphAvalanche Examples
DATA: 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

try:
    from graphavalanche import (
        adjacency_from_sc,
    )
    from graphavalanche.clinical import subject_criticality_profile
    from graphavalanche.viz import (
        plot_criticality_panel,
        plot_subject_criticality_spectrum,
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
# ANÁLISE DE CRITICIDADE
# =============================================================================

def load_subject_data(subject_id: str):
    """Carrega dados de um sujeito."""
    sub_dir = SUBJECTS_DIR / subject_id
    
    ts_file = sub_dir / "fmri" / "timeseries_schaefer100.npy"
    sc_file = sub_dir / "dmri" / "sc_schaefer100_sift2.npy"
    
    if not ts_file.exists() or not sc_file.exists():
        raise FileNotFoundError(
            f"Dados não encontrados para {subject_id}. "
            f"Certifique-se de que existem:\n  {ts_file}\n  {sc_file}"
        )
    
    timeseries = np.load(ts_file)
    sc = np.load(sc_file)
    
    return timeseries, sc


def run_full_criticality_analysis(subject_id: str, threshold: float = 1.0):
    """
    Executa análise completa de criticidade para um sujeito.
    
    PARÂMETROS DE DETECÇÃO:
    ----------------------
    - threshold_method: "zscore" (padrão) ou "absolute"
    - threshold_value: 1.0 σ (padrão) - valores típicos: 0.5-2.0 σ
    - event_type: "above_threshold" (padrão), "threshold_crossing", "local_peak"
    
    OPÇÕES DE ANÁLISE:
    -----------------
    - compute_mr: True (recomendado) - MR branching estimator (Wilting 2018)
      mais robusto para subsampling do que o estimador convencional
    - compute_collapse: True - otimiza γ para shape collapse
    - compute_doubly_truncated: True - fit doubly-truncated power-law
      (Deluca & Corral 2013) - recomendado para fMRI parcellated
    
    Returns:
    --------
    profile : dict com todas as métricas de criticidade
    """
    print("="*70)
    print(f"ANÁLISE DE CRITICIDADE: {subject_id}")
    print("="*70)
    
    # Carregar dados
    print(f"\nCarregando dados...")
    timeseries, sc = load_subject_data(subject_id)
    
    # Criar adjacência
    adj = adjacency_from_sc(sc, threshold=0)
    
    # Pipeline completo - função de conveniência que executa tudo
    profile = subject_criticality_profile(
        timeseries=timeseries,
        spatial_adjacency=adj,
        subject_id=subject_id,
        threshold_method="zscore",
        threshold_value=threshold,
        event_type="above_threshold",
        temporal_radius=1,
        compute_mr=True,           # MR branching estimator
        compute_collapse=True,      # Shape collapse optimization
        compute_doubly_truncated=True,  # Doubly-truncated fits
        verbose=True,
    )
    
    return profile


def interpret_criticality_profile(profile):
    """
    Interpreta o perfil de criticidade e classifica o regime.
    
    CLASSIFICAÇÃO:
    -------------
    Baseada primariamente em σ_MR (branching ratio MR estimator):
    - σ < 0.95: SUBCRITICAL
    - 0.95 ≤ σ ≤ 1.05: CRITICAL (±5% tolerance)
    - σ > 1.05: SUPERCRITICAL
    
    VALIDAÇÃO:
    ---------
    Verifica consistência com outros indicadores:
    - Exponent relation: |γ_pred - γ_fit| < 0.2
    - DCC (deviation from crackling): κ < 0.1 indica criticidade
    - Shape collapse quality: R² > 0.9 para colapso bem-sucedido
    """
    print("\n" + "="*70)
    print("INTERPRETAÇÃO DO PERFIL DE CRITICIDADE")
    print("="*70)
    
    # Expoentes críticos
    print("\n1. EXPOENTES CRÍTICOS:")
    print(f"   τ (size):     {profile.get('tau', np.nan):.3f}")
    print(f"   α (duration): {profile.get('alpha', np.nan):.3f}")
    print(f"   γ_fit:        {profile.get('gamma_fit', np.nan):.3f} (R²={profile.get('gamma_r_squared', np.nan):.3f})")
    print(f"   γ_pred:       {profile.get('gamma_pred', np.nan):.3f} (crackling noise relation)")
    
    # Doubly-truncated (se disponível)
    if "tau_doubly_truncated" in profile:
        print(f"\n   Doubly-truncated fits:")
        print(f"   τ_DT:         {profile['tau_doubly_truncated']:.3f}")
        print(f"   α_DT:         {profile['alpha_doubly_truncated']:.3f}")
    
    # Branching ratio
    print("\n2. BRANCHING RATIO:")
    print(f"   σ_conv:       {profile.get('sigma_conv', np.nan):.3f} ± {profile.get('sigma_conv_std', np.nan):.3f}")
    if "sigma_mr" in profile:
        print(f"   σ_MR:         {profile['sigma_mr']:.3f}")
        if "m_ci" in profile:
            ci = profile["m_ci"]
            print(f"   95% CI:       [{ci[0]:.3f}, {ci[1]:.3f}]")
    
    # Classificação
    sigma = profile.get("sigma_mr", profile.get("sigma_conv", np.nan))
    print("\n3. CLASSIFICAÇÃO:")
    
    if np.isnan(sigma):
        regime = "INDETERMINADO"
        print(f"   Regime: {regime} (σ não disponível)")
    elif sigma < 0.95:
        regime = "SUBCRÍTICO"
        print(f"   Regime: {regime}")
        print(f"   Interpretação: Atividade decai, avalanches não se propagam")
        print(f"   Contexto clínico: DOC, alguns estados patológicos")
    elif sigma > 1.05:
        regime = "SUPERCRÍTICO"
        print(f"   Regime: {regime}")
        print(f"   Interpretação: Atividade amplifica, risco de cascatas explosivas")
        print(f"   Contexto clínico: Epilepsy ictal, alguns estados psiquiátricos")
    else:
        regime = "CRÍTICO"
        print(f"   Regime: {regime}")
        print(f"   Interpretação: Ponto de transição, máxima range dinâmica")
        print(f"   Contexto clínico: Healthy resting state (típico)")
    
    # Validação de consistência
    print("\n4. VALIDAÇÃO:")
    
    # Exponent relation
    if "exponent_relation_consistent" in profile:
        consistent = profile["exponent_relation_consistent"]
        dcc = profile.get("dcc", np.nan)
        print(f"   Exponent relation: {'CONSISTENTE' if consistent else 'INCONSISTENTE'}")
        print(f"   DCC (κ):          {dcc:.3f} {'✓' if abs(dcc) < 0.1 else '✗'}")
    
    # Shape collapse
    if "collapse_quality" in profile:
        quality = profile["collapse_quality"]
        print(f"   Collapse quality: {quality:.3f} {'✓' if quality > 0.9 else '✗'}")
    
    # ATM correlation (se disponível)
    if "atm_sc_correlation" in profile:
        corr = profile["atm_sc_correlation"]
        print(f"   ATM-SC corr:      {corr:.3f} {'✓' if corr > 0.3 else '✗'}")
    
    return regime


def visualize_criticality_results(profile, subject_id: str):
    """
    Cria visualizações do perfil de criticidade.
    
    FIGURAS GERADAS:
    ---------------
    1. Painel de criticidade (6 subplots):
       A. Distribuição de tamanhos com fit power-law
       B. Distribuição de durações com fit power-law
       C. Size-duration scaling
       D. Shape collapse
       E. Branching ratio distribution
       F. Summary metrics
    
    2. Espectro de criticidade (posição no continuum subcrítico-supercrítico)
    """
    print("\n" + "="*70)
    print("GERANDO VISUALIZAÇÕES")
    print("="*70)
    
    catalog = profile["catalog"]
    
    # Preparar dicionário de resultados para plot_criticality_panel
    results = {
        "tau": profile.get("tau", np.nan),
        "alpha": profile.get("alpha", np.nan),
        "scaling": {
            "gamma": profile.get("gamma_fit", np.nan),
            "r_squared": profile.get("gamma_r_squared", np.nan),
            "unique_durations": np.unique(catalog.durations),
            "mean_sizes": [catalog.sizes[catalog.durations == d].mean() 
                          for d in np.unique(catalog.durations)],
            "intercept": 0,  # Será recalculado no plot
        },
        "branching_conventional": {
            "sigma": profile.get("sigma_conv", np.nan),
            "ratios": profile.get("catalog").avalanches[0].active_nodes_per_step 
                     if hasattr(profile.get("catalog").avalanches[0], "active_nodes_per_step")
                     else np.array([]),
        }
    }
    
    # Se temos shape collapse
    if "collapse_optimization" in profile or "shape_collapse" in profile:
        results["shape_collapse"] = profile.get("collapse_optimization", 
                                                profile.get("shape_collapse", {}))
    
    # Painel principal
    panel_path = OUTPUT_DIR / f"{subject_id}_criticality_panel.png"
    try:
        plot_criticality_panel(
            catalog=catalog,
            results=results,
            title=f"Criticality Analysis: {subject_id}",
            save_path=panel_path,
        )
        print(f"✓ Painel salvo: {panel_path}")
    except Exception as e:
        print(f"⚠ Erro ao criar painel: {e}")
    
    # Espectro de criticidade
    spectrum_path = OUTPUT_DIR / f"{subject_id}_criticality_spectrum.png"
    try:
        plot_subject_criticality_spectrum(
            [profile],  # Lista com um único perfil
            save_path=spectrum_path,
        )
        print(f"✓ Espectro salvo: {spectrum_path}")
    except Exception as e:
        print(f"⚠ Erro ao criar espectro: {e}")


def export_profile(profile, subject_id: str):
    """
    Exporta perfil de criticidade para arquivo .npz.
    
    CONTEÚDO:
    --------
    - Todos os expoentes críticos
    - Branching ratios
    - Catalog de avalanches (sizes, durations, etc)
    - Metadata
    
    DICA: Use para análises posteriores e comparações de grupo.
    """
    output_file = OUTPUT_DIR / f"{subject_id}_criticality_profile.npz"
    
    # Preparar dados para exportação
    export_data = {
        "subject_id": subject_id,
        "n_avalanches": profile["n_avalanches"],
        "tau": profile.get("tau", np.nan),
        "alpha": profile.get("alpha", np.nan),
        "gamma_fit": profile.get("gamma_fit", np.nan),
        "gamma_pred": profile.get("gamma_pred", np.nan),
        "sigma_conv": profile.get("sigma_conv", np.nan),
        "sigma_mr": profile.get("sigma_mr", np.nan),
        "dcc": profile.get("dcc", np.nan),
        "regime": profile.get("regime", "unknown"),
        # Catalog
        "avalanche_sizes": profile["catalog"].sizes,
        "avalanche_durations": profile["catalog"].durations,
        "avalanche_spatial_extents": profile["catalog"].spatial_extents,
    }
    
    np.savez(output_file, **export_data)
    print(f"\n✓ Perfil exportado: {output_file}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Pipeline completo de análise de criticidade."""
    
    print("="*70)
    print("GRAPHAVALANCHE - EXEMPLO 2: ANÁLISE COMPLETA DE CRITICIDADE")
    print("="*70)
    
    # Executar análise
    profile = run_full_criticality_analysis(SUBJECT_ID, threshold=1.0)
    
    # Interpretar resultados
    regime = interpret_criticality_profile(profile)
    
    # Visualizar
    visualize_criticality_results(profile, SUBJECT_ID)
    
    # Exportar
    export_profile(profile, SUBJECT_ID)
    
    print("\n" + "="*70)
    print("ANÁLISE CONCLUÍDA")
    print("="*70)
    print(f"Regime identificado: {regime}")
    print(f"Outputs salvos em: {OUTPUT_DIR}")
    
    # DICAS PARA ANÁLISE:
    print("\nDICAS DE INTERPRETAÇÃO:")
    print("1. σ_MR é mais robusto que σ_conv para dados fMRI (subsampled)")
    print("2. DCC (κ) < 0.1 indica aderência à relação de crackling noise")
    print("3. Shape collapse com R² > 0.9 valida o scaling power-law")
    print("4. Compare com surrogates (exemplo 04) para validar criticidade")
    
    print("\nPRÓXIMOS PASSOS:")
    print("1. Rode para múltiplos sujeitos e compare (exemplo 03)")
    print("2. Teste sensitivity a threshold: 0.5, 1.0, 1.5, 2.0 σ")
    print("3. Valide com surrogates (exemplo 04)")


if __name__ == "__main__":
    main()
