#!/usr/bin/env python3
"""
Exemplo 3: Comparação de Grupos Clínicos
========================================

Demonstra pipeline para comparação estatística entre grupos (ex: controles vs
pacientes) usando perfis de criticidade individuais.

FRAMEWORK ESTATÍSTICO:
---------------------
- Análise per-subject (Xu et al. 2022): superior a pooling de grupo
- Testes não-paramétricos: Mann-Whitney U (robust para n pequenos)
- Effect sizes: Cohen's d, rank-biserial correlation
- Correção para múltiplas comparações: Bonferroni

APLICAÇÕES CLÍNICAS:
-------------------
- Epilepsy: σ aumentado durante IEA (Arviv et al. 2016)
- DOC: desvio de criticidade (Tagliazucchi et al. 2016)
- Alzheimer: shift supercrítico progressivo (Javed et al. 2025)
- COVID-19 ICU: RESEARCH GAP - neuroinflammation effects unknown

ESTRUTURA DE DADOS:
------------------
examples/subjects/
├── sub-001/  # Grupo 1 (ex: controles)
├── sub-002/
├── sub-003/
├── sub-004/  # Grupo 2 (ex: pacientes)
└── sub-005/

AUTOR: GraphAvalanche Examples
DATA: 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from scipy import stats

try:
    from graphavalanche import adjacency_from_sc
    from graphavalanche.clinical import (
        subject_criticality_profile,
        group_comparison,
    )
    from graphavalanche.viz import plot_group_comparison
except ImportError:
    print("ERRO: graphavalanche não encontrado. Instale com:")
    print("  pip install graphavalanche")
    sys.exit(1)


# =============================================================================
# CONFIGURAÇÕES
# =============================================================================

SUBJECTS_DIR = Path(__file__).parent / "subjects"
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Definir grupos (modifique conforme seu design experimental)
GROUPS = {
    "Controls": ["sub-001", "sub-002"],    # Grupo 1
    "Patients": ["sub-003", "sub-004", "sub-005"],  # Grupo 2
}

# Parâmetros de análise
THRESHOLD = 1.0  # z-score threshold
EVENT_TYPE = "above_threshold"


# =============================================================================
# ANÁLISE DE GRUPO
# =============================================================================

def process_subject(subject_id: str, threshold: float = 1.0, verbose: bool = False):
    """
    Processa um único sujeito e retorna perfil de criticidade.
    
    RECOMENDAÇÕES:
    -------------
    - Use os mesmos parâmetros (threshold, event_type) para todos os sujeitos
    - Salve perfis individuais para posterior análise exploratória
    - Verifique n_avalanches >= 100 para análise confiável
    """
    sub_dir = SUBJECTS_DIR / subject_id
    
    # Carregar dados
    ts_file = sub_dir / "fmri" / "timeseries_schaefer100.npy"
    sc_file = sub_dir / "dmri" / "sc_schaefer100_sift2.npy"
    
    if not ts_file.exists() or not sc_file.exists():
        raise FileNotFoundError(f"Dados não encontrados para {subject_id}")
    
    timeseries = np.load(ts_file)
    sc = np.load(sc_file)
    
    # Criar adjacência
    adj = adjacency_from_sc(sc, threshold=0)
    
    # Análise de criticidade
    profile = subject_criticality_profile(
        timeseries=timeseries,
        spatial_adjacency=adj,
        subject_id=subject_id,
        threshold_method="zscore",
        threshold_value=threshold,
        event_type=EVENT_TYPE,
        compute_mr=True,
        compute_collapse=True,
        compute_doubly_truncated=True,
        verbose=verbose,
    )
    
    return profile


def process_all_subjects(groups: dict, threshold: float = 1.0):
    """
    Processa todos os sujeitos de todos os grupos.
    
    Returns:
    --------
    group_profiles : dict
        {group_name: [profile1, profile2, ...]}
    """
    print("="*70)
    print("PROCESSANDO TODOS OS SUJEITOS")
    print("="*70)
    
    group_profiles = {}
    
    for group_name, subject_ids in groups.items():
        print(f"\n{group_name.upper()}")
        print("-" * 70)
        
        profiles = []
        for subject_id in subject_ids:
            print(f"\nProcessando {subject_id}...")
            try:
                profile = process_subject(subject_id, threshold=threshold, verbose=False)
                profiles.append(profile)
                
                # Quick summary
                n_aval = profile["n_avalanches"]
                sigma_mr = profile.get("sigma_mr", np.nan)
                regime = profile.get("regime", "unknown")
                print(f"  ✓ {n_aval} avalanches, σ_MR={sigma_mr:.3f}, regime={regime}")
                
            except Exception as e:
                print(f"  ✗ ERRO: {e}")
                continue
        
        group_profiles[group_name] = profiles
        print(f"\n{group_name}: {len(profiles)}/{len(subject_ids)} sujeitos processados")
    
    return group_profiles


def compare_groups(group_profiles: dict, group_names: tuple = ("Controls", "Patients")):
    """
    Compara estatisticamente dois grupos.
    
    TESTES REALIZADOS:
    -----------------
    1. Mann-Whitney U test: não-paramétrico, robusto para n pequenos
    2. Welch's t-test: permite variâncias diferentes entre grupos
    3. Effect sizes:
       - Cohen's d: standardized mean difference
       - Rank-biserial: effect size para Mann-Whitney
    
    MÉTRICAS COMPARADAS:
    -------------------
    - τ, α: expoentes críticos de distribuições
    - γ: expoente de size-duration scaling
    - σ_MR: branching ratio (MÉTRICA PRINCIPAL para discriminação clínica)
    - DCC (κ): deviation from crackling relation
    
    INTERPRETAÇÃO:
    -------------
    - |d| < 0.2: small effect
    - |d| 0.2-0.5: medium effect
    - |d| > 0.8: large effect
    - p < 0.05: statistically significant (após Bonferroni)
    """
    print("\n" + "="*70)
    print(f"COMPARAÇÃO ESTATÍSTICA: {group_names[0]} vs {group_names[1]}")
    print("="*70)
    
    # Extrair perfis dos dois grupos
    group1_profiles = group_profiles[group_names[0]]
    group2_profiles = group_profiles[group_names[1]]
    
    if len(group1_profiles) == 0 or len(group2_profiles) == 0:
        print("ERRO: Um dos grupos está vazio")
        return None
    
    # Usar função de comparação da biblioteca
    results = group_comparison(
        group1_profiles,
        group2_profiles,
        group_names=group_names,
    )
    
    # Imprimir resultados formatados
    print_comparison_results(results, group_names)
    
    return results


def print_comparison_results(results: dict, group_names: tuple):
    """
    Formata e imprime resultados da comparação.
    
    OUTPUT:
    ------
    Tabela com médias ± SD, p-values, effect sizes para cada métrica.
    """
    metrics = [
        ("tau", "τ (size exponent)"),
        ("alpha", "α (duration exponent)"),
        ("gamma_fit", "γ (scaling exponent)"),
        ("sigma_mr", "σ_MR (branching ratio)"),
        ("dcc", "DCC (κ)"),
    ]
    
    print(f"\n{'Metric':<25} {group_names[0]:<20} {group_names[1]:<20} {'p-value':<12} {'Cohen d':<10}")
    print("-" * 95)
    
    for metric_key, metric_name in metrics:
        if metric_key not in results:
            continue
        
        stats_dict = results[metric_key]
        
        # Médias e SDs
        mean1 = stats_dict["group1_mean"]
        sd1 = stats_dict["group1_std"]
        mean2 = stats_dict["group2_mean"]
        sd2 = stats_dict["group2_std"]
        
        # Estatísticas
        p_mw = stats_dict.get("mannwhitney_p", np.nan)
        cohens_d = stats_dict.get("cohens_d", np.nan)
        
        # Formatação
        g1_str = f"{mean1:.3f} ± {sd1:.3f}"
        g2_str = f"{mean2:.3f} ± {sd2:.3f}"
        p_str = f"{p_mw:.4f}" if not np.isnan(p_mw) else "N/A"
        d_str = f"{cohens_d:.3f}" if not np.isnan(cohens_d) else "N/A"
        
        # Significância
        sig = ""
        if not np.isnan(p_mw):
            if p_mw < 0.001:
                sig = "***"
            elif p_mw < 0.01:
                sig = "**"
            elif p_mw < 0.05:
                sig = "*"
        
        print(f"{metric_name:<25} {g1_str:<20} {g2_str:<20} {p_str:<12} {d_str:<10} {sig}")
    
    # Notas
    print("\n* p < 0.05, ** p < 0.01, *** p < 0.001")
    print("Cohen's d: |d| < 0.2 (small), 0.2-0.5 (medium), 0.5-0.8 (large), > 0.8 (very large)")
    
    # Bonferroni correction
    n_tests = len([m for m in metrics if m[0] in results])
    alpha_bonf = 0.05 / n_tests
    print(f"\nBonferroni-corrected α: {alpha_bonf:.4f} (for {n_tests} tests)")


def visualize_group_differences(group_profiles: dict, group_names: tuple):
    """
    Cria visualizações das diferenças entre grupos.
    
    FIGURAS:
    -------
    1. Violin plots para cada métrica de criticidade
    2. Scatter plot: σ_MR vs τ (posição no espaço de parâmetros)
    3. Histogramas de distribuições de avalanches sobrepostas
    """
    group1_profiles = group_profiles[group_names[0]]
    group2_profiles = group_profiles[group_names[1]]
    
    # 1. Violin plots das métricas principais
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics = [
        ("tau", "τ (Size Exponent)"),
        ("alpha", "α (Duration Exponent)"),
        ("gamma_fit", "γ (Scaling Exponent)"),
        ("sigma_mr", "σ_MR (Branching Ratio)"),
    ]
    
    for idx, (metric_key, metric_label) in enumerate(metrics):
        ax = axes.flatten()[idx]
        
        # Extrair valores
        vals1 = [p[metric_key] for p in group1_profiles if metric_key in p and not np.isnan(p[metric_key])]
        vals2 = [p[metric_key] for p in group2_profiles if metric_key in p and not np.isnan(p[metric_key])]
        
        # Violin plot
        parts = ax.violinplot([vals1, vals2], positions=[1, 2], showmeans=True,
                              showmedians=True, widths=0.7)
        
        # Colorir
        colors = ["#2980B9", "#E74C3C"]
        for pc, color in zip(parts['bodies'], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        
        # Scatter individual points
        for i, vals in enumerate([vals1, vals2], start=1):
            x = np.random.normal(i, 0.04, size=len(vals))
            ax.scatter(x, vals, alpha=0.6, s=50, color=colors[i-1], edgecolors='white', linewidth=1)
        
        ax.set_xticks([1, 2])
        ax.set_xticklabels(group_names)
        ax.set_ylabel(metric_label)
        ax.grid(True, alpha=0.3)
        
        # Adicionar linha crítica para σ_MR
        if metric_key == "sigma_mr":
            ax.axhline(1.0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Critical')
            ax.legend()
    
    plt.tight_layout()
    
    output_path = OUTPUT_DIR / "group_comparison_violins.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\n✓ Violin plots salvos: {output_path}")
    plt.close()
    
    # 2. Parameter space plot (σ_MR vs τ)
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for group_name, color, marker in zip(group_names, ["#2980B9", "#E74C3C"], ['o', 's']):
        profiles = group_profiles[group_name]
        
        sigmas = [p.get("sigma_mr", np.nan) for p in profiles]
        taus = [p.get("tau", np.nan) for p in profiles]
        
        # Remover NaNs
        valid = ~np.isnan(sigmas) & ~np.isnan(taus)
        sigmas = np.array(sigmas)[valid]
        taus = np.array(taus)[valid]
        
        ax.scatter(taus, sigmas, s=150, alpha=0.7, color=color, 
                  edgecolors='white', linewidth=2, marker=marker, label=group_name)
    
    # Critical line
    ax.axhline(1.0, color='red', linestyle='--', linewidth=2, alpha=0.5, label='Critical σ=1')
    
    ax.set_xlabel("τ (Size Exponent)", fontsize=14)
    ax.set_ylabel("σ_MR (Branching Ratio)", fontsize=14)
    ax.set_title("Parameter Space: Criticality Landscape", fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    output_path = OUTPUT_DIR / "group_comparison_parameter_space.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✓ Parameter space plot salvo: {output_path}")
    plt.close()
    
    # 3. Usar plot_group_comparison da biblioteca (se disponível)
    try:
        output_path = OUTPUT_DIR / "group_comparison_official.png"
        plot_group_comparison(
            group1_profiles,
            group2_profiles,
            group_names=group_names,
            save_path=output_path,
        )
        print(f"✓ Comparação oficial salva: {output_path}")
    except Exception as e:
        print(f"⚠ Plot oficial não disponível: {e}")


def save_group_results(group_profiles: dict, comparison_results: dict):
    """
    Salva resultados agregados para análises posteriores.
    
    FORMATO:
    -------
    - group_summary.npz: médias, SDs, p-values, effect sizes
    - individual_profiles/: perfis .npz individuais
    """
    # Summary de grupo
    summary_file = OUTPUT_DIR / "group_comparison_summary.npz"
    
    # Extrair estatísticas de cada métrica
    summary = {
        "group_names": list(group_profiles.keys()),
        "group_sizes": [len(profiles) for profiles in group_profiles.values()],
    }
    
    # Adicionar resultados de comparação
    if comparison_results:
        for metric_key, stats_dict in comparison_results.items():
            if isinstance(stats_dict, dict):
                summary[f"{metric_key}_group1_mean"] = stats_dict.get("group1_mean", np.nan)
                summary[f"{metric_key}_group2_mean"] = stats_dict.get("group2_mean", np.nan)
                summary[f"{metric_key}_p_value"] = stats_dict.get("mannwhitney_p", np.nan)
                summary[f"{metric_key}_cohens_d"] = stats_dict.get("cohens_d", np.nan)
    
    np.savez(summary_file, **summary)
    print(f"\n✓ Summary salvo: {summary_file}")
    
    # Perfis individuais
    profiles_dir = OUTPUT_DIR / "individual_profiles"
    profiles_dir.mkdir(exist_ok=True)
    
    for group_name, profiles in group_profiles.items():
        for profile in profiles:
            subject_id = profile["subject_id"]
            profile_file = profiles_dir / f"{subject_id}_profile.npz"
            
            export_data = {
                "subject_id": subject_id,
                "group": group_name,
                "n_avalanches": profile["n_avalanches"],
                "tau": profile.get("tau", np.nan),
                "alpha": profile.get("alpha", np.nan),
                "gamma_fit": profile.get("gamma_fit", np.nan),
                "sigma_mr": profile.get("sigma_mr", np.nan),
                "regime": profile.get("regime", "unknown"),
            }
            
            np.savez(profile_file, **export_data)
    
    print(f"✓ {len([p for profiles in group_profiles.values() for p in profiles])} perfis individuais salvos em: {profiles_dir}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Pipeline completo de comparação de grupos."""
    
    print("="*70)
    print("GRAPHAVALANCHE - EXEMPLO 3: COMPARAÇÃO DE GRUPOS")
    print("="*70)
    
    # Processar todos os sujeitos
    group_profiles = process_all_subjects(GROUPS, threshold=THRESHOLD)
    
    # Verificar que temos dados
    if all(len(profiles) == 0 for profiles in group_profiles.values()):
        print("\nERRO: Nenhum sujeito foi processado com sucesso")
        print("Verifique que os dados estão em examples/subjects/")
        return
    
    # Comparar grupos
    group_names = tuple(GROUPS.keys())
    comparison_results = compare_groups(group_profiles, group_names)
    
    # Visualizar
    if comparison_results:
        visualize_group_differences(group_profiles, group_names)
    
    # Salvar resultados
    save_group_results(group_profiles, comparison_results)
    
    print("\n" + "="*70)
    print("COMPARAÇÃO CONCLUÍDA")
    print("="*70)
    print(f"Outputs salvos em: {OUTPUT_DIR}")
    
    # RECOMENDAÇÕES
    print("\nRECOMENDAÇÕES DE ANÁLISE:")
    print("1. σ_MR tipicamente mostra o maior effect size para discriminação clínica")
    print("2. Considere análise de covariância (ANCOVA) se houver fatores de confusão")
    print("3. Para n < 30/grupo, prefira testes não-paramétricos (Mann-Whitney)")
    print("4. Valide achados com surrogates para excluir artefatos de processamento")
    
    print("\nPRÓXIMOS PASSOS:")
    print("1. Correlacione métricas com variáveis clínicas (scores, sintomas)")
    print("2. Análise de sensibilidade a parâmetros (threshold scan)")
    print("3. Machine learning para classificação (se n suficiente)")


if __name__ == "__main__":
    main()
