"""
GraphAvalanche: Neuronal Avalanche Detection and Criticality Analysis for fMRI.

Spatiotemporal graph-based avalanche detection using connected components,
with rigorous power-law fitting, multi-metric criticality validation,
surrogate testing, and clinical analysis pipelines.

Install:
    pip install .                   # core dependencies only
    pip install ".[full]"           # + nilearn, mrestimator, powerlaw, networkx
    pip install ".[dev]"            # + testing & linting tools
    pip install -e ".[full,dev]"    # editable install with everything
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
this_dir = Path(__file__).parent
long_description = ""
readme_path = this_dir / "README.md"
if readme_path.exists():
    long_description = readme_path.read_text(encoding="utf-8")

setup(
    name="graphavalanche",
    version="0.1.0",
    description=(
        "Neuronal avalanche detection and criticality analysis for "
        "resting-state fMRI via spatiotemporal graph connected components"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="GraphAvalanche Contributors",
    license="MIT",
    python_requires=">=3.9",
    packages=find_packages(include=["graphavalanche", "graphavalanche.*"]),
    install_requires=[
        "numpy>=1.22",
        "scipy>=1.9",
        "matplotlib>=3.5",
    ],
    extras_require={
        "full": [
            "nilearn>=0.10",
            "mrestimator>=0.1",
            "powerlaw>=1.5",
            "networkx>=2.8",
        ],
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "flake8>=6.0",
            "black>=23.0",
            "mypy>=1.0",
            "pre-commit>=3.0",
        ],
        "docs": [
            "sphinx>=6.0",
            "sphinx-rtd-theme>=1.2",
            "numpydoc>=1.5",
            "myst-parser>=1.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    keywords=[
        "neuroimaging", "fMRI", "criticality", "neuronal avalanches",
        "power-law", "branching ratio", "brain dynamics", "resting-state",
        "graph theory", "connected components", "computational neuroscience",
    ],
    project_urls={
        "Homepage": "https://github.com/YOUR_USERNAME/graphavalanche",
        "Documentation": "https://graphavalanche.readthedocs.io",
        "Issues": "https://github.com/YOUR_USERNAME/graphavalanche/issues",
    },
)
