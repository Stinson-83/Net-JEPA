"""Net-JEPA — installable src/ layout.

All first-party packages live under src/ (netjepa_prep, netjepa, server, capture, flows, model).
`pip install -e .` from the repo root registers them so they import from any
working directory; the training/eval scripts also self-bootstrap sys.path, so they
run with `python src/netjepa/scripts/<script>.py` even without installing.

Metadata is kept here (rather than in a pyproject [project] table) for
compatibility with older setuptools toolchains.
"""
from setuptools import setup, find_packages

# Two packages, one distribution:
#   netjepa_prep  preprocessing (v1 + v2) — numpy/pandas/scapy, never torch
#   netjepa       model, training, evaluation — needs the `train` extra
# `pip install -e .` gives the preprocessing core only; `pip install -e .[all]`
# (or `pip install -r requirements.txt`) gives everything.
PREP_REQUIRES = [
    "numpy>=1.24.0",
    "pandas>=2.0.0",
    "pyarrow>=12.0.0",
    "scikit-learn>=1.3.0",
    "joblib>=1.3.0",
    "pyyaml>=6.0",
    "tqdm>=4.65.0",
    "scapy>=2.5.0",
]
EXTRAS = {
    # preprocessing v2 extras: QUIC SNI, ASN lookup, Step 8 classifier
    "prep": ["cryptography>=41.0", "maxminddb>=2.0", "xgboost>=2.0"],
    "train": ["torch>=2.0.0", "torchvision>=0.15.0", "matplotlib>=3.7.0", "seaborn>=0.12.0",
              "scipy>=1.11.0", "umap-learn>=0.5.4"],
    "serve": ["fastapi>=0.104.0", "uvicorn[standard]>=0.24.0", "websockets>=10",
              "python-multipart>=0.0.6", "huggingface_hub>=0.17.0"],
    "logging": ["wandb>=0.15.0"],
    "publish": ["huggingface_hub>=0.17.0"],
    "test": ["pytest>=7.0"],
}
EXTRAS["all"] = sorted({r for v in EXTRAS.values() for r in v})

setup(
    name="netjepa",
    version="0.1.0",
    description=(
        "Net-JEPA — Context-Aware Flow Embeddings for Adaptive AI-based "
        "Network Traffic Classification"
    ),
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/Stinson-83/Net-JEPA",
    license="Apache-2.0",
    python_requires=">=3.10",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    include_package_data=True,
    install_requires=PREP_REQUIRES,
    extras_require=EXTRAS,
)
