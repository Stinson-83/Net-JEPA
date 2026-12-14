"""Net-JEPA — installable src/ layout.

Two packages with a one-way dependency:
  netjepa_prep  preprocessing: raw captures -> per-flow tensors (no torch)
  netjepa       model + training on netjepa_prep's output (needs the `train` extra)

`pip install -e .` installs the preprocessing core; `pip install -e .[all]`
installs everything.
"""
from setuptools import setup, find_packages

PREP_REQUIRES = [
    "numpy>=1.24.0",
    "pandas>=2.0.0",
    "pyarrow>=12.0.0",
    "scikit-learn>=1.3.0",
    "joblib>=1.3.0",
    "pyyaml>=6.0",
]
EXTRAS = {
    # preprocessing v2 extras: QUIC SNI, ASN lookup, Step 8 classifier
    "prep": ["cryptography>=41.0", "maxminddb>=2.0", "xgboost>=2.0"],
    "train": ["torch>=2.0.0"],
    "logging": ["wandb>=0.15.0"],
    "test": ["pytest>=7.0", "scapy>=2.5.0"],   # scapy builds the synthetic test pcaps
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
