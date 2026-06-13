from setuptools import setup, find_packages

setup(
    name="psfl",
    version="1.0.0",
    description="Personalization Suppressed Federated Learning — experiments "
                "(Dirichlet study, adversarial ablation, advantage sweep).",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=["numpy>=1.24", "torch>=2.0"],
    extras_require={"plots": ["matplotlib>=3.6"]},
)
