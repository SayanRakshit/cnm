from setuptools import find_packages, setup

setup(
    name="cnm",
    version="0.1.0",
    description="Conditional Nuance Metrics: a shared tiny encoder + per-task metrics extending AnySimLite",
    packages=find_packages(exclude=("tests", "scripts")),
    python_requires=">=3.9",
    install_requires=["torch>=2.3", "numpy>=1.24", "scipy>=1.10", "scikit-learn>=1.3", "pandas>=2.0", "tqdm", "jiwer>=3.0"],
)
