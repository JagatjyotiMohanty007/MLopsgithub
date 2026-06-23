from setuptools import setup, find_packages

setup(
    name="mlops_project",
    version="1.0.0",
    author="Jagatjyoti Mohanty",
    description="End-to-End MLOps Project",
    packages=find_packages(),
    install_requires=[
        "pandas",
        "numpy",
        "scikit-learn",
        "mlflow",
        "joblib",
        "flask"
    ]
)