import setuptools
from distutils.core import setup


setup(
    name="conmap",
    description="code package of ConMAP: Concept-Guided Multi-Granularity Alignment with Dynamic Prompts",
    version="0.1",
    # Namespace packages (no __init__.py under conmap/); find_packages() returns [].
    packages=setuptools.find_namespace_packages(include=["conmap*"]),
    author="Xiangmin Kong"
)