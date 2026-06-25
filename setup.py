"""Setup script for fotso-audit-toolkit."""

from pathlib import Path
from setuptools import setup, find_packages

ROOT = Path(__file__).parent
readme = (ROOT / "README.md").read_text(encoding="utf-8")

setup(
    name="fotso-audit-toolkit",
    version="0.1.0",
    author="Augustin Kuate Fotso",
    author_email="augustin.fotso.quant@gmail.com",
    description="Open quantitative audit toolkit for trading strategies (FOTSO COMPANY).",
    long_description=readme,
    long_description_content_type="text/markdown",
    url="https://github.com/augustinfotso67-cloud/fotso-audit-toolkit",
    project_urls={
        "Homepage": "https://augustinfotso67-cloud.github.io/fotso-audit/",
        "Source": "https://github.com/augustinfotso67-cloud/fotso-audit-toolkit",
        "Bug Tracker": "https://github.com/augustinfotso67-cloud/fotso-audit-toolkit/issues",
    },
    license="MIT",
    packages=find_packages(exclude=["tests", "tests.*", "examples", "examples.*"]),
    python_requires=">=3.10",
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "openpyxl>=3.1.0",
        "beautifulsoup4>=4.12.0",
        "scipy>=1.10.0",
        "lxml>=4.9.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "pytest-cov>=4.0"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Financial and Insurance Industry",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Office/Business :: Financial :: Investment",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
    keywords="quant audit backtest trading mt5 sharpe sortino drawdown",
)
