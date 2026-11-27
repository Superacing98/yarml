#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Setup script for yarML"""

from setuptools import setup, find_packages
import os

# Read version
version_file = os.path.join(os.path.dirname(__file__), 'yarGen.py')
version = '0.26.0-ML'
for line in open(version_file):
    if line.startswith('__version__'):
        version = line.split("'")[1]
        break

# Read long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith('#')]

setup(
    name="yarml",
    version=version,
    author="Florian Roth, ML Enhancement Team",
    author_email="your-email@example.com",
    description="YARA Rule Generator with TensorFlow ML Enhancement",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/yarml",
    project_urls={
        "Bug Tracker": "https://github.com/yourusername/yarml/issues",
        "Documentation": "https://github.com/yourusername/yarml/wiki",
        "Source Code": "https://github.com/yourusername/yarml",
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Information Technology",
        "Topic :: Security",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        'gpu': ['tensorflow[and-cuda]>=2.10.0'],
        'dev': [
            'pytest>=7.0.0',
            'pytest-cov>=3.0.0',
            'black>=22.0.0',
            'flake8>=4.0.0',
            'mypy>=0.930',
            'bandit>=1.7.0',
            'pre-commit>=2.13.0',
        ],
        'docs': [
            'sphinx>=4.0.0',
            'sphinx-rtd-theme>=1.0.0',
            'sphinx-autodoc-typehints>=1.12.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'yarml=yarGen:main',
            'yargen=yarGen:main',
        ],
    },
    include_package_data=True,
    keywords=[
        'yara', 'malware', 'detection', 'machine-learning', 'tensorflow',
        'cnn', 'security', 'signatures', 'rule-generation'
    ],
    zip_safe=False,
)
