"""Setup configuration for VRAMSwapper."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="vram-swapper",
    version="1.0.0",
    author="Ayi NEDJIMI",
    author_email="contact@ayinedjimi-consultants.fr",
    description="Intelligent VRAM/RAM swapping for LLM inference",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/ayinedjimi/VRAMSwapper",
    project_urls={
        "Homepage": "https://ayinedjimi-consultants.fr",
        "Bug Tracker": "https://github.com/ayinedjimi/VRAMSwapper/issues",
        "KVortex": "https://github.com/ayinedjimi/kvortex",
        "HuggingFace": "https://huggingface.co/AYI-NEDJIMI",
    },
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.11",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "vram-swapper=vram_swapper.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="vram ram swap gpu cuda offloading llm inference memory management",
)
