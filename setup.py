"""Use a single logo for the package description on PyPI."""
from pathlib import Path

from setuptools import setup

readme = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
lines = (line for line in readme.splitlines(keepends=True) if "#gh-dark-mode-only" not in line)
setup(long_description="".join(lines).replace("#gh-light-mode-only", ""),
      long_description_content_type="text/markdown")
