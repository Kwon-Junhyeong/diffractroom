"""Use one logo and static figures in the PyPI description."""
import re
from pathlib import Path

from setuptools import setup


def static_figure(match):
    """PyPI drops the source tags, so use the narrow layout at every width."""
    image = re.search(r"<img\b[^>]+>", match[0])[0]
    still = re.search(r'<source media="\(max-width: \d+px\)" srcset="([^"]+)"', match[0])
    if still is None:
        return image
    image = re.sub(r' src="[^"]+"', f' src="{still[1]}"', image)
    return re.sub(r' width="\d+"', ' width="438"', image)


readme = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
lines = (line for line in readme.splitlines(keepends=True) if "#gh-dark-mode-only" not in line)
description = "".join(lines).replace("#gh-light-mode-only", "")
setup(long_description=re.sub(r"<picture>.*?</picture>", static_figure, description, flags=re.S),
      long_description_content_type="text/markdown")
