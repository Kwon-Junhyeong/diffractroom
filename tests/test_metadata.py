"""The package, CITATION.cff and the changelog name one version and one release date, and the README links to the
repository of pyproject.toml: to main before the release, to the tag of the version once it is dated."""
import os
import re

import pytest

import diffractroom

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def text(name):
    path = os.path.join(ROOT, name)
    if not os.path.exists(path):
        pytest.skip("%s is not in this copy" % name)
    with open(path, encoding="utf-8") as f:
        return f.read()


def test_one_version_and_date():
    version = diffractroom.__version__
    if ".dev" in version:
        pytest.skip("a trial build names a development version of its own")
    cff, log, readme = text("CITATION.cff"), text("CHANGELOG.md"), text("README.md")
    cited = re.search(r"^version: [\"']?([^\"'\s]+)[\"']?\s*$", cff, re.M)
    assert cited and cited[1] == version
    newest = re.search(r"^## (\d\S*) - (\S+)$", log, re.M)            # "unreleased" or the date of the release
    assert newest[1] == version and re.fullmatch(r"\d{4}-\d{2}-\d{2}|unreleased", newest[2])
    released = re.search(r"^date-released: [\"']?([\d-]+)", cff, re.M)
    assert (released[1] if released else "unreleased") == newest[2]
    repo = re.search(r'^Repository = "https://github\.com/([^"]+)"$', text("pyproject.toml"), re.M)[1]
    links = re.findall(r"(?:github\.com/([\w.-]+/diffractroom)(?:\.git)?/(?:blob|tree|raw|blame|commits|releases/"
                       r"download)|raw\.githubusercontent\.com/([\w.-]+/diffractroom))/([^/\s)#\"'?<>]+)", readme, re.I)
    pins = {((a or b).lower(), ref) for a, b, ref in links}
    assert pins == {(repo.lower(), "main" if newest[2] == "unreleased" else "v" + version)}
