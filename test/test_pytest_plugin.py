# Copyright (c) 2022 Google LLC
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import types

import pytest

import jaxtyping._pytest_plugin as pytest_plugin


class _DummyParser:
    def __init__(self, value: str):
        self._value = value

    def parse_known_args(self, args):
        del args
        return types.SimpleNamespace(jaxtyping_packages=self._value)


@pytest.mark.parametrize(
    ("option_value", "expected_packages", "expected_typechecker"),
    [
        (
            "foopackage,typeguard.typechecked",
            ["foopackage"],
            "typeguard.typechecked",
        ),
        (
            "foopackage,barpackage,typeguard.typechecked",
            ["foopackage", "barpackage"],
            "typeguard.typechecked",
        ),
        (
            "foopackage,beartype.beartype(conf=None)",
            ["foopackage"],
            "beartype.beartype(conf=None)",
        ),
        (
            "foopackage,barpackage,beartype.beartype(conf=None)",
            ["foopackage", "barpackage"],
            "beartype.beartype(conf=None)",
        ),
        (
            "foopackage,beartype.beartype(option_a=1, option_b=2)",
            ["foopackage"],
            "beartype.beartype(option_a=1, option_b=2)",
        ),
        (
            "foopackage,barpackage,beartype.beartype(option_a=1, option_b=2)",
            ["foopackage", "barpackage"],
            "beartype.beartype(option_a=1, option_b=2)",
        ),
    ],
)
def test_pytest_load_initial_conftests_parses_packages_and_typechecker(
    monkeypatch, option_value, expected_packages, expected_typechecker
):
    captured = {}

    def fake_install_import_hook(packages, typechecker):
        captured["packages"] = packages
        captured["typechecker"] = typechecker

    monkeypatch.setattr(pytest_plugin, "install_import_hook", fake_install_import_hook)

    pytest_plugin.pytest_load_initial_conftests(None, _DummyParser(option_value), [])

    assert captured["packages"] == expected_packages
    assert captured["typechecker"] == expected_typechecker
