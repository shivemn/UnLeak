"""The Make custom app (integrations/make). Make's own engine cannot run here, so this checks
what can be checked without it: every module is complete, uses only parameters it declares,
and calls endpoints and form fields that this Unleak server really has."""

import json
import re
from pathlib import Path

import pytest
from fastapi.routing import APIRoute

from unleak.service.api import create_app
from unleak.service.settings import Settings

MAKE = Path(__file__).resolve().parent.parent / "integrations" / "make"
APP = json.loads((MAKE / "app.json").read_text())


@pytest.fixture(scope="module")
def routes(tmp_path_factory):
    import os

    os.environ.setdefault("UNLEAK_TRACE_SECRET", "ab" * 32)
    tmp = tmp_path_factory.mktemp("make")
    app = create_app(Settings(database_url=f"sqlite:///{tmp}/j.db", scratch_root=str(tmp / "s"),
                              token_key="k" * 32, rate_salt="s" * 16))
    return {(m, r.path): r for r in app.routes if isinstance(r, APIRoute) for m in r.methods}


def test_every_file_is_json():
    for f in MAKE.rglob("*.json"):
        json.loads(f.read_text())


@pytest.mark.parametrize("module", [m["name"] for m in APP["modules"]])
def test_each_module_is_complete_and_calls_what_the_server_has(module, routes):
    folder = MAKE / "modules" / module
    comm = json.loads((folder / "communication.json").read_text())
    params = {p["name"] for p in json.loads((folder / "mappable-parameters.json").read_text())}
    interface = {p["name"] for p in json.loads((folder / "interface.json").read_text())}
    used = set(re.findall(r"parameters\.(\w+)", json.dumps(comm)))
    assert used <= params, f"{module} uses undeclared parameters {used - params}"
    assert set(comm["response"]["output"]) <= interface | {"data"}
    route = routes.get((comm["method"], comm["url"]))
    assert route is not None, f"{module}: no {comm['method']} {comm['url']} on the server"
    accepted = {p.alias or p.name for p in route.dependant.body_params}
    assert set(comm.get("body", {})) <= accepted, f"{module} sends fields the server does not take"


def test_the_connection_is_checked_against_the_server(routes):
    comm = json.loads((MAKE / "connection" / "communication.json").read_text())
    assert comm["url"].endswith("/healthz") and ("GET", "/healthz") in routes
    names = {p["name"] for p in json.loads((MAKE / "connection" / "parameters.json").read_text())}
    assert set(re.findall(r"connection\.(\w+)", (MAKE / "base.json").read_text())) <= names
