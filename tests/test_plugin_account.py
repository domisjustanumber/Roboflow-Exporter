"""The sign-in and the download of the converter plugin, against a small Roboflow on a port that the system chose.

The fake has the rules of the Roboflow documentation: PKCE with S256, an exact callback address, a code for one use, and a
bearer token for the API. The file server is an other port, and it must not get the token. As the real service did on
2026-12-30, it gives a refresh token that no one asked for, and an empty class list for a dataset version.
"""
import base64
import hashlib
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit

import pytest
import requests
from freemocap_plugin_kit import PluginError

from roboflow_exporter.plugin import account

WEIGHTS = b"weights" * 300_000
PROJECTS = [
    {"id": "lab/faces", "name": "Faces", "type": "classification"},
    {"id": "lab/cows", "name": "Cows", "type": "object-detection"},
    {"id": "lab/mice", "name": "Mice", "type": "object-detection", "classes": {"mouse": 9, "cat": 4}},
]
MODELS = [
    {"url": "mice/3", "name": "Mice 3", "modelType": "rfdetr-nano", "train": {"status": "finished"}, "version": 3},
    {"url": "lab/mice-new", "name": "Mice new", "modelType": "rfdetr-small"},
    {"url": "mice/4", "name": "Running", "modelType": "rfdetr-nano", "train": {"status": "running"}},
    {"url": "mice/5", "name": "Other", "modelType": "yolov8n", "train": {"status": "finished"}},
    {"url": "lab/nas", "name": "Search", "modelType": "rfdetr-nano", "nasFamily": "child"},
]


class Roboflow:
    """The state of the fake: what it gave, and what it got."""

    def __init__(self) -> None:
        self.client: dict[str, Any] = {}
        self.challenge, self.revoked, self.paths = "", [], []
        self.file_headers: dict[str, str] = {}
        self.weights_status = 200
        self.no_revoke: tuple[str, ...] = ()
        self.html: tuple[str, ...] = ()
        self.version_classes: list[str] = []
        self.api, self.files = self.serve(self.answer), self.serve(self.file)

    def serve(self, answer: Any) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
                status, headers, content = answer(self.command, urlsplit(self.path), self.headers, body)
                self.send_response(status)
                for name, value in {**headers, "Content-Length": str(len(content))}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(content)

            do_POST = do_GET

            def log_message(self, *_: Any) -> None:
                return None

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.servers = [*getattr(self, "servers", []), server]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_port}"

    def file(self, _method: str, _address: Any, headers: Any, _body: str) -> tuple[int, dict[str, str], bytes]:
        self.file_headers = dict(headers)
        return 200, {}, WEIGHTS

    def answer(self, method: str, address: Any, headers: Any, body: str) -> tuple[int, dict[str, str], bytes]:
        def reply(content: Any, status: int = 200) -> tuple[int, dict[str, str], bytes]:
            return status, {"Content-Type": "application/json"}, json.dumps(content).encode()

        form = dict(parse_qsl(body))
        if address.path in self.html:
            return 200, {"Content-Type": "text/html"}, b"<p>We are back soon"
        match method, address.path:
            case "POST", "/oauth/register":
                self.client = json.loads(body) | {"client_id": "client-1"}
                return reply(self.client, 201)
            case "GET", "/oauth/authorize":
                query = {name: values[0] for name, values in parse_qs(address.query).items()}
                if query["redirect_uri"] not in self.client["redirect_uris"] or query["code_challenge_method"] != "S256":
                    return reply({"error": "invalid_request"}, 400)
                self.challenge = query["code_challenge"]
                return 302, {"Location": f"{query['redirect_uri']}?" + urlencode({"code": "code-1", "state": query["state"]})}, b""
            case "POST", "/oauth/token":
                challenge = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).rstrip(b"=").decode()
                right = (form["code"], challenge, form["redirect_uri"]) == ("code-1", self.challenge, self.client["redirect_uris"][0])
                self.challenge = ""
                return reply({"access_token": "token-1", "refresh_token": "refresh-1"}) if right else reply({"error": "invalid_grant"}, 400)
            case "POST", "/oauth/revoke":
                if form["token"] in self.no_revoke:
                    return reply({"error": "invalid_request"}, 400)
                self.revoked.append((form["token"], form["client_id"]))
                return reply({})
        self.paths.append(address.path)
        if headers.get("Authorization") != "Bearer token-1":
            return reply({"error": "OAuthException"}, 401)
        content = {
            "/": {"workspace": "lab"},
            "/lab": {"workspace": {"name": "Lab", "projects": PROJECTS}},
            "/lab/cows/models": [],
            "/lab/mice/models": MODELS,
            "/lab/mice/3": {"version": {"classes": self.version_classes}},
            "/lab/mice/3/ptFile": {"weightsUrl": f"{self.files}/signed"},
            "/lab/mice/mice-new/ptFile": {"weightsUrl": "file:///secret"},
        }.get(address.path)
        if content is None or address.path.endswith("ptFile") and self.weights_status != 200:
            return reply({"error": "GraphMethodException"}, 404)
        return reply(content)


@pytest.fixture
def roboflow(monkeypatch: pytest.MonkeyPatch) -> Iterator[Roboflow]:
    fake = Roboflow()
    monkeypatch.setattr(account, "APP", fake.api)
    monkeypatch.setattr(account, "API", fake.api)
    yield fake
    for server in fake.servers:
        server.shutdown()
        server.server_close()


def host(folder: Path, choices: list[str], browser: Any = requests.get) -> SimpleNamespace:
    """FreeMoCap with a browser that signs in at once. `seen` has each list of choices, `notices` each notice."""
    made = SimpleNamespace(work_folder=folder, seen=[], notices=[], progress=lambda *_: None)

    def choose(_title: str, options: dict[str, str]) -> str:
        made.seen.append(options)
        return choices.pop(0)

    made.choose, made.notice, made.open_address = choose, made.notices.append, browser
    return made


def test_the_user_signs_in_and_picks_a_model(roboflow: Roboflow, tmp_path: Path) -> None:
    freemocap = host(tmp_path, ["cows", "mice", "mice/3"])
    path, name, classes = account.weights_from_the_account(freemocap)
    assert (path.read_bytes(), name, classes) == (WEIGHTS, "Mice", ["cat", "mouse"])
    assert freemocap.seen[0] == {"cows": "Cows", "mice": "Mice"}
    assert set(freemocap.seen[2]) == {"mice/3", "lab/mice-new"}
    assert "Cows has no RF-DETR model" in freemocap.notices[0]
    assert roboflow.client["token_endpoint_auth_method"] == "none"
    assert "Authorization" not in roboflow.file_headers
    assert roboflow.revoked == [("refresh-1", "client-1"), ("token-1", "client-1")]


def test_the_class_list_of_the_version_comes_first(roboflow: Roboflow, tmp_path: Path) -> None:
    roboflow.version_classes = ["dog", "mouse"]
    assert account.weights_from_the_account(host(tmp_path, ["mice", "mice/3"]))[2] == ["dog", "mouse"]


def test_the_access_ends_also_after_a_refusal(roboflow: Roboflow, tmp_path: Path) -> None:
    roboflow.weights_status = 404
    with pytest.raises(PluginError, match="did not allow this step.*404"):
        account.weights_from_the_account(host(tmp_path, ["mice", "mice/3"]))
    assert roboflow.revoked == [("refresh-1", "client-1"), ("token-1", "client-1")]


def test_each_token_ends_also_when_an_other_one_does_not(roboflow: Roboflow, tmp_path: Path) -> None:
    roboflow.no_revoke = ("refresh-1",)
    freemocap = host(tmp_path, ["mice", "mice/3"])
    account.weights_from_the_account(freemocap)
    assert roboflow.revoked == [("token-1", "client-1")]
    assert ["could not end its access" in notice for notice in freemocap.notices] == [True]


@pytest.mark.parametrize("path", ["/oauth/register", "/oauth/token", "/", "/lab/mice/models"])
def test_an_unknown_answer_gives_a_sentence(roboflow: Roboflow, tmp_path: Path, path: str) -> None:
    roboflow.html = (path,)
    with pytest.raises(PluginError, match="does not know"):
        account.weights_from_the_account(host(tmp_path, ["mice", "mice/3"]))
    assert len(roboflow.revoked) == (0 if path.startswith("/oauth") else 2)


def test_only_a_web_address_is_downloaded(roboflow: Roboflow, tmp_path: Path) -> None:
    with pytest.raises(PluginError, match="not safe"):
        account.weights_from_the_account(host(tmp_path, ["mice", "lab/mice-new"]))


def test_a_refused_access_ends_with_a_sentence(roboflow: Roboflow, tmp_path: Path) -> None:
    def refuse(address: str) -> None:
        query = dict(parse_qsl(urlsplit(address).query))
        pages.append(requests.get(query["redirect_uri"], params={"error": "access_denied", "state": query["state"]}, timeout=5).text)

    pages: list[str] = []
    with pytest.raises(PluginError, match="did not allow the access"):
        account.weights_from_the_account(host(tmp_path, [], refuse))
    assert "<p>You can close this page and go back to FreeMoCap.</p>" in pages[0]


def test_a_forged_callback_does_not_count(roboflow: Roboflow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(account, "SIGN_IN_SECONDS", 0.6)
    status = []

    def forge(address: str) -> None:
        query = dict(parse_qsl(urlsplit(address).query))
        status.append(requests.get(query["redirect_uri"], params={"code": "code-1", "state": "wrong"}, timeout=5).status_code)

    with pytest.raises(PluginError, match="took too long"):
        account.weights_from_the_account(host(tmp_path, [], forge))
    assert status == [404]


def test_without_a_connection_the_user_gets_a_sentence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as closed:
        address = f"http://127.0.0.1:{closed.server_port}"
    monkeypatch.setattr(account, "APP", address)
    with pytest.raises(PluginError, match="connection to Roboflow failed"):
        account.weights_from_the_account(host(tmp_path, []))
