"""The weights of a model in the Roboflow account of the user, with "Sign in with Roboflow".

The plugin is a public OAuth client: it registers itself, and PKCE protects the code. FreeMoCap is open source, so it cannot
keep the client secret of an app of the Roboflow dashboard. The plugin keeps no token: it revokes the token after the download.
"""
from __future__ import annotations

import base64
import hashlib
import queue
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

import requests
from freemocap_plugin_kit import PluginError

APP, API = "https://app.roboflow.com", "https://api.roboflow.com"
SCOPE = "workspace:read project:read version:read model:infer"
MODEL_TYPES = ("rfdetr-nano", "rfdetr-small", "rfdetr-medium", "rfdetr-large")
SIGN_IN_SECONDS = 600
# The colours are those of the theme "skull" of FreeMoCap. The page loads nothing, so it has no logo and no font file.
PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>FreeMoCap</title>
<style>
body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: #0f1919; color: #e1e5e5;
  font: 16px/1.5 "Inter Variable", Inter, system-ui, sans-serif; }
main { margin: 16px; padding: 24px 32px; background: #1a2424; border: 1px solid #ffffff1f; border-radius: 8px; }
h1 { margin: 0 0 8px; font-size: 20px; font-weight: 600; color: #4cafb4; }
p { margin: 0; }
</style>
<main><h1>FreeMoCap</h1><p>%s</p></main>
</html>
"""


def request(method: str, url: str, refusal: str, **more: Any) -> requests.Response:
    """Send one request. `refusal` is the sentence for the user when Roboflow does not accept it."""
    try:
        response = requests.request(method, url, timeout=30, **more)
        response.raise_for_status()
    except requests.HTTPError as error:
        raise PluginError(f"{refusal} (Roboflow gave the error {error.response.status_code}.)") from None
    except requests.RequestException:
        raise PluginError("The connection to Roboflow failed. Check your internet connection and try again.") from None
    return response


def wait_for_the_browser(host: Any, state: str, open_page: Any) -> dict[str, str]:
    """Serve the callback address on this computer. `open_page` gets the address. Return what Roboflow sent to it."""
    answers: queue.Queue[dict[str, str]] = queue.Queue()

    class Callback(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            address = urlsplit(self.path)
            answer = dict(parse_qsl(address.query))
            ours = address.path == "/callback" and secrets.compare_digest(answer.get("state", "").encode(), state.encode())
            text = "You can close this page and go back to FreeMoCap." if ours else "This page is not part of the sign-in."
            self.send_response(200 if ours else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write((PAGE % text).encode())
            if ours:
                answers.put(answer)

        def log_message(self, *_: Any) -> None:
            """Write nothing: the address holds the sign-in code, and the log is a file."""

    with ThreadingHTTPServer(("127.0.0.1", 0), Callback) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            open_page(f"http://127.0.0.1:{server.server_port}/callback")
            host.progress(None, "Waiting for the sign-in in your browser")
            end = time.monotonic() + SIGN_IN_SECONDS
            while time.monotonic() < end:
                try:
                    return answers.get(timeout=0.5)  # a short wait, so that a cancel gets through on Windows
                except queue.Empty:
                    continue
        finally:
            server.shutdown()
    raise PluginError("The sign-in took too long. Start the import again.")


def sign_in(host: Any) -> tuple[str, dict[str, Any]]:
    """Return the client ID and the tokens."""
    verifier, state = secrets.token_urlsafe(48), secrets.token_urlsafe(24)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    client: dict[str, str] = {}

    def open_page(callback: str) -> None:
        # shortcut: one registration for each import, because the port changes; use a hosted client metadata document when FreeMoCap has one.
        registered = request("POST", f"{APP}/oauth/register", "Roboflow did not accept FreeMoCap as an app.", json={
            "client_name": "FreeMoCap", "redirect_uris": [callback], "grant_types": ["authorization_code"],
            "response_types": ["code"], "token_endpoint_auth_method": "none", "scope": SCOPE,
        }).json()
        client.update(client_id=registered["client_id"], redirect_uri=callback)
        host.open_address(f"{APP}/oauth/authorize?" + urlencode({
            **client, "response_type": "code", "scope": SCOPE, "state": state,
            "code_challenge": challenge, "code_challenge_method": "S256",
        }))

    answer = wait_for_the_browser(host, state, open_page)
    if "code" not in answer:
        raise PluginError("Roboflow did not sign you in, or you did not allow the access. Start the import again.")
    tokens = request("POST", f"{APP}/oauth/token", "Roboflow did not finish the sign-in. Start the import again.", data={
        **client, "grant_type": "authorization_code", "code": answer["code"], "code_verifier": verifier,
    }).json()
    return client["client_id"], tokens


def usable(model: dict[str, Any]) -> bool:
    """A model of a Neural Architecture Search has no weights to download."""
    trained = (model.get("train") or {}).get("status", "finished") == "finished"
    return trained and model.get("modelType") in MODEL_TYPES and model.get("nasFamily") != "child"


def download(host: Any, url: str, target: Path) -> None:
    if urlsplit(url).scheme != urlsplit(API).scheme:
        raise PluginError("Roboflow gave a download address that is not safe.")
    # The address is signed. The token does not go to the file server.
    with request("GET", url, "The download of the weights failed.", stream=True) as response, target.open("wb") as file:
        size, done = int(response.headers.get("Content-Length", 0)), 0
        try:
            for part in response.iter_content(1 << 20):
                file.write(part)
                done += len(part)
                host.progress(min(done / size, 1) if size else None, "Downloading the weights")
        except requests.RequestException:
            raise PluginError("The download of the weights stopped. Try again.") from None


def pick_and_download(host: Any, token: str) -> tuple[Path, str, list[str]]:
    """Let the user pick a model and download it. Return the file, the name of the project and the class names.

    A file of Roboflow does not record its class names, and the class list of a dataset version can be empty. Then the names are
    those of the project, which can be different now. So the user must check them.
    """
    def get(*path: str) -> Any:
        address = "/".join([API, *(quote(str(part), safe="") for part in path)])
        return request("GET", address, "Your Roboflow account did not allow this step.", headers={"Authorization": f"Bearer {token}"}).json()

    workspace = get()["workspace"]
    projects = {
        project["id"].split("/")[-1]: project
        for project in get(workspace)["workspace"]["projects"] if project["type"] == "object-detection"
    }
    if not projects:
        raise PluginError(f"The Roboflow workspace {workspace} has no object detection project.")
    while True:
        project = host.choose("Choose the project", {key: value["name"] for key, value in projects.items()})
        models = {model["url"]: model for model in get(workspace, project, "models") if usable(model)}
        if models:
            break
        host.notice(f"{projects[project]['name']} has no RF-DETR model of the sizes nano, small, medium or large. Choose another project.")
    model = host.choose("Choose the model", {url: f"{model['name']} ({model['modelType']})" for url, model in models.items()})
    version = models[model].get("version")
    classes = get(workspace, project, version)["version"].get("classes") if version else None
    # The ID is `<project>/<version>` or `<workspace>/<model>`. Its last part is the address of the weights.
    address = get(workspace, project, model.split("/", 1)[1], "ptFile")["weightsUrl"]
    target = host.work_folder / "weights.pt"
    download(host, address, target)
    return target, projects[project]["name"], classes or sorted(projects[project].get("classes") or {})


def end_the_access(host: Any, client_id: str, tokens: dict[str, Any]) -> None:
    """Revoke each token. Roboflow gives a refresh token also when no one asks for it."""
    ended = True
    for name in ("refresh_token", "access_token"):
        if name in tokens:
            try:
                requests.post(f"{APP}/oauth/revoke", data={"token": tokens[name], "client_id": client_id}, timeout=4).raise_for_status()
            except requests.RequestException:
                ended = False
    if not ended:
        host.notice("FreeMoCap could not end its access to your Roboflow account. It keeps no key, and the access ends by itself later.")


def weights_from_the_account(host: Any) -> tuple[Path, str, list[str]]:
    """Sign in, and get the weights of a model that the user picks. Return what `pick_and_download` returns."""
    try:
        client_id, tokens = sign_in(host)
        try:
            return pick_and_download(host, tokens["access_token"])
        finally:
            end_the_access(host, client_id, tokens)
    except (ValueError, KeyError, TypeError, AttributeError) as error:  # not JSON, or JSON with an other form
        raise PluginError("Roboflow gave an answer that this plugin does not know. Look for a newer version of the plugin.") from error
