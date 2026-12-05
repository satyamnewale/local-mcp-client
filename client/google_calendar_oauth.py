
import asyncio
import json
import threading
import webbrowser

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from pydantic import AnyUrl

from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthToken,
)


# --------------------------------------------------
# LOCAL TOKEN STORAGE
# --------------------------------------------------

class LocalOAuthStorage(TokenStorage):
    def __init__(self):
        self.path = (
            Path.home()
            / ".local-mcp-client"
            / "google-calendar-oauth.json"
        )

        self.tokens = None
        self.client_info = None

        self._load()

    def _load(self):
        if not self.path.exists():
            return

        data = json.loads(self.path.read_text(encoding="utf-8"))

        if data.get("tokens"):
            self.tokens = OAuthToken.model_validate(data["tokens"])

        if data.get("client_info"):
            self.client_info = OAuthClientInformationFull.model_validate(
                data["client_info"]
            )

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "tokens": (
                self.tokens.model_dump(mode="json")
                if self.tokens else None
            ),
            "client_info": (
                self.client_info.model_dump(mode="json")
                if self.client_info else None
            ),
        }

        temp_path = self.path.with_suffix(".tmp")

        temp_path.write_text(
            json.dumps(data, indent=2),
            encoding="utf-8",
        )

        temp_path.replace(self.path)

    async def get_tokens(self):
        return self.tokens

    async def set_tokens(self, tokens: OAuthToken):
        self.tokens = tokens
        self._save()

    async def get_client_info(self):
        return self.client_info

    async def set_client_info(self, client_info):
        self.client_info = client_info
        self._save()


# --------------------------------------------------
# LOCAL OAUTH CALLBACK SERVER
# --------------------------------------------------

class OAuthCallbackServer:

    def __init__(self, port=8765):
        self.port = port
        self.data = {}
        self.event = threading.Event()
        self.server = None
        self.thread = None

    def start(self):
        self.data = {}
        self.event.clear()
        owner = self

        class CallbackHandler(BaseHTTPRequestHandler):

            def do_GET(self):
                parsed = urlparse(self.path)

                if parsed.path != "/callback":
                    self.send_error(404)
                    return

                params = parse_qs(parsed.query)

                owner.data = {
                    "code": params.get("code", [None])[0],
                    "state": params.get("state", [None])[0],
                    "error": params.get("error", [None])[0],
                }

                owner.event.set()

                status = 400 if owner.data["error"] else 200

                self.send_response(status)
                self.send_header("Content-Type", "text/html")
                self.end_headers()

                self.wfile.write(
                    b"""
                    <html>
                    <body>
                        <h2>Google Calendar authorization completed.</h2>
                        <p>You can close this window and return to your terminal.</p>
                    </body>
                    </html>
                    """
                )

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(
            ("127.0.0.1", self.port),
            CallbackHandler,
        )

        self.thread = threading.Thread(
            target=self.server.serve_forever,
            daemon=True,
        )

        self.thread.start()

        print(
            f"OAuth callback listening on "
            f"http://127.0.0.1:{self.port}/callback"
        )

    def wait_for_callback(self):

        if not self.event.wait(timeout=300):
            raise TimeoutError("OAuth authorization timed out.")

        if self.data.get("error"):
            raise RuntimeError(
                f"OAuth authorization failed: {self.data['error']}"
            )

        code = self.data.get("code")
        state = self.data.get("state")

        if not code or not state:
            raise RuntimeError(
                "OAuth callback did not contain the authorization code and state."
            )

        return code, state

    def stop(self):

        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


# --------------------------------------------------
# GOOGLE CALENDAR OAUTH PROVIDER
# --------------------------------------------------

def create_google_calendar_oauth():

    callback_server = OAuthCallbackServer(port=8765)

    async def redirect_handler(authorization_url: str):

        callback_server.start()

        print("\nOpening Google Calendar authorization...")
        print(authorization_url)

        webbrowser.open(authorization_url)

    async def callback_handler():

        try:
            return await asyncio.to_thread(
                callback_server.wait_for_callback
            )
        finally:
            callback_server.stop()

    return OAuthClientProvider(
        server_url=(
            "https://google-calendar-mcp-remote.fastmcp.app/mcp"
        ),

        client_metadata=OAuthClientMetadata(
            client_name="Local MCP Client",
            redirect_uris=[
                AnyUrl("http://127.0.0.1:8765/callback")
            ],
            grant_types=[
                "authorization_code",
                "refresh_token",
            ],
            response_types=["code"],
        ),

        storage=LocalOAuthStorage(),

        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
    )
