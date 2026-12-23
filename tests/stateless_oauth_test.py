# Copyright 2026 Google LLC All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests that sealed OAuth state survives server restarts."""

import base64
import hashlib
import secrets
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlparse

from analytics_mcp import oauth, server
from analytics_mcp.tools import client
import httpx

ISSUER = "http://127.0.0.1:8080"
REDIRECT = "https://claude.ai/api/mcp/auth_callback"
READONLY = "https://www.googleapis.com/auth/analytics.readonly"
ENV = {
    "GOOGLE_OAUTH_CLIENT_ID": "google-client-id",
    "GOOGLE_OAUTH_CLIENT_SECRET": "google-client-secret",
    "ANALYTICS_MCP_ISSUER_URL": ISSUER,
}


def _pkce_pair():
    verifier = secrets.token_urlsafe(48)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .decode()
        .rstrip("=")
    )
    return verifier, challenge


def _google_http_mock(responses):
    """Patches httpx.AsyncClient in oauth.py to return queued JSON bodies."""
    calls = []

    async def post(url, data=None):
        calls.append((url, dict(data or {})))
        body = responses.pop(0) if responses else {"error": "unexpected"}
        resp = MagicMock()
        resp.status_code = 200 if "error" not in body else 400
        resp.json.return_value = body
        return resp

    http_client = AsyncMock()
    http_client.post.side_effect = post
    cm = AsyncMock()
    cm.__aenter__.return_value = http_client
    return (
        patch("analytics_mcp.oauth.httpx.AsyncClient", return_value=cm),
        calls,
    )


def _build_app():
    """Builds a fresh HTTP app, as a newly started server process would."""
    args = server.parse_args(
        ["--transport", "http", "--stateless-http", "--oauth"]
    )
    return server.build_http_app(args)


class _Instance:
    """A running app instance with its own (empty) process memory."""

    def __init__(self):
        self.app = _build_app()

    async def __aenter__(self):
        self._lifespan = self.app.router.lifespan_context(self.app)
        await self._lifespan.__aenter__()
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url=ISSUER
        )
        return self

    async def __aexit__(self, *exc):
        await self.http.aclose()
        await self._lifespan.__aexit__(*exc)


class TestTokenSealer(unittest.TestCase):

    def test_round_trip_and_type_binding(self):
        sealer = oauth._TokenSealer("secret-a")
        blob = sealer.seal("at", {"x": 1, "exp": time.time() + 60})
        self.assertTrue(blob.startswith(oauth._SEALED_PREFIX))
        self.assertEqual(sealer.unseal("at", blob)["x"], 1)
        # A blob of one type can't be used as another type.
        self.assertIsNone(sealer.unseal("rt", blob))
        # A different secret can't open it, and tampering is detected.
        self.assertIsNone(oauth._TokenSealer("secret-b").unseal("at", blob))
        self.assertIsNone(sealer.unseal("at", blob[:-4] + "AAAA"))
        self.assertIsNone(sealer.unseal("at", "not-a-sealed-token"))

    def test_expired_blob_is_rejected(self):
        sealer = oauth._TokenSealer("secret-a")
        blob = sealer.seal("at", {"exp": time.time() - 1})
        self.assertIsNone(sealer.unseal("at", blob))

    def test_secrets_never_appear_in_plaintext(self):
        sealer = oauth._TokenSealer("secret-a")
        blob = sealer.seal("rt", {"grt": "1//super-secret-refresh"})
        self.assertNotIn("super-secret", blob)


class TestSignInSurvivesRestart(unittest.IsolatedAsyncioTestCase):

    def tearDown(self):
        client.set_allow_write(False)
        client.set_require_request_credentials(False)

    async def _sign_in(self, inst):
        """Runs register, authorize, Google callback and code exchange."""
        reg = await inst.http.post(
            "/register",
            json={
                "redirect_uris": [REDIRECT],
                "token_endpoint_auth_method": "client_secret_post",
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "client_name": "claudeai",
            },
        )
        self.assertEqual(reg.status_code, 201, reg.text)
        reg_body = reg.json()
        client_id = reg_body["client_id"]
        client_secret = reg_body["client_secret"]
        self.assertTrue(client_id.startswith(oauth._SEALED_PREFIX))

        verifier, challenge = _pkce_pair()
        auth = await inst.http.get(
            "/authorize",
            params={
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": REDIRECT,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": "claude-state",
                "scope": READONLY,
                "resource": f"{ISSUER}/mcp",
            },
        )
        self.assertEqual(auth.status_code, 302, auth.text)
        google_query = parse_qs(urlparse(auth.headers["location"]).query)
        google_state = google_query["state"][0]
        return client_id, client_secret, verifier, google_state

    async def _finish_sign_in(self, inst, google_state):
        exchange = AsyncMock(
            return_value={
                "access_token": "ya29.first-google-access",
                "refresh_token": "1//google-refresh",
                "expires_in": 3599,
                "scope": READONLY,
            }
        )
        with patch.object(
            oauth.GoogleOAuthProvider, "_exchange_code_with_google", exchange
        ):
            cb = await inst.http.get(
                "/oauth/callback",
                params={"state": google_state, "code": "4/google-code"},
            )
        self.assertEqual(cb.status_code, 302, cb.text)
        cb_query = parse_qs(urlparse(cb.headers["location"]).query)
        self.assertEqual(cb_query["state"], ["claude-state"])
        return cb_query["code"][0]

    async def _token(self, inst, data):
        return await inst.http.post("/token", data=data)

    async def test_full_flow_across_restarts(self):
        with patch.dict("os.environ", ENV, clear=False):
            # Each step runs on a fresh instance, as after a Render restart.
            async with _Instance() as inst:
                client_id, client_secret, verifier, google_state = (
                    await self._sign_in(inst)
                )
            async with _Instance() as inst:
                code = await self._finish_sign_in(inst, google_state)
            async with _Instance() as inst:
                tok = await self._token(
                    inst,
                    {
                        "grant_type": "authorization_code",
                        "code": code,
                        "redirect_uri": REDIRECT,
                        "client_id": client_id,
                        "client_secret": client_secret,
                        "code_verifier": verifier,
                    },
                )
                self.assertEqual(tok.status_code, 200, tok.text)
                tokens = tok.json()
                self.assertTrue(
                    tokens["access_token"].startswith(oauth._SEALED_PREFIX)
                )
                self.assertEqual(
                    tokens["expires_in"],
                    oauth._SEALED_ACCESS_TOKEN_TTL_SECONDS,
                )
                self.assertNotIn("google-refresh", tokens["access_token"])

                # The same code can't be exchanged twice on one instance.
                again = await self._token(
                    inst,
                    {
                        "grant_type": "authorization_code",
                        "code": code,
                        "redirect_uri": REDIRECT,
                        "client_id": client_id,
                        "client_secret": client_secret,
                        "code_verifier": verifier,
                    },
                )
                self.assertEqual(again.status_code, 400)

            # Simulated restart: a new process must accept the bearer token
            # and fetch a new Google access token with the refresh token.
            google_patch, calls = _google_http_mock(
                [{"access_token": "ya29.after-restart", "expires_in": 3599}]
            )
            async with _Instance() as inst:
                with google_patch:
                    mcp = await inst.http.post(
                        "/mcp",
                        headers={
                            "Authorization": f"Bearer {tokens['access_token']}",
                            "Accept": "application/json, text/event-stream",
                            "Content-Type": "application/json",
                        },
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": "2025-06-18",
                                "capabilities": {},
                                "clientInfo": {"name": "t", "version": "1"},
                            },
                        },
                    )
                self.assertEqual(mcp.status_code, 200, mcp.text)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], oauth.GOOGLE_TOKEN_URL)
            self.assertEqual(calls[0][1]["refresh_token"], "1//google-refresh")
            self.assertEqual(calls[0][1]["grant_type"], "refresh_token")

            # Refresh grant on yet another fresh instance.
            google_patch, calls = _google_http_mock(
                [{"access_token": "ya29.refreshed", "expires_in": 3599}]
            )
            async with _Instance() as inst:
                with google_patch:
                    ref = await self._token(
                        inst,
                        {
                            "grant_type": "refresh_token",
                            "refresh_token": tokens["refresh_token"],
                            "client_id": client_id,
                            "client_secret": client_secret,
                        },
                    )
                self.assertEqual(ref.status_code, 200, ref.text)
                refreshed = ref.json()
                self.assertTrue(
                    refreshed["refresh_token"].startswith(oauth._SEALED_PREFIX)
                )

            # A wrong client secret is still rejected after restart.
            async with _Instance() as inst:
                bad = await self._token(
                    inst,
                    {
                        "grant_type": "refresh_token",
                        "refresh_token": tokens["refresh_token"],
                        "client_id": client_id,
                        "client_secret": "wrong",
                    },
                )
                self.assertEqual(bad.status_code, 401)

    async def test_bad_bearer_and_revoked_google_grant_get_401(self):
        with patch.dict("os.environ", ENV, clear=False):
            async with _Instance() as inst:
                garbage = await inst.http.post(
                    "/mcp",
                    headers={"Authorization": "Bearer gam1.garbage"},
                    json={},
                )
                self.assertEqual(garbage.status_code, 401)

        provider = oauth.GoogleOAuthProvider(
            google_client_id="google-client-id",
            google_client_secret="google-client-secret",
            issuer_url=ISSUER,
            token_secret="google-client-secret",
        )
        sealed = provider._sealer.seal(
            "at",
            {
                "cid": "x",
                "scopes": [READONLY],
                "exp": time.time() + 600,
                "grt": "1//revoked",
            },
        )
        google_patch, _ = _google_http_mock([{"error": "invalid_grant"}])
        with google_patch:
            self.assertIsNone(await provider.load_access_token(sealed))

    async def test_google_access_token_is_cached(self):
        provider = oauth.GoogleOAuthProvider(
            google_client_id="google-client-id",
            google_client_secret="google-client-secret",
            issuer_url=ISSUER,
            token_secret="s",
        )
        sealed = provider._sealer.seal(
            "at",
            {
                "cid": "x",
                "scopes": [READONLY],
                "exp": time.time() + 600,
                "grt": "1//r",
            },
        )
        google_patch, calls = _google_http_mock(
            [{"access_token": "ya29.one", "expires_in": 3599}]
        )
        with google_patch:
            first = await provider.load_access_token(sealed)
            second = await provider.load_access_token(sealed)
        self.assertEqual(first.token, "ya29.one")
        self.assertEqual(second.token, "ya29.one")
        self.assertEqual(len(calls), 1)

    def test_server_uses_explicit_token_secret_when_set(self):
        env = dict(ENV, ANALYTICS_MCP_TOKEN_SECRET="explicit-secret")
        with patch.dict("os.environ", env, clear=False):
            with patch.object(
                server, "GoogleOAuthProvider", wraps=oauth.GoogleOAuthProvider
            ) as ctor:
                _build_app()
        self.assertEqual(
            ctor.call_args.kwargs["token_secret"], "explicit-secret"
        )


if __name__ == "__main__":
    unittest.main()
