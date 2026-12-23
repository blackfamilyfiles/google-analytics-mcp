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

"""MCP OAuth 2.1 Authorization Server provider backed by Google OAuth 2.0."""

import asyncio
import base64
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import secrets
import time
from typing import Any, List, Optional, Tuple
from urllib.parse import urlencode
import zlib

from analytics_mcp.tools.client import get_required_scopes
from cryptography.fernet import Fernet, InvalidToken
import httpx
from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    OAuthAuthorizationServerProvider,
    ProviderTokenVerifier,
    RefreshToken,
    TokenError,
    TokenVerifier,
    construct_redirect_uri,
)
from mcp.server.auth.settings import (
    AuthSettings,
    ClientRegistrationOptions,
    RevocationOptions,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from pydantic import AnyHttpUrl, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response
from starlette.routing import Route

GOOGLE_AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
GOOGLE_REVOKE_URL = "https://oauth2.googleapis.com/revoke"
OAUTH_CALLBACK_PATH = "/oauth/callback"

_AUTH_CODE_TTL_SECONDS = 300
_DEFAULT_TOKEN_TTL_SECONDS = 3600
_MAX_STORED_ENTRIES = 10000

# Lifetimes of the sealed (stateless) tokens this server issues to MCP clients.
# The access token carries the user's Google refresh token, so the server can
# mint fresh Google access tokens on any instance, including after a restart.
_SEALED_ACCESS_TOKEN_TTL_SECONDS = 7 * 24 * 3600
_SEALED_REFRESH_TOKEN_TTL_SECONDS = 365 * 24 * 3600
# Refresh cached Google access tokens this long before Google expires them.
_GOOGLE_TOKEN_EXPIRY_SKEW_SECONDS = 120
_SEALED_PREFIX = "gam1."
_SEAL_KEY_CONTEXT = b"analytics-mcp/oauth-token-seal/v1\x00"


def _bounded_set(store: OrderedDict, key: str, value) -> None:
    """Inserts into an OrderedDict and evicts the oldest entry if over capacity."""
    if key in store:
        store.move_to_end(key)
    store[key] = value
    while len(store) > _MAX_STORED_ENTRIES:
        store.popitem(last=False)


def _token_subject(token: str) -> str:
    """Derives a deterministic, non-reversible principal subject per token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _client_ref(client_id: str) -> str:
    """Short, non-reversible reference to an MCP client_id for sealed blobs."""
    return hashlib.sha256(client_id.encode("utf-8")).hexdigest()[:32]


def _is_sealed(value: Any) -> bool:
    """Reports whether a string looks like a blob produced by _TokenSealer."""
    return isinstance(value, str) and value.startswith(_SEALED_PREFIX)


class _TokenSealer:
    """Encrypts and authenticates OAuth state so no server-side storage is needed.

    Blobs are Fernet tokens (AES-128-CBC + HMAC-SHA256) over compressed JSON,
    keyed from a server secret. Any instance holding the same secret can open
    them, so registrations and sign-ins survive restarts and redeploys.
    """

    def __init__(self, secret: str) -> None:
        if not secret:
            raise ValueError("A non-empty secret is required to seal tokens.")
        digest = hashlib.sha256(
            _SEAL_KEY_CONTEXT + secret.encode("utf-8")
        ).digest()
        self._fernet = Fernet(base64.urlsafe_b64encode(digest))

    def seal(self, typ: str, payload: dict) -> str:
        """Returns an opaque, URL-safe blob holding payload tagged with typ."""
        body = json.dumps(
            {**payload, "typ": typ}, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        sealed = self._fernet.encrypt(zlib.compress(body, 9))
        return _SEALED_PREFIX + sealed.decode("ascii")

    def unseal(self, typ: str, value: Any) -> Optional[dict]:
        """Opens a blob of the given type, or returns None if invalid or expired."""
        if not _is_sealed(value):
            return None
        try:
            raw = self._fernet.decrypt(
                value[len(_SEALED_PREFIX) :].encode("ascii")
            )
            data = json.loads(zlib.decompress(raw).decode("utf-8"))
        except (InvalidToken, ValueError, TypeError, zlib.error):
            return None
        if not isinstance(data, dict) or data.get("typ") != typ:
            return None
        expires_at = data.get("exp")
        if expires_at is not None:
            try:
                if float(expires_at) < time.time():
                    return None
            except (TypeError, ValueError):
                return None
        return data


@dataclass
class _PendingAuthorization:
    """Stores MCP client authorization parameters during Google OAuth redirect."""

    client_id: str
    params: AuthorizationParams
    created_at: float


class GoogleAuthorizationCode(AuthorizationCode):
    """MCP authorization code paired with exchanged Google OAuth tokens."""

    google_access_token: str
    google_refresh_token: Optional[str] = None
    google_expires_in: int = _DEFAULT_TOKEN_TTL_SECONDS


class GoogleRefreshToken(RefreshToken):
    """MCP refresh token paired with the user's Google refresh token."""

    google_refresh_token: Optional[str] = None


class GoogleOAuthProvider(
    OAuthAuthorizationServerProvider[
        GoogleAuthorizationCode, RefreshToken, AccessToken
    ]
):
    """OAuth 2.1 Authorization Server provider that proxies to Google OAuth 2.0."""

    def __init__(
        self,
        google_client_id: str,
        google_client_secret: str,
        issuer_url: str,
        allow_write: bool = False,
        streamable_http_path: str = "/mcp",
        token_secret: Optional[str] = None,
    ) -> None:
        """Creates the provider.

        When token_secret is set, client registrations, pending authorizations,
        authorization codes, and access/refresh tokens are sealed into
        encrypted, self-contained strings instead of being kept in memory, so
        they survive restarts and work across instances. Without it, all state
        lives in process memory and is lost on restart.
        """
        if not google_client_id or not google_client_secret:
            raise ValueError(
                "google_client_id and google_client_secret are required for "
                "GoogleOAuthProvider."
            )
        self.google_client_id = google_client_id
        self.google_client_secret = google_client_secret
        self.issuer_url = issuer_url.rstrip("/")
        self.resource_server_url = (
            f"{self.issuer_url}/{streamable_http_path.lstrip('/')}"
        )
        self.callback_url = f"{self.issuer_url}{OAUTH_CALLBACK_PATH}"
        self.google_scopes = get_required_scopes(allow_write=allow_write)

        self._clients: OrderedDict[str, OAuthClientInformationFull] = (
            OrderedDict()
        )
        self._pending_authorizations: OrderedDict[
            str, _PendingAuthorization
        ] = OrderedDict()
        self._auth_codes: OrderedDict[str, GoogleAuthorizationCode] = (
            OrderedDict()
        )
        self._access_tokens: OrderedDict[str, AccessToken] = OrderedDict()
        self._refresh_tokens: OrderedDict[str, RefreshToken] = OrderedDict()

        self._sealer: Optional[_TokenSealer] = (
            _TokenSealer(token_secret) if token_secret else None
        )
        # Sealed mode only: spent authorization codes (best-effort replay guard;
        # PKCE still protects codes across restarts) and a cache of Google
        # access tokens keyed by Google refresh token and scopes.
        self._used_codes: OrderedDict[str, bool] = OrderedDict()
        self._google_access_cache: OrderedDict[str, Tuple[str, float]] = (
            OrderedDict()
        )
        self._google_refresh_lock = asyncio.Lock()

    @property
    def stateless(self) -> bool:
        """Whether OAuth state is sealed into tokens instead of kept in memory."""
        return self._sealer is not None

    def _prune_expired(self) -> None:
        """Evicts expired pending states, authorization codes, and access tokens."""
        now = time.time()
        expired_pending = [
            k
            for k, v in self._pending_authorizations.items()
            if v.created_at + _AUTH_CODE_TTL_SECONDS < now
        ]
        for k in expired_pending:
            self._pending_authorizations.pop(k, None)

        expired_codes = [
            k for k, v in self._auth_codes.items() if v.expires_at < now
        ]
        for k in expired_codes:
            self._auth_codes.pop(k, None)

        expired_tokens = [
            k
            for k, v in self._access_tokens.items()
            if v.expires_at and v.expires_at < int(now)
        ]
        for k in expired_tokens:
            self._access_tokens.pop(k, None)

    async def get_client(
        self, client_id: str
    ) -> Optional[OAuthClientInformationFull]:
        """Retrieves registered MCP OAuth client information by client_id."""
        if self._sealer is not None and _is_sealed(client_id):
            data = self._sealer.unseal("client", client_id)
            if data is None or not isinstance(data.get("info"), dict):
                return None
            try:
                return OAuthClientInformationFull.model_validate(
                    {**data["info"], "client_id": client_id}
                )
            except ValidationError:
                return None
        return self._clients.get(client_id)

    async def register_client(
        self, client_info: OAuthClientInformationFull
    ) -> None:
        """Registers a dynamic MCP OAuth client.

        In sealed mode the client's metadata is sealed into its client_id,
        which the registration endpoint then returns to the client.
        """
        if not client_info.client_id:
            return
        if self._sealer is not None:
            info = client_info.model_dump(
                mode="json", exclude={"client_id"}, exclude_none=True
            )
            client_info.client_id = self._sealer.seal("client", {"info": info})
            return
        _bounded_set(self._clients, client_info.client_id, client_info)

    async def authorize(
        self, client: OAuthClientInformationFull, params: AuthorizationParams
    ) -> str:
        """Redirects the user's browser to Google's OAuth 2.0 consent page."""
        self._prune_expired()
        now = time.time()
        if self._sealer is not None:
            state_key = self._sealer.seal(
                "state",
                {
                    "cid": _client_ref(client.client_id),
                    "params": params.model_dump(mode="json"),
                    "iat": now,
                    "exp": now + _AUTH_CODE_TTL_SECONDS,
                },
            )
        else:
            state_key = secrets.token_urlsafe(32)
            _bounded_set(
                self._pending_authorizations,
                state_key,
                _PendingAuthorization(
                    client_id=client.client_id,
                    params=params,
                    created_at=now,
                ),
            )
        query = urlencode(
            {
                "client_id": self.google_client_id,
                "redirect_uri": self.callback_url,
                "response_type": "code",
                "scope": " ".join(self.google_scopes),
                "access_type": "offline",
                "prompt": "consent",
                "state": state_key,
            }
        )
        return f"{GOOGLE_AUTHORIZE_URL}?{query}"

    async def handle_oauth_callback(self, request: Request) -> Response:
        """Handles the OAuth 2.0 callback from Google and redirects to the MCP client."""
        self._prune_expired()
        state_key = request.query_params.get("state")
        pending = self._take_pending_authorization(state_key)
        if pending is None:
            return JSONResponse(
                {
                    "error": "invalid_request",
                    "error_description": "Invalid or expired OAuth state.",
                },
                status_code=400,
            )

        if pending.created_at + _AUTH_CODE_TTL_SECONDS < time.time():
            redirect_url = construct_redirect_uri(
                str(pending.params.redirect_uri),
                error="invalid_request",
                error_description="OAuth authorization request expired.",
                state=pending.params.state,
            )
            return RedirectResponse(url=redirect_url, status_code=302)

        error = request.query_params.get("error")
        if error:
            redirect_url = construct_redirect_uri(
                str(pending.params.redirect_uri),
                error=error,
                error_description=request.query_params.get("error_description"),
                state=pending.params.state,
            )
            return RedirectResponse(url=redirect_url, status_code=302)

        google_code = request.query_params.get("code")
        if not google_code:
            redirect_url = construct_redirect_uri(
                str(pending.params.redirect_uri),
                error="invalid_request",
                error_description="Missing authorization code from Google.",
                state=pending.params.state,
            )
            return RedirectResponse(url=redirect_url, status_code=302)

        token_data = await self._exchange_code_with_google(google_code)
        if "error" in token_data or "access_token" not in token_data:
            redirect_url = construct_redirect_uri(
                str(pending.params.redirect_uri),
                error="server_error",
                error_description=token_data.get(
                    "error_description",
                    "Failed to exchange authorization code with Google.",
                ),
                state=pending.params.state,
            )
            return RedirectResponse(url=redirect_url, status_code=302)

        try:
            expires_in = int(
                token_data.get("expires_in", _DEFAULT_TOKEN_TTL_SECONDS)
            )
        except (TypeError, ValueError):
            expires_in = _DEFAULT_TOKEN_TTL_SECONDS

        granted_scope_str = token_data.get("scope")
        if isinstance(granted_scope_str, str) and granted_scope_str.strip():
            scopes = granted_scope_str.split()
        else:
            scopes = list(pending.params.scopes or self.google_scopes)
        resource = pending.params.resource or self.resource_server_url

        if self._sealer is not None:
            mcp_code = self._sealer.seal(
                "code",
                {
                    "cid": pending.client_id,
                    "scopes": scopes,
                    "exp": time.time() + _AUTH_CODE_TTL_SECONDS,
                    "cc": pending.params.code_challenge,
                    "ru": str(pending.params.redirect_uri),
                    "rue": bool(
                        pending.params.redirect_uri_provided_explicitly
                    ),
                    "res": resource,
                    "gat": token_data["access_token"],
                    "grt": token_data.get("refresh_token"),
                    "gexp": expires_in,
                },
            )
            redirect_url = construct_redirect_uri(
                str(pending.params.redirect_uri),
                code=mcp_code,
                state=pending.params.state,
            )
            return RedirectResponse(url=redirect_url, status_code=302)

        mcp_code = secrets.token_urlsafe(32)
        _bounded_set(
            self._auth_codes,
            mcp_code,
            GoogleAuthorizationCode(
                code=mcp_code,
                scopes=scopes,
                expires_at=time.time() + _AUTH_CODE_TTL_SECONDS,
                client_id=pending.client_id,
                code_challenge=pending.params.code_challenge,
                redirect_uri=pending.params.redirect_uri,
                redirect_uri_provided_explicitly=(
                    pending.params.redirect_uri_provided_explicitly
                ),
                resource=resource,
                google_access_token=token_data["access_token"],
                google_refresh_token=token_data.get("refresh_token"),
                google_expires_in=expires_in,
            ),
        )

        redirect_url = construct_redirect_uri(
            str(pending.params.redirect_uri),
            code=mcp_code,
            state=pending.params.state,
        )
        return RedirectResponse(url=redirect_url, status_code=302)

    def _take_pending_authorization(
        self, state_key: Optional[str]
    ) -> Optional[_PendingAuthorization]:
        """Returns (and consumes, in memory mode) the pending authorization."""
        if not state_key:
            return None
        if self._sealer is not None and _is_sealed(state_key):
            data = self._sealer.unseal("state", state_key)
            if data is None:
                return None
            try:
                return _PendingAuthorization(
                    client_id=str(data["cid"]),
                    params=AuthorizationParams.model_validate(data["params"]),
                    created_at=float(data["iat"]),
                )
            except (KeyError, TypeError, ValueError, ValidationError):
                return None
        return self._pending_authorizations.pop(state_key, None)

    async def _exchange_code_with_google(self, code: str) -> dict:
        """Exchanges a Google authorization code for access and refresh tokens."""
        try:
            async with httpx.AsyncClient() as http_client:
                response = await http_client.post(
                    GOOGLE_TOKEN_URL,
                    data={
                        "client_id": self.google_client_id,
                        "client_secret": self.google_client_secret,
                        "code": code,
                        "grant_type": "authorization_code",
                        "redirect_uri": self.callback_url,
                    },
                )
                return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            return {
                "error": "server_error",
                "error_description": f"Upstream Google token exchange failed: {exc}",
            }

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> Optional[GoogleAuthorizationCode]:
        """Loads a pending MCP authorization code."""
        if self._sealer is not None and _is_sealed(authorization_code):
            return self._load_sealed_authorization_code(
                client, authorization_code
            )
        code_obj = self._auth_codes.get(authorization_code)
        if not code_obj or code_obj.client_id != client.client_id:
            return None
        if code_obj.expires_at < time.time():
            self._auth_codes.pop(authorization_code, None)
            return None
        return code_obj

    def _load_sealed_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> Optional[GoogleAuthorizationCode]:
        """Opens a sealed authorization code issued to this client."""
        if _token_subject(authorization_code) in self._used_codes:
            return None
        data = self._sealer.unseal("code", authorization_code)
        if data is None or data.get("cid") != _client_ref(client.client_id):
            return None
        try:
            return GoogleAuthorizationCode(
                code=authorization_code,
                scopes=list(data["scopes"]),
                expires_at=float(data["exp"]),
                client_id=client.client_id,
                code_challenge=data["cc"],
                redirect_uri=data["ru"],
                redirect_uri_provided_explicitly=bool(data["rue"]),
                resource=data.get("res") or self.resource_server_url,
                google_access_token=data["gat"],
                google_refresh_token=data.get("grt"),
                google_expires_in=int(data["gexp"]),
            )
        except (KeyError, TypeError, ValueError, ValidationError):
            return None

    async def exchange_authorization_code(
        self,
        client: OAuthClientInformationFull,
        authorization_code: GoogleAuthorizationCode,
    ) -> OAuthToken:
        """Exchanges the MCP authorization code for the Google OAuth tokens."""
        self._auth_codes.pop(authorization_code.code, None)
        now = int(time.time())
        access_token_str = authorization_code.google_access_token
        expires_in = authorization_code.google_expires_in
        scopes = authorization_code.scopes or list(self.google_scopes)

        if self._sealer is not None:
            _bounded_set(
                self._used_codes, _token_subject(authorization_code.code), True
            )
            return self._issue_sealed_tokens(
                client_id=client.client_id,
                scopes=scopes,
                refresh_scopes=scopes,
                resource=authorization_code.resource
                or self.resource_server_url,
                google_access_token=access_token_str,
                google_expires_in=expires_in,
                google_refresh_token=authorization_code.google_refresh_token,
            )

        _bounded_set(
            self._access_tokens,
            access_token_str,
            AccessToken(
                token=access_token_str,
                client_id=client.client_id,
                scopes=scopes,
                expires_at=now + expires_in,
                resource=authorization_code.resource
                or self.resource_server_url,
                subject=_token_subject(access_token_str),
            ),
        )

        refresh_token_str = authorization_code.google_refresh_token
        if refresh_token_str:
            _bounded_set(
                self._refresh_tokens,
                refresh_token_str,
                RefreshToken(
                    token=refresh_token_str,
                    client_id=client.client_id,
                    scopes=scopes,
                    resource=(
                        authorization_code.resource or self.resource_server_url
                    ),
                ),
            )

        return OAuthToken(
            access_token=access_token_str,
            token_type="Bearer",
            expires_in=expires_in,
            scope=" ".join(scopes),
            refresh_token=refresh_token_str,
        )

    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> Optional[RefreshToken]:
        """Loads a stored or sealed refresh token."""
        if self._sealer is not None and _is_sealed(refresh_token):
            data = self._sealer.unseal("rt", refresh_token)
            if (
                data is None
                or data.get("cid") != _client_ref(client.client_id)
                or not data.get("grt")
            ):
                return None
            try:
                return GoogleRefreshToken(
                    token=refresh_token,
                    client_id=client.client_id,
                    scopes=list(data["scopes"]),
                    expires_at=int(data["exp"]),
                    resource=data.get("res") or self.resource_server_url,
                    google_refresh_token=data["grt"],
                )
            except (KeyError, TypeError, ValueError, ValidationError):
                return None
        token_obj = self._refresh_tokens.get(refresh_token)
        if not token_obj or token_obj.client_id != client.client_id:
            return None
        return token_obj

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: RefreshToken,
        scopes: List[str],
    ) -> OAuthToken:
        """Exchanges a Google refresh token for a fresh Google access token."""
        if scopes and not set(scopes).issubset(set(refresh_token.scopes)):
            raise TokenError(
                error="invalid_scope",
                error_description=(
                    "Requested scopes exceed those granted to the refresh token."
                ),
            )
        google_refresh_token = (
            getattr(refresh_token, "google_refresh_token", None)
            or refresh_token.token
        )
        token_data = await self._refresh_with_google(
            google_refresh_token, scopes
        )

        access_token_str = token_data["access_token"]
        try:
            expires_in = int(
                token_data.get("expires_in", _DEFAULT_TOKEN_TTL_SECONDS)
            )
        except (TypeError, ValueError):
            expires_in = _DEFAULT_TOKEN_TTL_SECONDS
        effective_scopes = scopes or refresh_token.scopes

        if self._sealer is not None and _is_sealed(refresh_token.token):
            return self._issue_sealed_tokens(
                client_id=client.client_id,
                scopes=list(effective_scopes),
                refresh_scopes=list(refresh_token.scopes),
                resource=refresh_token.resource or self.resource_server_url,
                google_access_token=access_token_str,
                google_expires_in=expires_in,
                google_refresh_token=(
                    token_data.get("refresh_token") or google_refresh_token
                ),
            )

        _bounded_set(
            self._access_tokens,
            access_token_str,
            AccessToken(
                token=access_token_str,
                client_id=client.client_id,
                scopes=effective_scopes,
                expires_at=int(time.time()) + expires_in,
                resource=refresh_token.resource or self.resource_server_url,
                subject=_token_subject(access_token_str),
            ),
        )

        returned_refresh_token = (
            token_data.get("refresh_token") or refresh_token.token
        )
        if returned_refresh_token != refresh_token.token:
            self._refresh_tokens.pop(refresh_token.token, None)
            _bounded_set(
                self._refresh_tokens,
                returned_refresh_token,
                RefreshToken(
                    token=returned_refresh_token,
                    client_id=client.client_id,
                    scopes=refresh_token.scopes,
                    resource=(
                        refresh_token.resource or self.resource_server_url
                    ),
                ),
            )

        return OAuthToken(
            access_token=access_token_str,
            token_type="Bearer",
            expires_in=expires_in,
            scope=" ".join(effective_scopes),
            refresh_token=returned_refresh_token,
        )

    async def _refresh_with_google(
        self, google_refresh_token: str, scopes: Optional[List[str]]
    ) -> dict:
        """Uses a Google refresh token to get a new Google access token."""
        form_data = {
            "client_id": self.google_client_id,
            "client_secret": self.google_client_secret,
            "refresh_token": google_refresh_token,
            "grant_type": "refresh_token",
        }
        if scopes:
            form_data["scope"] = " ".join(scopes)

        try:
            async with httpx.AsyncClient() as http_client:
                response = await http_client.post(
                    GOOGLE_TOKEN_URL,
                    data=form_data,
                )
                token_data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise TokenError(
                error="invalid_grant",
                error_description=f"Failed to contact Google token endpoint: {exc}",
            ) from exc

        if (
            not isinstance(token_data, dict)
            or "error" in token_data
            or "access_token" not in token_data
        ):
            raise TokenError(
                error="invalid_grant",
                error_description=(
                    token_data.get(
                        "error_description",
                        "Failed to refresh Google access token.",
                    )
                    if isinstance(token_data, dict)
                    else "Failed to refresh Google access token."
                ),
            )
        return token_data

    @staticmethod
    def _google_cache_key(google_refresh_token: str, scopes: List[str]) -> str:
        """Keys the Google access token cache by refresh token and scopes."""
        material = google_refresh_token + "\n" + " ".join(sorted(scopes))
        return _token_subject(material)

    def _remember_google_access_token(
        self,
        google_refresh_token: str,
        scopes: List[str],
        google_access_token: str,
        google_expires_in: int,
    ) -> None:
        """Caches a Google access token until shortly before it expires."""
        _bounded_set(
            self._google_access_cache,
            self._google_cache_key(google_refresh_token, scopes),
            (
                google_access_token,
                time.time()
                + google_expires_in
                - _GOOGLE_TOKEN_EXPIRY_SKEW_SECONDS,
            ),
        )

    async def _google_access_token_for(
        self, google_refresh_token: str, scopes: List[str]
    ) -> Optional[str]:
        """Returns a valid Google access token, refreshing it with Google if needed."""
        key = self._google_cache_key(google_refresh_token, scopes)
        cached = self._google_access_cache.get(key)
        if cached is not None and cached[1] > time.time():
            return cached[0]
        async with self._google_refresh_lock:
            cached = self._google_access_cache.get(key)
            if cached is not None and cached[1] > time.time():
                return cached[0]
            try:
                token_data = await self._refresh_with_google(
                    google_refresh_token, scopes
                )
            except TokenError:
                self._google_access_cache.pop(key, None)
                return None
            try:
                expires_in = int(
                    token_data.get("expires_in", _DEFAULT_TOKEN_TTL_SECONDS)
                )
            except (TypeError, ValueError):
                expires_in = _DEFAULT_TOKEN_TTL_SECONDS
            self._remember_google_access_token(
                google_refresh_token,
                scopes,
                token_data["access_token"],
                expires_in,
            )
            return token_data["access_token"]

    def _issue_sealed_tokens(
        self,
        client_id: str,
        scopes: List[str],
        refresh_scopes: List[str],
        resource: str,
        google_access_token: str,
        google_expires_in: int,
        google_refresh_token: Optional[str],
    ) -> OAuthToken:
        """Issues sealed MCP access and refresh tokens wrapping Google tokens."""
        now = int(time.time())
        ref = _client_ref(client_id)
        if not google_refresh_token:
            # Without a Google refresh token the session can't outlive the
            # Google access token, so seal that token with its own expiry.
            access_token = self._sealer.seal(
                "at",
                {
                    "cid": ref,
                    "scopes": scopes,
                    "exp": now + google_expires_in,
                    "res": resource,
                    "gat": google_access_token,
                },
            )
            return OAuthToken(
                access_token=access_token,
                token_type="Bearer",
                expires_in=google_expires_in,
                scope=" ".join(scopes),
            )

        self._remember_google_access_token(
            google_refresh_token, scopes, google_access_token, google_expires_in
        )
        access_token = self._sealer.seal(
            "at",
            {
                "cid": ref,
                "scopes": scopes,
                "exp": now + _SEALED_ACCESS_TOKEN_TTL_SECONDS,
                "res": resource,
                "grt": google_refresh_token,
            },
        )
        refresh_token = self._sealer.seal(
            "rt",
            {
                "cid": ref,
                "scopes": refresh_scopes,
                "exp": now + _SEALED_REFRESH_TOKEN_TTL_SECONDS,
                "res": resource,
                "grt": google_refresh_token,
            },
        )
        return OAuthToken(
            access_token=access_token,
            token_type="Bearer",
            expires_in=_SEALED_ACCESS_TOKEN_TTL_SECONDS,
            scope=" ".join(scopes),
            refresh_token=refresh_token,
        )

    async def _load_sealed_access_token(
        self, token: str
    ) -> Optional[AccessToken]:
        """Opens a sealed access token and resolves its Google access token."""
        data = self._sealer.unseal("at", token)
        if data is None:
            return None
        try:
            scopes = [str(s) for s in data["scopes"]]
            expires_at = int(data["exp"])
            client_ref = str(data["cid"])
        except (KeyError, TypeError, ValueError):
            return None
        google_refresh_token = data.get("grt")
        if google_refresh_token:
            google_access_token = await self._google_access_token_for(
                google_refresh_token, scopes
            )
            subject = _token_subject(google_refresh_token)
        else:
            google_access_token = data.get("gat")
            subject = _token_subject(google_access_token or token)
        if not google_access_token:
            return None
        # token carries the Google access token: tools call Google with it.
        return AccessToken(
            token=google_access_token,
            client_id=client_ref,
            scopes=scopes,
            expires_at=expires_at,
            resource=data.get("res") or self.resource_server_url,
            subject=subject,
        )

    async def _introspect_google_token(
        self, token: str
    ) -> Optional[AccessToken]:
        """Verifies a Google OAuth access token via Google's tokeninfo endpoint."""
        try:
            async with httpx.AsyncClient() as http_client:
                response = await http_client.post(
                    GOOGLE_TOKENINFO_URL,
                    data={"access_token": token},
                )
                if response.status_code != 200:
                    return None
                data = response.json()
                expires_in = int(data.get("expires_in", 0))
        except (httpx.HTTPError, TypeError, ValueError):
            return None

        if expires_in <= 0:
            return None

        # Prevent confused-deputy attacks by ensuring the token was issued for
        # this server's configured Google OAuth Client ID.
        if self.google_client_id not in (data.get("aud"), data.get("azp")):
            return None

        token_scopes = str(data.get("scope", "")).split()
        subject = data.get("sub") or _token_subject(token)
        access_token = AccessToken(
            token=token,
            client_id=self.google_client_id,
            scopes=token_scopes,
            expires_at=int(time.time()) + expires_in,
            resource=self.resource_server_url,
            subject=subject,
        )
        _bounded_set(self._access_tokens, token, access_token)
        return access_token

    async def load_access_token(self, token: str) -> Optional[AccessToken]:
        """Loads and validates an access token from cache or Google tokeninfo."""
        if not token:
            return None
        if self._sealer is not None and _is_sealed(token):
            return await self._load_sealed_access_token(token)
        token_obj = self._access_tokens.get(token)
        if token_obj is not None:
            if token_obj.expires_at and token_obj.expires_at < int(time.time()):
                self._access_tokens.pop(token, None)
                return None
            return token_obj
        return await self._introspect_google_token(token)

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        """Revokes an access or refresh token locally and with Google."""
        google_token = token.token
        if isinstance(token, AccessToken):
            self._access_tokens.pop(token.token, None)
        elif isinstance(token, RefreshToken):
            self._refresh_tokens.pop(token.token, None)
            google_token = (
                getattr(token, "google_refresh_token", None) or token.token
            )
        # Revoking at Google ends the grant, so cached Google tokens are dead.
        self._google_access_cache.clear()

        try:
            async with httpx.AsyncClient() as http_client:
                await http_client.post(
                    GOOGLE_REVOKE_URL,
                    data={"token": google_token},
                )
        except httpx.HTTPError:
            pass


def build_oauth_components(
    provider: GoogleOAuthProvider,
) -> Tuple[AuthSettings, TokenVerifier, List[Route]]:
    """Builds AuthSettings, TokenVerifier, and custom callback route for Server."""
    auth_settings = AuthSettings(
        issuer_url=AnyHttpUrl(provider.issuer_url),
        resource_server_url=AnyHttpUrl(provider.resource_server_url),
        validate_token_resource=False,
        client_registration_options=ClientRegistrationOptions(
            enabled=True,
            valid_scopes=provider.google_scopes,
            default_scopes=provider.google_scopes,
        ),
        revocation_options=RevocationOptions(enabled=True),
        required_scopes=provider.google_scopes,
    )
    verifier = ProviderTokenVerifier(provider)
    routes = [
        Route(
            OAUTH_CALLBACK_PATH,
            endpoint=provider.handle_oauth_callback,
            methods=["GET"],
        )
    ]
    return auth_settings, verifier, routes
