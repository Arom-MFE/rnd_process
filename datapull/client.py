"""ThetaData clients: one for option data, one for index data, keys from .env."""
import collections
import functools
import logging
import threading
import time
from pathlib import Path

import grpc
import httpx
import pandas as pd
from dotenv import dotenv_values
from thetadata import ThetaClient
from thetadata.errors import AuthenticationError, NoDataFoundError

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
KEY_VARIABLES = {"options": "THETADATA_OPTIONS_API_KEY", "index": "THETADATA_INDEX_API_KEY"}
# seconds to wait before each retry, by gRPC code; a failure after the last wait ends the run
RETRY_WAITS_SECONDS = {
    # gRPC documents these as temporary conditions that a retry with backoff can clear
    grpc.StatusCode.UNAVAILABLE: (2, 4, 8),
    grpc.StatusCode.DEADLINE_EXCEEDED: (2, 4, 8),
    # the server is rate limiting, so give it longer
    grpc.StatusCode.RESOURCE_EXHAUSTED: (10, 30, 60),
}
# a wrong key or a missing subscription fails every later call the same way
STOP_CODES = {grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.PERMISSION_DENIED}

# the library logs the whole login response at INFO on thetadata.client, a child of this logger
logging.getLogger("thetadata").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
# held while a client is built, so workers making their first call together log in once per asset
_CLIENT_LOCK = threading.Lock()


class StopPull(Exception):
    """Auth, permission or connection failure: the run cannot go on."""


class CallError(Exception):
    """One call failed in a way that does not stop the run."""


@functools.cache
def _keys() -> dict[str, str]:
    """Both API keys from .env at the repo root, by asset."""
    if not ENV_FILE.is_file():
        raise FileNotFoundError(f"{ENV_FILE} not found; it must set {' and '.join(KEY_VARIABLES.values())}")
    values = dotenv_values(ENV_FILE)
    keys = {}
    for asset, variable in KEY_VARIABLES.items():
        key = values.get(variable)
        # an empty key would make the library fall back to THETADATA_API_KEY from the environment
        if not key or not key.strip():
            raise ValueError(f"{variable} is missing or empty in {ENV_FILE}")
        keys[asset] = key
    return keys


def _hide_keys(text: str) -> str:
    """text with any API key blanked out, so no message can carry one."""
    for key in _keys().values():
        text = text.replace(key, "<api key>")
    return text


def _client(asset: str) -> ThetaClient:
    """The logged-in client for asset, built on first use and reused."""
    # one client serves every worker: its calls only read the instance, and its gRPC channel is thread-safe
    with _CLIENT_LOCK:
        return _logged_in_client(asset)


@functools.cache
def _logged_in_client(asset: str) -> ThetaClient:
    """Log in with the asset's key and build its client; called only by _client, under _CLIENT_LOCK."""
    if asset not in KEY_VARIABLES:
        raise ValueError(f"asset must be one of {sorted(KEY_VARIABLES)}, got {asset!r}")
    try:
        return ThetaClient(api_key=_keys()[asset], dataframe_type="pandas")
    except AuthenticationError as error:
        raise StopPull(f"login with {KEY_VARIABLES[asset]} failed: {_hide_keys(str(error))}") from None
    except httpx.HTTPError as error:
        raise StopPull(f"could not reach the ThetaData login server: {_hide_keys(str(error))}") from None


def _describe(method: str, kwargs: dict) -> str:
    """method(name=value, ...) for messages."""
    return f"{method}({', '.join(f'{name}={value!r}' for name, value in kwargs.items())})"


def _wait_or_raise(error: grpc.RpcError, described: str, retries_done: int) -> int:
    """Seconds to wait before the next try; raises StopPull or CallError when there is none."""
    code, details = error.code(), _hide_keys(str(error.details()))
    if code in STOP_CODES:
        raise StopPull(f"{described} was refused: {code.name}: {details}") from None
    waits = RETRY_WAITS_SECONDS.get(code)
    if waits is None:
        raise CallError(f"{described} failed: {code.name}: {details}") from None
    if retries_done >= len(waits):
        raise StopPull(f"{described} still failing after {len(waits)} retries: {code.name}: {details}") from None
    return waits[retries_done]


def call(asset: str, method: str, kwargs: dict) -> pd.DataFrame:
    """Run method on the asset's client; an empty DataFrame means the vendor has no data."""
    client = _client(asset)
    if method.startswith("_") or not callable(getattr(ThetaClient, method, None)):
        raise CallError(f"{method} is not a ThetaClient method")
    described = _describe(method, kwargs)
    # counted per code, so the loop ends once any code has used up its waits
    retries_done = collections.Counter()
    while True:
        try:
            result = getattr(client, method)(**kwargs)
        except NoDataFoundError:
            # the library's name for gRPC NOT_FOUND
            return pd.DataFrame()
        except grpc.RpcError as error:
            code = error.code()
            wait_seconds = _wait_or_raise(error, described, retries_done[code])
            retries_done[code] += 1
            logger.warning("%s: %s; retry %d in %s s", described, code.name, retries_done[code], wait_seconds)
            time.sleep(wait_seconds)
            continue
        except Exception as error:
            raise CallError(f"{described} failed: {type(error).__name__}: {_hide_keys(str(error))}") from error
        if not isinstance(result, pd.DataFrame):
            raise CallError(f"{described} returned {type(result).__name__}, expected a pandas DataFrame")
        return result
