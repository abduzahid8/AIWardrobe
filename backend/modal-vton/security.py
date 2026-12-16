import hashlib
import hmac
import re
import threading
import time
import uuid

SIGNATURE_RE = re.compile(r"^[0-9a-f]{64}$")
NONCE_RE = re.compile(r"^[a-f0-9-]{36}$")


class AuthenticationError(ValueError):
    pass


class ReplayWindow:
    def __init__(self, max_entries=4096):
        self._seen = {}
        self._lock = threading.Lock()
        self._max_entries = max_entries

    def accept(self, nonce, now, window_seconds):
        with self._lock:
            expired = [key for key, expiry in self._seen.items() if expiry < now]
            for key in expired:
                del self._seen[key]
            if nonce in self._seen:
                return False
            if len(self._seen) >= self._max_entries:
                return False
            self._seen[nonce] = now + window_seconds
            return True


def signature_for(secret, timestamp, nonce, body):
    message = str(timestamp).encode() + b"." + nonce.encode() + b"." + body
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


def verify_request(secret, timestamp, nonce, signature, body, replay_window, now=None, window_seconds=300):
    now = int(time.time()) if now is None else int(now)
    if not secret:
        raise AuthenticationError("Modal shared secret is not configured")
    if not isinstance(timestamp, str) or not re.fullmatch(r"[0-9]{10}", timestamp):
        raise AuthenticationError("Invalid request timestamp")
    if abs(now - int(timestamp)) > window_seconds:
        raise AuthenticationError("Request timestamp is outside the replay window")
    if not isinstance(nonce, str) or not NONCE_RE.fullmatch(nonce):
        raise AuthenticationError("Invalid request nonce")
    try:
        uuid.UUID(nonce)
    except ValueError as exc:
        raise AuthenticationError("Invalid request nonce") from exc
    if not isinstance(signature, str) or not SIGNATURE_RE.fullmatch(signature):
        raise AuthenticationError("Invalid request signature")
    expected = signature_for(secret, timestamp, nonce, body)
    if not hmac.compare_digest(expected, signature):
        raise AuthenticationError("Invalid request signature")
    if not replay_window.accept(nonce, now, window_seconds + max(0, int(timestamp) - now)):
        raise AuthenticationError("Request nonce has already been used")
    return True
