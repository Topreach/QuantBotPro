"""
TOTP Manager
============
Time-based One-Time Password (TOTP) implementation for two-factor authentication.
Compatible with Google Authenticator, Authy, and any standard TOTP app.

Uses HMAC-SHA1 as per RFC 6238. No external dependencies required.
"""

import base64
import hashlib
import hmac
import logging
import struct
import time
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Default TOTP configuration
TOTP_DIGITS = 6          # Number of digits in the OTP
TOTP_PERIOD = 30         # Time step in seconds
TOTP_ALGORITHM = "SHA1"  # HMAC algorithm
TOTP_ISSUER = "QuantBot Pro"  # Default issuer name shown in authenticator app


def _generate_secret(length: int = 20) -> str:
    """
    Generate a random base32-encoded secret key.

    Args:
        length: Number of random bytes (default 20 = 160 bits, standard for TOTP)

    Returns:
        Base32-encoded secret string (without padding)
    """
    random_bytes = hashlib.sha256(
        str(time.time_ns()).encode("utf-8")
        + str(hashlib.sha256(str(time.time_ns()).encode("utf-8")).hexdigest()).encode("utf-8")
    ).digest()[:length]
    # Use base32 encoding (standard for TOTP secrets)
    secret = base64.b32encode(random_bytes).decode("utf-8").rstrip("=")
    return secret


def _hotp(secret: str, counter: int, digits: int = TOTP_DIGITS) -> str:
    """
    Generate an HMAC-based One-Time Password (HOTP) per RFC 4226.

    Args:
        secret: Base32-encoded secret key
        counter: 8-byte counter value (as integer)
        digits: Number of digits to output (default 6)

    Returns:
        Numeric OTP string of specified length
    """
    # Decode the base32 secret
    try:
        # Add padding if needed
        padding = 8 - (len(secret) % 8)
        if padding != 8:
            secret_padded = secret + "=" * padding
        else:
            secret_padded = secret
        key = base64.b32decode(secret_padded)
    except Exception as e:
        logger.error(f"Failed to decode TOTP secret: {e}")
        raise ValueError("Invalid TOTP secret")

    # Pack counter as 8-byte big-endian
    counter_bytes = struct.pack(">Q", counter)

    # Compute HMAC-SHA1
    hmac_result = hmac.new(key, counter_bytes, hashlib.sha1).digest()

    # Dynamic truncation (RFC 4226 Section 5.3)
    offset = hmac_result[-1] & 0x0F
    truncated = struct.unpack(">I", hmac_result[offset : offset + 4])[0] & 0x7FFFFFFF

    # Reduce to desired number of digits
    otp = truncated % (10 ** digits)

    return str(otp).zfill(digits)


def _timecode(for_time: Optional[float] = None, period: int = TOTP_PERIOD) -> int:
    """
    Compute the TOTP time code for a given time.

    Args:
        for_time: Unix timestamp (default: current time)
        period: Time step in seconds (default: 30)

    Returns:
        Integer time counter value
    """
    if for_time is None:
        for_time = time.time()
    return int(for_time) // period


def generate_totp(
    secret: str,
    for_time: Optional[float] = None,
    digits: int = TOTP_DIGITS,
    period: int = TOTP_PERIOD,
) -> str:
    """
    Generate a TOTP code for the given secret and time.

    Args:
        secret: Base32-encoded secret key
        for_time: Unix timestamp (default: current time)
        digits: Number of digits (default: 6)
        period: Time step in seconds (default: 30)

    Returns:
        TOTP code as a string
    """
    counter = _timecode(for_time, period)
    return _hotp(secret, counter, digits)


def verify_totp(
    secret: str,
    code: str,
    for_time: Optional[float] = None,
    digits: int = TOTP_DIGITS,
    period: int = TOTP_PERIOD,
    window: int = 1,
) -> bool:
    """
    Verify a TOTP code against the secret.

    Uses a window of +/- `window` time steps to account for clock drift.

    Args:
        secret: Base32-encoded secret key
        code: The TOTP code to verify (as string)
        for_time: Unix timestamp (default: current time)
        digits: Number of digits (default: 6)
        period: Time step in seconds (default: 30)
        window: Number of time steps to check on each side (default: 1)

    Returns:
        True if the code is valid, False otherwise
    """
    if for_time is None:
        for_time = time.time()

    # Normalize code: strip whitespace, ensure digits only
    code = code.strip()
    if not code.isdigit() or len(code) != digits:
        return False

    counter = _timecode(for_time, period)

    # Check current, previous, and next time steps
    for offset in range(-window, window + 1):
        expected = _hotp(secret, counter + offset, digits)
        if hmac.compare_digest(expected, code):
            return True

    return False


def generate_totp_secret() -> str:
    """
    Generate a new TOTP secret key.

    Returns:
        Base32-encoded secret string
    """
    return _generate_secret(20)


def generate_totp_uri(
    secret: str,
    email: str,
    issuer: str = TOTP_ISSUER,
) -> str:
    """
    Generate a TOTP provisioning URI (otpauth://) for QR code generation.

    Compatible with Google Authenticator, Authy, and other TOTP apps.

    Args:
        secret: Base32-encoded secret key
        email: User's email (used as the account name)
        issuer: Issuer name shown in the authenticator app

    Returns:
        otpauth:// URI string
    """
    import urllib.parse

    params = {
        "secret": secret,
        "issuer": issuer,
        "algorithm": TOTP_ALGORITHM,
        "digits": str(TOTP_DIGITS),
        "period": str(TOTP_PERIOD),
    }
    query_string = urllib.parse.urlencode(params)
    label = urllib.parse.quote(f"{issuer}:{email}", safe="")
    return f"otpauth://totp/{label}?{query_string}"


def generate_backup_codes(count: int = 8) -> list:
    """
    Generate one-time backup codes for account recovery.

    Each code is a 10-character alphanumeric string.

    Args:
        count: Number of backup codes to generate (default: 8)

    Returns:
        List of backup code strings
    """
    import secrets
    import string

    codes = []
    alphabet = string.ascii_uppercase + string.digits
    for _ in range(count):
        code = "".join(secrets.choice(alphabet) for _ in range(10))
        # Format as XXXXX-XXXXX for readability
        formatted = f"{code[:5]}-{code[5:]}"
        codes.append(formatted)
    return codes


class TOTPManager:
    """
    Manages TOTP-based two-factor authentication for users.

    Handles secret generation, verification, and provisioning URI creation.
    This class is stateless — all state is stored in the user profile.
    """

    def __init__(
        self,
        digits: int = TOTP_DIGITS,
        period: int = TOTP_PERIOD,
        window: int = 1,
        issuer: str = TOTP_ISSUER,
    ):
        """
        Initialize the TOTP manager.

        Args:
            digits: Number of digits in the OTP (default: 6)
            period: Time step in seconds (default: 30)
            window: Clock drift tolerance in time steps (default: 1)
            issuer: Issuer name for provisioning URI
        """
        self.digits = digits
        self.period = period
        self.window = window
        self.issuer = issuer

    def generate_secret(self) -> str:
        """Generate a new TOTP secret key."""
        return generate_totp_secret()

    def generate_provisioning_uri(self, secret: str, email: str) -> str:
        """Generate an otpauth:// URI for QR code provisioning."""
        return generate_totp_uri(secret, email, self.issuer)

    def generate_backup_codes(self, count: int = 8) -> list:
        """Generate one-time backup codes."""
        return generate_backup_codes(count)

    def verify_code(self, secret: str, code: str) -> bool:
        """
        Verify a TOTP code against the secret.

        Args:
            secret: Base32-encoded secret key
            code: The 6-digit TOTP code to verify

        Returns:
            True if valid, False otherwise
        """
        return verify_totp(
            secret=secret,
            code=code,
            digits=self.digits,
            period=self.period,
            window=self.window,
        )

    def verify_backup_code(self, code: str, stored_codes: list) -> Tuple[bool, list]:
        """
        Verify a backup code and remove it if valid (one-time use).

        Args:
            code: The backup code to verify
            stored_codes: List of valid backup codes

        Returns:
            Tuple of (is_valid, updated_codes_list)
        """
        code = code.strip().upper()
        if code in stored_codes:
            updated = [c for c in stored_codes if c != code]
            return True, updated
        return False, stored_codes

    def get_status(self) -> Dict[str, object]:
        """Return the TOTP manager configuration status."""
        return {
            "digits": self.digits,
            "period": self.period,
            "window": self.window,
            "issuer": self.issuer,
            "algorithm": TOTP_ALGORITHM,
        }
