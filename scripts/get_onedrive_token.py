"""Acquire a OneDrive refresh token for Mojo using MSAL's supported token cache.

The refresh token is NOT printed to stdout. It is written to a user-profile-local
temporary file so automation can set the Render secret without exposing it in logs.
After the Render environment variable is updated, delete the file.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from msal import PublicClientApplication, SerializableTokenCache, TokenCache

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")

CLIENT_ID = (os.getenv("ONEDRIVE_CLIENT_ID") or "c215cb27-ffba-47c2-8f32-7c3dec27edf5").strip()
ACCOUNT = "xaheeru23@gmail.com"
AUTHORITY = "https://login.microsoftonline.com/consumers"
SCOPES = ["Files.ReadWrite", "User.Read"]


def _latest_refresh_token(cache: Any, home_account_id: str) -> str:
    """Return the newest refresh token for the signed-in account from MSAL's cache."""
    entries = list(
        cache.find(
            TokenCache.CredentialType.REFRESH_TOKEN,
            query={"home_account_id": home_account_id},
        )
    )
    entries = [entry for entry in entries if entry.get("secret")]
    if not entries:
        raise RuntimeError(
            "MSAL completed sign-in but its cache contains no refresh token. "
            "Confirm Files.ReadWrite consent and that offline access is allowed."
        )

    def cached_at(entry: dict[str, Any]) -> int:
        try:
            return int(entry.get("cached_at") or 0)
        except (TypeError, ValueError):
            return 0

    return max(entries, key=cached_at)["secret"]


def _output_path() -> Path:
    override = os.getenv("ONEDRIVE_TOKEN_OUTPUT_FILE")
    if override:
        return Path(override).expanduser()
    local_app_data = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return local_app_data / "MojoAgent" / "secrets" / "onedrive_refresh_token.txt"


def main() -> int:
    if not CLIENT_ID:
        print("Missing ONEDRIVE_CLIENT_ID. Check the repository .env file.")
        return 2

    cache = SerializableTokenCache()
    app = PublicClientApplication(
        CLIENT_ID,
        authority=AUTHORITY,
        token_cache=cache,
    )

    print(f"A browser window will open. Sign in with {ACCOUNT}.")
    result = app.acquire_token_interactive(
        scopes=SCOPES,
        prompt="select_account",
        login_hint=ACCOUNT,
    )
    if "access_token" not in result:
        print("Microsoft sign-in failed.")
        print("Error:", result.get("error") or "unknown_error")
        if result.get("error_description"):
            print("Details:", result["error_description"][:500])
        return 1

    matches = [
        account
        for account in app.get_accounts()
        if (account.get("username") or "").casefold() == ACCOUNT.casefold()
    ]
    if len(matches) != 1:
        usernames = [account.get("username") or "(username unavailable)" for account in app.get_accounts()]
        print(f"Expected exactly one signed-in account matching {ACCOUNT}; found {len(matches)}.")
        print("Accounts in MSAL cache:", ", ".join(usernames) or "(none)")
        return 2

    try:
        refresh_token = _latest_refresh_token(cache, matches[0]["home_account_id"])
    except (KeyError, RuntimeError) as exc:
        print("Could not extract the OneDrive refresh token:", str(exc))
        return 1

    output = _output_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output.with_name(output.name + ".tmp")
    try:
        temp_output.write_text(refresh_token, encoding="utf-8")
        try:
            os.chmod(temp_output, 0o600)
        except OSError:
            pass  # Windows permissions are inherited from the user-profile directory.
        os.replace(temp_output, output)
    except OSError as exc:
        try:
            temp_output.unlink(missing_ok=True)
        except OSError:
            pass
        print("Could not write the refresh token to the local output file:", str(exc))
        return 1

    print("SUCCESS: OneDrive authorization completed for the expected Microsoft account.")
    print("The current refresh token was extracted from the MSAL cache and saved locally.")
    print("Output file:", output)
    print("Do not share this file. Delete it after updating Render's ONEDRIVE_REFRESH_TOKEN.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
