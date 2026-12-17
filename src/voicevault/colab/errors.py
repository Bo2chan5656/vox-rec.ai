"""Colab errors (design §13.3; owner: 基盤).

Messages are Japanese (they reach the user through job errors, notifications and the UI).

- :class:`ColabError`: a step failure (retried up to ``MAX_ATTEMPTS`` like any other failure)
- :class:`ColabUnavailable`: Colab cannot be used right now (no CLI, login needed, no GPU, no
  compute units) -> the job waits (``waiting_colab``) or falls back to local
- :class:`ColabAuthRequired`: the CLI is waiting for a Google login
- :class:`RemoteError`: an exception on the VM; ``remote_traceback`` holds the remote traceback
  (never any transcript text or secrets)
"""

from __future__ import annotations


class ColabError(RuntimeError):
    """Something went wrong with Colab (Japanese message)."""

    def __init__(self, message: str = "Colab での処理に失敗しました") -> None:
        super().__init__(message)


class ColabUnavailable(ColabError):
    """Colab cannot be used right now; wait for it or process locally."""

    def __init__(self, message: str = "今は Colab を使えません") -> None:
        super().__init__(message)


class ColabAuthRequired(ColabUnavailable):
    """The Colab CLI needs a Google login."""

    def __init__(
        self, message: str = "Colab CLI のログインが必要です（ターミナルで colab を実行してログインしてください）"
    ) -> None:
        super().__init__(message)


class RemoteError(ColabError):
    """An exception raised on the Colab VM."""

    def __init__(self, message: str = "Colab の VM 上でエラーが起きました", *, remote_traceback: str = "") -> None:
        super().__init__(message)
        self.remote_traceback = remote_traceback
