"""Allow ``python -m voicevault`` (used by jobs.spawn and launchd agents)."""

from voicevault.cli import main

if __name__ == "__main__":
    main()
