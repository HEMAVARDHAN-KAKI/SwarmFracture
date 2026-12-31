"""Backwards-compatible entry point re-exporting the packaged dashboard app."""

from swarmfracture.dashboard.app import app

__all__ = ["app"]
