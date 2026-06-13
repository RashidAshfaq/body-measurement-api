"""Pytest configuration: ensure DATABASE_URL is set before app modules load."""
import os

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_app.db")
