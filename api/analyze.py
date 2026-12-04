"""Vercel serverless function: POST /api/analyze  - classify, extract entities, resolve ambiguity and triage text.

All logic lives in the fleetiq package (see fleetiq/routes.py). This file only
connects the URL to it.
"""
import os
import sys

# Make the project root importable so the shared fleetiq package can be found.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fleetiq.http_utils import JsonApiHandler  # noqa: E402


class handler(JsonApiHandler):  # Vercel looks for a class named "handler"
    route_path = "/api/analyze"
