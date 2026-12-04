"""Precompute MiniLM embeddings of all records (run after changing fleetiq/data.py).

    python3 scripts/build_embeddings.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fleetiq.vectors import STORE_PATH, save_record_vectors  # noqa: E402

if __name__ == "__main__":
    save_record_vectors()
    print("Saved", STORE_PATH)
