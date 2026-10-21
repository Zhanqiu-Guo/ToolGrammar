"""Put the repo root on sys.path so scripts run without `pip install -e .`."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
