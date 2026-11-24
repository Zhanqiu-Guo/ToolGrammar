"""Put the repo root on sys.path so scripts run without `pip install -e .`.

``TOOLGRAMMAR_ROOT`` selects another checkout of the package instead, which is how the benchmark
scripts of this version measure an older version of the engine (``run_final.sh``, stage ``before``).
"""
import gc
import os
import sys

sys.path.insert(0, os.environ.get("TOOLGRAMMAR_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def settle_gc() -> None:
    """Call before a timed stream or cell: collect garbage, then freeze the survivors.

    A full collection of the interpreter scans every tracked object. With a tokenizer, torch and
    transformers loaded that is about 300,000 objects and 50 ms, whichever engine runs, and an
    engine that allocates Python objects triggers one every few hundred requests. After
    ``gc.freeze()`` a collection only scans objects created since, that is the objects of the
    engine under test, which is also what a server does after loading its model. The collector
    stays enabled.
    """
    gc.collect()
    gc.freeze()
