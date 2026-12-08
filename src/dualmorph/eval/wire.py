"""Messages between our evaluator (py3.12, numpy 2) and the RoboTwin simulator server (py3.11, numpy 1.26).

A message is a dict of JSON values and numpy arrays. Arrays travel as .npy bytes, never pickles, so the two
numpy versions cannot disagree. Imports numpy only: the RoboTwin env loads this file by path.
"""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np


def send(conn: Any, msg: dict[str, Any]) -> None:
    arrays = {k: v for k, v in msg.items() if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in msg.items() if k not in arrays}
    conn.send_bytes(json.dumps({"meta": meta, "arrays": list(arrays)}).encode())
    for v in arrays.values():
        buf = io.BytesIO()
        np.save(buf, v, allow_pickle=False)
        conn.send_bytes(buf.getvalue())


def recv(conn: Any) -> dict[str, Any]:
    head = json.loads(conn.recv_bytes())
    msg = dict(head["meta"])
    for k in head["arrays"]:
        msg[k] = np.load(io.BytesIO(conn.recv_bytes()), allow_pickle=False)
    return msg
