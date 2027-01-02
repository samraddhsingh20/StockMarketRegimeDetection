"""The recorder against a stand-in for Delta's feed: real TLS WebSocket, made-up prices."""

import json
import os
import ssl
import struct
import subprocess
import threading
import time
from pathlib import Path

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

BUILD = Path(os.environ.get("DESK_BUILD", "build")).resolve()
QUOTE, TRADE, INDEX, GAP = range(4)


@pytest.fixture
def feed(tmp_path):
    key, crt = tmp_path / "key.pem", tmp_path / "crt.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            key,
            "-out",
            crt,
            "-days",
            "2",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=DNS:localhost",
        ],
        check=True,
        capture_output=True,
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(crt, key)
    got = []

    def talk(ws):
        k = len(got)
        got.append([ws.recv(), ws.recv()])
        try:
            quote(ws, "1.01", 5)
            quote(ws, "1.01", 5)  # nothing new
            quote(ws, "1.01", 50)  # the size changed
            if k == 0:
                return  # hangs up
            ws.send("not json")
            ws.send(
                json.dumps({"type": "trades", "sy": "AUSD", "p": "1.01", "s": 2, "r": "m", "t": 1})
            )
            ws.send(json.dumps({"type": "spot_price", "sy": ".DEA", "p": "1.005"}))
            time.sleep(10)
        except ConnectionClosed:
            pass

    server = serve(talk, "localhost", 0, ssl=context, compression=None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"wss://localhost:{server.socket.getsockname()[1]}/", crt, got
    server.shutdown()


def quote(ws, ask, size):
    ws.send(
        json.dumps(
            {
                "type": "ob_l1",
                "sy": "AUSD",
                "bp": "1.00",
                "bs": "7",
                "ap": ask,
                "as": str(size),
                "ts": int(time.time() * 1e6),
            }
        )
    )


def records(path):
    data = path.read_bytes()
    return [
        struct.unpack_from("<qqqqIIHBb4x", data, at) for at in range(12 + 48, len(data), 48)
    ]  # after one product


def test_records_and_reconnects(feed, tmp_path):
    url, crt, got = feed
    products, tape = tmp_path / "products.csv", tmp_path / "tape"
    products.write_text("symbol,index,tick,lot\nAUSD,.DEA,0.01,1\n")
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("https_proxy", "all_proxy")} | {
        "SSL_CERT_FILE": str(crt)
    }
    run = subprocess.run(
        [BUILD / "record", products, tape, "--url", url, "--seconds", "4"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    assert len(got) == 2 and "heartbeat" in got[0][0]
    channels = {c["name"]: c["symbols"] for c in json.loads(got[1][1])["payload"]["channels"]}
    assert channels == {"ob_l1": ["AUSD"], "trades": ["AUSD"], "spot_price": [".DEA"]}
    kinds = [r[7] for r in records(tape)]
    assert kinds == [GAP, QUOTE, QUOTE, GAP, QUOTE, QUOTE, TRADE, INDEX]
    trade = records(tape)[6]
    assert trade[2] == 10_100_000_000 and trade[4] == 2 and trade[8] == -1
    assert "1 skipped, 1 gaps" in run.stdout
