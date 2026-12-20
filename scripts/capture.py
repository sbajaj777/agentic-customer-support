"""Capture a rendered local portal using an existing Chrome debug session."""

import asyncio
import base64
import json
import os
from itertools import count

import httpx
from tornado.websocket import websocket_connect

from support.db import ROOT


async def capture():
    async with httpx.AsyncClient() as client:
        debug_port = int(os.getenv("CAPTURE_DEBUG_PORT", "9222"))
        tabs = (await client.get(f"http://127.0.0.1:{debug_port}/json/list")).json()
    portal = os.getenv("CAPTURE_PORTAL", "http://127.0.0.1:8501")
    tab = next(tab for tab in tabs if tab["type"] == "page" and tab["url"].startswith(portal))
    socket = await websocket_connect(tab["webSocketDebuggerUrl"], max_message_size=20_000_000)
    identifiers = count(1)

    async def call(method, params=None):
        identifier = next(identifiers)
        await socket.write_message(json.dumps({"id": identifier, "method": method, "params": params or {}}))
        while True:
            response = json.loads(await socket.read_message())
            if response.get("id") == identifier:
                if "error" in response:
                    raise RuntimeError(response["error"])
                return response["result"]

    async def rendered(text):
        for _ in range(60):
            result = await call("Runtime.evaluate", {"expression": f"document.body.innerText.includes({json.dumps(text)})", "returnByValue": True})
            if result["result"].get("value"):
                return
            await asyncio.sleep(0.5)
        visible = await call("Runtime.evaluate", {"expression": "document.body.innerText", "returnByValue": True})
        raise TimeoutError(f"{text}: {visible['result'].get('value', '')}")

    try:
        await rendered("Agent activity")
        await call("Runtime.evaluate", {"expression": "Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Track order #1')).click()"})
        await rendered("Order #1 is")
        shot = await call("Page.captureScreenshot", {"format": "png"})
        (ROOT / "docs" / "portal.png").write_bytes(base64.b64decode(shot["data"]))
    finally:
        socket.close()


if __name__ == "__main__":
    asyncio.run(capture())

