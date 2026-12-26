"""Serve the local workbench using only the Python standard library."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser


class WorkbenchServer(ThreadingHTTPServer):
    # Each browser tab requests its modules, stylesheets and samples concurrently.
    request_queue_size = 64


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    address = ("127.0.0.1", 8765)
    root = Path(__file__).resolve().parents[1] / "web"
    handler = partial(SimpleHTTPRequestHandler, directory=root)
    with WorkbenchServer(address, handler) as server:
        url = f"http://{address[0]}:{address[1]}/"
        print(f"LumaLUT 已启动 · {url} · Ctrl+C 停止", flush=True)
        if args.open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
