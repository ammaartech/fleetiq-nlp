"""Local development API server: serves every /api route from one process.

    python3 dev_server.py          # http://127.0.0.1:8000

Vite (npm run dev) proxies /api requests here, so the frontend behaves exactly as on Vercel.
"""
import logging
from http.server import ThreadingHTTPServer

from fleetiq.http_utils import JsonApiHandler

HOST, PORT = "127.0.0.1", 8000  # bound to localhost only

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server = ThreadingHTTPServer((HOST, PORT), JsonApiHandler)
    logging.info("FleetIQ API running on http://%s:%d", HOST, PORT)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
