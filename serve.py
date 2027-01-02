"""API server entry point: python serve.py  (or  uvicorn serve:app)"""
import errno
import logging
import socket
import sys

import uvicorn

from api.app import create_app
from config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)

app = create_app()


def port_in_use(host: str, port: int) -> bool:
    """Whether another program already listens there; uvicorn only notices after the jobs have started."""
    try:
        family, kind, proto, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0]
        with socket.socket(family, kind, proto) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(address)
    except OSError as exc:
        return exc.errno == errno.EADDRINUSE
    return False


if __name__ == "__main__":
    config = load_config()
    if port_in_use(config.api_host, config.api_port):
        sys.exit(f"Port {config.api_port} is already in use, so the API is probably running already. "
                 f"Stop that one first (find it with: ss -ltnp | grep :{config.api_port}), or set API_PORT.")
    uvicorn.run(
        "serve:app",
        host=config.api_host,
        port=config.api_port,
        reload=False,
        log_level="info",
    )
