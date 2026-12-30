from dataclasses import dataclass, field
from threading import Thread
from typing import Callable
from fastapi import FastAPI
import uvicorn


@dataclass
class WebAppEntryPoint:
    app: FastAPI
    port: int
    host: str = '0.0.0.0'
    daemon_threads: tuple[Callable, ...] = field(default_factory=tuple)

    def run(self):
        for callable in self.daemon_threads:
            Thread(target=callable, daemon=True).start()
        # The client of a websocket does not answer the pings while it is sending a stream, so with them the server
        # would close each stream that is longer than 40 seconds
        uvicorn.run(self.app, host=self.host, port=self.port, log_level='warning', ws_ping_interval=None)
