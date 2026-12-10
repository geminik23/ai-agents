"""Run the example's stateful, in-memory order HTTP API on loopback. No database or Docker."""

import argparse
import json
import secrets
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from demo_shop import InvalidatedReview, Shop


def handler(shop, tokens):
    class API(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def handle_api(self):
            user = tokens.get(self.headers.get("Authorization", ""))
            if not user:
                return self.respond(401, {"error": "Unauthorized"})
            try:
                if self.command == "GET":
                    if self.path == "/catalog":
                        value = list(shop.stock.values())
                    elif self.path == "/orders":
                        value = shop.recent(user)
                    elif self.path.startswith("/orders/"):
                        value = shop.order(
                            user, int(self.path.removeprefix("/orders/"))
                        )
                    elif self.path.startswith("/proposals/") and self.path.endswith(
                        "/context"
                    ):
                        proposal = self.path.removeprefix("/proposals/").removesuffix(
                            "/context"
                        )
                        value = shop.current_context(user, proposal)
                    elif self.path.startswith("/receipts/"):
                        value = shop.receipt(user, self.path.removeprefix("/receipts/"))
                    else:
                        raise KeyError("route")
                else:
                    length = int(self.headers.get("Content-Length", 0))
                    if not 0 < length <= 65536:
                        return self.respond(
                            400, {"error": "Expected a bounded JSON request"}
                        )
                    body = json.loads(self.rfile.read(length))
                    if self.path == "/proposals":
                        value = shop.prepare(user, body["intent"])
                    elif self.path == "/apply":
                        value = shop.apply(user, body["offer"])
                    else:
                        raise KeyError("route")
                return self.respond(200, value)
            except InvalidatedReview as exc:
                return self.respond(409, exc.outcome)
            except KeyError:
                return self.respond(404, {"error": "Not found"})
            except (ValueError, TypeError) as exc:
                return self.respond(409, {"error": str(exc)})

        do_GET = do_POST = handle_api

    return API


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", type=Path, default=Path(__file__).with_name("catalog.json")
    )
    parser.add_argument(
        "--session-dir",
        required=True,
        type=Path,
        help="New private directory for localhost session credentials",
    )
    args = parser.parse_args()
    shop = Shop(json.loads(args.catalog.read_text()))
    directory = args.session_dir
    tokens = {name: secrets.token_urlsafe(32) for name in ("customer", "control")}
    with HTTPServer(
        ("127.0.0.1", 0),
        handler(shop, {"Bearer " + t: name for name, t in tokens.items()}),
    ) as server:
        directory.mkdir(mode=0o700, parents=True)
        try:
            for name, token in tokens.items():
                with (directory / (name + ".json")).open("x") as f:
                    json.dump({"port": server.server_port, "token": token}, f)
            print(
                f"Shop ready. Set ORDER_SESSION_FILE to {directory.resolve() / 'customer.json'}",
                flush=True,
            )
            server.serve_forever()
        finally:
            for name in tokens:
                (directory / (name + ".json")).unlink(missing_ok=True)
            directory.rmdir()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
