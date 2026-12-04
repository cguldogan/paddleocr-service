import argparse
import faulthandler
import logging
import signal


def main():
    ap = argparse.ArgumentParser(description="PaddleOCR-VL (MLX) REST + MCP server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()
    # `kill -USR1 <pid>` dumps every thread's Python stack to the log (for hangs).
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import uvicorn

    from .app import app

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
