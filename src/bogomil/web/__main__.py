"""Entry point: python -m bogomil.web"""

import argparse

from bogomil.web.app import create_app


def main():
    parser = argparse.ArgumentParser(description="HereticSOMx Web Dashboard")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--checkpoints", default="checkpoints",
                        help="Path to checkpoints directory")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    app = create_app(checkpoint_dir=args.checkpoints)
    print(f"\n  HereticSOMx Dashboard: http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
