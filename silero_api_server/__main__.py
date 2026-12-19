import argparse
import asyncio

import uvicorn


def build_parser():
    parser = argparse.ArgumentParser(
        prog='silero_api_server',
        description='Run Silero within a FastAPI application')
    parser.add_argument('-o', '--host', action='store', dest='host', default='0.0.0.0')
    parser.add_argument('-p', '--port', action='store', dest='port', type=int, default=8001)
    parser.add_argument('-s', '--session_path', action='store', dest='session_path', type=str, default="sessions")
    parser.add_argument('-m', '--model', action='store', dest='model', type=str, default="v5_ru.pt")
    parser.add_argument(
        '--sample-rate',
        dest='sample_rate',
        type=int,
        choices=[8000, 24000, 48000],
        default=48000,
        help='Output sample rate in Hz: one of 8000, 24000, 48000 (default: 48000)',
    )
    parser.add_argument('--show-models', action='store_true', dest='show_models')
    parser.add_argument('--wyoming-port', type=int, dest='wyoming_port', help='Start Wyoming protocol server on this port')
    return parser


parser = build_parser()

if __name__ == "__main__":
    from silero_api_server.server import app, tts_service
    from silero_api_server.wyoming_server import run_wyoming_server

    args = parser.parse_args()

    if args.show_models:
        for lang in tts_service.langs.keys():
            print(lang)
    else:
        # Validate/apply the sample rate before the server starts. The service
        # validates too (ValueError), so both the CLI and programmatic paths
        # refuse a value outside {8000, 24000, 48000}.
        tts_service.sample_rate = args.sample_rate
        # The service already loads model_id="v5_ru.pt" in __init__; only
        # switch when a different model was requested (LRU caches it).
        if args.model != tts_service.current_model:
            tts_service.load_model(args.model)

        async def main():
            tasks = []

            # FastAPI task
            config = uvicorn.Config(app, host=args.host, port=args.port)
            server = uvicorn.Server(config)
            tasks.append(server.serve())

            # Wyoming task
            if args.wyoming_port:
                tasks.append(run_wyoming_server(args.host, args.wyoming_port, tts_service))

            await asyncio.gather(*tasks)

        try:
            asyncio.run(main())
        except KeyboardInterrupt:
            pass
