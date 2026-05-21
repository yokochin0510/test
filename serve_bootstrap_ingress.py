import argparse
import time

import ray
from ray import serve

from serve_ingress import ingress_app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ray-address", default="auto")
    p.add_argument("--namespace", default="proto-demo")
    p.add_argument("--route-prefix", default="/ingest")
    p.add_argument("--app-name", default="ingress")
    args = p.parse_args()

    ray.init(address=args.ray_address, namespace=args.namespace)
    serve.start(http_options={"host": "0.0.0.0", "port": 8000})
    serve.run(ingress_app, name=args.app_name, route_prefix=args.route_prefix)
    print(
        f"[serve_bootstrap_ingress] deployed "
        f"app={args.app_name} route_prefix={args.route_prefix}"
    )

    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()