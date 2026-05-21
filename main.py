import time
from pathlib import Path
import argparse
import yaml
import ray

from src.agent_serve import AgentServe
from timekeeper import TimeKeeper


p = argparse.ArgumentParser()
p.add_argument("-c", "--config", default="config/test/agent_serve.yaml")
p.add_argument("--fps", type=int, default=5)
p.add_argument("--idle-timeout-sec", type=int, default=30)
p.add_argument("--output-path", default="output/test/")
args = p.parse_args()


def main():
    ray.init(
        "ray://localhost:10001",
        namespace="proto-demo",
        runtime_env={"env_vars": {"PYTHONPATH": "/opt/tritonserver"}},
    )

    try:
        old = ray.get_actor("AgentServe")
        ray.kill(old, no_restart=True)
    except ValueError:
        pass

    try:
        agent_serve = ray.get_actor("AgentServe")
    except ValueError:
        agent_config = yaml.safe_load(Path(args.config).read_text())
        agent_serve = AgentServe.options(
            name="AgentServe",
            lifetime="detached",
            num_cpus=0,
            resources={"ray-head": 0.001},
        ).remote(agent_config)
        ray.get(agent_serve.run.remote())
        while not ray.get(agent_serve.ready.remote()):
            time.sleep(0.1)

    print("✅ AgentServe is up")

    try:
        old_tk = ray.get_actor("timekeeper")
        ray.kill(old_tk, no_restart=True)
    except ValueError:
        pass

    tk = TimeKeeper.options(name="timekeeper", num_cpus=0.1).remote(
        fps=args.fps,
        idle_timeout_sec=args.idle_timeout_sec,
        output_path=args.output_path,
        x_min=0,
        x_max=600,
        y_min=0,
        y_max=500,
    )
    ray.get(tk.start.remote())

    print("✅ TimeKeeper is up")
    print(
        f"fps={args.fps}, idle_timeout_sec={args.idle_timeout_sec}, "
        f"output_path={args.output_path}"
    )

    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()