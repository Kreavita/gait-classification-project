import argparse
import _bootstrap  # noqa: F401
from thermal_gait.data.prepare import prepare
from thermal_gait.utils import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/data.yaml")
    p.add_argument("--data-root")
    p.add_argument("--inventory")
    p.add_argument("--cache-root")
    args = p.parse_args()
    cfg = load_config(args.config)
    for key in ["data_root", "inventory", "cache_root"]:
        if getattr(args, key):
            cfg[key] = getattr(args, key)
    result = prepare(cfg)
    print(f"Prepared {len(result['recordings'])} recordings; rejected {len(result['rejected'])}")


if __name__ == "__main__":
    main()
