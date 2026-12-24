import argparse
from importlib.resources import files
from pathlib import Path

import yaml


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, required=True, help="KITTI odometry root")
    parser.add_argument("--config", type=Path, help="Path to a custom YAML configuration")
    return parser


def load_config(path):
    default = files(__package__).joinpath("configs/template.yaml")
    return yaml.safe_load((path or default).read_text())
