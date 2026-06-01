# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import os
import warnings

from . import distrib as dist
from omegaconf import OmegaConf
from termcolor import colored


def custom_warning_format(message, category, filename, lineno, file=None, line=None):
    # Use ANSI escape codes to color the warning message in red
    return f"\033[91m{category.__name__}: {message} ({filename}:{lineno})\033[0m\n"


warnings.formatwarning = custom_warning_format


def instantiate_from_name(module_name: str, **kwargs):
    """helper method to instantiate model depending on name
    
    This handles paths relative to src directory (legacy) or full paths.
    e.g. "models.processes.diffusion.DiffusionProcess"
    """
    mod_path, class_name = module_name.rsplit(".", 1)
    try:
        # 1. Try importing exactly as written (e.g. "src.models...")
        module = importlib.import_module(mod_path)
    except ModuleNotFoundError:
        # 2. If that fails, try prepending "src." (e.g. "models..." -> "src.models...")
        if not mod_path.startswith("src."):
            try:
                module = importlib.import_module(f"src.{mod_path}")
            except ModuleNotFoundError:
                # If it still fails, raise the original error to avoid confusion
                raise
        else:
            raise

    InstanceClass = getattr(module, class_name)
    module_instance = InstanceClass(**kwargs)
    
    return module_instance


def save(filename: str, cfg: OmegaConf):
    """Save a cfg to a yaml file."""
    if dist.is_main_process():
        path = "/".join(filename.split("/")[:-1])
        if len(path) > 0:
            os.makedirs(path, exist_ok=True)

        with open(f"{filename}_tmp", "w") as f:
            OmegaConf.save(config=cfg, f=f.name)

        os.rename(f"{filename}_tmp", filename)  # atomic


def merge(cfg1, cfg2):
    """Merge two configs together, with cfg2 taking precedence."""
    cfg = OmegaConf.merge(OmegaConf.create(cfg1), OmegaConf.create(cfg2))
    return cfg


def find_overridden_keys(original, merged, path=""):
    # Set the custom format function as the warning format
    for key in original:
        current_path = f"{path}.{key}" if path else key
        if key in merged:
            if isinstance(original[key], dict) and isinstance(merged[key], dict):
                # Recursively check nested dictionaries
                find_overridden_keys(original[key], merged[key], current_path)
            elif original[key] != merged[key]:
                # Record the path of the overridden key
                warnings.warn(
                    f"[config.py]: {current_path} overriding default with {merged[key]}"
                )


class Config:
    """
    Class to handle config files.
    It receives an optional default config on construction
    and allows to load a yaml file and update it with command line arguments.

    The yaml file needs to be passed via command line under the "config" argument.
    All other command line arguments are considered additions to the config.

    The merge order is default config -> yaml file -> command line arguments.

    The OmegaConf object is obtained through the get() method.

    Example:
    DEFAULT_CONFIG = {...}
    config = Config(DEFAULT_CONFIG).get()  # this will return the default config
                                           # overwritten by the yaml file and command
                                           # line arguments

    Command line args:
    python main.py config=config.yaml a=1 b=2
    """

    def __init__(
        self,
        default_cfg=None,
    ):
        if default_cfg is None:
            default_cfg = {}

        # initialize with default cfg
        self.cfg = OmegaConf.create(default_cfg)
        # update cfg with yaml file and command line arguments
        args = OmegaConf.from_cli()
        if "config" in args and os.path.exists(args.config):
            yaml_file_cfg = OmegaConf.load(args.config)
            print(colored("CONFIG", "green") + f" Loaded config file {args.config}")
            self.cfg = merge(self.cfg, yaml_file_cfg)
        else:
            print(colored("CONFIG", "green") + " No config file, generating new config")
        merged_cfg = merge(self.cfg, args)
        find_overridden_keys(self.cfg, args)
        self.cfg = merged_cfg

    def get(self) -> OmegaConf:
        return self.cfg