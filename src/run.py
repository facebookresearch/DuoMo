# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import sys

from .recipes import RecipeRegistry

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "recipe",
        type=str,
        help="recipe name (something like vqvae.VqVaeTraining defined in src/recipes)",
    )
    parser.add_argument(
        "--launcher",
        type=str,
        default="slurm",
        help="one of [slurm, pytorch] for how to run the job",
        choices=["slurm", "pytorch"],
    )
    parser.add_argument(
        "--port",
        type=int,
        default=29500,
        help="port used for multinode gpu training",
    )
    parser.add_argument(
        "--test_mode",
        action="store_true",
        help="whether or not to just run test",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="path to the checkpoint to load, whether pretraining or testing",
    )
    # separate runner arguments from recipe arguments
    runner_args, recipe_args = parser.parse_known_args()
    # reassemble remaining args as string and use recipe name as program name
    sys.argv = [runner_args.recipe] + recipe_args

    # instanciate and run the recipe
    recipe_cls = RecipeRegistry().get_recipe_cls(runner_args.recipe)
    recipe = recipe_cls(
        launcher=runner_args.launcher,
        port=runner_args.port,
        test_mode=runner_args.test_mode,
        ckpt=runner_args.ckpt,
    )
    recipe.run()