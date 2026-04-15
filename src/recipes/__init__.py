import importlib.util
import os

# make BaseRecipe available directly from recipe package,
# so that users can import it directly
from .base_recipes import BaseRecipe  # noqa


class RecipeRegistry:
    """Singleton class to keep track of all recipes"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            # create instance
            cls._instance = super().__new__(cls)
            cls._instance._recipe_registry = {}
            # list all available modules and load them
        return cls._instance

    def register(self, cls):
        """register a class as a recipe"""
        id = f"{cls.__module__}.{cls.__name__}"
        if id in self._recipe_registry:
            raise Exception(
                f"class id {id} already exists in RecipeRegistry. \
                Please rename your recipe class."
            )
        self._recipe_registry.update({id: cls})
        return cls

    def get_recipe_cls(self, recipe_name):
        """return a model class indexed by the name"""
        # 1. Try Exact Match
        if recipe_name in self._recipe_registry:
            return self._recipe_registry[recipe_name]
        
        # 2. Try Suffix Match
        matches = [
            k for k in self._recipe_registry.keys() 
            if k.endswith(f".{recipe_name}") or k == recipe_name
        ]
        
        if len(matches) == 1:
            return self._recipe_registry[matches[0]]
        elif len(matches) > 1:
            match_list = "\n    * ".join(sorted(matches))
            raise Exception(
                f"Ambiguous model name '{recipe_name}'. Found multiple matches:\n    * {match_list}"
            )

        # 3. Failure (No match found)
        options = "\n    * " + "\n    * ".join(sorted(self._recipe_registry.keys()))
        raise Exception(
            f"{recipe_name} is not available.\nThese are your options:{options}"
        )

    def info(self):
        """return a list of all available recipes"""
        return list(self._recipe_registry.keys())


def recipe(cls):
    """decorator to register recipes"""
    RecipeRegistry().register(cls)


def import_current_folder(package_path):
    """
    Imports all .py modules located directly in the current package folder.
    """
    # package_path is a list, usually passed as __path__
    root_dir = package_path[0]
    
    for file in os.listdir(root_dir):
        if file.endswith(".py") and not file.startswith("__"):
            module_name = file[:-3]  # e.g. "my_recipe"
            
            # THE FIX: 
            # We use a single dot (.) because these files are siblings 
            # in the current package.
            full_module_name = f".{module_name}"
            
            try:
                importlib.import_module(full_module_name, package=__name__)
            except ImportError as e:
                print(f"[Warning] Could not import {full_module_name}: {e}")


# Usage inside src/recipes/__init__.py
import_current_folder(__path__)
