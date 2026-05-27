import importlib.util
import os


class ModelRegistry:
    """Singleton class to keep track of all models"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            # create instance
            cls._instance = super().__new__(cls)
            cls._instance._model_registry = {}
            # list all available modules and load them
        return cls._instance

    def register(self, cls):
        """register a class as a model"""
        id = f"{cls.__module__}.{cls.__name__}"
        if id in self._model_registry:
            raise Exception(
                f"class id {id} already exists in ModelRegistry. \
                Please rename your model class."
            )
        self._model_registry.update({id: cls})
        return cls

    
    def get_model_cls(self, model_name):
        """return a model class indexed by the name"""
        # 1. Try Exact Match
        if model_name in self._model_registry:
            return self._model_registry[model_name]
        
        # 2. Try Suffix Match
        matches = [
            k for k in self._model_registry.keys() 
            if k.endswith(f".{model_name}") or k == model_name
        ]

        if len(matches) == 1:
            return self._model_registry[matches[0]]
        elif len(matches) > 1:
            match_list = "\n    * ".join(sorted(matches))
            raise Exception(
                f"Ambiguous model name '{model_name}'. Found multiple matches:\n    * {match_list}"
            )

        # 3. Failure (No match found)
        options = "\n    * " + "\n    * ".join(sorted(self._model_registry.keys()))
        raise Exception(
            f"{model_name} is not available.\nThese are your options:{options}"
        )

    def info(self):
        """return a list of all available models"""
        return list(self._model_registry.keys())


def model(cls):
    """decorator to register models"""
    ModelRegistry().register(cls)
    return cls


class ProcessRegistry:
    """Singleton class to keep track of all processes"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            # create instance
            cls._instance = super().__new__(cls)
            cls._instance._process_registry = {}
            # list all available modules and load them
        return cls._instance

    def register(self, cls):
        """register a class as a process"""
        id = f"{cls.__module__}.{cls.__name__}"
        if id in self._process_registry:
            raise Exception(
                f"class id {id} already exists in ProcessRegistry. \
                Please rename your process class."
            )
        self._process_registry.update({id: cls})
        return cls
    
    def get_process_cls(self, process_name):
        """return a model class indexed by the name"""
        # 1. Try Exact Match
        if process_name in self._process_registry:
            return self._process_registry[process_name]
        
        # 2. Try Suffix Match
        matches = [
            k for k in self._process_registry.keys() 
            if k.endswith(f".{process_name}") or k == process_name
        ]

        if len(matches) == 1:
            return self._process_registry[matches[0]]
        elif len(matches) > 1:
            match_list = "\n    * ".join(sorted(matches))
            raise Exception(
                f"Ambiguous model name '{process_name}'. Found multiple matches:\n    * {match_list}"
            )

        # 3. Failure (No match found)
        options = "\n    * " + "\n    * ".join(sorted(self._process_registry.keys()))
        raise Exception(
            f"{process_name} is not available.\nThese are your options:{options}"
        )
    

    def info(self):
        """return a list of all available models"""
        return list(self._process_registry.keys())


def process(cls):
    """decorator to register models"""
    ProcessRegistry().register(cls)
    return cls


def import_modules(folder_name):
    """
    Dynamically imports all modules in a subfolder relative to this package.
    e.g., if we are in 'src.models', and folder_name is 'layers',
    it imports 'src.models.layers.file1', 'src.models.layers.file2', etc.
    """
    # Get the path to the subfolder (e.g., .../src/models/layers)
    package_dir = os.path.join(__path__[0], folder_name)
    
    # Iterate over files in that folder
    for file in os.listdir(package_dir):
        if file.endswith(".py") and not file.startswith("__"):
            module_name = file[:-3]  # e.g., "attention"
            
            # THE FIX: Use standard relative import syntax
            # This constructs: ".layers.attention"
            full_module_name = f".{folder_name}.{module_name}"
            
            # Import it using the current package (__name__) as the anchor
            importlib.import_module(full_module_name, package=__name__)


# Now call it using just the folder names
import_modules("modules")
import_modules("processes")