"""Load motion templates without allowing arbitrary pickle globals."""

import pickle


# Motion templates contain dictionaries, lists, scalars, and NumPy arrays.
# NumPy 1.x and 2.x use different module paths for array reconstruction.
_ALLOWED_GLOBALS = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
}


class _TemplateUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"Unsupported template type: {module}.{name}")
        return super().find_class(module, name)


def load_template(fp):
    with open(fp, "rb") as file:
        return _TemplateUnpickler(file).load()
