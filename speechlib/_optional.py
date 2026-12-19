"""Import backends whose dependencies live in optional extras."""
from importlib import import_module
from types import ModuleType


def missing_extra(err: ModuleNotFoundError, feature: str, extra: str) -> ModuleNotFoundError:
    """Turn a missing third-party module into an error that names the extra to install."""
    return ModuleNotFoundError(
        f"{feature} needs the optional dependency {err.name!r}, which is not installed. "
        f'Install it with: pip install "speechlib[{extra}]"',
        name=err.name,
    )


def import_backend(module: str, package: str, feature: str, extra: str | None) -> ModuleType:
    try:
        return import_module(module, package)
    except ModuleNotFoundError as err:
        # Only rewrite errors for third-party modules; a missing speechlib module is a bug.
        if extra is None or not err.name or err.name.split(".")[0] == "speechlib":
            raise
        raise missing_extra(err, feature, extra) from err
