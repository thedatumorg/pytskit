from importlib.metadata import version, PackageNotFoundError

try:
    # load version from installation
    __version__ = version("pytskit")
except PackageNotFoundError:
    # cannot find package version
    __version__ = "unknown"

__all__ = []