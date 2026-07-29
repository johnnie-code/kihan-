"""Plugin discovery and registration system for Kihan Sentinel."""

import importlib
import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any

from logger.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable


class PluginManager:
    """Manages discovery, loading, and execution of external benchmark plugins."""

    def __init__(self) -> None:
        self.logger = get_logger()
        self.registered_benchmarks: dict[str, Any] = {}

    def register_benchmark(self, name: str, benchmark_obj: Any) -> None:
        """Manually registers a benchmark with Sentinel.

        Args:
            name: Unique name of the benchmark.
            benchmark_obj: The benchmark instance/callable.
        """
        self.registered_benchmarks[name] = benchmark_obj
        self.logger.info("Successfully registered benchmark plugin: %s", name)

    def load_plugin_from_path(self, filepath: str | Path) -> None:
        """Loads a plugin dynamically from a direct file path.

        The plugin file must expose a `register_sentinel_plugin` function that accepts
        the PluginManager instance.

        Args:
            filepath: Path to the .py plugin file.
        """
        path = Path(filepath)
        if not path.exists():
            self.logger.error("Plugin path does not exist: %s", path)
            return

        module_name = path.stem
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                self.logger.error("Could not load spec for plugin: %s", path)
                return

            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            register_fn: Callable[[PluginManager], None] | None = getattr(
                module, "register_sentinel_plugin", None
            )
            if register_fn is not None:
                register_fn(self)
                self.logger.info("Loaded plugin file: %s", path)
            else:
                self.logger.warning(
                    "Plugin file %s does not define 'register_sentinel_plugin'", path
                )
        except Exception:
            self.logger.exception("Failed to load plugin from path %s", path)

    def load_plugin_by_import_string(self, import_str: str) -> None:
        """Loads a plugin module dynamically by its Python import path.

        The module must define a `register_sentinel_plugin` function.

        Args:
            import_str: Standard python module import path (e.g. 'mypackage.myplugin').
        """
        try:
            module = importlib.import_module(import_str)
            register_fn: Callable[[PluginManager], None] | None = getattr(
                module, "register_sentinel_plugin", None
            )
            if register_fn is not None:
                register_fn(self)
                self.logger.info("Loaded plugin module: %s", import_str)
            else:
                self.logger.warning(
                    "Plugin module %s does not define 'register_sentinel_plugin'",
                    import_str,
                )
        except Exception:
            self.logger.exception("Failed to load plugin module %s", import_str)

    def discover_and_load_all(self, plugins_list: list[str]) -> None:
        """Discovers and loads all plugins from a configured list of file paths or modules.

        Args:
            plugins_list: List of file paths or python module import strings.
        """
        for item in plugins_list:
            if item.endswith(".py") or "/" in item or "\\" in item:
                self.load_plugin_from_path(item)
            else:
                self.load_plugin_by_import_string(item)
