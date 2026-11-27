"""Load project-local domain plugins (custom facets, mappings, assessments, profiles).

Allows any external project to register its own domain schema via
``entity_graph.yaml`` (``domain.plugins``) without modifying the core
``entity-graph`` codebase.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Iterable
from pathlib import Path

log = logging.getLogger(__name__)

_LOADED_PATHS: set[Path] = set()


def load_domain_plugins(
    plugin_paths: Iterable[str | Path],
    *,
    base_dir: Path | None = None,
) -> list[Path]:
    """Load Python plugin modules or JSON column-mapping files into global registries.

    A Python plugin may define a ``register()`` function (called if present) or
    register directly into ``FACET_REGISTRY``, ``DEFAULT_MAPPINGS``,
    ``ASSESSMENT_SPECS``, and ``PROFILES`` at import time.
    A JSON plugin registers a custom ``ColumnMapping`` under its ``facet_type``
    in ``DEFAULT_MAPPINGS``.
    """
    loaded: list[Path] = []
    root = base_dir or Path.cwd()
    for raw in plugin_paths:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = (root / p).resolve()
        else:
            p = p.resolve()
        if not p.exists():
            raise FileNotFoundError(f"Domain plugin not found: {p}")
        if p in _LOADED_PATHS:
            continue

        suffix = p.suffix.lower()
        if suffix == ".json":
            from .structured_ingest import DEFAULT_MAPPINGS, load_mapping

            mapping = load_mapping(p)
            DEFAULT_MAPPINGS[mapping.facet_type] = mapping
            _LOADED_PATHS.add(p)
            loaded.append(p)
            log.info("Loaded JSON mapping plugin %s (facet_type=%s)", p.name, mapping.facet_type)
        elif suffix == ".py":
            mod_name = f"entity_graph_plugin_{abs(hash(str(p)))}"
            spec = importlib.util.spec_from_file_location(mod_name, p)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Could not import plugin module {p}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            register_fn = getattr(module, "register", None)
            if callable(register_fn):
                register_fn()
            _LOADED_PATHS.add(p)
            loaded.append(p)
            log.info("Loaded Python domain plugin %s", p.name)
        else:
            raise ValueError(f"Unsupported plugin file {p} (expected .py or .json)")
    return loaded
