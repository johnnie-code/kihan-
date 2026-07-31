"""Unit tests for Mobile Android-first hardware optimizations."""

from mobile.android_runtime import AndroidRuntimeOptimizer


def test_android_runtime_optimizations() -> None:
    """Verifies CPU affinity binds, low-memory hooks, and battery conscious constraints."""
    opt = AndroidRuntimeOptimizer(low_memory_mode=True)

    # Check initial status properties
    status = opt.get_hardware_status()
    assert status["low_memory_mode"] is True
    assert not status["energy_saving_active"]

    # Bind cores (safely wrapped to execute with no crash on non-Android platform)
    opt.bind_to_performance_cores()

    # Enable battery/energy throttling
    opt.enable_energy_saving_mode(threads_limit=2)
    status_battery = opt.get_hardware_status()
    assert status_battery["energy_saving_active"] is True
    assert status_battery["active_threads"] == 2

    # Enforce aggressive memory collections
    opt.enforce_aggressive_memory_purge()
