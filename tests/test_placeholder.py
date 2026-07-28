import pathlib
import sys


def test_python_version() -> None:
    """Ensure that the local environment runs Python 3.12+."""
    assert sys.version_info >= (3, 12), "Kihan requires Python 3.12 or newer"


def test_foundation_directories() -> None:
    """Ensure that the directory structure is preserved and tracked."""
    project_root = pathlib.Path(__file__).parent.parent
    expected_dirs = [
        "tokenizer",
        "attention",
        "transformer",
        "models",
        "agents",
        "memory",
    ]

    for directory in expected_dirs:
        dir_path = project_root / directory
        assert dir_path.is_dir(), f"Expected directory {directory} was not found"
        assert (
            dir_path / ".gitkeep"
        ).is_file(), f"Expected .gitkeep file in {directory} directory"


def test_tools_directories() -> None:
    """Ensure that all specific tools subdirectories are tracked."""
    project_root = pathlib.Path(__file__).parent.parent
    tools_dir = project_root / "tools"
    assert tools_dir.is_dir()

    expected_tools = [
        "filesystem",
        "terminal",
        "compiler",
        "linter",
        "git",
        "search",
        "docs",
        "symbols",
        "testing",
    ]

    for tool in expected_tools:
        tool_path = tools_dir / tool
        assert tool_path.is_dir(), f"Expected tools subdirectory {tool} was not found"
        assert (
            tool_path / ".gitkeep"
        ).is_file(), f"Expected .gitkeep file in tools/{tool} directory"
