from pathlib import Path


def get_project_root() -> str:
    """返回 backend 目录的绝对路径。"""
    return str(Path(__file__).resolve().parents[1])


def get_abs_path(relative_path: str) -> str:
    return str(Path(get_project_root()) / relative_path)
