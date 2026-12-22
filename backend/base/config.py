import configparser
import json
import os
from ipaddress import ip_network
from pathlib import Path
from string import Formatter
from tempfile import NamedTemporaryFile
from threading import RLock

from .path_tools import get_project_root


PROMPT_FIELDS = {
    "rag": {"context", "question"},
    "rag_with_history": {"context", "question", "history"},
    "history_turn": {"question", "answer"},
    **dict.fromkeys(("strategy", "hyde", "subquery", "backtracking"), {"query"}),
}


def _read(path):
    # 只将行首注释视作注释，保留缩进的 Markdown 标题和百分号。
    parser = configparser.ConfigParser(interpolation=None, comment_prefixes=())
    with path.open(encoding="utf-8-sig") as file:
        parser.read_file(line for line in file if not line.startswith(("#", ";")))
    return parser


def _resolve_device(device):
    device = device.strip().lower()
    if device == "cuda" or device.startswith("cuda:"):
        import torch

        if not torch.cuda.is_available():
            return "cpu"
    return device


def _validate_prompts(prompts):
    for key, required in PROMPT_FIELDS.items():
        names = set()
        for _, name, spec, conversion in Formatter().parse(prompts[key]):
            if name is not None:
                if spec or conversion or name not in required:
                    raise ValueError(f"prompts.{key} 包含不支持的占位符")
                names.add(name)
        if names != required:
            raise ValueError(f"prompts.{key} 需要占位符 {sorted(required)}")


class Settings:
    """合并默认和本地配置。所有修改只写入 data/config.ini。"""

    def __init__(self, root):
        self.root = Path(root)
        self.local_path = self.root / "data/config.ini"
        self._lock = RLock()
        self.reload()

    def _values(self, cfg):
        _validate_prompts(cfg["prompts"])
        values = {}
        for section in ("mysql", "redis", "milvus"):
            for key, value in cfg[section].items():
                if key in ("port", "ttl") or (section == "redis" and key == "db"):
                    value = int(value)
                name = "database" if key == "database_name" else key
                if section == "mysql" and key == "database":
                    name = "db"
                values[f"{section}_{name}".upper()] = value

        retrieval = cfg["retrieval"]
        values["CHUNK_STRATEGY"] = retrieval.get("chunk_strategy", "auto")
        if values["CHUNK_STRATEGY"] not in {"auto", "recursive", "semantic"}:
            raise ValueError("不支持的切块策略")
        for key in ("parent_chunk_size", "child_chunk_size", "chunk_overlap", "retrieval_k", "candidate_m"):
            number = int(retrieval[key])
            if number < (0 if key == "chunk_overlap" else 1):
                raise ValueError(f"retrieval.{key} 无效")
            values[key.upper()] = number
        if values["CHUNK_OVERLAP"] >= min(values["PARENT_CHUNK_SIZE"], values["CHILD_CHUNK_SIZE"]):
            raise ValueError("chunk_overlap 必须小于父块和子块大小")

        if retrieval["hybrid_mode"] not in {"dense_sparse", "dense_bm25", "dense", "sparse", "bm25"}:
            raise ValueError("不支持的检索模式")
        values["DENSE_INDEX"] = retrieval["dense_index"].upper()
        if values["DENSE_INDEX"] not in {"FLAT", "IVF_FLAT", "HNSW"}:
            raise ValueError("不支持的稠密索引")
        values["EF"] = int(retrieval["ef"])
        if not 1 <= values["EF"] <= 32768:
            raise ValueError("ef 超出范围")
        for key in ("dense_k", "sparse_k", "nprobe"):
            values[key.upper()] = int(retrieval[key])
            if values[key.upper()] < 0:
                raise ValueError(f"retrieval.{key} 不能为负数")
        if not 1 <= values["NPROBE"] <= 128:
            raise ValueError("nprobe 必须在 1 到 128 之间")
        for key in ("dense_weight", "sparse_weight", "sparse_drop_ratio"):
            values[key.upper()] = float(retrieval[key])
            if not 0 <= values[key.upper()] <= 1:
                raise ValueError(f"retrieval.{key} 超出范围")
        if values["SPARSE_DROP_RATIO"] == 1 or not (values["DENSE_WEIGHT"] or values["SPARSE_WEIGHT"]):
            raise ValueError("稀疏丢弃比例必须小于 1，融合权重不能同时为 0")

        model = cfg["model"]
        log = cfg["log"]
        return dict(
            values,
            HYBRID_MODE=retrieval["hybrid_mode"],
            LOG_ENABLED=log.getboolean("enabled"),
            LOG_DIR=str(self.root / log["log_dir"]),
            LOG_CONSOLE_LEVEL=int(log["log_console_level"]),
            LOG_FILE_LEVEL=int(log["log_file_level"]),
            DATA_DIR=str(self.root / cfg["data"]["data_dir"]),
            LLM_MODEL=model["dashscope_model"],
            DASHSCOPE_API_KEY=model.get("dashscope_api_key") or os.getenv(model["env_api_key"]),
            DASHSCOPE_BASE_URL=model["dashscope_base_url"],
            EMBEDDING_MODEL_PATH=str(self.root / model["embedding_path"]),
            RERANK_MODEL_PATH=str(self.root / model["rerank_path"]),
            RERANK_ENABLED=retrieval.getboolean("rerank_enabled"),
            DEVICE=_resolve_device(cfg["device"]["device"]),
            LISTEN_HOST=cfg["app"].get("listen_host", "127.0.0.1"),
            ALLOWED_CLIENTS=tuple(ip_network(entry) for entry in cfg["app"].get("allowed_clients", "").split()),
            CORS_ORIGINS=cfg["app"].get("cors_origins", "").split(),
            PROMPTS=dict(cfg["prompts"]),
        )

    def __getattr__(self, name):
        try:
            return object.__getattribute__(self, "_state")[1][name]
        except KeyError:
            raise AttributeError(name) from None

    def read(self):
        """返回合并后的 INI 字段副本，省略密码和 API 密钥。"""
        cfg = self._state[0]
        return {
            section: {k: v for k, v in cfg[section].items() if k not in ("password", "dashscope_api_key")}
            for section in cfg.sections()
        }

    def reload(self):
        """重新读取两个文件，验证失败时保留当前配置。"""
        return self._apply(None)

    def update(self, changes):
        """按节更新，例如 {"retrieval": {"rerank_enabled": True}}。None 移除单项覆盖。"""
        return self._apply(changes)

    def _apply(self, changes):
        with self._lock:
            cfg = _read(self.root / "config.ini")
            if self.local_path.exists():
                local = _read(self.local_path)
            else:
                local = configparser.ConfigParser(interpolation=None)
            # 忽略旧版的预设集合和目录分类，下次保存时清除失效的覆盖项。
            for section, key in (("milvus", "collection_name"), ("milvus", "bm25_collection_name"),
                                 ("app", "valid_sources")):
                if local.has_section(section):
                    local.remove_option(section, key)
            for section, fields in (changes or {}).items():
                if section not in cfg.sections():
                    raise ValueError(f"未知配置节 {section}")
                if not local.has_section(section):
                    local.add_section(section)
                for key, value in fields.items():
                    key = key.lower()
                    if key not in cfg[section] and (section, key) != ("model", "dashscope_api_key"):
                        raise ValueError(f"未知配置项 {section}.{key}")
                    if value is None:
                        local.remove_option(section, key)
                    else:
                        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                        local.set(section, key, text.replace("\r\n", "\n").replace("\r", "\n").strip())

            if changes:
                self.local_path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=self.local_path.parent, delete=False, mode="w", encoding="utf8") as tmp:
                    path = Path(tmp.name)
                try:
                    with path.open("w", encoding="utf8") as file:
                        local.write(file)
                    cfg.read_dict(_read(path))
                    values = self._values(cfg)
                    path.replace(self.local_path)
                finally:
                    path.unlink(missing_ok=True)
            else:
                cfg.read_dict(local)
                values = self._values(cfg)
            self._state = cfg, values
            return self.read()


Config = Settings(get_project_root())
