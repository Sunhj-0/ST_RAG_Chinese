import configparser
import json
import os
from dataclasses import dataclass, field
from ipaddress import ip_network
from pathlib import Path
from string import Formatter
from tempfile import NamedTemporaryFile
from threading import RLock
from urllib.parse import urlsplit

from .path_tools import get_project_root

PROMPT_FIELDS = {
    "rag": {"context", "question"},
    "rag_with_history": {"context", "question", "history"},
    "history_turn": {"question", "answer"},
    **dict.fromkeys(("strategy", "hyde", "subquery", "backtracking"), frozenset({"query"})),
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
        try:
            import torch
        except ModuleNotFoundError:
            return "cpu"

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


@dataclass(frozen=True)
class ModelAPI:
    provider: str
    model: str
    url: str
    timeout: int
    key: str | None = field(repr=False)


def _origin(url):
    parts = urlsplit(url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return f"{parts.scheme}://{parts.hostname}:{port}"


def _key_origin(model, scope):
    embedding = _origin(model["embedding_base_url"])
    rerank = _origin(model["rerank_url"])
    if scope == "shared":
        return embedding if embedding == rerank else None
    return embedding if scope == "embedding" else rerank


def _model_api(model, kind, shared_key, secrets):
    provider = model.get(f"{kind}_provider", "local")
    if provider == "local":
        return None
    native = kind == "embedding" and provider == "dashscope"
    if provider != "api" and not native:
        raise ValueError(f"不支持的 model.{kind}_provider")
    name = model[f"{kind}_model"]
    timeout = int(model.get("api_timeout", 30))
    if not name or not 1 <= timeout <= 600:
        raise ValueError("请填写 API 模型名和 1 到 600 秒的超时")
    if kind == "embedding":
        base = model["embedding_base_url"].rstrip("/")
        if native:
            base = base.removesuffix("/compatible-mode/v1").removesuffix("/api/v1")
            url = base + "/api/v1/services/embeddings/text-embedding/text-embedding"
        else:
            url = base + "/embeddings"
    else:
        url = model["rerank_url"]
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or parts.query
        or parts.fragment
        or any(c.isspace() for c in url)
    ):
        raise ValueError(f"请检查 {kind} 接口地址，不要在地址中填写凭据或查询参数")
    # 菜单密钥绑定保存时的服务来源。后续换网关不能把旧密钥带到新地址。
    origin = _origin(url)
    env = model.get(f"{kind}_env_key")
    if kind in secrets:
        key = secrets[kind] if secrets.get(f"{kind}_origin") == origin else None
    elif env:
        key = os.getenv(env)
    elif model.get(f"{kind}_api_key"):
        key = model[f"{kind}_api_key"]
    elif not _key_origin(model, "shared"):
        key = None
    elif "shared" in secrets:
        key = secrets["shared"] if secrets.get("shared_origin") == origin else None
    else:
        # 保留阿里云预设的旧配置。自定义厂商不可继承其他来源的聊天密钥。
        chat = _origin(model["dashscope_base_url"])
        preset = (
            chat == "https://dashscope.aliyuncs.com:443"
            and origin == "https://cn-beijing.maas.qianwenaiapi.com:443"
        )
        key = shared_key if origin == chat or preset else None
    return ModelAPI(provider, name, url, timeout, key)


class Settings:
    """合并默认和本地配置。菜单密钥独立保存，不写入普通设置。"""

    def __init__(self, root):
        self.root = Path(root)
        self.local_path = self.root / "data/config.ini"
        self.secret_path = self.root / "data/secrets.json"
        self._lock = RLock()
        self.reload()

    def _values(self, cfg, secrets):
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
        key = model.get("dashscope_api_key") or os.getenv(model["env_api_key"])
        embedding = _model_api(model, "embedding", key, secrets)
        if (
            embedding
            and embedding.provider == "api"
            and retrieval["hybrid_mode"] in ("dense_sparse", "sparse")
        ):
            retrieval["hybrid_mode"] = "dense_bm25"
        dimensions = int(model.get("embedding_dimensions", 1024))
        batch_size = int(model.get("embedding_batch_size", 10))
        if not 2 <= dimensions <= 32768 or not 1 <= batch_size <= 32:
            raise ValueError("embedding_dimensions 应在 2–32768 之间，embedding_batch_size 应在 1–32 之间")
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
            DASHSCOPE_API_KEY=key,
            DASHSCOPE_BASE_URL=model["dashscope_base_url"],
            EMBEDDING_API=embedding,
            EMBEDDING_DIMENSIONS=dimensions,
            EMBEDDING_BATCH_SIZE=batch_size,
            RERANK_API=_model_api(model, "rerank", key, secrets),
            SAVED_KEYS={scope: bool(secrets.get(scope)) for scope in ("shared", "embedding", "rerank")},
            SHARED_KEY_ALLOWED=bool(_key_origin(model, "shared")),
            EMBEDDING_MODEL_PATH=str(self.root / model["embedding_path"]),
            RERANK_MODEL_PATH=str(self.root / model["rerank_path"]),
            RERANK_ENABLED=retrieval.getboolean("rerank_enabled"),
            DEVICE=_resolve_device(cfg["device"]["device"]),
            LISTEN_HOST=cfg["app"].get("listen_host", "127.0.0.1"),
            ALLOWED_CLIENTS=tuple(
                ip_network(entry) for entry in cfg["app"].get("allowed_clients", "").split()
            ),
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
            section: {
                k: v
                for k, v in cfg[section].items()
                if k != "password" and (k == "env_api_key" or not k.endswith("_api_key"))
            }
            for section in cfg.sections()
        }

    def reload(self):
        """重新读取两个文件，验证失败时保留当前配置。"""
        return self._apply(None)

    def update(self, changes):
        """按节更新，例如 {"retrieval": {"rerank_enabled": True}}。None 移除单项覆盖。"""
        return self._apply(changes)

    def _secrets(self):
        if not self.secret_path.exists():
            return {}
        data = json.loads(self.secret_path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
            raise ValueError("请检查 data/secrets.json 格式")
        return data

    def save_key(self, scope, value):
        """只允许更新本扩展管理的三种密钥。None 删除，空字符串不覆盖。"""
        if scope not in ("shared", "embedding", "rerank"):
            raise ValueError("未知密钥用途")
        with self._lock:
            self.check_private_directory()
            cfg = self._state[0]
            secrets = self._secrets()
            if value is None:
                secrets.pop(scope, None)
                secrets.pop(f"{scope}_origin", None)
            elif (
                not 1 <= len(value) <= 2048 or not value.isascii() or not value.isprintable() or " " in value
            ):
                raise ValueError("API 密钥为空或包含非法字符")
            else:
                origin = _key_origin(cfg["model"], scope)
                if not origin:
                    raise ValueError("不同来源的模型请分别保存专用密钥")
                secrets[scope] = value
                secrets[f"{scope}_origin"] = origin
            values = self._values(cfg, secrets)
            self.secret_path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.secret_path.parent, delete=False) as tmp:
                path = Path(tmp.name)
            try:
                path.write_text(json.dumps(secrets, indent=2), encoding="utf8")
                path.replace(self.secret_path)
            finally:
                path.unlink(missing_ok=True)
            self._state = cfg, values

    def check_private_directory(self):
        for parent in self.secret_path.resolve().parents:
            if parent.name.lower() == "public" and (parent / "scripts/extensions").is_dir():
                raise ValueError("请把后端移出 SillyTavern 的 public 目录，仅安装清单和前端文件")

    def _apply(self, changes):
        with self._lock:
            cfg = _read(self.root / "config.ini")
            if self.local_path.exists():
                local = _read(self.local_path)
            else:
                local = configparser.ConfigParser(interpolation=None)
            # 忽略旧版的预设集合和目录分类，下次保存时清除失效的覆盖项。
            for section, key in (
                ("milvus", "collection_name"),
                ("milvus", "bm25_collection_name"),
                ("app", "valid_sources"),
            ):
                if local.has_section(section):
                    local.remove_option(section, key)
            for section, fields in (changes or {}).items():
                if section not in cfg.sections():
                    raise ValueError(f"未知配置节 {section}")
                if not local.has_section(section):
                    local.add_section(section)
                for key, value in fields.items():
                    key = key.lower()
                    secret = section == "model" and key in (
                        "dashscope_api_key",
                        "embedding_api_key",
                        "rerank_api_key",
                    )
                    if key not in cfg[section] and not secret:
                        raise ValueError(f"未知配置项 {section}.{key}")
                    if value is None:
                        local.remove_option(section, key)
                    else:
                        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                        local.set(section, key, text.replace("\r\n", "\n").replace("\r", "\n").strip())

            if changes:
                self.local_path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(
                    dir=self.local_path.parent, delete=False, mode="w", encoding="utf8"
                ) as tmp:
                    path = Path(tmp.name)
                try:
                    with path.open("w", encoding="utf8") as file:
                        local.write(file)
                    cfg.read_dict(_read(path))
                    values = self._values(cfg, self._secrets())
                    path.replace(self.local_path)
                finally:
                    path.unlink(missing_ok=True)
            else:
                cfg.read_dict(local)
                values = self._values(cfg, self._secrets())
            self._state = cfg, values
            return self.read()


Config = Settings(get_project_root())
