# API: Configuration Definitions

## Public functions

| Owner | Signature or property | Description |
|---|---|---|
| quanta.config | settings(yaml_file, env_file) | Merge package defaults and project override YAML into a Box |
|  | login_info(env_file) | Load one credential YAML from the project `.env` directory |

## Default configuration families

| File | Top-level sections |
|---|---|
| data.yaml | public_keys, tables |
| flow.yaml | start_date, extra_pandas_attrname, listing, status, trade_keys, cap, index_mapping |
| factors.yaml | finance_keys |
| libs.yaml | db |
| trade.yaml | pipeline |

## Behavior

- `settings()` appends `.yaml` to `yaml_file` when it does not already end with
  that suffix. When `env_file` is supplied, it is used exactly as given; no
  extension is appended. When `env_file` is None, the extension-normalized
  `yaml_file` name is used for the project file.
- The package default is read from `config/<yaml_file>` when present. The project
  override is read from `PROJECT_ROOT/.env/<override_filename>` when present. At
  least one file must exist; otherwise `FileNotFoundError` is raised.
- Files are loaded in order, with the package default first and the project
  override second. `yaml.safe_load_all` processes multiple documents in each
  file, and `Box.merge_update` applies later documents and files over earlier
  values.
- `settings()` returns `Box(default_box=False, box_dots=True)`, so nested keys
  support dot-style and item-style access.
- `login_info()` appends `.yaml` when needed, reads only
  `PROJECT_ROOT/.env/<env_file>`, and raises `FileNotFoundError` when that file is
  absent. It does not read package defaults.
- The project root is the nearest ancestor of the current working directory that
  contains a `.env` directory. If none exists, the current working directory is
  used. This `.env` directory is separate from the dotenv file loaded at import.

---

# API: 配置定义

## 公共函数

| Owner | Signature or property | Description |
|---|---|---|
| quanta.config | settings(yaml_file, env_file) | 将包内默认配置与项目覆盖 YAML 合并为 Box |
|  | login_info(env_file) | 从项目 `.env` 目录加载单个凭据 YAML |

## 默认配置族

| File | Top-level sections |
|---|---|
| data.yaml | public_keys, tables |
| flow.yaml | start_date, extra_pandas_attrname, listing, status, trade_keys, cap, index_mapping |
| factors.yaml | finance_keys |
| libs.yaml | db |
| trade.yaml | pipeline |

## 行为说明

- `yaml_file` 不以该后缀结尾时, `settings()` 自动补 `.yaml`. 传入 `env_file`
  时按原名使用, 不补扩展名; `env_file` 为 None 时使用补全后的 `yaml_file` 名称
  作为项目文件名.
- `settings()` 在包内 `config/<yaml_file>` 存在时读取默认配置, 在
  `PROJECT_ROOT/.env/<override_filename>` 存在时读取项目覆盖. 两个文件至少须
  存在一个; 否则抛出 `FileNotFoundError`.
- 加载顺序为包内默认在前, 项目覆盖在后. 每个文件通过 `yaml.safe_load_all`
  处理多个文档, 后加载的文件或文档由 `Box.merge_update` 覆盖先前值.
- `settings()` 返回 `Box(default_box=False, box_dots=True)`, 嵌套键支持点号与
  下标访问.
- `login_info()` 在需要时补 `.yaml` 后缀, 只读取
  `PROJECT_ROOT/.env/<env_file>`; 文件不存在时抛出 `FileNotFoundError`. 它不会
  读取包内默认配置.
- 项目根是当前工作目录向上最近的 `.env` 目录所在目录; 若不存在则使用当前工作
  目录. 该 `.env` 目录与导入时加载的 dotenv 文件是两套独立查找.
