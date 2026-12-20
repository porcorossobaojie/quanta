# Tech: Configuration Definitions

## Architecture

`config` consists of one export module, one loader module and five default YAML
files:

```
config/
├── __init__.py    # re-exports settings and login_info
├── _internal.py   # project-root lookup and YAML loading
├── data.yaml      # data mappings and table settings
├── flow.yaml      # flow filters and trade/index mappings
├── factors.yaml   # finance keyword mappings
├── libs.yaml      # database engine and dtype settings
├── trade.yaml     # broker/strategy file layouts
└── docs/          # this four-file manual
```

The module is pure Python and YAML loading; it contains no Numba kernels.

The main call paths are:

```
quanta.config.settings  -> _internal.settings -> _yaml_config -> Box
quanta.config.login_info -> _internal.login_info -> _yaml_config -> Box
```

## Composition and responsibilities

| Layer | Code | Responsibility | Result |
|---|---|---|---|
| Package export | `__init__.py` | Star-export `_internal.__all__` | `settings`, `login_info` |
| Import-time setup | `_internal.py` | Load dotenv and compute `MODULE_DIR`, `PROJECT_ROOT` | Module globals |
| File resolution | `settings`, `login_info` | Normalize names, find package/project YAML paths | Ordered path list |
| YAML merger | `_yaml_config` | Load all documents and merge mappings | Box |
| Public API | `settings`, `login_info` | Return merged Box or raise when no file exists | Box |

`_internal.py` is exported through `__all__`:

```python
__all__ = ['settings', 'login_info']
```

The package `__init__.py` only performs:

```python
from quanta.config._internal import *
```

## Project-root discovery at import

At import time, `_internal.py` loads a dotenv file and computes the project root:

```python
load_dotenv(find_dotenv(usecwd=True))
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _find_project_root_containing_env_folder()
```

The root finder walks from the current working directory upward:

```python
current_dir = Path(os.getcwd())
while True:
    if (current_dir / '.env').is_dir():
        return current_dir
    if current_dir == current_dir.parent:
        break
    current_dir = current_dir.parent
return Path(os.getcwd())
```

This `.env` directory is the location used for YAML overrides. The
`load_dotenv(find_dotenv(usecwd=True))` call separately searches for a `.env`
file and loads environment variables. The two mechanisms share a name but are
not the same lookup.

`MODULE_DIR` is the directory containing `_internal.py`, used for package default
YAML files. `PROJECT_ROOT` is computed once; changing the working directory after
import does not recompute it.

## YAML loading and merge order

`settings` normalizes the base file name and builds a path list:

```python
if yaml_file[-5:].lower() != '.yaml':
    yaml_file = f"{yaml_file}.yaml"

config_files = []
default_config_path = Path(MODULE_DIR) / yaml_file
if default_config_path.is_file():
    config_files.append(default_config_path)

override_filename = yaml_file if env_file is None else env_file
override_config_path = PROJECT_ROOT / '.env' / override_filename
if override_config_path.is_file():
    config_files.append(override_config_path)

if not config_files:
    raise FileNotFoundError(
        f"No configuration files found for '{yaml_file}' in quanta or project's .env folder."
    )
```

The package default is optional, the project override is optional, and at least
one must exist. When `env_file` is passed, it is used verbatim for the project
name; no `.yaml` suffix is added. When `env_file` is omitted, the normalized base
name is used.

The merger processes all files in order:

```python
config = Box(default_box=False, box_dots=True)
for i in files:
    with open(str(i), 'r', encoding='utf-8') as f:
        x = yaml.safe_load_all(f)
        for j in x:
            if j:
                config.merge_update(j)
return config
```

`yaml.safe_load_all` supports multiple documents per file. A later document or
file overrides the same key; nested mappings are merged rather than replaced.
For example, an override containing `tables.recommend_settings.key` merges into
the existing `tables.recommend_settings` mapping while retaining sibling keys.

`Box(default_box=False, box_dots=True)` gives dot-style and item-style access:

```python
flow = settings('flow')
assert flow.start_date == '2014-01-01'
assert flow['extra_pandas_attrname'] == 'f'
assert flow.trade_keys.returns == 'ret'
```

## Login information

`login_info` uses the same extension normalization but only searches the project
directory:

```python
if env_file[-5:].lower() != '.yaml':
    env_file = f"{env_file}.yaml"

override_config_path = PROJECT_ROOT / '.env' / env_file
if override_config_path.is_file():
    config_files.append(override_config_path)

if not config_files:
    raise FileNotFoundError(
        f"Login info file '{env_file}' not found in project's .env folder."
    )
```

There is no package-default fallback. The function returns the result of
`_yaml_config`, so multiple YAML documents and nested keys follow the same merge
rules.

## Default YAML families

`data.yaml` has the top-level sections `public_keys` and `tables`. `tables`
contains `recommend_settings`, `transform`, `id_table`, `dt_table` and
`minute_table`; the mappings connect source fields to standardized names and
identify table query/update layouts.

`flow.yaml` contains `start_date`, `extra_pandas_attrname`, `listing`, `status`,
`trade_keys`, `cap` and `index_mapping`. YAML anchors such as
`trade_keys: &public_keys` allow the `cap` section to reuse the same field
mapping.

`factors.yaml` contains `finance_keys`, mapping factor names to source field
names. `libs.yaml` contains `db`, with `recommend_settings`, `DuckDB` and `MySQL`
subsections; each engine has recommended connection settings and a `data_type`
mapping. `trade.yaml` contains `pipeline`, with broker/strategy file formats and
column mappings.

The loader does not validate a schema; it merges whichever keys the YAML files
contain. Missing files are handled at the path-resolution step, not by
substituting individual missing keys.

## Invariants

- `settings()` and `login_info()` return a Box with `box_dots=True`; both accept
  names with or without `.yaml` where noted.
- `settings()` considers package defaults first and project overrides second, and
  raises `FileNotFoundError` when neither exists.
- `login_info()` reads only the project `.env` directory and raises when the
  requested file is absent.
- `PROJECT_ROOT` is fixed at import and is based on the nearest `.env` directory;
  the dotenv-file lookup at import is a separate mechanism.
- The loader performs deep mapping merges for nested dictionaries. It does not
  validate config values beyond YAML parsing.
- This module contains no Numba kernels.

## Source map

| Component | Source |
|---|---|
| Package export | [__init__.py](../__init__.py#L1) |
| Dotenv setup, root lookup, YAML merger | [_internal.py](../_internal.py#L15-L75) |
| settings | [_internal.py](../_internal.py#L79-L138) |
| login_info | [_internal.py](../_internal.py#L140-L184) |
| Data defaults | [data.yaml](../data.yaml) |
| Flow defaults | [flow.yaml](../flow.yaml) |
| Factor defaults | [factors.yaml](../factors.yaml) |
| Library defaults | [libs.yaml](../libs.yaml) |
| Trade defaults | [trade.yaml](../trade.yaml) |

---

# 技术说明: 配置定义

## 架构

`config` 由一个导出模块, 一个加载模块和五个默认 YAML 文件组成:

```
config/
├── __init__.py    # 重导出 settings 与 login_info
├── _internal.py   # 项目根查找与 YAML 加载
├── data.yaml      # 数据映射与表设置
├── flow.yaml      # flow 过滤与交易/指数映射
├── factors.yaml   # 财务关键字映射
├── libs.yaml      # 数据库引擎与 dtype 设置
├── trade.yaml     # 券商/策略文件布局
└── docs/          # 本四文件手册
```

模块只做 Python 与 YAML 加载, 不包含 Numba 内核.

调用路径:

```
quanta.config.settings   -> _internal.settings -> _yaml_config -> Box
quanta.config.login_info -> _internal.login_info -> _yaml_config -> Box
```

## 函数组合与职责分工

| 阶段 | 代码 | 职责 | 结果 |
|---|---|---|---|
| 包导出 | `__init__.py` | 星号导出 `_internal.__all__` | `settings`, `login_info` |
| 导入初始化 | `_internal.py` | 加载 dotenv, 计算 `MODULE_DIR`, `PROJECT_ROOT` | 模块级变量 |
| 路径解析 | `settings`, `login_info` | 规范化名称, 定位包内/项目 YAML | 有序路径列表 |
| YAML 合并 | `_yaml_config` | 加载所有文档并合并映射 | Box |
| 公共接口 | `settings`, `login_info` | 返回合并 Box 或在无文件时抛错 | Box |

`_internal.py` 通过 `__all__` 导出:

```python
__all__ = ['settings', 'login_info']
```

包的 `__init__.py` 只有:

```python
from quanta.config._internal import *
```

## 导入时寻找项目根

导入时, `_internal.py` 加载 dotenv 文件并计算项目根:

```python
load_dotenv(find_dotenv(usecwd=True))
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _find_project_root_containing_env_folder()
```

根查找从当前工作目录向上:

```python
current_dir = Path(os.getcwd())
while True:
    if (current_dir / '.env').is_dir():
        return current_dir
    if current_dir == current_dir.parent:
        break
    current_dir = current_dir.parent
return Path(os.getcwd())
```

这里的 `.env` 目录用于 YAML 覆盖文件. `load_dotenv(find_dotenv(usecwd=True))`
则单独查找 `.env` 文件并加载环境变量. 两者同名但查找对象不同.

`MODULE_DIR` 是 `_internal.py` 所在目录, 用于包内默认 YAML. `PROJECT_ROOT` 只在
导入时计算一次; 导入后改变工作目录不会重新计算.

## YAML 加载与合并顺序

`settings` 规范化基础文件名并构造路径列表:

```python
if yaml_file[-5:].lower() != '.yaml':
    yaml_file = f"{yaml_file}.yaml"

config_files = []
default_config_path = Path(MODULE_DIR) / yaml_file
if default_config_path.is_file():
    config_files.append(default_config_path)

override_filename = yaml_file if env_file is None else env_file
override_config_path = PROJECT_ROOT / '.env' / override_filename
if override_config_path.is_file():
    config_files.append(override_config_path)

if not config_files:
    raise FileNotFoundError(
        f"No configuration files found for '{yaml_file}' in quanta or project's .env folder."
    )
```

包内默认和项目覆盖都可选, 但至少有一个须存在. 传入 `env_file` 时按原名使用,
不补 `.yaml`; 省略时使用规范化后的基础文件名.

合并器按顺序处理文件:

```python
config = Box(default_box=False, box_dots=True)
for i in files:
    with open(str(i), 'r', encoding='utf-8') as f:
        x = yaml.safe_load_all(f)
        for j in x:
            if j:
                config.merge_update(j)
return config
```

`yaml.safe_load_all` 支持单文件多文档. 后加载的文档或文件覆盖同名键; 嵌套映射
会合并而不是整体替换. 例如项目覆盖只含 `tables.recommend_settings.key` 时,
会在原 `tables.recommend_settings` 中合并该键, 保留同级其他键.

`Box(default_box=False, box_dots=True)` 支持点号与下标访问:

```python
flow = settings('flow')
assert flow.start_date == '2014-01-01'
assert flow['extra_pandas_attrname'] == 'f'
assert flow.trade_keys.returns == 'ret'
```

## 登录信息

`login_info` 使用同样的扩展名规范化, 但只搜索项目目录:

```python
if env_file[-5:].lower() != '.yaml':
    env_file = f"{env_file}.yaml"

override_config_path = PROJECT_ROOT / '.env' / env_file
if override_config_path.is_file():
    config_files.append(override_config_path)

if not config_files:
    raise FileNotFoundError(
        f"Login info file '{env_file}' not found in project's .env folder."
    )
```

没有包内默认回退. 返回值来自 `_yaml_config`, 所以多文档和嵌套键的合并规则相同.

## 默认 YAML 配置族

`data.yaml` 的顶层段为 `public_keys` 和 `tables`. `tables` 包含
`recommend_settings`, `transform`, `id_table`, `dt_table`, `minute_table`; 这些
映射把源字段连接到标准名称, 并记录表的查询/更新布局.

`flow.yaml` 包含 `start_date`, `extra_pandas_attrname`, `listing`, `status`,
`trade_keys`, `cap`, `index_mapping`. YAML 锚点 `trade_keys: &public_keys` 让
`cap` 复用同一字段映射.

`factors.yaml` 包含 `finance_keys`, 将因子名映射为源字段名. `libs.yaml` 包含
`db`, 下有 `recommend_settings`, `DuckDB`, `MySQL`; 每个引擎包含推荐连接参数和
`data_type` 映射. `trade.yaml` 包含 `pipeline`, 保存券商/策略文件格式与列名
映射.

加载器不做 schema 校验; 它只合并 YAML 中实际出现的键. 缺失文件在路径解析阶段
处理, 不会为单个缺失键自动补默认值.

## 不变量

- `settings()` 与 `login_info()` 返回 `box_dots=True` 的 Box; 两者按各自规则
  接受带或不带 `.yaml` 的名称.
- `settings()` 先考虑包内默认, 再合并项目覆盖; 两者都不存在时抛出
  `FileNotFoundError`.
- `login_info()` 只读取项目 `.env` 目录, 文件不存在时抛错.
- `PROJECT_ROOT` 在导入时固定, 以最近的 `.env` 目录为准; 导入时的 dotenv
  文件查找是独立机制.
- 加载器对嵌套字典做深度合并, 除 YAML 解析外不校验配置值.
- 本模块不包含 Numba 内核.

## 源码地图

| 组件 | 源码 |
|---|---|
| 包导出 | [__init__.py](../__init__.py#L1) |
| dotenv 初始化, 根查找与 YAML 合并 | [_internal.py](../_internal.py#L15-L75) |
| settings | [_internal.py](../_internal.py#L79-L138) |
| login_info | [_internal.py](../_internal.py#L140-L184) |
| 数据默认配置 | [data.yaml](../data.yaml) |
| flow 默认配置 | [flow.yaml](../flow.yaml) |
| 因子默认配置 | [factors.yaml](../factors.yaml) |
| 库默认配置 | [libs.yaml](../libs.yaml) |
| 交易默认配置 | [trade.yaml](../trade.yaml) |
