"""Shared runtime options | Quanta 访问器共用的运行时默认参数."""
from collections.abc import Mapping
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Iterator, NamedTuple

import yaml

from quanta.config._internal import MODULE_DIR, PROJECT_ROOT

_template = Path(MODULE_DIR) / 'options.yaml'
_project = PROJECT_ROOT / '.env' / 'options.yaml'
_types = {'int': Integral, 'float': Real, 'bool': bool, 'str': str}


class _State(NamedTuple):
    """Rules, bindings, defaults and effective values | 校验规则, 参数绑定, 默认值和当前值."""
    rules: dict
    groups: dict
    base: dict
    current: dict


_state = _State({}, {}, {}, {})


def _validate(key: str, value: Any, rule: Mapping[str, Any]) -> None:
    """
    ===========================================================================
    Check a single value against its YAML rule.

    Parameters
    ----------
    key : str
        Dotted option name.
    value : object
        Candidate value, including None for nullable options.
    rule : Mapping
        Type, bounds and allowed choices for this key.

    Returns
    -------
    None
        Invalid types raise TypeError. Invalid values raise ValueError.
    ---------------------------------------------------------------------------
    按 YAML 规则校验单个值.

    参数
    --
    key : str
        以点号分隔的参数名.
    value : object
        待校验的值. 允许空值的参数可以传入 None.
    rule : Mapping
        该键的类型, 取值范围和可选值.

    返回
    --
    None
        类型错误抛出 TypeError, 取值越界或不合法抛出 ValueError.
    ---------------------------------------------------------------------------
    """
    if value is None and rule.get('nullable'):
        return
    dtype = _types[rule['type']]
    if not isinstance(value, dtype) or (isinstance(value, bool) and dtype is not bool):
        raise TypeError(f"option '{key}' must be {dtype.__name__}")
    if dtype is Real and not isfinite(value):
        raise ValueError(f"option '{key}' must be finite")
    if 'min' in rule:
        lower = rule['min']
        inclusive = rule.get('min_inclusive', True)
        if value < lower or (value == lower and not inclusive):
            op = '>=' if inclusive else '>'
            raise ValueError(f"option '{key}' must be {op} {lower}")
    if 'max' in rule and value > rule['max']:
        raise ValueError(f"option '{key}' must be <= {rule['max']}")
    if 'choices' in rule and value not in rule['choices']:
        raise ValueError(f"option '{key}' must be one of {rule['choices']}")


def _flatten(data: Mapping, schema: Mapping, prefix: str = '') -> Iterator[tuple[str, Any]]:
    """
    ===========================================================================
    Walk nested YAML keys using the package template.

    Parameters
    ----------
    data : Mapping
        Package template or project overrides.
    schema : Mapping
        Template subtree that identifies groups and leaf rules.
    prefix : str
        Dotted path of the parent group, empty at the root.

    Returns
    -------
    Iterator[tuple[str, Any]]
        Pairs of dotted keys and their rules or project values.
    ---------------------------------------------------------------------------
    按包内模板遍历嵌套的 YAML 配置.

    参数
    --
    data : Mapping
        包内模板或项目覆盖值.
    schema : Mapping
        区分参数组和叶节点规则的模板子树.
    prefix : str
        父级参数组的点号路径, 根节点为空字符串.

    返回
    --
    Iterator[tuple[str, Any]]
        依次返回点号键及对应的规则或项目值.
    ---------------------------------------------------------------------------
    """
    if not isinstance(data, Mapping):
        raise TypeError(f'expected a mapping at {prefix or "options"}')
    for name, value in data.items():
        key = f'{prefix}.{name}' if prefix else name
        if not isinstance(name, str) or '.' in name or name not in schema:
            raise ValueError(f'unknown option: {key}')
        rule = schema[name]
        if 'default' in rule:
            yield key, value
        else:
            yield from _flatten(value, rule, key)


def _merge(rules: Mapping, base: dict, values: Mapping) -> dict:
    """
    ===========================================================================
    Validate updates without modifying the input dictionary.

    Parameters
    ----------
    rules : Mapping
        Rules indexed by dotted keys.
    base : dict
        Values to retain for omitted keys.
    values : Mapping
        Candidate updates. Unknown keys raise ValueError.

    Returns
    -------
    dict
        A new dictionary containing all validated updates.
    ---------------------------------------------------------------------------
    校验更新项, 不修改输入字典.

    参数
    --
    rules : Mapping
        以点号键索引的校验规则.
    base : dict
        未指定的键保留这里的值.
    values : Mapping
        待更新的参数. 未知键抛出 ValueError.

    返回
    --
    dict
        包含所有已通过校验的更新项的新字典.
    ---------------------------------------------------------------------------
    """
    if not isinstance(values, Mapping):
        raise TypeError('options must be a mapping')
    updated = base.copy()
    for key, value in values.items():
        if key not in rules:
            raise ValueError(f'unknown option: {key!r}')
        _validate(key, value, rules[key])
        updated[key] = value
    return updated


def reload_options(path: str | Path | None = None) -> None:
    """
    ===========================================================================
    Reload YAML defaults and clear runtime overrides on success.

    Parameters
    ----------
    path : str or Path, optional
        Use this file instead of the project file for this load.
        If omitted, use .env/options.yaml when present.

    Returns
    -------
    None
        A failed load preserves both defaults and runtime overrides.
    ---------------------------------------------------------------------------
    重新读取 YAML 默认值, 成功后清除运行时覆盖项.

    参数
    --
    path : str or Path, optional
        本次加载使用指定文件代替项目配置. 省略时读取项目中存在的
        .env/options.yaml.

    返回
    --
    None
        加载失败时保留此前的默认值和运行时覆盖项.
    ---------------------------------------------------------------------------
    """
    global _state
    template = yaml.safe_load(_template.read_text(encoding='utf-8'))
    rules = dict(_flatten(template, template))
    if not rules:
        raise ValueError('expected a nonempty options template')
    if _state.rules and rules.keys() != _state.rules.keys():
        raise ValueError('option keys changed; restart Quanta to register new bindings')
    groups = {}
    for key in rules:
        group, _, name = key.rpartition('.')
        groups.setdefault(group, {})[name] = key
    base = _merge(rules, {}, {key: rule['default'] for key, rule in rules.items()})
    source = _project if path is None else Path(path)
    if path is not None or source.is_file():
        values = yaml.safe_load(source.read_text(encoding='utf-8'))
        if values is not None:
            base = _merge(rules, base, dict(_flatten(values, template)))
    _state = _State(rules, groups, base, base)


def set_options(values: Mapping[str, Any]) -> None:
    """
    ===========================================================================
    Update the options shared by Quanta and pandas accessors.

    Parameters
    ----------
    values : Mapping[str, Any]
        Map dotted keys to values. Omitted keys keep their values.
        An empty mapping does nothing. Use reset_options() to reset.

    Returns
    -------
    None
        No updates take effect if any key or value is invalid.
    ---------------------------------------------------------------------------
    增量更新 Quanta 和 pandas 访问器共用的参数.

    参数
    --
    values : Mapping[str, Any]
        用点号键指定新值. 未列出的参数保持不变.
        空字典不重置参数. 如需重置, 请调用 reset_options().

    返回
    --
    None
        任一键或值校验失败时, 整次更新均不生效.
    ---------------------------------------------------------------------------
    """
    global _state
    state = _state
    _state = state._replace(current=_merge(state.rules, state.current, values))


def reset_options() -> None:
    """Restore defaults without disk access | 恢复上次加载的默认值, 不读磁盘."""
    global _state
    _state = _state._replace(current=_state.base)


def get_options(key: str | None = None, *, default: bool = False) -> Any:
    """
    ===========================================================================
    Read a single option or a snapshot of all options.

    Parameters
    ----------
    key : str, optional
        Dotted name such as 'gen.rule'. None selects all options.
    default : bool, keyword-only
        True selects the last merged YAML defaults. False includes
        runtime overrides. This flag does not reload files.

    Returns
    -------
    object or dict
        One value or an independent dictionary. Unknown keys raise KeyError.
    ---------------------------------------------------------------------------
    读取单个参数或全部参数的快照.

    参数
    --
    key : str, optional
        点号键, 例如 'gen.rule'. 传入 None 或省略时读取全部参数.
    default : bool, keyword-only
        True 读取上次合并的 YAML 默认值. False 包含运行时覆盖项.
        两种方式都不重新读取文件.

    返回
    --
    object or dict
        返回单个值或独立字典. 未知键抛出 KeyError.
    ---------------------------------------------------------------------------
    """
    values = _state.base if default else _state.current
    return values.copy() if key is None else values[key]


def group_values(path: str) -> dict[str, Any]:
    """Copy a group by argument name | 按形参名返回参数组的副本."""
    state = _state
    return {name: state.current[key] for name, key in state.groups[path].items()}


reload_options()
