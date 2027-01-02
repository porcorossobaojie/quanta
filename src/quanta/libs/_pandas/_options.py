"""Pandas options namespace independent of flow | 不依赖行情数据库的参数入口."""
from types import MappingProxyType

import pandas as pd

from quanta.config import settings
from quanta.libs.utils import get_options, reload_options, reset_options, set_options


accessor_name = settings('flow').extra_pandas_attrname


def register(api: type) -> type:
    """Register the pandas namespace | 统一注册 pandas 参数入口及 flow 扩展."""
    setattr(pd, accessor_name, api)
    return api


class _options_meta(type):
    """Expose read-only snapshots | 提供只读参数快照."""

    @property
    def options(cls: type) -> MappingProxyType:
        """Effective options | 包含运行时覆盖项的当前参数."""
        return MappingProxyType(get_options())

    @property
    def default_options(cls: type) -> MappingProxyType:
        """Merged YAML defaults | 上次合并的 YAML 默认值."""
        return MappingProxyType(get_options(default=True))


@register
class options_api(metaclass=_options_meta):
    """Shared pd.f options API | pd.f 参数接口, 由 flow 扩展."""
    set_options = staticmethod(set_options)
    reset_options = staticmethod(reset_options)
    reload_options = staticmethod(reload_options)
