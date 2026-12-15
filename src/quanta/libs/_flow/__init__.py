from . import _extra_pandas
from ._main import *

# Keep both public names bound to the same field mapping. | 两个入口共用一份字段配置.
config = trade_keys

try:
    import jqdatasdk as jq
    __JQ__ = True
except Exception:
    __JQ__ = False
