# Register pandas and Series accessors first. | 首先注册 pandas 与 Series 访问器.
from .libs import _pandas
from .libs.utils import get_options, reload_options, reset_options, set_options

# Optional aliases share one try block. | 可选别名共用同一个 try 块.
try:
    from .libs import _flow as flow
    from .libs import _mins as mins
    from .trade.account.main import main as account
    from .strategies import meta as strategies
    from . import config, libs, data
    from . import faclib
except Exception as e:
    # Report the first failure; later aliases are skipped.
    # 打印首个失败; 后续别名被跳过.
    print(f"[quanta] optional imports partially failed: {e}")

__version__ = "0.9.0"
