# Register pandas and Series accessors first. | 首先注册 pandas 与 Series 访问器.
from quanta.libs import _pandas
from quanta.libs.utils import get_options, reload_options, reset_options, set_options

# Optional aliases share one try block. | 可选别名共用同一个 try 块.
try:
    from quanta.libs import _flow as flow
    from quanta.libs import _mins as mins
    from quanta.trade.account.main import main as account
    from quanta.strategies import meta as strategies
    from quanta import config, libs, data
    from quanta import faclib
except Exception as e:
    # Report the first failure; later aliases are skipped.
    # 打印首个失败; 后续别名被跳过.
    print(f"[quanta] optional imports partially failed: {e}")

__version__ = "0.9.0"
