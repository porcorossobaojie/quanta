from quanta.config import settings as _settings
_portfolio_types = _settings('data').public_keys.recommend_settings.portfolio_types

from quanta.libs._flow._main._base import main as _meta
from quanta.libs._flow._main._connect import main as _calendar

calendar_days = _calendar.calendar.calendar_days
trade_days = _calendar.calendar.trade_days
trade_keys = _settings('flow').trade_keys
finance_keys = _settings('factors').finance_keys

__instance__ = {}

for _i in _portfolio_types:
    __instance__[_i] = _meta(_i)
    globals()[_i] = __instance__[_i]

__all__ = _portfolio_types.to_list() + ['calendar_days', 'trade_days', 'trade_keys', 'finance_keys']
__instance__.update({'calendar_days':calendar_days, 'trade_days': trade_days, 'trade_keys': trade_keys, 'finance_keys': finance_keys})
