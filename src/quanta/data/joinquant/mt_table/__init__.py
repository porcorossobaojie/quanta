from quanta.config import settings as _settings
_config = _settings('data').tables.minute_table

from quanta.data.joinquant.mt_table.main import main as _class_obj

__all__ = ['daily']
def daily() -> None:
    """Updates all configured minute tables by date | 按日期更新所有配置的分钟表"""
    for i in _config.values():
        instance_obj = _class_obj(**i)
        instance_obj.daily()
