"""Build docs/api.md from the checkout without importing Quanta or opening a store."""
import argparse
import ast
from copy import deepcopy
from functools import cache
from pathlib import Path

DOCS = Path(__file__).resolve().parent
SRC = DOCS.parent / 'src' / 'quanta'

# Public bindings are explicit: several classes are named main, some are created
# from YAML, and getters/constructors are not exposed under their Python names.
# (public receiver, source module, class or None, selected names or None)
GROUPS = {
    'Setup / 配置与数据': [
        ('config', 'config/_internal', None, 'settings login_info'),
        ('data', 'data/__init__', None, 'daily minute'),
        ('data', 'data/joinquant/__init__', None, 'check'),
        ('duckui', 'duckui', None, 'launch_ui'),
        ('libs.db', 'libs/db/main', 'main', '__init__'),
        *[(f'libs.db [{engine}]', f'libs/db/_engines/{engine}', 'main', '__read__ __schema_info__')
          for engine in ('DuckDB', 'MySQL')],
        ('libs.utils', 'libs/utils/_base', None, 'filter_class_attrs filter_parents_class_attrs merge_dicts flatten_list'),
        ('libs.utils.DictBundle', 'libs/utils/_base', 'DictBundle', None),
        ('libs.utils', 'libs/utils/_decorator', None, 'defaults timing_decorator doc_inherit lru_cache'),
        ('quanta', 'libs/utils/_options', None, 'get_options set_options reset_options reload_options'),
        ('libs.utils.calendar', 'libs/utils/_calendar/main', 'main', None),
    ],
    'Market data / 行情与财报': [
        ('flow.astock', 'libs/_flow/_main/_base', 'main', None),
        ('mins.astock', 'libs/_mins/_base', 'main', None),
        ('events', 'libs/_pandas/gen/event/_event', 'event_window', None),
    ],
    'Pandas / 面板计算': [],
    'Windows and portfolios / 窗口与组合': [
        ('window', 'libs/_pandas/rollings/core', '_rolls', None),
        ('selection', 'libs/_pandas/rollings/core', '_max', None),
        ('result', 'libs/_pandas/gen/portfolio/__init__', 'PortfolioResult', None),
        ('test', 'libs/_flow/_extra_pandas/core', 'test', None),
        ('unit', 'libs/_flow/_cap/core', 'Unit', None),
        ('chain', 'libs/_flow/_cap/core', 'Chain', None),
    ],
    'Factors / 因子': [
        (f'faclib.barra.{model}', f'faclib/barra/{model}', 'main', None)
        for model in ('cn6', 'us4')
    ],
    'Strategies and accounts / 策略与账户': [
        ('strategies', 'strategies/meta/main', 'main', '__init__'),
        ('strategy', 'strategies/meta/main', 'main', None),
        ('account', 'trade/account/main', 'main', '__init__'),
        ('acct', 'trade/account/main', 'main', None),
        ('acct.pipeline', 'trade/pipeline/tonghua/main', 'main', None),
    ],
}


@cache
def parse(module):
    path = SRC / (module + '.py')
    return ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))


def accessors():
    modules = sorted((SRC / 'libs/_pandas').glob('*/main.py'))
    modules.append(SRC / 'libs/_flow/_extra_pandas/main.py')
    for path in modules:
        module = path.relative_to(SRC).with_suffix('').as_posix()
        name = 'f' if '_flow' in module else path.parent.name
        for node in parse(module).body:
            if not isinstance(node, ast.ClassDef):
                continue
            for deco in node.decorator_list:
                if isinstance(deco, ast.Call) and isinstance(deco.func, ast.Attribute):
                    receiver = {'register_dataframe_accessor': 'df', 'register_series_accessor': 's'}.get(deco.func.attr)
                    if receiver:
                        yield f'{receiver}.{name}', module, node, None
    yield 'pd.tools', 'libs/_pandas/tools/core', None, 'halflife array_roll'
    yield 'pd.f', 'libs/_flow/_extra_pandas/core', None, 'merge industry'
    yield 'pd.f', 'libs/utils/_options', None, 'set_options reset_options reload_options'
    yield 'pd.f', 'libs/_pandas/_options', '_options_meta', None
    for name in ('Series', 'DataFrame', 'Unit', 'Chain'):
        receiver = name if name in ('Series', 'DataFrame') else name.lower()
        module = 'base' if name == receiver else 'core'
        yield f'pd.f.{receiver}', 'libs/_flow/_cap/' + module, name, '__init__'


def entries(prefix, module, owner, names):
    body = parse(module).body
    if isinstance(owner, str):
        owner = next(c for c in body if isinstance(c, ast.ClassDef) and c.name == owner)
    if names == '__init__' and not any(getattr(n, 'name', None) == '__init__' for n in owner.body):
        base = ast.unparse(owner.bases[0])
        yield f'- [`{prefix}`](../src/quanta/{module}.py#L{owner.lineno}) ← `{base}`'
        return
    selected = set(names.split()) if names else None
    found = set()
    for fn in owner.body if owner else body:
        if not isinstance(fn, ast.FunctionDef) or fn.name in found:
            continue
        if selected is not None:
            if fn.name not in selected:
                continue
        elif fn.name.startswith('_') and fn.name != '__call__':
            continue
        found.add(fn.name)
        args = deepcopy(fn.args)
        if owner and 'staticmethod' not in map(ast.unparse, fn.decorator_list):
            params = args.posonlyargs or args.args
            if params:
                params.pop(0)
        name = prefix if fn.name in ('__init__', '__call__') else prefix + '.' + fn.name
        if 'property' not in map(ast.unparse, fn.decorator_list):
            name += '(' + ast.unparse(args) + ')'
        if fn.returns and fn.name != '__init__':
            name += ' -> ' + ast.unparse(fn.returns)
        yield f'- [`{name}`](../src/quanta/{module}.py#L{fn.lineno})'
    if not found or (selected and selected != found):
        raise ValueError(f'Check public bindings: {module} {prefix} {selected} vs {found}')


def render():
    lines = ['# Quanta API', '', '[Guide](guide.md) · [使用指南](guide.zh-CN.md)', '',
             'Generated by `python docs/generate_api.py` (verify with `--check`). Click a signature for source. '
             'Names omit `quanta.`; annotations and defaults reflect source, not runtime availability. '
             'Asset examples use `astock`; DB methods are selected per engine. Barra requires a working `faclib` import.', '',
             '自动生成，点击签名跳转源码。省略 `quanta.` 前缀，按源码列出声明，不保证运行环境可导入。'
             '资产实例以 `astock` 为例；仅列常用数据库方法。Barra 要求 `faclib` 可正常导入。', '',
             '`libs.utils.dict_to_dataclass` = `libs.utils.DictBundle.build_legacy` · `df` = DataFrame · `s` = Series · `pd` = pandas · `events` = `flow.astock.finance(...)` / `df.f.event(...)`', '',
             '`window` = `df.rollings(...)` · `selection` = `window.max(...)` / `window.min(...)` · `result` = `df.gen.portfolio(..., return_stats=True)`', '',
             '`test` = `df.f.test()` · `unit` / `chain` = `pd.f.unit(...)` / `pd.f.chain(...)` · `strategy` / `acct` = strategy / account instances（策略与账户实例）', '',
             ' · '.join(f'[{title}](#api-{i})' for i, title in enumerate(GROUPS)), '']
    for i, (title, items) in enumerate(GROUPS.items()):
        lines.extend([f'<a id="api-{i}"></a>', '', f'## {title}', ''])
        previous = None
        for item in items or accessors():
            if item[0] != previous:
                lines.extend(['', '### ' + item[0], ''])
                previous = item[0]
            lines.extend(entries(*item))
        lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='fail if api.md needs regeneration')
    args = parser.parse_args()
    target = DOCS / 'api.md'
    text = render()
    if args.check:
        if not target.exists() or target.read_text(encoding='utf-8') != text:
            raise SystemExit('Run python docs/generate_api.py to refresh docs/api.md')
    else:
        target.write_text(text, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
