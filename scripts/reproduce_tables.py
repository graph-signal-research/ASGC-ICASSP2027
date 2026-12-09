from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import tempfile

import pandas as pd

from src.utils import load_config


SYNTHETIC_METHODS = ['Raw-GAT', 'GlobalMean', 'NodeMean', 'ASGC']
METR_METHODS = ['Raw-GAT', 'ASGC']
METRICS = ['E_c', 'E_w', 'E_x']


def synthetic_table(config: dict) -> pd.DataFrame:
    """Build paper Table 1 from released synthetic summaries."""
    source = ROOT / config['frozen_results_dir']
    summary = pd.read_csv(source / 'table1_summary.csv').set_index('Method')
    bootstrap = pd.read_csv(source / 'table1_paired_bootstrap.csv')

    rows = []
    for method in SYNTHETIC_METHODS:
        row = summary.loc[method]
        significant = {metric: False for metric in METRICS}
        if method == 'ASGC':
            for metric in METRICS:
                result = bootstrap[
                    (bootstrap['Comparison'] == 'ASGC - Raw-GAT')
                    & (bootstrap['Metric'] == metric)
                ].iloc[0]
                significant[metric] = bool(result['95% CI upper'] < 0)

        rows.append(
            {
                'Method': method,
                'Edge MAE': float(row['Mean missing_edge_MAE']),
                'E_c': float(row['Mean E_c']),
                'E_w': float(row['Mean E_w']),
                'E_x': float(row['Mean E_x']),
                'E_c_significant': significant['E_c'],
                'E_w_significant': significant['E_w'],
                'E_x_significant': significant['E_x'],
            }
        )
    return pd.DataFrame(rows)


def metr_la_table(config: dict) -> pd.DataFrame:
    """Build paper Table 2 from node-disjoint METR-LA summaries."""
    source = ROOT / config['frozen_results_dir']
    summary = pd.read_csv(source / 'test_summary.csv')
    signflip = pd.read_csv(source / 'graph_exact_signflip.csv')

    metric_map = {
        'E_c': 'E_c',
        'E_w': 'E_w',
        'E_x': 'E_x2_METR',
    }
    rows = []
    for ratio in (0.4, 0.7):
        for method in METR_METHODS:
            row = {
                'Observation': int(round(100 * ratio)),
                'Method': method,
            }
            for output_metric, source_metric in metric_map.items():
                result = summary[
                    (summary['observation_ratio'] == ratio)
                    & (summary['Method'] == method)
                    & (summary['metric'] == source_metric)
                ].iloc[0]
                row[f'{output_metric}_mean'] = float(result['mean'])

                significant = False
                if method == 'ASGC':
                    paired = signflip[
                        (signflip['observation_ratio'] == ratio)
                        & (signflip['metric'] == source_metric)
                    ].iloc[0]
                    significant = bool(
                        float(paired['exact_two_sided_signflip_p']) < 0.05
                    )
                row[f'{output_metric}_significant'] = significant
            rows.append(row)
    return pd.DataFrame(rows)

RANK_NOTE = (
    'Bold and underline mark the lowest and second-lowest distinct errors, '
    'respectively, within each comparison. Exact ties share the same rank.'
)


def ranked_cells(group: pd.DataFrame, columns: list[str], latex: bool = False):
    """Rank the original values and associate significance independently."""
    ranks = {column: sorted(set(group[column]))[:2] for column in columns}
    precision = {}
    for column in columns:
        values = set(group[column])
        digits = 4
        while len({f'{value:.{digits}f}' for value in values}) < len(values):
            digits += 1
        precision[column] = digits

    for _, row in group.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            label = f'{value:.{precision[column]}f}'
            if value == ranks[column][0]:
                label = '\\textbf{' + label + '}' if latex else f'**{label}**'
            elif len(ranks[column]) > 1 and value == ranks[column][1]:
                label = '\\underline{' + label + '}' if latex else ''.join(character + '\u0332' for character in label)
            metric = column.removesuffix('_mean')
            if row.get(f'{metric}_significant', False):
                label += '$^*$' if latex else '<sup>*</sup>'
            cells.append(label)
        yield row, cells


def synthetic_markdown(table: pd.DataFrame) -> str:
    """Format Table 1 as Markdown."""
    lines = [
        '**Table 1. Mean errors over 20 synthetic test scenarios under uniform edge missingness.**',
        '',
        '| Method | Missing-edge MAE | E<sub>c</sub> | E<sub>w</sub> | E<sub>x</sub> |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for row, cells in ranked_cells(table, ['Edge MAE', *METRICS]):
        lines.append('| ' + ' | '.join([row['Method'], *cells]) + ' |')
    lines.extend([
        '', RANK_NOTE, '',
        '<sup>*</sup> The graph-level paired 95% bootstrap confidence interval '
        'for ASGC minus Raw-GAT lies entirely below zero (3,000 resamples).',
        'MAE denotes mean absolute error. E<sub>c</sub>, E<sub>w</sub>, and '
        'E<sub>x</sub> denote in-strength, normalized-weight, and fused-signal errors.',
    ])
    return '\n'.join(lines) + '\n'


def metr_la_markdown(table: pd.DataFrame) -> str:
    """Format paper Table 2 as Markdown."""
    lines = [
        '**Table 2. METR-LA mean errors at two graph observation ratios.**',
        '',
        '| Observation | Method | E<sub>c</sub> | E<sub>w</sub> | E<sub>x,2</sub><sup>METR</sup> |',
        '| ---: | --- | ---: | ---: | ---: |',
    ]
    for ratio, group in table.groupby('Observation', sort=False):
        for row, cells in ranked_cells(group, [f'{metric}_mean' for metric in METRICS]):
            lines.append('| ' + ' | '.join([f'{ratio}%', row['Method'], *cells]) + ' |')
    lines.extend([
        '', RANK_NOTE, '',
        '<sup>*</sup> ASGC versus Raw-GAT, exact two-sided graph-level '
        'paired sign-flip test, p &lt; 0.05 after averaging two masks per test graph.',
        'E<sub>x,2</sub><sup>METR</sup> is the mean per-window temporal '
        'ℓ<sub>2</sub> fused-signal deviation.',
    ])
    return '\n'.join(lines) + '\n'


def write_latex_table1(table: pd.DataFrame, path: Path) -> None:
    """Write the synthetic paper table in LaTeX format."""
    lines = [
        '\\begin{tabular}{lrrrr}', '\\toprule',
        'Method & Missing-edge MAE & $E_c$ & $E_w$ & $E_x$\\\\', '\\midrule',
    ]
    for row, cells in ranked_cells(table, ['Edge MAE', *METRICS], latex=True):
        lines.append(' & '.join([row['Method'], *cells]) + '\\\\')
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_latex_table2(table: pd.DataFrame, path: Path) -> None:
    """Write the METR-LA paper table in LaTeX format."""
    lines = [
        '\\begin{tabular}{rlrrr}', '\\toprule',
        'Observation & Method & $E_c$ & $E_w$ & $E_{x,2}^{\\mathrm{METR}}$\\\\',
        '\\midrule',
    ]
    for ratio, group in table.groupby('Observation', sort=False):
        for row, cells in ranked_cells(group, [f'{metric}_mean' for metric in METRICS], latex=True):
            lines.append(' & '.join([f'{ratio}\\%', row['Method'], *cells]) + '\\\\')
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Reproduce the paper tables from released result files.'
    )
    parser.add_argument('--config', default='configs/synthetic.yaml')
    parser.add_argument('--metr-config', default='configs/metr_la.yaml')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--output-dir', default='results/replay/paper-tables')
    args = parser.parse_args()

    synthetic_config = load_config(args.config)
    metr_config = load_config(args.metr_config)
    if args.smoke_test:
        temporary = tempfile.TemporaryDirectory(prefix='asgc-table-smoke-')
        output = Path(temporary.name)
    else:
        temporary = None
        output = ROOT / args.output_dir
        output.mkdir(parents=True, exist_ok=False)

    table1 = synthetic_table(synthetic_config)
    table2 = metr_la_table(metr_config)
    table1.to_csv(output / 'table1_paper.csv', index=False)
    table2.to_csv(output / 'table2_paper.csv', index=False)
    (output / 'table1_paper.md').write_text(
        synthetic_markdown(table1), encoding='utf-8'
    )
    (output / 'table2_paper.md').write_text(
        metr_la_markdown(table2), encoding='utf-8'
    )
    write_latex_table1(table1, output / 'table1_paper.tex')
    write_latex_table2(table2, output / 'table2_paper.tex')

    if args.smoke_test:
        print('table reproduction smoke test: PASS')
    else:
        print(output)
    if temporary is not None:
        temporary.cleanup()


if __name__ == '__main__':
    main()
