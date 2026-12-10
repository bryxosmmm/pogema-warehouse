"""Fetch published scenario inputs; convert formats without changing map cells or edges."""
import csv
import io
import json
from pathlib import Path
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'build' / 'warehouse-benchmark'
RHCR = 'Jiaoyang-Li/RHCR/d009a3bd716419b0d6c04aead9dbca1720c012da'
ZHANG = 'lunjohnzhang/warehouse_env_gen_public/7cf2ae03f157c448291323760bf6f6eecb4b0c41'
LORR = 'MAPF-Competition/Benchmark-Archive/1adae003763d53eb4100a59ce4bcbc0c7212eae0'
ARCHIVE = '2023 Competition/Example Instances/warehouse.domain/'


def fetch(repo, path):
    cached = DATA / 'upstream' / repo / path
    if not cached.exists():
        url = 'https://raw.githubusercontent.com/' + urllib.parse.quote(f'{repo}/{path}')
        with urllib.request.urlopen(url, timeout=30) as source:
            body = source.read()
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(body)
    return cached.read_text()


def save(name, rows, lanes=()):
    assert rows and len({len(row) for row in rows}) == 1
    (DATA / f'{name}.map').write_text(
        '\n'.join(''.join('#' if tile == '#' else '.' for tile in row) for row in rows) + '\n')
    assert set(''.join(rows)) <= set('.#rew')
    with (DATA / f'{name}.grid').open('w') as f:
        print(len(rows), len(rows[0]), bool(lanes) * 1, file=f)
        print(*rows, sep='\n', file=f)
        if lanes:
            assert len(lanes) == len(rows) * len(rows[0])
            print(''.join(format(mask, 'x') for mask in lanes), file=f)


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    kiva = fetch(RHCR, 'maps/kiva.map').splitlines()
    assert kiva[0] == '33,46' and len(kiva[4:]) == 33
    save('rhcr-fulfillment', [row.replace('@', '#') for row in kiva[4:]])

    sorting = fetch(RHCR, 'maps/sorting_map.grid').splitlines()
    assert sorting[1] == '77,37'
    tiles = {'Obstacle': '#', 'Travel': '.', 'Induct': 'w', 'Eject': 'e'}
    grid, lanes = [''] * (37 * 77), [0] * (37 * 77)
    for i, row in enumerate(csv.reader(sorting[3:])):
        idx, role, _, x, y, north, west, south, east, wait = row
        assert (int(idx), int(x), int(y)) == (i, *divmod(i, 37))
        assert wait == '1' and {north, south, west, east} <= {'1', 'inf'}
        # SortingGraph uses offsets +1, -37, -1, +37 in file order.
        # Transpose from 77 rows x 37 columns to the paper's orientation.
        p = int(y) * 77 + int(x)
        grid[p] = tiles[role]
        lanes[p] = sum((edge != 'inf') << bit for bit, edge in
                       enumerate((south, north, west, east)))
    assert all(grid)
    save('rhcr-sortation', [''.join(grid[i:i+77]) for i in range(0, len(grid), 77)], lanes)

    layouts = {
        'home-conventional': 'human/kiva_small_r_mode',
        'home-optimized': 'ours/to_show/kiva_small_RHCR_r_88_agents_opt_dsage',
        'station-conventional': 'human/kiva_large_w_mode',
        'station-optimized': 'ours/to_show/kiva_large_RHCR_w_200_agents_opt_dsage',
    }
    for name, path in layouts.items():
        layout = json.loads(fetch(ZHANG, f'maps/{path}.json'))
        rows = [row.replace('@', '#') for row in layout['layout']]
        assert (len(rows), len(rows[0])) == (layout['n_row'], layout['n_col'])
        save(name, rows)

    for domain, fleets in [('warehouse', (1000, 2000, 3000)),
                           ('sortation', (1200, 2400, 5000))]:
        name = f'{domain}_large'
        for n in fleets:
            cfg = json.loads(fetch(LORR, f'{ARCHIVE}EI23-{name}_{n}.json'))
            assert cfg['teamSize'] == n and cfg['taskAssignmentStrategy'] == 'roundrobin'
            header, rows = fetch(LORR, ARCHIVE + cfg['mapFile']).split('map\n', 1)
            assert 'height 140' in header and 'width 500' in header
            assert set(rows.strip()) <= set('.@TSE\n')
            tiles = str.maketrans('@TSE', '##ew')
            save(name, [row.translate(tiles) for row in rows.splitlines()])
            for kind, file in [('starts', cfg['agentFile']), ('tasks', cfg['taskFile'])]:
                values = list(map(int, io.StringIO(fetch(LORR, ARCHIVE + file)).read().split()))
                assert values[0] == len(values) - 1
                assert kind != 'starts' or values[0] == n
                output = name if kind == 'tasks' else f'{name}-{n}'
                (DATA / f'{output}.{kind}').write_text(' '.join(map(str, values)) + '\n')


if __name__ == '__main__':
    prepare()
