"""Read back the two published projects and compare them with the staged manifest."""

import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


def check_project(project, version, expected):
    with urlopen(f'https://pypi.org/pypi/{project}/{version}/json', timeout=15) as response:
        release = json.load(response)
    if release['info']['version'] != version or release['info']['name'] != project:
        raise ValueError(f'Unexpected PyPI release for {project} {version}')
    missing = set(expected)
    for entry in release['urls']:
        name = entry['filename']
        if name not in missing or entry['yanked'] or entry['digests']['sha256'] != expected[name]:
            raise ValueError(f'Unexpected, duplicate, yanked or mismatched file: {name}')
        missing.remove(name)
    if missing:
        raise RuntimeError(f'Not yet visible on PyPI: {sorted(missing)}')


def check_release(manifest):
    version = manifest['release_tag'][1:]
    for project in ('tensor0', 'tensor0-cuda12'):
        prefix = project.replace('-', '_') + '-'
        expected = {name: digest for name, digest in manifest['distributions'].items()
                    if name.startswith(prefix)}
        for attempt in range(6):
            try:
                check_project(project, version, expected)
                break
            except (URLError, TimeoutError, RuntimeError) as error:
                if isinstance(error, HTTPError) and error.code not in (404, 429) and error.code < 500:
                    raise
                if attempt == 5:
                    raise
                print(f'{error}; retrying PyPI read in 10 seconds', flush=True)
                time.sleep(10)
        print(f'{project} {version}: {len(expected)} published hashes verified')


if __name__ == '__main__':
    check_release(json.loads(Path(sys.argv[1]).read_text()))
