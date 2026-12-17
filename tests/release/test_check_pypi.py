"""Exercise post-publication checks without accessing PyPI."""

import importlib.util
import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest


spec = importlib.util.spec_from_file_location(
    'check_pypi', Path(__file__).resolve().parents[2] / '.github/scripts/check_pypi.py')
assert spec and spec.loader
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

CORE = 'tensor0-1.2.3.tar.gz'
ADDON = 'tensor0_cuda12-1.2.3.tar.gz'
MANIFEST = {'release_tag': 'v1.2.3', 'distributions': {CORE: 'a', ADDON: 'b'}}


def response(project, *files):
    data = {'info': {'name': project, 'version': '1.2.3'}, 'urls': [
        {'filename': name, 'digests': {'sha256': digest}, 'yanked': yanked}
        for name, digest, yanked in files]}
    return io.BytesIO(json.dumps(data).encode())


def test_delayed_visibility(monkeypatch):
    calls = []
    replies = iter([HTTPError('url', 404, 'missing', {}, None), response('tensor0'),
                    response('tensor0', (CORE, 'a', False)),
                    response('tensor0-cuda12', (ADDON, 'b', False))])

    def read(url, timeout):
        calls.append(url)
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(check, 'urlopen', read)
    monkeypatch.setattr(check.time, 'sleep', lambda _: None)
    check.check_release(MANIFEST)
    assert calls == ['https://pypi.org/pypi/tensor0/1.2.3/json'] * 3 + [
        'https://pypi.org/pypi/tensor0-cuda12/1.2.3/json']


@pytest.mark.parametrize('files', [
    [(CORE, 'wrong', False)], [(CORE, 'a', True)], [(ADDON, 'b', False)],
    [(CORE, 'a', False)] * 2, [(CORE, 'a', False), ('extra.whl', 'b', False)],
])
def test_bad_files_fail_without_retry(monkeypatch, files):
    monkeypatch.setattr(check, 'urlopen', lambda *a, **kw: response('tensor0', *files))
    monkeypatch.setattr(check.time, 'sleep', lambda _: pytest.fail('unexpected retry'))
    with pytest.raises(ValueError, match='mismatched file'):
        check.check_release(MANIFEST)


def test_missing_files_do_not_retry_forever(monkeypatch):
    sleeps = []
    monkeypatch.setattr(check, 'urlopen', lambda *a, **kw: response('tensor0'))
    monkeypatch.setattr(check.time, 'sleep', sleeps.append)
    with pytest.raises(RuntimeError, match=CORE):
        check.check_release(MANIFEST)
    assert len(sleeps) == 5
