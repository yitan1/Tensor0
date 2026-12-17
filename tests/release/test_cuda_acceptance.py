"""CPU-only checks of the manual installed-wheel CUDA acceptance gate."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import zipfile
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "cuda_acceptance", Path(__file__).resolve().parents[2] / ".github/scripts/cuda_acceptance.py")
assert spec is not None and spec.loader is not None
acceptance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acceptance)


@pytest.fixture
def wheel_info(tmp_path):
    wheel = tmp_path / "tensor0-test.whl"
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr('tensor0/_native.so', b'unchanged core')
        archive.writestr('tensor0_cuda12/_stride_cuda.so', b'unchanged core')
    build = dict.fromkeys(acceptance.BUILD_FIELDS, "test")
    build.update(wheel=wheel.name, sha256=hashlib.sha256(wheel.read_bytes()).hexdigest())
    direct = {"url": wheel.as_uri(), "archive_info": {"hashes": {"sha256": build["sha256"]}}}
    return wheel, build, direct


def test_wheel_binding(wheel_info):
    wheel, build, direct = wheel_info
    assert acceptance.verify_wheel(wheel, build, direct) == build["sha256"]
    direct["archive_info"] = {"hash": "sha256=" + build["sha256"]}
    assert acceptance.verify_wheel(wheel, build, direct) == build["sha256"]


@pytest.mark.parametrize("change", ["bytes", "basename", "installed_hash", "installed_name", "editable", "field"])
def test_wheel_binding_rejects(wheel_info, change):
    wheel, build, direct = wheel_info
    if change == "bytes":
        wheel.write_bytes(b"changed")
    elif change == "basename":
        build["wheel"] = "other.whl"
    elif change == "installed_hash":
        direct["archive_info"]["hashes"]["sha256"] = "0" * 64
    elif change == "installed_name":
        direct["url"] = "file:///other.whl"
    elif change == "editable":
        direct["dir_info"] = {"editable": True}
    else:
        del build["cuda_arch"]
    with pytest.raises(RuntimeError):
        acceptance.verify_wheel(wheel, build, direct)


@pytest.mark.parametrize("body,code,accepted", [
    ('<testcase name="pass"/>', 0, True),
    ('<testcase name="pass"/>', 1, False),
    ('', 0, False),
    ('<testcase><failure/></testcase>', 0, False),
    ('<testcase><error/></testcase>', 0, False),
    ('<testcase><skipped type="pytest.skip" message="requires CPU-only extension"/></testcase>', 0, False),
    ('<testcase name="pass"/><testcase><skipped type="pytest.skip" message="requires CPU-only extension"/></testcase>', 0, True),
    ('<testcase name="pass"/><testcase><skipped type="pytest.skip" message="requires a CPU-only extension"/></testcase>', 0, True),
    ('<testcase/><testcase><skipped type="pytest.skip" message="CUDA device is unavailable"/></testcase>', 0, False),
    ('<testcase/><testcase><skipped type="pytest.xfail" message="requires CPU-only extension"/></testcase>', 0, False),
])
def test_junit_policy(tmp_path, body, code, accepted):
    path = tmp_path / "junit.xml"
    path.write_text(f'<testsuites><testsuite>{body}</testsuite></testsuites>')
    assert acceptance.junit_result(path, code, {})["accepted"] is accepted


def test_junit_coverage_is_per_contract_and_rejects_duplicates(tmp_path):
    path = tmp_path / "junit.xml"
    def check(*names):
        cases = ''.join(f'<testcase classname="module" name="{n}"/>' for n in names)
        path.write_text(f'<testsuite>{cases}</testsuite>')
        return acceptance.junit_result(path, 0, {"module": 2, "module::test_ad": 1})

    assert check("test_ad[0]", "test_ad[1]", "test_new")["accepted"]
    assert not check("test_ad[0]")["accepted"]
    assert not check("test_ad[0]", "test_ad[0]")["accepted"]
    assert not check("test_other", "test_new")["accepted"]


@pytest.mark.parametrize("suite", acceptance.SUITES)
def test_production_suite_rejects_one_pass(tmp_path, suite):
    path = tmp_path / "junit.xml"
    path.write_text('<testsuite><testcase name="one"/></testsuite>')
    result = acceptance.junit_result(path, 0, acceptance.MIN_PASSES[suite])
    assert not result["accepted"] and result["coverage_errors"]


def test_environment(monkeypatch):
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "XLA_FLAGS"):
        monkeypatch.setenv(key, "pollution")
    env = acceptance.environment()
    assert not any(k in env for k in ("PYTHONPATH", "PYTHONHOME", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "XLA_FLAGS"))
    assert env["JAX_PLATFORMS"] == "cuda,cpu"
    assert env["JAX_DISABLE_JIT"] == "0"


@pytest.mark.parametrize("problem", [None, "noenv", "not_isolated", "dirty", "commit", "origin",
                                     "cuda", "versions", "jax_pin", "registration", "gpu", "cpu", "driver",
                                     "addon_version", "core_changed", "baseline_failed", "companion_origin", "native_version",
                                     "core_payload", "addon_payload", "other_prefix", "other_executable", "other_native"])
def test_preflight(monkeypatch, wheel_info, problem, tmp_path):
    wheel, build, direct = wheel_info
    monkeypatch.setattr(acceptance, "sys", SimpleNamespace(
        prefix="/venv", base_prefix="/venv" if problem == "noenv" else "/base",
        flags=SimpleNamespace(isolated=problem != "not_isolated"), version=sys.version, executable='/venv/bin/python'))
    monkeypatch.setattr(acceptance.subprocess, "check_output", lambda cmd, **kw:
                        ("dirty" if problem == "dirty" else "") if "status" in cmd
                        else ("wrong" if problem == "commit" else build["source_commit"]))
    monkeypatch.setattr(acceptance.metadata, "distribution", lambda name:
                        SimpleNamespace(read_text=lambda filename: json.dumps(direct),
                                        locate_file=lambda filename: ("/checkout/" if problem == "companion_origin" else "/venv/") + filename))
    monkeypatch.setattr(acceptance.metadata, "version", lambda name:
                        "wrong" if problem == "addon_version" and name == "tensor0-cuda12"
                        else ("0.10.1" if problem == "jax_pin" else "0.11.2") if name in ("jax", "jaxlib") else "test")
    binary = tmp_path / "native.so"
    binary.write_bytes(b"unchanged core")
    monkeypatch.setattr(acceptance.Path, "read_bytes", lambda self:
                        b'changed payload' if (problem == 'core_payload' and self.name == 'native.so')
                        or (problem == 'addon_payload' and self.name == '_stride_cuda.so') else b"unchanged core")
    native = SimpleNamespace(
        __file__="/checkout/native.so" if problem == "origin" else "/venv/native.so",
        native_version=lambda: "wrong" if problem == "native_version" else "test",
        _stride_cuda_available=lambda: problem != "cuda",
        _stride_ffi_build_versions=lambda: ("wrong", "0.11.2") if problem == "versions"
        else ("0.10.1", "0.10.1") if problem == "jax_pin" else ("0.11.2", "0.11.2"),
        _stride_cuda_registration=lambda: {} if problem == "registration" else {"target": object()},
    )
    package = SimpleNamespace(__file__="/venv/tensor0/__init__.py", __version__="test", _native=native)
    monkeypatch.setitem(sys.modules, "tensor0", package)
    monkeypatch.setitem(sys.modules, "tensor0._native", native)
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(
        __version__="0.10.1" if problem == "jax_pin" else "0.11.2", devices=lambda backend: [] if problem == backend or
        (backend == "cuda" and problem == "gpu") else ["device"], default_backend=lambda: "gpu"))
    monkeypatch.setattr(acceptance.subprocess, "run", lambda *args, **kw:
                        SimpleNamespace(returncode=int(problem == "driver"), stdout="driver", stderr=""))
    # Restore the environment after preflight sets JAX_PLATFORMS.
    monkeypatch.setattr(acceptance.os, "environ", dict(acceptance.os.environ))
    build.update(cuda_wheel=wheel.name, cuda_sha256=build["sha256"])
    baseline = {"accepted": problem != "baseline_failed", "mode": "cpu", "sha256": build["sha256"],
                "core_binary_sha256": "wrong" if problem == "core_changed" else hashlib.sha256(b"unchanged core").hexdigest(),
                "checkout": {"root": str(acceptance.ROOT), "commit": build["source_commit"]},
                "prefix": '/other-venv' if problem == 'other_prefix' else '/venv',
                "executable": '/other-venv/bin/python' if problem == 'other_executable' else '/venv/bin/python',
                "origins": {'native': '/other-venv/native.so' if problem == 'other_native' else '/venv/native.so'}}
    if problem:
        with pytest.raises(RuntimeError):
            acceptance.preflight(wheel, wheel, build, {}, baseline)
    else:
        report = {}
        acceptance.preflight(wheel, wheel, build, report, baseline)
        assert report["devices"] == {"cpu": ["device"], "cuda": ["device"]}
        assert report["sha256"] == build["sha256"]
        assert report['core_binary_sha256'] == report['cuda_binary_sha256'] == hashlib.sha256(b'unchanged core').hexdigest()


def test_main_failure_report_and_existing_output(tmp_path, monkeypatch):
    build = tmp_path / "build.json"
    build.write_text('{}')
    output = tmp_path / "results"
    monkeypatch.setattr(acceptance, "preflight", lambda *args: (_ for _ in ()).throw(RuntimeError("no GPU")))
    # This unit test exercises failure reporting, not the Git preflight.
    monkeypatch.setattr(acceptance.subprocess, "run", lambda *args, **kwargs:
                        SimpleNamespace(returncode=0, stdout="", stderr=""))
    args = ["--cuda-wheel", "addon.whl", "--cpu-report", str(build), "--wheel", str(tmp_path / "test.whl"), "--build-info", str(build), "--output", str(output)]
    assert acceptance.main(args) == 1
    report = json.loads((output / "report.json").read_text())
    assert not report["accepted"] and "no GPU" in report["error"]
    assert (output / "preflight.log").exists()
    with pytest.raises(FileExistsError):
        acceptance.main(args)


@pytest.mark.parametrize("empty_suite", [False, True])
def test_fixed_suites_all_run_and_each_needs_passes(tmp_path, monkeypatch, empty_suite):
    build = tmp_path / "build.json"
    build.write_text('{}')
    output = tmp_path / "results"
    monkeypatch.setattr(acceptance, "preflight", lambda *args: None)
    calls = []
    monkeypatch.setattr(acceptance, "MIN_PASSES", {s: {"fixture": 1} for s in acceptance.SUITES})

    def run(command, **kwargs):
        if command[0] == "git":
            assert not output.exists()
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        calls.append(command[4])
        xml = Path(command[-1].split("=", 1)[1])
        xml.write_text('<testsuites><testsuite>' + ('<testcase classname="fixture" name="one"/>' if not empty_suite or len(calls) != 2 else '') +
                       '</testsuite></testsuites>')
        assert command[:4] == [sys.executable, "-I", "-m", "pytest"]
        assert "xfail_strict=true" in command
        assert kwargs["cwd"] == acceptance.ROOT
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(acceptance.subprocess, "run", run)
    assert acceptance.main(["--cuda-wheel", "addon.whl", "--cpu-report", str(build), "--wheel", "test.whl", "--build-info", str(build),
                            "--output", str(output)]) == int(empty_suite)
    assert calls == list(acceptance.SUITES)
    report = json.loads((output / "report.json").read_text())
    assert [s["accepted"] for s in report["suites"]] == [True, not empty_suite, True]
    assert report["accepted"] is not empty_suite


def test_real_pytest_junit_skip_format(tmp_path):
    source = tmp_path / "test_sample.py"
    source.write_text('import pytest\n'
                      'def test_pass(): pass\n'
                      'def test_skip(): pytest.skip("requires a CPU-only extension")\n')
    xml = tmp_path / "result.xml"
    process = subprocess.run(
        [sys.executable, "-I", "-m", "pytest", str(source), "-q", f"--junitxml={xml}"],
        cwd=tmp_path, env=acceptance.environment(), capture_output=True, text=True, timeout=30)
    result = acceptance.junit_result(xml, process.returncode, {})
    assert result["accepted"], process.stdout + process.stderr
    assert result["passed"] == 1 and len(result["skipped"]) == 1


@pytest.mark.parametrize("change", ["bytes", "basename", "installed_hash"])
def test_addon_wheel_binding_rejects(wheel_info, change):
    wheel, build, direct = wheel_info
    build.update(cuda_wheel=wheel.name, cuda_sha256=build["sha256"])
    assert acceptance.verify_wheel(wheel, build, direct, cuda=True) == build["cuda_sha256"]
    if change == "bytes":
        wheel.write_bytes(b"changed addon")
    elif change == "basename":
        build["cuda_wheel"] = "other.whl"
    else:
        direct["archive_info"]["hashes"]["sha256"] = "0" * 64
    with pytest.raises(RuntimeError):
        acceptance.verify_wheel(wheel, build, direct, cuda=True)


def test_cpu_baseline_mode_records_smoke_without_running_gpu_suites(tmp_path, monkeypatch):
    build = tmp_path / "build.json"
    build.write_text('{}')
    output = tmp_path / "cpu-results"
    monkeypatch.setattr(acceptance, "preflight", lambda *args: None)
    commands = []
    def run(command, **kwargs):
        commands.append(command)
        if command[0] != "git":
            assert kwargs["env"]["JAX_PLATFORMS"] == "cpu"
            assert command[-1].endswith("wheel_smoke.py")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(acceptance.subprocess, "run", run)
    assert acceptance.main(["--cpu-only", "--wheel", "core.whl", "--build-info", str(build),
                            "--output", str(output)]) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["accepted"] and report["mode"] == "cpu" and report["suites"] == []
    assert len(commands) == 2


@pytest.mark.parametrize('cuda', [False, True])
def test_unique_wheel_binary_payload(wheel_info, cuda):
    wheel, _, _ = wheel_info
    assert acceptance.wheel_binary_hash(wheel, cuda=cuda) == hashlib.sha256(b'unchanged core').hexdigest()
    with zipfile.ZipFile(wheel, 'a') as archive:
        if cuda:
            with pytest.warns(UserWarning, match='Duplicate name'):
                archive.writestr('tensor0_cuda12/_stride_cuda.so', b'other addon')
        else:
            archive.writestr('tensor0/_native.other.so', b'other core')
    with pytest.raises(RuntimeError, match='exactly one native'):
        acceptance.wheel_binary_hash(wheel, cuda=cuda)
