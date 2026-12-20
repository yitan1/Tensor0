"""Offline maintenance-rule tests runnable with the standard library."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'check_maintenance', ROOT / '.github/scripts/check_maintenance.py')
maintenance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(maintenance)


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_document_budget_counts_bytes_and_accepts_exact_limit(self):
        path = self.root / 'README.md'
        path.write_text('éé', encoding='utf-8')
        self.assertEqual(maintenance.check_document(path, 4), [])
        errors = maintenance.check_document(path, 3)
        self.assertEqual(len(errors), 1)
        self.assertIn('DOC001', errors[0])
        self.assertIn('Move detail', errors[0])

    def test_forbidden_static_imports(self):
        path = self.root / 'module.py'
        for statement in (
            'import tests.support as support',
            'import numpy, examples.basic_usage',
            'from benchmarks import helper',
            'from local.reference import helper',
            'if False:\n    import tests',
        ):
            with self.subTest(statement=statement):
                path.write_text(statement, encoding='utf-8')
                errors = maintenance.check_imports(path)
                self.assertEqual(len(errors), 1)
                self.assertIn('ARCH001', errors[0])
                self.assertIn(str(path), errors[0])

    def test_relative_imports_comments_and_similar_names_are_allowed(self):
        path = self.root / 'module.py'
        path.write_text(
            'from . import tensor\nfrom .local import helper\n'
            'import local_helper\nimport tensor0\n'
            '# import tests\ntext = "import tests"\n',
            encoding='utf-8')
        self.assertEqual(maintenance.check_imports(path), [])

    def test_syntax_errors_fail(self):
        path = self.root / 'module.py'
        path.write_text('import (', encoding='utf-8')
        self.assertIn('ARCH000', maintenance.check_imports(path)[0])

    def test_repository_checks_stubs_but_not_test_helpers(self):
        for name in maintenance.DOCUMENT_BUDGETS:
            (self.root / name).write_text('Entry point', encoding='utf-8')
        package = self.root / 'src/tensor0'
        package.mkdir(parents=True)
        (package / 'native.pyi').write_text('import tests', encoding='utf-8')
        tests = self.root / 'tests'
        tests.mkdir()
        (tests / 'helper.py').write_text('import tests', encoding='utf-8')
        errors = maintenance.check_repository(self.root)
        self.assertEqual(len(errors), 1)
        self.assertIn('native.pyi:1:', errors[0])

    def test_test_modules_are_not_helpers(self):
        path = self.root / 'tests/stride/api/test_view.py'
        path.parent.mkdir(parents=True)
        (path.parent / 'test_update.py').touch()
        for statement in (
            'import tests.stride.api.test_update as helper',
            'from tests.stride.api import test_update as helper',
            'from .test_update import sample',
            'from ..api import test_update',
        ):
            with self.subTest(statement=statement):
                path.write_text(statement)
                errors = maintenance.check_boundaries(self.root)
                self.assertEqual(len(errors), 1)
                self.assertIn('test_view.py:1: ARCH002', errors[0])
        path.write_text('from tests.stride.support import test_data\n'
                        'from .helpers import test_update\nimport other.test_update\n')
        self.assertEqual(maintenance.check_boundaries(self.root), [])

    def test_benchmark_suites_are_independent(self):
        for suite, other in [('standard', 'cross_backend'), ('cross_backend', 'standard')]:
            path = self.root / 'benchmarks' / suite / 'nested' / 'run it.py'
            path.parent.mkdir(parents=True)
            for statement in (
                f'import benchmarks.{other}._runner',
                f'from benchmarks import {other} as helpers',
                f'from ...{other} import workloads',
                f'from {other}._runner import run',
            ):
                with self.subTest(suite=suite, statement=statement):
                    path.write_text(statement)
                    errors = maintenance.check_boundaries(self.root)
                    self.assertEqual(len(errors), 1)
                    self.assertIn('run it.py:1: ARCH003', errors[0])
            path.write_text(f'# benchmarks.{other}\nfrom .. import {other}_helpers\n'
                            f'from benchmarks.{suite} import workloads\n')
            self.assertEqual(maintenance.check_boundaries(self.root), [])

    def test_dtype_tables_do_not_initialize_jax(self):
        def loads_jax(root):
            probe = ('import sys; import tests.stride.support.data; '
                     'print("jax" in sys.modules)')
            return subprocess.check_output([sys.executable, '-E', '-c', probe],
                                           cwd=root, text=True).strip()

        self.assertEqual(loads_jax(ROOT), 'False')
        # Even a transitive import through a package initializer counts.
        support = self.root / 'tests/stride/support'
        support.mkdir(parents=True)
        (self.root / 'tests/__init__.py').touch()
        (support / 'data.py').touch()
        (support / '__init__.py').write_text('import jax')
        (self.root / 'jax.py').touch()
        self.assertEqual(loads_jax(self.root), 'True')

    def test_gate_runs_without_change_classification(self):
        workflow = (ROOT / '.github/workflows/ci.yml').read_text()
        job = workflow.split('  maintenance:\n')[1].split('  changes:\n')[0]
        self.assertNotIn('needs:', job)
        self.assertNotIn('if:', job)
        self.assertIn('python3 .github/scripts/check_maintenance.py', job)
        self.assertIn('python3 -m unittest discover', job)


if __name__ == '__main__':
    unittest.main()
