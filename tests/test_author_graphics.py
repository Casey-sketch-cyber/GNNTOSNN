"""05c 共享准入的隔离检查。所有监控输入、版本回应及入口均为模拟。"""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import author_graphics as ag


GPU = "0, NVIDIA RTX 6000D, 2048, 10\n1, NVIDIA RTX 6000D, 1130, 0"
FREE = "0, 64000\n1, 83900"
PROCESSES = """# gpu pid type sm mem enc dec jpg ofa command
# Idx # C/G % % % % % % name
0 3114 G - - - - - - Xorg
0 123456 G 1 0 - - - - python
1 3114 G - - - - - - Xorg"""
EMPTY = "0 - - - - - - - - -\n1 - - - - - - - - -"


def readings(proc=PROCESSES, gpu=GPU, free=FREE, first="", last=""):
    return [first, proc, free, gpu, last]


def snapshot(*args, **kwargs):
    with patch.dict(os.environ, ag.ENV, clear=True), patch.object(
            ag, "smi", side_effect=readings(*args, **kwargs)) as smi:
        result = ag.sample()
        assert smi.call_count == 5
        assert smi.call_args_list[0].args == smi.call_args_list[-1].args == (
            "--query-compute-apps=pid", ag.FORMAT)
        return result


class Monitoring(unittest.TestCase):
    def test_limits_and_real_text(self):
        row = snapshot()
        self.assertEqual(row["devices"], GPU.splitlines())
        self.assertEqual(row["free"], FREE.splitlines())
        self.assertEqual(row["graphics"], [2, 1])
        self.assertNotIn("123456", json.dumps(row))
        self.assertEqual(snapshot(EMPTY)["graphics"], [0, 0])
        self.assertEqual(snapshot(gpu=GPU.replace("2048, 10", "90, 2"))["graphics"], [2, 1])

    def test_invalid_device(self):
        for changed in ("2049, 10", "2048, 11", "-1, 0", "N/A, 0", "5, N/A", "5, 3.5"):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                snapshot(gpu=GPU.replace("2048, 10", changed))
        for value in (GPU.replace("6000D", "other"), GPU.splitlines()[0], GPU+"\n"+GPU,
                      GPU.replace("1, NVIDIA", "0, NVIDIA"), GPU.replace("0, NVIDIA", "1, NVIDIA")):
            with self.subTest(device=value), self.assertRaises(ValueError):
                snapshot(gpu=value)

    def test_invalid_free(self):
        for value in ("0, 64000", FREE.replace("64000", "63999"), FREE.replace("64000", "N/A"),
                      FREE.replace("1, ", "0, ")):
            with self.subTest(free=value), self.assertRaises(ValueError):
                snapshot(free=value)

    def test_mixed_and_unknown(self):
        for val in ("C", "C+G", "G+C", "N/A", "M", "-", "?", "Gfoo"):
            with self.subTest(kind=val), self.assertRaises(ValueError):
                snapshot(PROCESSES.replace("123456 G", "123456 "+val))

    def test_incomplete_pmon(self):
        for value in ("", "0 1 G\n1 1 G", PROCESSES.rsplit("\n", 1)[0], PROCESSES+"\n"+EMPTY,
                      PROCESSES+"\n"+PROCESSES, PROCESSES.replace("1 3114", "2 3114"),
                      PROCESSES.replace("123456", "N/A"), PROCESSES.replace("1 0", "N/A 0"),
                      PROCESSES.replace("python", "N/A"), PROCESSES+"\nunexpected warning"):
            with self.subTest(processes=value), self.assertRaises(ValueError):
                snapshot(value)

    def test_compute_before_or_after(self):
        for param in ("first", "last"):
            with self.subTest(param=param), self.assertRaises(ValueError):
                snapshot(**{param: "1234"})

    def test_broken_command(self):
        with patch.dict(os.environ, ag.ENV, clear=True), patch.object(
                ag.subprocess, "check_output", side_effect=subprocess.TimeoutExpired("smi", 1)):
            with self.assertRaises(subprocess.TimeoutExpired):
                ag.sample()

    def test_environment(self):
        for key in ag.ENV:
            with self.subTest(key=key), patch.dict(os.environ, ag.ENV, clear=True), patch.object(
                    ag, "smi") as smi:
                del os.environ[key]
                with self.assertRaises(ValueError):
                    ag.sample()
                smi.assert_not_called()

    def test_four_spaced_samples(self):
        readings_out = []
        times = [i*60_000_000_000 for i in range(4)]
        with patch.object(ag.time, "sleep") as sleep, patch.object(
                ag.time, "monotonic_ns", side_effect=times), patch.object(
                ag, "sample", side_effect=lambda: {}):
            ag.observe(readings_out)
        self.assertEqual(sleep.call_count, 3)
        ag.stable(readings_out)
        for other in (readings_out[:3], readings_out[::-1],
                      readings_out[:3]+[{"monotonic_ns": times[-1]-1}]):
            with self.assertRaises(ValueError):
                ag.stable(other)

    def test_unstable(self):
        with patch.object(ag.time, "sleep"), patch.object(
                ag, "sample", side_effect=[{}, ValueError("load"), {}, {}]) as read:
            kept = []
            with self.assertRaises(ValueError):
                ag.observe(kept)
            self.assertEqual(len(kept), 1)
            self.assertEqual(read.call_count, 2)


class Controls(unittest.TestCase):
    def test_closed_destinations(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            (home/"reports").mkdir()
            (home/"logs").mkdir()
            ag.fresh(home)
            for name in ("blind", "score", "reports/predicted.json", "reports/scored.json",
                         "reports/check-scored.json", "logs/bpredict.sh", "logs/bpredict.log",
                         "logs/bpredict.end", "logs/bpredict-run.sh"):
                path = home/name
                path.touch()
                with self.subTest(path=name), self.assertRaises(ValueError):
                    ag.fresh(home)
                path.unlink()

    def test_version_and_permissions(self):
        prior = dict(stage="predict", version="old", lock="locked", fitted="fixed")
        hashes = dict(entry="code", suite="suite", evidence="receipt")
        proof = dict(tested="tested", entry="code", suite="suite", success=True, cases=1, device="cpu")
        permit = dict(prior, version="new", graphics=dict(
            replaces=ag.PREVIOUS, plan=ag.PLAN, tested="tested", **hashes))

        def verify(p=permit, r=proof, h=hashes, tested="tested"):
            ag.verify_approval(p, prior, r, h, tested)

        verify()
        for bad in (prior, {}, dict(permit, stage="score"), dict(permit, fitted="other")):
            with self.assertRaises((ValueError, KeyError)):
                verify(p=bad)
        for key in permit["graphics"]:
            bad = copy.deepcopy(permit)
            bad["graphics"][key] = "wrong"
            with self.assertRaises(ValueError):
                verify(p=bad)
        for patch_info in (dict(cases=0), dict(success=False), dict(device="cuda"),
                           dict(entry="different"), dict(tested="different")):
            with self.assertRaises(ValueError):
                verify(r=dict(proof, **patch_info))
        with self.assertRaises(ValueError):
            verify(tested="other")
        with self.assertRaises(ValueError):
            verify(h=dict(hashes, entry="other"))

    def test_checkout(self):
        with patch.object(ag.Path, "cwd", return_value=Path("/unrelated")):
            with self.assertRaises(ValueError):
                ag.authorize(Path("/unrelated"), {}, Mock(), Mock())

    def test_scope_and_restoration(self):
        for fail in (False, True):
            old, guard, schedule = Mock(), Mock(return_value=["raw"]), object()
            blind = SimpleNamespace(check_gpu=old, schedule=schedule)

            def fake_main():
                self.assertIs(blind.check_gpu, guard)
                self.assertIs(blind.schedule, schedule)
                self.assertEqual(blind.check_gpu(), ["raw"])
                if fail:
                    raise ValueError("test")
                return 123

            blind.main = fake_main
            before = vars(blind).copy()
            if fail:
                with self.assertRaises(ValueError):
                    ag.invoke(blind, guard)
            else:
                self.assertEqual(ag.invoke(blind, guard), 123)
            guard.assert_called_once_with()
            old.assert_not_called()
            self.assertEqual(vars(blind), before)


if __name__ == "__main__":
    unittest.main()
