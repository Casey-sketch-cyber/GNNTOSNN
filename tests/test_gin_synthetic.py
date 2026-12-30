"""05d 独立验收与拒绝测试。只在实验室服务器运行。"""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from scripts.gin_synthetic.audit import audit
from scripts.gin_synthetic.build import TRIAL, TRIAL_SEED, generate, seal
from scripts.gin_synthetic.construct import controls, main_pairs, templates
from scripts.gin_synthetic.verify import (
    adjacency, check_limit, first_wl, hand_example, verify_pair,
)


@skipUnless(sys.platform == "linux", "server only")
class StructureTest(TestCase):
    def test_eight_vertices(self):
        self.assertEqual(hand_example(), [([14, 12], 66, 1), ([13, 13], 66, 0)])

    def test_regular(self):
        for k, (a, b) in enumerate(controls(TRIAL_SEED), 3):
            self.assertEqual(check_limit(a, b), k)
            with self.assertRaisesRegex(ValueError, "bipartite"):
                check_limit(b, a)

    def test_edgelist(self):
        doc = {"x": [1, 2, 3], "edges": [[0, 1], [1, 2]]}
        self.assertEqual(adjacency(doc), [{1}, {0, 2}, {1}])
        for change in ({"label": 1}, {"edges": [[1, 2]]},
                       {"x": [False, 1, 2]}, {"edges": [[0, 1], [0, 1], [1, 2]]},
                       {"edges": [[0, 0], [0, 1], [1, 2]]},
                       {"edges": [[0, 1], [1, 3]]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                adjacency(doc | change)

    def test_first_difference(self):
        star = [{1, 2, 3}, {0}, {0}, {0}]
        path = [{1}, {0, 2}, {1, 3}, {2}]
        mono = [0] * 4
        self.assertEqual(first_wl([star, path], [mono, mono], 4), 1)
        self.assertIsNone(first_wl([path, path], [mono, mono], 3))
        self.assertEqual(first_wl([star, star], [mono, [1, 0, 0, 0]], 3), 0)

    def test_all_design_cells(self):
        for task, depth in (("M", 1), ("R", 1), ("B2", 2), ("B3", 3)):
            seen = set()
            cfg = templates(task[0], "train", 8, (20,), TRIAL_SEED, set())
            for a, b in main_pairs(task, "train", cfg, TRIAL_SEED):
                k, _, v, _, first = verify_pair(task, a, b, (20,))
                self.assertEqual(len(k), 20)
                seen.add(v)
                self.assertEqual(first, depth)
                with self.assertRaises(ValueError):
                    verify_pair(task, b, a, (20,))
                with self.assertRaises(ValueError):
                    verify_pair(task, a, b, (28,))
                with self.assertRaises(ValueError):
                    verify_pair(task, a, a, (20,))
            self.assertEqual(len(seen), 8 if depth == 1 else 2)

    def test_permutation(self):
        cfg = templates("B", "held", 2, (20,), TRIAL_SEED, set())
        a, b = next(main_pairs("B3", "held", cfg, TRIAL_SEED))
        idx = list(range(len(a["x"])))
        Random(52).shuffle(idx)
        doc = {"x": [0]*len(idx),
               "edges": sorted(sorted((idx[u], idx[v])) for u, v in a["edges"])}
        self.assertEqual(verify_pair("B3", a, b, (20,)), verify_pair("B3", doc, b, (20,)))

    def test_seeded_duplicate_guard(self):
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            templates("R", "held", 9, (20,), TRIAL_SEED, set())
        seen = set()
        first = templates("M", "train", 8, (20,), TRIAL_SEED, seen)
        second = templates("M", "train", 8, (20,), TRIAL_SEED, seen)
        self.assertEqual(len(seen), 16)
        self.assertNotEqual(first, second)


@skipUnless(sys.platform == "linux", "server only")
class FileTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=os.environ["TMPDIR"])
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "protected"
        self.hashes = generate(self.base, TRIAL, TRIAL_SEED)

    def check(self):
        return audit(self.base, self.hashes, TRIAL, TRIAL_SEED)

    def replace(self, name, change):
        path = self.base / name
        values = [json.loads(x) for x in path.read_text().splitlines()]
        change(values)
        data = "".join(json.dumps(row) + "\n" for row in values).encode()
        path.write_bytes(data)
        self.hashes[name] = sha256(data).hexdigest()

    def test_roundtrip(self):
        report = self.check()
        self.assertEqual(report["unique_capacity_templates"], 64)
        self.assertEqual(report["unique_ring_templates"], 32)
        self.assertEqual(report["regular_pairs_tied"], 12)
        self.assertEqual(self.hashes, generate(self.base.parent / "other", TRIAL, TRIAL_SEED))
        with self.assertRaises(FileExistsError):
            generate(self.base, TRIAL, TRIAL_SEED)
        self.assertEqual(seal(self.base), {"000": 35, "400": 16})
        for f in self.base.iterdir():
            readable = ("_train." in f.name or "_validation." in f.name) and ".pairs." not in f.name
            self.assertEqual(f.stat().st_mode & 0o777, 0o400 if readable else 0)

    def test_checksum(self):
        self.hashes["M_train.graphs.jsonl"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "file hash"):
            self.check()

    def test_label(self):
        def flip(y):
            y[0] = 1 - y[0]
        self.replace("M_train.labels.jsonl", flip)
        with self.assertRaisesRegex(ValueError, "row order"):
            self.check()

    def test_duplicated_pair(self):
        def duplicate(pairs):
            pairs[0] = deepcopy(pairs[1])
        self.replace("M_train.pairs.jsonl", duplicate)
        with self.assertRaisesRegex(ValueError, "pair positions"):
            self.check()

    def test_leak(self):
        def leak(docs):
            docs[0]["generation_order"] = 5
        self.replace("M_train.graphs.jsonl", leak)
        with self.assertRaisesRegex(ValueError, "input fields"):
            self.check()

    def test_changed_color(self):
        def recolor(docs):
            x = docs[0]["x"]
            x[x.index(1)] = 2
        self.replace("M_train.graphs.jsonl", recolor)
        with self.assertRaisesRegex(ValueError, "graph invariants"):
            self.check()

    def test_unlisted_file(self):
        (self.base / "extra.txt").touch()
        with self.assertRaisesRegex(ValueError, "file list"):
            self.check()
