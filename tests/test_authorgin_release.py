"""仅从已公开的匿名材料检查 05c 交付。不接触实验目录和逐图文件。"""
import copy
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gin-author"
sys.path.insert(0, str(ROOT / "scripts"))
import author_report as report
import author_verify_b as verify


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((OUT / name).read_bytes())


def permit(stage):
    return json.loads((ROOT / "tasks" / f"05c-{stage}-approved.json").read_bytes())


@unittest.skipUnless(sys.platform == "linux", "05c 的复算限原服务器 Linux 检出")
class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = report.load(OUT, demo=False)
        cls.replica, cls.score, cls.fit, cls.training, cls.trials = cls.bundle
        cls.pred = read("predicted.json")

    def test_release_inventory(self):
        note = (ROOT / "tasks/05c-release.md").read_text(encoding="utf-8")
        rows = re.findall(r"^\| \[([\w-]+\.json)\]\(\.\./results/gin-author/\1\) \| ([a-f0-9]{64}) \|$",
                          note, re.MULTILINE)
        self.assertEqual(len(rows), 9)
        self.assertEqual({name for name, _ in rows}, {
            "resume.json", "graphics.json", "fitted.json", "predicted.json", "scored.json",
            "check-fitted.json", "check-scored.json", "trials-rb.json", "trials-r5.json"})
        for name, expected in rows:
            self.assertEqual(digest(OUT / name), expected, name)

    def test_authorizations(self):
        for stage in ("fit", "resume", "predict", "score"):
            a = permit(stage)
            self.assertEqual(a["stage"], stage)
            self.assertEqual(a["approved"], ["Codex", "Claude Opus 5.6", "Gemini 4 Neon"])
            self.assertEqual(a["protocol"], permit("fit")["protocol"])
            self.assertEqual(a["lock"], self.fit["lock"])
            self.assertEqual(a["partition"], digest(OUT / "partition.json"))
        for stage in ("predict", "score"):
            a = permit(stage)
            self.assertEqual(a["fitted"], digest(OUT / "fitted.json"))
            self.assertEqual(a["trainer"], self.fit["commit"])
        self.assertEqual(permit("score")["predictor"], self.pred["commit"])
        self.assertEqual(permit("score")["predicted"], digest(OUT / "predicted.json"))
        self.assertEqual(self.score["partition"], permit("score")["partition"])

    def test_preserved_training(self):
        r = read("resume.json")
        audit = read("pause-check.json")
        old = audit["checked"]
        self.assertTrue(r["verified"] and audit["verified"])
        self.assertEqual(self.fit["resume"], dict(r, receipt=digest(OUT / "resume.json")))
        self.assertEqual(r["program"], digest(ROOT / "scripts/author_resume.py"))
        self.assertEqual(r["check"], digest(OUT / "pause-check.json"))
        self.assertEqual(r["test"], digest(OUT / "resume-test.json"))
        self.assertEqual(r["trainer"], self.fit["commit"])
        self.assertEqual(r["first"], self.fit["first"])
        self.assertEqual(r["inventory"], old["tree"])
        self.assertEqual(r["prefix"], {k: v["evidence"] for k, v in old["partial"].items()})
        self.assertEqual(set(r["preserved"]), set(old["complete"]))
        self.assertFalse(set(r["preserved"]) & set(r["remaining"]))
        self.assertEqual(set(r["preserved"] + r["remaining"]), set(self.fit["receipts"]))
        for job in r["preserved"]:
            self.assertEqual(old["complete"][job]["receipt"], self.fit["receipts"][job])
        self.assertEqual(sum(p["count"] for p in old["complete"].values()) + r["reused"],
                         old["trials"])
        self.assertEqual(r["preserved_count"] + r["jobs"], self.training["units"])
        self.assertLess(audit["ended"], r["started"])
        self.assertLess(r["finished"], self.fit["closed"])

    def test_graphics(self):
        g = read("graphics.json")
        self.assertIs(g["accepted"], True)
        self.assertEqual(g["commit"], self.pred["commit"])
        self.assertEqual(g["approval"], digest(ROOT / "tasks/05c-predict-approved.json"))
        self.assertEqual(g["graphics"], permit("predict")["graphics"])
        for key, path in (("entry", ROOT / "scripts/author_graphics.py"),
                          ("suite", ROOT / "tests/test_author_graphics.py"),
                          ("evidence", OUT / "graphics-test.json")):
            self.assertEqual(g["graphics"][key], digest(path))
        self.assertEqual(g["final"]["devices"], self.pred["devices"])
        times = [x["monotonic_ns"] for x in g["window"]]
        self.assertEqual(len(times), 4)
        self.assertTrue(all(b > a for a, b in zip(times, times[1:])))
        self.assertGreaterEqual(times[-1] - times[0], 180_000_000_000)
        self.assertLess(self.fit["closed"], g["started"])
        self.assertLess(g["checked"], self.pred["started"])
        for row in [*g["window"], g["final"]]:
            self.assertEqual((row["compute_before"], row["compute_after"]), (0, 0))
            self.assertEqual(len(row["graphics"]), 2)
            self.assertEqual(len(row["devices"]), 2)
            for i, (dev, free) in enumerate(zip(row["devices"], row["free"], strict=True)):
                ix, card, used, util = map(str.strip, dev.split(","))
                iy, available = map(str.strip, free.split(","))
                self.assertEqual((ix, iy, card), (str(i), str(i), "NVIDIA RTX 6000D"))
                self.assertTrue(0 <= int(used) <= 2048 and int(available) >= 64000)
                self.assertTrue(0 <= int(util) <= 10 and row["graphics"][i] >= 0)

    def test_tables_rebuild_from_counts(self):
        self.assertEqual(report.report(*self.bundle), (OUT / "tables.md").read_text(encoding="utf-8"))
        self.assertEqual(len(self.score["receipts"]), 20)
        self.assertEqual(set(self.pred["docs"]), set(self.pred["packets"]))
        for key, e in self.score["evaluated"].items():
            self.assertEqual(len(e["ordered"]), 11)
            self.assertNotIn("original", e["ordered"])
            self.assertEqual(set(e["paired"]), {*verify.RIVALS, "original"})
            for row in self.score["counts"][key]:
                self.assertEqual(sum(len(v) for v in row.values()), 28)
            # 同一个格应复用三次确认，不允许把参照算成另三个训练编号。
            for group, row in zip(self.fit["datasets"][key], self.score["counts"][key], strict=True):
                chosen = group["selected"]
                if chosen["gin"][0]["cell"] < 4:
                    self.assertEqual(chosen["gin"], chosen["original"])
                    self.assertEqual(row["gin"], row["original"])

    def test_chart_rebuild(self):
        html = report.chart(self.replica, self.score)
        self.assertEqual(sha256(html.encode()).hexdigest(),
                         "2e9bfd94f3be53a5604ebed8f3070fe9236a7df8ec15425cde57714778727c40")
        self.assertEqual(html.count('class="mark"'), 24)

    def test_bad_order_rejected(self):
        wrong = copy.deepcopy(self.score)
        wrong["evaluated"]["rb"]["ordered"].reverse()
        with self.assertRaisesRegex(ValueError, "排序或并列"):
            verify.check_score(self.fit, read("partition.json"), wrong)


if __name__ == "__main__":
    unittest.main()
