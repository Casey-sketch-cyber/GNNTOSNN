"""无真实图、无 CUDA。屏障先等全部盲检，再登记，最后等全部完成。"""
from concurrent.futures import ThreadPoolExecutor
import sys
from threading import BrokenBarrierError, Event

import pytest
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))
from gin_train_barrier import barrier, together
from run_gin_recovery import authorize


@pytest.mark.parametrize("fail", ["before", "after", "never"])
def test_all_or_none(tmp_path, fail):
    gate = barrier(3)
    ready, release, second, final = (Event() for _ in range(4))

    def lane(rank):
        with together(gate):
            if rank == 0:
                ready.set()
            if rank == 2:
                assert release.wait(15)
                if fail == "before":
                    raise ValueError("blind check")
            stamp = authorize(rank, gate, tmp_path, "7"*40)
            if rank == 0:
                second.set()
            if rank == 2:
                assert final.wait(15)
                if fail == "after":
                    raise ValueError("group")
        return stamp

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(lane, i) for i in range(3)]
        try:
            assert ready.wait(10)
            assert not (tmp_path/"incident.json").exists() and not futures[0].done()
            release.set()
            if fail != "before":
                assert second.wait(10) and not futures[0].done()
                assert (tmp_path/"incident.json").is_file()
            final.set()
            if fail == "never":
                assert all(f.result(10) == futures[0].result(10) for f in futures)
                with pytest.raises(FileExistsError):
                    authorize(0, barrier(1), tmp_path, "7"*40)
            else:
                for f in futures[:2]:
                    with pytest.raises(BrokenBarrierError):
                        f.result(10)
                with pytest.raises(ValueError):
                    futures[2].result(10)
                assert (tmp_path/"incident.json").exists() == (fail == "after")
        finally:
            release.set()
            final.set()
            gate.abort()
