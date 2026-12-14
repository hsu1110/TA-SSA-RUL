import torch

from src.methods.ta_ssa_v51 import V51Adapter
from src.methods.ta_ssa_v52 import Persistence, V52Adapter


def test_strict_threshold_and_no_retroactive_detection():
    counter = Persistence()
    seq = [counter.advance(z,z,True) for z in (2,2,1,2,2,2,2,2)]
    assert [x[-1] for x in seq] == [False]*5+[True]*3
    assert seq[4] == (True, True, False, False, False)
    assert all(seq[-1])
    assert not any(counter.advance(99,99,False))
    assert counter.raw == counter.smooth == 0


def test_overlapping_windows_can_double_count_one_spike():
    counter = Persistence()
    flags = [counter.advance(z,1.2,True) for z in (3.6,0,0)]
    assert flags[-1][3] and not any(row[-1] for row in flags)


def test_causal_readouts_reset_and_shared_stop(monkeypatch):
    # Synthetic v5 and v5.1 predictions let the switching test avoid training.
    def fixed(self, batch_x):
        self.t += 1
        self.gamma = float(self.t<10)
        p = torch.zeros(9,16)
        p[5] = .98
        p[8] = .82 if self.gamma else .98
        return p, torch.zeros(3), (1.,0.,.1,0.,0.,0.,batch_x,batch_x,.5,.5 if self.gamma else .1)
    monkeypatch.setattr(V51Adapter,"adapt_and_predict",fixed)
    adapter = V52Adapter.__new__(V52Adapter)
    adapter.timer = Persistence()
    adapter.t = 0
    result = []
    for z in [2]*6+[0,2,2,2]:
        pred,_,features = adapter.adapt_and_predict(z)
        result.append((bool(torch.equal(pred[-1],pred[5])),features[-1]))
    assert result == [(True,.1)]*5+[(False,.5)]+[(True,.1)]*4
    assert adapter.timer.raw == 0
