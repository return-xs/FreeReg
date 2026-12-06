import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import gen_config
from .benchmark import pairs, score_saved
from .features import depth_cloud
from .fine_match import Edges, FineConfig
from .guard import GuardConfig, local_proposal, match
from .matching import MatchConfig
from .model import Result


class GuardTests(unittest.TestCase):
    def proposal(self, geo, diff):
        xy = np.array([[0,0],[6,0]])
        return local_proposal(np.stack((geo,diff)),0,0,xy,xy,3,4,.008,.015)

    def test_gain_must_improve_same_evidence_and_both_margins(self):
        g = np.array([[.65,.55],[.55,.8]])
        d = np.array([[.70,.6],[.55,.85]])
        self.assertEqual(self.proposal(g,d)[:2],(1,1))
        bad = d.copy(); bad[1,1] = np.nan
        self.assertIsNone(self.proposal(g,bad))
        bad[1,1] = .69
        self.assertIsNone(self.proposal(g,bad))
        bad[1,1] = .85
        weak = g.copy(); weak[1,0] = .795; bad[1,0] = .849
        self.assertIsNone(self.proposal(weak,bad))
        weak = g.copy(); weak[0,1] = .8; bad[0,1] = .85
        self.assertIsNone(self.proposal(weak,bad))  # exact tie is not evidence

    def test_no_distinct_peak_keeps_old(self):
        xy = np.array([[0,0],[3,0]])
        one = [[.85,.7],[.7,.9]]
        self.assertIsNone(local_proposal(np.array([one,one]),0,0,xy,xy,3,4,.008,.015))

    def test_other_coarse_endpoint_cannot_be_stolen(self):
        cfg = gen_config('config/3dmatch.yaml')
        depth = np.full((20,20),2,np.float32)
        xyz, ids = depth_cloud(depth,np.eye(3))
        uv = np.array([[6,6],[12,6]])
        identity = ids[uv[:,1],uv[:,0]]
        g = np.array([.8,.9],dtype=np.float32)
        e = Edges(np.arange(2),np.arange(2),g,g.copy(),np.zeros(2,dtype=int),g)
        class Raster:
            query_depth = depth
            target_xyz = xyz
            def sample(self,q,t,real_ids):
                np.testing.assert_array_equal(ids[t[:,1],t[:,0]],real_ids)
                return [np.ones((len(q),2))]*2,[np.ones((len(t),2))]*2
        ext = SimpleNamespace(query=None,target=None,image_uv=uv,native_uv=uv,target_ids=identity,fine=Raster())
        def forced(blocks,i,j,qu,tu,*unused):
            other = np.flatnonzero((qu == uv[1]).all(axis=1))
            return (int(other[0]),j,.03,np.zeros(2),np.ones(2)) if (qu[i] == uv[0]).all() else None
        with patch('freereg_anchor_guard.guard._coarse_graph',return_value=e), \
             patch('freereg_anchor_guard.guard.select_matches',return_value=(e,np.ones(2))), \
             patch('freereg_anchor_guard.guard.local_proposal',side_effect=forced):
            m = match(ext,depth,ids,MatchConfig(),FineConfig(),GuardConfig(),cfg,'cpu')
        self.assertEqual(m.diagnostics['conflicts'],1)
        np.testing.assert_equal(m.uv,uv)
        np.testing.assert_equal(m.ids,identity)
        self.assertFalse(m.provenance['moved'].any())

    def test_saved_guard_uses_real_pair_while_rejecting_mislabeled_move(self):
        cfg = gen_config('config/3dmatch.yaml')
        if not Path(cfg.meta.base).is_dir():
            self.skipTest('Local benchmark inputs unavailable')
        pair = next(pairs(cfg)); iv = np.array([[3,3]])
        ids = np.array([2]); g = np.array([.9]); empty = np.full((1,2),np.nan)
        result = Result(None,iv,ids,g,g,g,'fixture',{'reason':'no_pose'},{},g,g,np.array([3]),
                        dict(base_uv=iv.copy(),base_point_ids=ids.copy(),moved=np.zeros(1,dtype=bool),
                             local_gain=np.zeros(1),old_local_scores=empty,old_local_margins=empty,new_local_margins=empty))
        with tempfile.TemporaryDirectory(dir='.') as out:
            p = Path(out)/'pred.npz'; result.save(p)
            s = score_saved(pair,cfg,p,.015,.008)
            self.assertEqual((s['rescued'],s['harmed'],s['moved'],s['rr']),(0,0,0,False))
            result.provenance['moved'][:] = True; result.save(p)
            with self.assertRaisesRegex(ValueError,'Movement flag'):
                score_saved(pair,cfg,p,.015,.008)


if __name__ == '__main__':
    unittest.main()
