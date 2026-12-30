import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import challenge as c

class ChallengeTests(unittest.TestCase):
    def test_free_and_menu(self):
        with TemporaryDirectory() as folder:
            for i,policy in enumerate([c.tight.controller,c.witness_menu,c.fixed_wall]):
                p=Path(folder)/str(i)
                result=c.evaluate(policy,interface='menu' if i==1 else 'free',
                                  layout_seed=7756,layouts=8,presentation_seed=55+i,save_to=p)
                for rule in ['any_hit','terminal']:
                    r=result[rule]
                    self.assertEqual(r['matched'],.5 if i==2 else 1)
                    self.assertEqual(r['door']['independent'],.5)
                    self.assertEqual(r['door']['alignment'],0 if i==2 else .5)
                with np.load(p) as f:
                    self.assertEqual(f['success'].shape,(8,2,2,2,4,2))
                    if i==2:
                        np.testing.assert_array_equal(f['commands'][:,0],f['commands'][:,1])
    def test_shared_menu_order(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/"decisions.npz"
            result=c.evaluate(lambda s,g,m: 0,interface="menu",layouts=5,
                              presentation_seed=41,save_to=path)
            self.assertLessEqual(result["any_hit"]["matched"],.5)
            with np.load(path) as f:
                moves=f["commands"].reshape(5,8,25,2)
                np.testing.assert_array_equal(moves,np.broadcast_to(moves[:,:1],moves.shape))

    def test_reject_invalid_decisions(self):
        for bad in [np.zeros((24,2)),np.full((25,2),1.001),np.full((25,2),np.nan),np.zeros((25,2),complex)]:
            with self.assertRaises(ValueError):c._actions(bad)
        for bad in [-1,True,8,1.0]:
            with self.assertRaises(ValueError):c.evaluate(lambda *a:bad,layouts=1,interface='menu')
if __name__=='__main__':unittest.main()
