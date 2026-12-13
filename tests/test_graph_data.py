import unittest
import numpy as np
from gpufault.data.graph_data import control_edges, reaching_edges, normalize_counts


def node(op='MOV', defs=(), uses=(), predicated=False, target=None, function='kernel', text=None):
    return {'op':op,'defs':defs,'uses':uses,'predicated':predicated,
            'target':target,'function':function,'text':text or op}


class GraphDataTests(unittest.TestCase):
    def test_branch_and_loop_edges(self):
        nodes = [node('BRA',predicated=True,target='end'),node(),node('BRA',target='loop'),node('EXIT')]
        edges = control_edges(nodes, {'end':3,'loop':0})
        self.assertEqual(set(edges), {(0,1),(0,3),(1,2),(2,0)})

    def test_overwrite_predication_and_loop(self):
        nodes = [node(defs=['R1']),node(defs=['R1'],predicated=True),node(uses=['R1'])]
        self.assertEqual(set(reaching_edges(nodes,[(0,1),(1,2)])), {(0,2),(1,2)})
        nodes[1]['predicated'] = False
        self.assertEqual(reaching_edges(nodes,[(0,1),(1,2)]), [(1,2)])
        self.assertIn((1,0), reaching_edges([node(uses=['R1']),node(defs=['R1'])],[(0,1),(1,0)]))

    def test_call_and_return(self):
        nodes = [node('CALL',target='helper'), node('EXIT'),node(function='helper'),node('RET',function='helper')]
        self.assertEqual(set(control_edges(nodes,{'helper':2})),{(0,2),(2,3),(3,1)})

    def test_unresolved_target_rejected(self):
        with self.assertRaises(ValueError): control_edges([node('BRA',target='missing')],{})

    def test_counts_constant_and_active(self):
        result = normalize_counts([[5,5],[0,10],[0,0]])
        np.testing.assert_array_equal(result[:,:,0], [[0,0],[0,1],[0,0]])
        np.testing.assert_array_equal(result[:,:,1], [[1,1],[0,1],[0,0]])
        self.assertTrue(np.isfinite(result).all())


if __name__=='__main__': unittest.main()
