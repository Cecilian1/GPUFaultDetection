import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'graph environment with PyTorch required')
class DualFlowTests(unittest.TestCase):
    def setUp(self):
        from gpufault.models.dual_flow_model import DualFlow, GraphBatches
        self.config = {'hidden': 8, 'heads': 2, 'layers': 2, 'dropout':0.0}
        self.arrays = {'embeddings':np.arange(30,dtype=np.float32).reshape(6,5)/30,
                       'dynamic':np.random.default_rng(1).random((2,6,2)).astype(np.float32),
                       'cfg':np.array([[0,1,2,3],[1,2,3,4]]), 'rdg':np.array([[0,3],[2,4]])}
        self.graphs = GraphBatches(self.arrays,self.config,torch.device('cpu'))
        self.model = DualFlow(5,2,self.config)
        self.context = np.array([[0.2,0.3],[0.4,0.5]],dtype=np.float32)

    def test_sparse_mean_matches_dense(self):
        from gpufault.models.dual_flow_model import incoming_mean
        h = torch.arange(12,dtype=torch.float32).reshape(4,3)
        e = torch.tensor([[0,1,1,2,3],[0,1,2,2,3]])
        dense = torch.zeros(4,4)
        for a,b in e.T: dense[b,a] = 1
        expected = (dense/dense.sum(1,keepdim=True))@h
        torch.testing.assert_close(incoming_mean(h,e),expected)

    def test_exact_neighborhood_matches_full_graph(self):
        model = self.model.eval()
        local = model(*self.graphs.pack([2],[0],self.context[:1]))
        count = 6
        def edges(a):
            return torch.tensor(np.concatenate([a,np.stack([np.arange(count)]*2)],1))
        full = model(self.graphs.embedding,torch.tensor(self.context[:1]),torch.zeros(count,dtype=torch.long),
                     torch.tensor([2]),edges(self.arrays['cfg']),edges(self.arrays['rdg']),self.graphs.dynamic[0])
        torch.testing.assert_close(local,full)

    def test_static_ignores_counts_and_dynamic_uses_them(self):
        batch = self.graphs.pack([2,4],[0,1],self.context)
        self.model.eval()
        changed = (*batch[:-1], torch.zeros_like(batch[-1]))
        torch.testing.assert_close(self.model(*batch),self.model(*changed))
        self.model.variant = 'dynamic'
        with torch.no_grad(): self.model.gate.weight.fill_(0.5)
        self.assertGreater(float((self.model(*batch)-self.model(*changed)).abs().max()),1e-7)

    def test_batch_isolation_and_backward(self):
        batch = self.graphs.pack([2,4],[0,1],self.context)
        model = self.model.eval()
        full = model(*batch)
        for i,target in enumerate([2,4]):
            single = model(*self.graphs.pack([target],[i],self.context[i:i+1]))
            torch.testing.assert_close(full[i:i+1],single)
        torch.nn.functional.cross_entropy(full,torch.tensor([0,2])).backward()
        self.assertTrue(torch.isfinite(model.project.weight.grad).all())


if __name__=='__main__': unittest.main()
