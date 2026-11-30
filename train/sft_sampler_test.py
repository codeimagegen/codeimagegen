"""LengthMatchedSampler: every example once per epoch, ranks get similar lengths in a micro-batch (through accelerate's
own sharding), every update spans the length bands, and the order is fixed by (seed, epoch)."""
import random, statistics as st, unittest
from accelerate.data_loader import BatchSamplerShard
from torch.utils.data import BatchSampler
from sft_sampler import LengthMatchedSampler

def lengths(n, seed=0):  # distinct, so an example's place in its sorted block is unambiguous
    return random.Random(seed).sample(range(1000, 1000 + 4 * n), n)

def spread(order, L, ranks):  # mean (longest - shortest) over the micro-batches
    g = [order[i:i + ranks] for i in range(0, len(order) - ranks + 1, ranks)]
    return st.mean(max(L[i] for i in x) - min(L[i] for i in x) for x in g)

class SamplerTests(unittest.TestCase):
    def test_every_example_once_per_epoch(self):
        for n, ranks, acc in ((35000, 8, 4), (640, 8, 4), (700, 8, 4), (323, 8, 4), (37, 4, 8), (5, 8, 4)):
            for epoch in (0, 1):
                o = LengthMatchedSampler(lengths(n), ranks, acc, seed=42).order(epoch)
                self.assertEqual(sorted(o), list(range(n)), (n, ranks, acc))

    def test_a_micro_batch_holds_similar_lengths_and_random_order_does_not(self):
        L = lengths(3200); o = LengthMatchedSampler(L, 8, 4).order()
        shuffled = list(range(3200)); random.Random(1).shuffle(shuffled)
        self.assertLess(spread(o, L, 8), spread(shuffled, L, 8) / 10)

    def test_every_update_of_a_full_block_takes_one_group_from_each_length_band(self):
        for ranks, acc in ((8, 4), (4, 8)):
            L = lengths(960, seed=3); o = LengthMatchedSampler(L, ranks, acc).order(); block = ranks * acc * 10
            for b in range(0, 960, block):
                part = o[b:b + block]; place = {i: k for k, i in enumerate(sorted(part, key=lambda i: L[i]))}
                band = lambda i: place[i] // (ranks * 10)
                for u in range(0, block, ranks * acc):
                    groups = [part[g:g + ranks] for g in range(u, u + ranks * acc, ranks)]
                    for g in groups:
                        self.assertEqual(len({band(i) for i in g}), 1)       # a micro-batch is one band
                    self.assertEqual(sorted(band(g[0]) for g in groups), list(range(acc)))  # an update is all bands

    def test_order_is_fixed_by_seed_and_epoch(self):
        L = lengths(700); s = LengthMatchedSampler(L, 8, 4, seed=42)
        self.assertEqual(s.order(0), LengthMatchedSampler(L, 8, 4, seed=42).order(0))
        self.assertNotEqual(s.order(0), s.order(1))
        self.assertNotEqual(s.order(0), LengthMatchedSampler(L, 8, 4, seed=43).order(0))
        s.set_epoch(1); self.assertEqual(list(s), s.order(1))

    def test_accelerate_gives_each_rank_one_example_of_the_same_group(self):
        L = lengths(640); s = LengthMatchedSampler(L, 8, 4); o = s.order()
        per_rank = [[b[0] for b in BatchSamplerShard(BatchSampler(s, 1, False), num_processes=8, process_index=r)] for r in range(8)]
        self.assertEqual({len(p) for p in per_rank}, {80})
        for m in range(80):
            self.assertEqual([per_rank[r][m] for r in range(8)], o[m * 8:(m + 1) * 8])

    def test_a_group_short_of_the_ranks_stays_last(self):
        L = lengths(338); tail = LengthMatchedSampler(L, 8, 4).order()[320:]  # 2 groups of 8 and one of 2 after the full block
        self.assertEqual(len(tail), 18)
        self.assertEqual(set(tail[16:]), set(sorted(tail, key=lambda i: L[i])[16:]))  # the short group is the 2 longest, kept last

    def test_updates_per_epoch_counts_as_transformers_does(self):
        self.assertEqual(LengthMatchedSampler(lengths(35000), 8, 4).updates_per_epoch(), 1094)  # 4375 batches per rank, in 4s
        self.assertEqual(LengthMatchedSampler(lengths(640), 8, 4).updates_per_epoch(), 20)

if __name__ == '__main__':
    unittest.main()
