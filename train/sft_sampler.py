"""SFT training order that keeps the ranks from waiting on each other.

Under FSDP the ranks gather every layer together, so a micro-batch costs the longest sequence on any rank. With one
sequence per rank in random order that is the longest of 8: 17.5 s per update on a 35k SFT set, against
14.8 s when the 8 ranks get sequences of similar length (smoke runs on 8 H100, 12 and 14 updates; about
7 s of an update does not depend on the lengths, so the gain is 15%, not the 27% the lengths alone suggest).

The order, for `ranks` processes and `accumulation` micro-batches per update:
  1. shuffle all examples (seed + epoch);
  2. cut them into blocks of ranks x accumulation x 10 examples (10 updates);
  3. sort a block by length and cut it into groups of `ranks`. A group is one micro-batch, one example per rank:
     accelerate deals example i of the order to rank i % ranks;
  4. split the block's groups into `accumulation` length bands and give every update one group from each band, so every
     update spans the lengths. Grouping by length alone makes updates lopsided, because one teacher's programs are the
     long ones: that teacher's rows per update 6.4 +- 4.7 against 6.4 +- 2.2 in random order; with the bands it is 6.4 +- 2.6;
  5. shuffle the block's updates, each update's micro-batches and each micro-batch's ranks.
The examples after the last full block keep the groups of `ranks` but have no bands.

Every example appears once per epoch, and the order depends only on (seed, epoch). A resume relies on that: transformers
rebuilds the order and skips the batches already trained.
"""
import math
import random

import torch


class LengthMatchedSampler(torch.utils.data.Sampler):
    UPDATES_PER_BLOCK = 10

    def __init__(self, lengths, ranks, accumulation, seed=0):
        self.lengths, self.ranks, self.accumulation = list(lengths), ranks, accumulation
        self.seed, self.epoch = seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def updates_per_epoch(self):
        """As transformers counts them: each rank's batches, in accumulation steps, the last one possibly short."""
        return max(math.ceil(math.ceil(len(self.lengths) / self.ranks) / self.accumulation), 1)

    def order(self, epoch=None):
        rng = random.Random(self.seed + (self.epoch if epoch is None else epoch))
        idx = list(range(len(self.lengths)))
        rng.shuffle(idx)
        groups_per_block = self.accumulation * self.UPDATES_PER_BLOCK
        block = self.ranks * groups_per_block
        out = []
        for start in range(0, len(idx), block):
            part = sorted(idx[start:start + block], key=lambda i: self.lengths[i])
            groups = [part[g:g + self.ranks] for g in range(0, len(part), self.ranks)]
            if len(groups) == groups_per_block and len(groups[-1]) == self.ranks:
                bands = [groups[b * self.UPDATES_PER_BLOCK:(b + 1) * self.UPDATES_PER_BLOCK] for b in range(self.accumulation)]
                for band in bands:
                    rng.shuffle(band)
                updates = [[band[u] for band in bands] for u in range(self.UPDATES_PER_BLOCK)]
                rng.shuffle(updates)
                for update in updates:
                    rng.shuffle(update)
                groups = [g for update in updates for g in update]
            else:  # the examples after the last full block; a group short of `ranks` stays last, or it would shift the ranks
                short = [groups.pop()] if len(groups[-1]) < self.ranks else []
                rng.shuffle(groups)
                groups += short
            for g in groups:
                rng.shuffle(g)
                out += g
        return out

    def __iter__(self):
        return iter(self.order())

    def __len__(self):
        return len(self.lengths)
