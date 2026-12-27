"""Match generation observations per request without changing generation."""
class Pairing:
    def __init__(self, reference):
        self.groups = [[] for _ in range(4)]
        self.prefix = [True]*4
        self.counts = [0]*4
        for index, row in enumerate(reference):
            request = row['request']
            assert 0 <= request < 4
            self.groups[request].append((index, row))
        assert all(self.groups)

    def observe(self, row):
        request = row['request']
        assert 0 <= request < 4
        step = self.counts[request]
        self.counts[request] += 1
        group = self.groups[request]
        if step >= len(group):
            self.prefix[request] = False
            return dict(step=step, reference_index=None, comparable=False, reason='extra_step')
        index, ref = group[step]
        self.prefix[request] &= row['input_ids'] == ref['input_ids']
        return dict(step=step, reference_index=index, comparable=self.prefix[request],
                    reason=None if self.prefix[request] else 'divergent_prefix')

    def lengths_equal(self):
        return self.counts == list(map(len,self.groups))
