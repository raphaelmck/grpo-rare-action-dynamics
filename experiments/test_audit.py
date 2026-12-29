"""Small exhaustive check of the executable stopping rule."""
from itertools import product, permutations
from unittest import TestCase, main
from unittest.mock import patch
import checkpoint_audit as ca


class Audit(TestCase):
    def test_all_three_row_worlds(self):
        for weights in product((-2, 0, 3), repeat=3):
            delta = dict(enumerate(weights))
            for world in product((False,True), repeat=3):
                for order in permutations(delta):
                    queries = []
                    def label(key):
                        queries.append(key)
                        return world[key]
                    with patch.object(ca,'bad',label):
                        got = ca.certify(order,delta)
                    self.assertEqual(queries,list(order[:got]))
                    first = None
                    for n in range(1,4):
                        vals = [sum(w*y for w,y in zip(weights,other))
                                for other in product((False,True),repeat=3)
                                if all(world[i]==other[i] for i in order[:n])]
                        if min(vals) > 0 or max(vals) < 0:
                            first = n
                            break
                    self.assertEqual(got,first)

if __name__ == '__main__':
    main()
