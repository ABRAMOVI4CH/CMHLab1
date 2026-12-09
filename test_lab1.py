import unittest

from lab1 import (
    count_naive, count_fastpow, count_iter, count_sp_naive,
    count_sp_fastpow, count_sp_iter, kappa_lab, neighbours, sparse_y,
)


class Lab1Tests(unittest.TestCase):
    def test_full_algorithms_agree(self):
        for b in range(2, 31):
            for a in range(b):
                for c in range(b):
                    with self.subTest(a=a, b=b, c=c):
                        self.assertEqual(
                            count_naive(a,b,c),
                            count_fastpow(a,b,c),
                        )
                        self.assertEqual(
                            count_fastpow(a,b,c),
                            count_iter(a,b,c),
                        )

    def test_sparse_algorithms_agree(self):
        for b in (2,7,499,500,1000):
            for a,c in ((0,0),(0,1),(1,1),(2,1)):
                if a >= b: continue
                with self.subTest(a=a,b=b,c=c):
                    self.assertEqual(count_sp_naive(a,b,c),
                                     count_sp_fastpow(a,b,c))
                    self.assertEqual(count_sp_fastpow(a,b,c),
                                     count_sp_iter(a,b,c))

    def test_edge_cases(self):
        self.assertEqual(count_iter(0,7,0),6)
        self.assertEqual(count_iter(0,7,1),1)
        self.assertEqual(count_sp_fastpow(1,10**12,1),500)
        self.assertEqual(len(sparse_y(7)),7)
        self.assertEqual(len(neighbours(0,2,0)),5)
        self.assertGreaterEqual(kappa_lab((2,7,3)),0)

    def test_invalid_inputs(self):
        for fn in (count_naive,count_fastpow,count_iter,
                   count_sp_naive,count_sp_fastpow,count_sp_iter):
            with self.subTest(fn=fn.__name__):
                with self.assertRaises(ValueError):
                    fn(2,2,0)


if __name__ == "__main__":
    unittest.main()
