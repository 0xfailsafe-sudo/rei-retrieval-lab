# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from benchmark import (allowed, canonical, compare, cosine, fixture, ranked,
                       serialize, sha, stats, validated_vector)


class Tests(unittest.TestCase):
    def test_fixture_repeatable(self):
        a = fixture(np, 768, 64, 8)
        b = fixture(np, 768, 64, 8)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual(a[1:4], b[1:4])
        np.testing.assert_allclose(np.linalg.norm(a[0], axis=1), 1.0, atol=1e-6)
        for x,y in zip(a[4],b[4]):
            np.testing.assert_array_equal(x[0],y[0])
            self.assertEqual(x[1:],y[1:])

    def test_rank_ties(self):
        self.assertEqual(ranked([.2,.9,.9],["c","b","a"],2),[("a",.9),("b",.9)])

    def test_percentile(self):
        self.assertEqual(stats([float(x) for x in range(1,33)])["p95_ms"],31.0)
        self.assertEqual(stats([1.,2.,3.,4.])["p50_ms"],2.5)

    def test_filter(self):
        self.assertTrue(allowed({"owner":"a","role":"x"},{"owner":"a"}))
        self.assertFalse(allowed({"owner":"a"},{"role":"x"}))

    def test_score(self):
        self.assertAlmostEqual(cosine([1.,1.],[1.,0.]),1/math.sqrt(2))

    def test_checksum(self):
        rows,ids,docs,metadata,_ = fixture(np,32,8,2)
        identity,checksum,d = serialize(rows,ids,docs,metadata,8)[0]
        self.assertEqual(len(validated_vector(identity,checksum,d)),8)
        changed = identity[:-1] + ["[1,2,3]"]
        with self.assertRaises(RuntimeError):
            validated_vector(changed,checksum,d)
        with self.assertRaises(RuntimeError):
            validated_vector(changed,sha(canonical(changed)),d)

    def test_compare(self):
        rec = {"a":("a",{"owner":"x"}),"b":("b",{"owner":"y"}),"c":("c",{"owner":"x"})}
        self.assertEqual(compare([("a",1.),("c",.5)],[("a",1.),("c",.5)],rec,{"owner":"x"}),(1.,0.))
        with self.assertRaises(RuntimeError):
            compare([("a",1.),("a",1.)],[("a",1.),("c",.5)],rec,{"owner":"x"})
        with self.assertRaises(RuntimeError):
            compare([("a",1.),("b",.5)],[("a",1.),("c",.5)],rec,{"owner":"x"})


if __name__=="__main__":
    unittest.main()
