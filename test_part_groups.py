"""Small, deterministic cross-drawing matching and quantity regressions."""
import unittest

import cv2
import numpy as np

from part_groups import Profile, make_groups, rotated


def shape(x=0.25):
    mask=np.zeros((160,160),np.uint8)
    cv2.rectangle(mask,(4,4),(155,155),1,2)
    cv2.circle(mask,(int(4+151*x),36),8,1,2)
    return Profile(mask,[(x,.21,.12)],(20.,40.))


def compare(*cases):
    data={"rows":[],"dimensions":[]}
    profiles={}
    for code,label,qty,p,w,h,op in cases:
        data["rows"].append([code,"name",label,"part","",qty,"","part.pdf"])
        data["dimensions"].append([code,label,1,w,h,"","",op])
        profiles[code,label]=p
    return make_groups(data,profiles)


class MatchingTests(unittest.TestCase):
    def test_rotation_and_separate_machining(self):
        result=compare(("a","B",2,shape(),"20","40","M5 THRU"),
                       ("b","G",5,rotated(shape(),1),"40","20","M5 DP10"),
                       ("c","F",3,shape(),"20","40","m5 thru"))
        self.assertEqual(len(result["groups"]),1)
        g=result["groups"][0]
        self.assertEqual(g["total"],10)
        self.assertEqual(sorted(v["total"] for v in g["variants"]),[5,5])

    def test_different_holes_or_printed_dimensions(self):
        result=compare(("a","B",3,shape(),"20","40",""),
                       ("b","B",1,shape(.5),"20","40",""),
                       ("c","B",4,shape(),"21","40",""))
        self.assertFalse(result["groups"])

    def test_estimate_does_not_bridge_printed_sizes(self):
        result=compare(("a","A",3,shape(),"20","40",""),
                       ("b","A",1,shape(),"21","40",""),
                       ("c","D",2,shape(),"","40",""))
        self.assertEqual(len(result["groups"]),1)
        self.assertTrue(result["groups"][0]["estimated"])
        self.assertEqual(len(result["excluded"]),1)

    def test_no_duplicates_within_one_drawing_or_unverified_quantity(self):
        result=compare(("a","B",3,shape(),"20","40",""),
                       ("a","D",2,shape(),"20","40",""),
                       ("b","B","?",shape(),"20","40",""))
        self.assertFalse(result["groups"])
        self.assertEqual(len(result["excluded"]),3)


if __name__=="__main__":
    unittest.main()
