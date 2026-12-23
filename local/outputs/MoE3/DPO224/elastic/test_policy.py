"""CPU-only Windows resource rules. No model load or system changes."""
from pathlib import Path
import unittest,argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy import choose,add_options

class Check(unittest.TestCase):
    def args(self,*extra):
        p=argparse.ArgumentParser()
        p.add_argument('--gpu',type=int)
        add_options(p)
        return p.parse_args(['--elastic',*extra])
    def test_exact_control(self):
        self.assertEqual(choose(self.args('--gpu','4800','--slots','4096'),7834,6000,9100,16384),(4800,3722,4096,493))
        self.assertEqual(choose(self.args('--gpu','3302','--slots','2560'),7834,6000,9100,16384),(3302,2560,2560,2))
    def test_keep_floor(self):
        for free,avail,commit in [(1800,8000,11000),(7800,2100,11000),(7800,7000,4640)]:
            with self.assertRaises(RuntimeError):choose(self.args(),free,avail,commit,8000)
        with self.assertRaises(RuntimeError):choose(self.args('--reserve-mib','4096'),7800,4400,11000,8000)
        with self.assertRaises(RuntimeError):choose(self.args('--gpu','4800','--slots','2560'),7800,6000,9800,8000)
    def test_autobudget(self):
        p=self.args()
        for free in (3200,4280,5800,7834):
            for commit in (4800,5200,7200,9100,16000):
                v,g,n,m=choose(p,free,6200,commit,15000)
                self.assertTrue(768<=v<=min(free-2290,commit-3950))
                self.assertTrue(g<=n<=max(g,4608) and 0<=n-g<=2752)
                self.assertLessEqual(m,3614)
        self.assertGreater(choose(p,7800,6200,9200,16000)[0],choose(p,7800,6200,7500,16000)[0])
        self.assertLess(choose(p,5700,6200,9200,16000)[0],choose(p,7800,6200,9200,16000)[0])
    def test_scratch_fallback(self):
        _,gpu,total,_=choose(self.args(),7800,6200,9000,1620)
        self.assertEqual(gpu,total)
if __name__=='__main__':unittest.main()
