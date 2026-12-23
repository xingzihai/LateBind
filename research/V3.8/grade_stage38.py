"""Score finished job directories with the V3.7 offline worker. Parallelism is across jobs."""
import sys
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
from judge38 import score
from concurrent.futures import ThreadPoolExecutor

def process(folder):
    if folder.is_dir() and list(folder.glob('*.jsonl')):score(folder,'full')
if __name__=='__main__':
    for arg in sys.argv[1:]:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(process,sorted(P(arg).iterdir())))
