"""Extract inert data fields from a hash-verified OpenCoder Parquet file (DuckDB 2.0.1)."""
from pathlib import Path
import argparse
import hashlib
import duckdb


def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    d=p.parse_args().folder
    src=d/'educational.parquet'
    dst=d/'educational.jsonl'
    with src.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!='59cc262e240140ca265655a8d14d2a0f28139164a8e532294308692408095759':
            raise ValueError('Unrecognized educational training shard')
    if dst.exists():
        raise FileExistsError(dst)
    con=duckdb.connect()
    copied=con.execute("COPY (SELECT seq_id,instruction,code,entry_point,testcase FROM read_parquet(?)) TO ? (FORMAT JSON)",[str(src),str(dst)]).fetchone()
    if copied!=(118278,):
        raise ValueError('Partition size mismatch')


if __name__=='__main__':
    main()
