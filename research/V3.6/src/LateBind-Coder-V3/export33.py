"""Read data fields only. Use a local file pinned by content hash."""
from pathlib import Path
import hashlib
import sys
import duckdb

if __name__=='__main__':
    d=Path(sys.argv[1])
    shard=d/'bigcode.parquet'
    with shard.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!='7bd6092e9940aedebe31f7049c460ba1549a920de5cb4b9bb36b0093cd51fc93':
            raise ValueError('BigCode hash mismatch')
    out=d/'bigcode.jsonl'
    if out.exists():
        raise FileExistsError(out)
    n=duckdb.connect().execute('COPY (SELECT id, instruction, response FROM read_parquet(?)) TO ? (FORMAT JSON)',
                               [str(shard),str(out)]).fetchone()
    assert n==(50661,)
    print(n)
