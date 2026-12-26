"""Read-only audit of pinned historical files. Requires a local Git object store."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

ROOT = Path(__file__).resolve().parent
MA = ROOT.parent
FILES = ("report","verification","protocol","table")
HASH = re.compile("[a-f0-9]{40}")
VALID = {"ledger","disposition","reconciled","feasibility","pilot","follow_up"}
EXCLUSIONS = {("MA-1066","1"):"MA-XXX",("MA-898","1"):"MA-897"}


def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def write(path,items):
    with path.open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def key(row):
    return row["id"],str(row["variant"])


def validate(row):
    ident = row["id"]
    assert re.fullmatch(r"MA-[0-9]{3,}",ident)
    assert row["scope"] in VALID and int(row["variant"])>=1
    assert row["folder"].startswith("experiments/mirror_applications/"+ident.lower()+"-")
    assert HASH.fullmatch(row["revision"])
    assert not row["protocol_revision"] or HASH.fullmatch(row["protocol_revision"])
    for part in FILES:
        name = "PROTOCOL.json" if part=="protocol" else row[part]
        if not name:
            assert part=="table" and ident=="MA-594" and row["table_blob"]==""
            continue
        assert ".." not in PurePosixPath(row["folder"]+"/"+name).parts
        assert re.fullmatch("[A-Za-z0-9_./-]+",row["folder"]+"/"+name)
        assert HASH.fullmatch(row[part+"_blob"])
        yield part,(row.get(part+"_revision") or row["revision"]),row["folder"]+"/"+name,row[part+"_blob"]


def blob_reader(git):
    return subprocess.Popen(git+["cat-file","--batch"],stdin=subprocess.PIPE,stdout=subprocess.PIPE)


def inspect_blob(reader,oid,kind):
    reader.stdin.write((oid+"\n").encode())
    reader.stdin.flush()
    header = reader.stdout.readline().split()
    assert len(header)==3 and header[:2]==[oid.encode(),kind], (oid,header)
    raw = reader.stdout.read(int(header[2]))
    assert reader.stdout.read(1)==b"\n" and len(raw)==int(header[2])
    content = kind+b" "+header[2]+b"\x00"+raw
    assert hashlib.sha1(content).hexdigest()==oid
    return raw


def walk(git,links):
    """Check SHA-1 object identity along each path, including intermediate trees."""
    revisions = sorted(set(rev for rev,_,_ in links))
    trees = {}
    traversed = {}
    with blob_reader(git) as reader:
        try:
            for rev in revisions:
                line = inspect_blob(reader,rev,b"commit").split(b"\n",1)[0]
                assert line.startswith(b"tree ")
                trees[rev] = line[5:].decode()
            for rev,name,oid in links:
                location = trees[rev]
                for entry in name.split("/"):
                    if location not in traversed:
                        data = inspect_blob(reader,location,b"tree")
                        nodes = {}
                        pos = 0
                        while pos<len(data):
                            start = data.index(b" ",pos)+1
                            stop = data.index(b"\x00",start)
                            nodes[data[start:stop]] = data[stop+1:stop+21].hex()
                            pos = stop+21
                        traversed[location] = nodes
                    location = traversed[location][entry.encode()]
                assert location==oid, (rev,name,location,oid)
        finally:
            reader.stdin.close()
    assert reader.returncode==0
    return len(revisions),len(traversed)


def marker(record,parent,flag):
    obj = record.get(parent)
    v = obj.get(flag) if isinstance(obj,dict) else None
    return "yes" if v is True else "no" if v is False else ""


def inspect(row,parts):
    assert len(parts["report"].strip())>30
    v = json.loads(parts["verification"])
    assert isinstance(v,dict)
    tag = v.get("experiment_id",v.get("id",""))
    ident = row["id"]
    if key(row) in EXCLUSIONS:
        assert tag==EXCLUSIONS[key(row)] and row["scope"]=="feasibility"
    else:
        assert not tag or tag==ident, (key(row),tag)
    tests = v.get("tests")
    if isinstance(tests,dict) and row["scope"] in ("ledger","reconciled","follow_up"):
        assert tests.get("failed") in (0,None,"0")
    try:
        protocol = json.loads(parts["protocol"])
        assert protocol.get("experiment_id",protocol.get("id",ident))==ident
        syntax = "valid"
    except json.JSONDecodeError:
        assert ident=="MA-436"
        syntax = "malformed"
    lines = None
    if "table" in parts:
        lines = list(csv.reader(io.StringIO(parts["table"].decode("utf-8-sig"))))
        lines = [r for r in lines if any(r)]
    return dict(id=ident,variant=row["variant"],protocol_syntax=syntax,
                verification_id=tag or "",table_rows="" if lines is None else max(0,len(lines)-1),
                reported_replay=marker(v,"metric_replay","checked"),
                reported_roundtrip=marker(v,"serialization","roundtrip_checked"))


def check_coverage(rows,claims,registry):
    assert len(set(key(x) for x in rows))==len(rows)
    assert len({r["id"] for r in registry})==len(registry)
    reg = {r["id"]:r["status"] for r in registry}
    assert len({r["id"] for r in claims})==len(claims)
    for claim in claims:
        assert reg[claim["id"]]==claim["status"]
        signed = [r for r in rows if r["id"]==claim["id"] and r["scope"] in
                  ("ledger","disposition","reconciled")]
        assert signed and any(r["local_status"]==claim["status"] for r in signed), claim["id"]
        for r in signed:
            assert r["folder"] in claim["report_path"].replace("mirror-applications","mirror_applications") or (
                claim["id"]=="MA-314" and r["variant"]=="2"),key(r)
    ids = {r["id"] for r in claims}
    assert all(r["id"] in reg and (r["id"] in ids or r["scope"] in ("feasibility","pilot")) for r in rows)


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(git,coverage=True):
    rows = read(ROOT/"PINS.csv")
    tests = json.loads((ROOT/"HISTORICAL_CHECKS.json").read_text())["tests"]
    assert {key(r) for r in rows if r["scope"]=="reconciled"}=={key(t) for t in tests}
    assert all(t["tests_passed"]>0 and t["tests_failed"]==0 for t in tests)
    check = {key(t):t for t in tests}
    if coverage:
        check_coverage(rows,read(MA/"CLAIM_LEDGER.csv"),read(MA/"IDEA_REGISTRY.csv"))
    paths = [a[1:] for r in rows for a in validate(r)]
    for r in rows:
        if key(r) in check:
            t = check[key(r)]
            assert t["commit"]==r["revision"] and t["scoped_decision"]==r["local_status"]
            paths.extend((r["revision"],r["folder"]+"/"+name,oid) for name,oid in t["test_files"].items())
    commits,trees = walk(git,paths)
    records = []
    with blob_reader(git) as reader:
        try:
            for r in rows:
                parts = {k:inspect_blob(reader,oid,b"blob") for k,_,_,oid in validate(r)}
                records.append(inspect(r,parts))
                if key(r) in check:
                    for oid in check[key(r)]["test_files"].values():
                        inspect_blob(reader,oid,b"blob")
        finally:
            reader.stdin.close()
    assert reader.returncode==0
    result = dict(pins=len(rows),ids=len({r["id"] for r in rows}),paths_checked=len(paths),
                  objects=dict(commits=commits,trees=trees,blobs=len({p[2] for p in paths})),
                  by_scope=dict(Counter(r["scope"] for r in rows)),historical_suites=len(tests),
                  historical_tests_passed=sum(t["tests_passed"] for t in tests),
                  invalid_protocols=[r["id"] for r in records if r["protocol_syntax"]!="valid"],
                  verifier_id_mismatches=[r["id"] for r in records if r["verification_id"] not in ("",r["id"])],
                  hashes={f:file_digest(ROOT/f) for f in ("PINS.csv","HISTORICAL_CHECKS.json","recheck.py")},
                  scope="Git objects, paths and reported metadata. Scientific replay is limited to HISTORICAL_CHECKS.json.")
    return records,result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--git-dir",type=Path)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    git = ["git"]+(["--git-dir="+str(args.git_dir.resolve())] if args.git_dir else [])+["--no-lazy-fetch"]
    records,result = verify(git)
    output = ROOT/"VERIFICATION.json"
    if args.write:
        write(ROOT/"CHECKS.csv",records)
        result["hashes"]["CHECKS.csv"] = file_digest(ROOT/"CHECKS.csv")
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    else:
        result["hashes"]["CHECKS.csv"] = file_digest(ROOT/"CHECKS.csv")
        assert records==[{**r,"table_rows":int(r["table_rows"]) if r["table_rows"] else ""}
                         for r in read(ROOT/"CHECKS.csv")]
        assert result==json.loads(output.read_text())
    print(json.dumps(result,indent=2))
