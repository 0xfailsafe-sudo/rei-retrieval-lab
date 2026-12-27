# SPDX-License-Identifier: Apache-2.0
"""Reproducible, synthetic-only filtered cosine retrieval benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import tempfile
import time
import urllib.request
import uuid
from importlib.metadata import version

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def allowed(metadata, filters):
    return all(metadata.get(k) == v for k, v in filters.items())


def ranked(scores, ids, k=10):
    return sorted(zip(ids, map(float, scores)), key=lambda p: (-p[1], p[0]))[:k]


def normalize_score(score):
    return (float(score) + 1.0) / 2.0


def stats(values):
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "p50_ms": round(statistics.median(ordered), 4),
        "p95_ms": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 4),
        "max_ms": round(ordered[-1], 4),
    }


def fixture(np, n, d, query_count=32, seed=32790):
    # Same clustered vector distribution and filtered query sequence as the
    # historical experiment; labels below are entirely synthetic.
    rng = np.random.default_rng(seed)
    anchors = rng.normal(size=(64, d)).astype("float32")
    anchors /= np.linalg.norm(anchors, axis=1, keepdims=True)
    rows = anchors[np.arange(n) % 64] + rng.normal(0, .028, (n, d)).astype("float32")
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, "rei-retrieval-synthetic-" + str(i))) for i in range(n)]
    metadata = [
        {"owner": f"fixture-{i % 3}", "file_id": f"file-{i % 23}",
         "hash": sha(f"text {i}".encode()), "role": ("user" if i % 2 else "assistant"),
         "revision": str(i % 5), "ordinal": i}
        for i in range(n)
    ]
    documents = [f"Synthetic text {i}, topic {i % 64}; reference {m['file_id']}"
                 for i, m in enumerate(metadata)]
    queries = []
    for j in range(query_count):
        i = (j * 173 + 31) % n
        f = {"owner": metadata[i]["owner"]}
        field = (None, "role", "file_id", "revision")[j % 4]
        if field:
            f[field] = metadata[i][field]
        q = rows[i] + rng.normal(0, .006, d).astype("float32")
        q /= np.linalg.norm(q)
        queries.append((q, f, ids[i]))
    return rows, ids, documents, metadata, queries


def serialize(rows, ids, docs, metadata, d):
    provider = sha(b"Synthetic vector provider")
    result = []
    for i, row in enumerate(rows):
        raw = canonical(row.tolist()).decode()
        source = sha(docs[i].encode())
        identity = [metadata[i]["owner"], provider, ids[i], source, raw]
        result.append((identity, sha(canonical(identity)), d))
    return result


def validated_vector(identity, checksum, dimensions):
    require(sha(canonical(identity)) == checksum, "vector checksum mismatch")
    v = json.loads(identity[-1])
    require(isinstance(v, list) and len(v) == dimensions and
            all(type(x) in (float, int) and math.isfinite(x) and abs(x) <= 1e10 for x in v)
            and any(v), "invalid vector")
    return v


def cosine(a, b):
    return sum(x*y for x,y in zip(a,b)) / math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))


def compare(got, oracle, records, filters):
    ids = [i for i, _ in got]
    require(len(ids) == len(oracle) and len(set(ids)) == len(ids), "result count or duplicate")
    require(all(i in records and allowed(records[i][1], filters) for i in ids), "filter boundary")
    require(all(math.isfinite(s) for _, s in got), "non-finite score")
    expected = dict(oracle)
    errors = [abs(float(s) - expected[i]) for i, s in got if i in expected]
    return len(set(ids) & expected.keys()) / len(expected), max(errors, default=0.0)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("HTTP redirect blocked")


class Qdrant:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        self.path = "/collections/rei_retrieval_lab_" + uuid.uuid4().hex

    def request(self, method, path, body=None):
        require(path.startswith("/") and "://" not in path, "invalid request path")
        req = urllib.request.Request(self.base + path, method=method,
                                     data=None if body is None else canonical(body),
                                     headers={"Content-Type": "application/json"})
        with self.opener.open(req, timeout=60) as response:
            return json.load(response)

    def close(self):
        self.request("DELETE", self.path)

    def build(self, np, rows, ids, docs, metadata):
        n, d = rows.shape
        self.request("PUT", self.path, {
            "vectors": {"size": d, "distance": "Cosine", "on_disk": False},
            "hnsw_config": {"m": 16, "ef_construct": 100},
            "optimizers_config": {"indexing_threshold": 50 if n < 1000 else 1000},
        })
        try:
            for field in ("owner", "file_id", "role", "revision"):
                self.request("PUT", self.path+"/index?wait=true",
                             {"field_name": "metadata."+field, "field_schema": "keyword"})
            for i in range(0,n,128):
                self.request("PUT", self.path+"/points?wait=true", {"points": [
                    {"id": k, "vector": v.tolist(), "payload": {"text": doc, "metadata": m}}
                    for k,v,doc,m in zip(ids[i:i+128],rows[i:i+128],docs[i:i+128],metadata[i:i+128])]})
            deadline = time.monotonic() + (25 if n < 1000 else 120)
            while True:
                info = self.request("GET", self.path)["result"]
                if self.index_ready(info,n) or time.monotonic() > deadline:
                    break
                time.sleep(.5)
            require(info["points_count"] == n, "Qdrant count mismatch")
            build_end = time.perf_counter()
            for i in range(0,n,128):
                points = self.request("POST", self.path+"/points",
                                      {"ids": ids[i:i+128], "with_payload": True, "with_vector": True})["result"]
                require(set(p["id"] for p in points) == set(ids[i:i+128]), "Qdrant readback ID mismatch")
                for p in points:
                    m = p["payload"]["metadata"]
                    j = m["ordinal"]
                    require(p["id"] == ids[j] and p["payload"]["text"] == docs[j] and m == metadata[j],
                            "Qdrant payload mismatch")
                    require(float(np.max(np.abs(np.asarray(p["vector"])-rows[j]))) < 1e-5,
                            "Qdrant vector mismatch")
            return info, build_end
        except BaseException:
            self.close()
            raise

    @staticmethod
    def index_ready(info,n):
        return info["status"] == "green" and info.get("indexed_vectors_count",0) >= int(n*.9)

    def query(self, v, f, exact, records, k):
        a = self.request("POST", self.path+"/points/query", {
            "query": v.tolist(), "filter": {"must": [
                {"key":"metadata."+field, "match":{"value":value}} for field,value in f.items()]},
            "limit": k, "with_payload": True, "params": {"exact": exact, "hnsw_ef":100},
        })["result"]["points"]
        for p in a:
            require(records[p["id"]] == (p["payload"]["text"],p["payload"]["metadata"]),
                    "Qdrant query payload mismatch")
        return [(p["id"], normalize_score(p["score"])) for p in a]


def benchmark(args):
    # Set before first NumPy/Chroma import. Record requested rather than verified thread count.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    import numpy as np
    rows, ids, docs, metadata, queries = fixture(np,args.records,args.dimensions,args.queries,args.seed)
    records = dict(zip(ids,zip(docs,metadata)))
    serial = serialize(rows,ids,docs,metadata,args.dimensions)
    start = time.perf_counter()
    checked = [validated_vector(*r) for r in serial]
    matrix = np.asarray(checked,dtype="float32")
    matrix /= np.linalg.norm(matrix,axis=1,keepdims=True)
    del checked
    cache_ms = (time.perf_counter()-start)*1000
    reference = rows.astype("float64")
    reference /= np.linalg.norm(reference,axis=1,keepdims=True)
    oracle = []
    for q,f,_ in queries:
        mask = np.array([allowed(m,f) for m in metadata])
        q64 = q.astype("float64")
        q64 /= np.linalg.norm(q64)
        exact = ranked(reference[mask] @ q64, [i for i,m in zip(ids,mask) if m], args.k)
        oracle.append([(i,normalize_score(s)) for i,s in exact])
    for result in oracle:
        require(bool(result),"empty filtered candidate set")

    def mat(q,f):
        mask = np.array([allowed(m,f) for m in metadata])
        return [(i,normalize_score(s)) for i,s in ranked(matrix[mask] @ q,[i for i,m in zip(ids,mask) if m],args.k)]

    def scalar(q,f):
        q = q.tolist()
        return sorted([(i,normalize_score(cosine(q,validated_vector(*record))))
                       for i,m,record in zip(ids,metadata,serial) if allowed(m,f)],
                      key=lambda x:(-x[1],x[0]))[:args.k]

    arms = {"matrix_f32_exact":mat}
    if args.scalar_queries:
        arms["json_scalar_subset"] = scalar
    build = {"matrix_validation_build_ms": round(cache_ms,2), "matrix_bytes": int(matrix.nbytes)}
    backends = {"numpy":np.__version__}
    qdrant = None
    temp = None
    try:
        # Backend setup/readback is separate from timed queries.
        if args.chroma:
            import chromadb
            from chromadb.config import Settings
            temp = tempfile.TemporaryDirectory(prefix="rei-retrieval-",ignore_cleanup_errors=True)
            start = time.perf_counter()
            client = chromadb.PersistentClient(path=temp.name,settings=Settings(anonymized_telemetry=False,allow_reset=False))
            col = client.create_collection("synthetic_fixture",metadata={"hnsw:space":"cosine"},embedding_function=None)
            for i in range(0,len(ids),256):
                col.add(ids=ids[i:i+256],embeddings=rows[i:i+256].tolist(),documents=docs[i:i+256],metadatas=metadata[i:i+256])
            require(col.count()==len(ids),"Chroma count mismatch")
            build["chroma_build_ms"] = round((time.perf_counter()-start)*1000,2)
            for i in range(0,len(ids),256):
                a = col.get(ids=ids[i:i+256],include=["documents","metadatas","embeddings"])
                require(set(a["ids"])==set(ids[i:i+256]),"Chroma readback ID mismatch")
                for k,doc,m,v in zip(a["ids"],a["documents"],a["metadatas"],a["embeddings"]):
                    require(records[k] == (doc,m),"Chroma payload mismatch")
                    require(float(np.max(np.abs(np.asarray(v)-rows[m["ordinal"]]))) < 1e-5,"Chroma vector mismatch")
            def ch(q,f):
                terms=[{k:{"$eq":v}} for k,v in f.items()]
                result = col.query(query_embeddings=[q.tolist()],where=terms[0] if len(terms)==1 else {"$and":terms},
                                   n_results=args.k,include=["documents","metadatas","distances"])
                for k,doc,m in zip(result["ids"][0],result["documents"][0],result["metadatas"][0]):
                    require(records[k]==(doc,m),"Chroma query payload mismatch")
                return [(k,(2-float(s))/2) for k,s in zip(result["ids"][0],result["distances"][0])]
            arms["chroma_native"] = ch
            backends["chromadb"] = version("chromadb")
        if args.qdrant:
            candidate=Qdrant(args.qdrant_port)
            backends["qdrant"] = candidate.request("GET","/")["version"]
            start = time.perf_counter()
            info,end = candidate.build(np,rows,ids,docs,metadata)
            qdrant=candidate
            build["qdrant_build_and_index_ms"] = round((end-start)*1000,2)
            build["qdrant_status"]=info["status"]
            build["indexed_vectors_count"]=info.get("indexed_vectors_count",0)
            build["ann_index_ready"]=qdrant.index_ready(info,args.records)
            arms["qdrant_server_exact"] = lambda q,f:qdrant.query(q,f,True,records,args.k)
            arms["qdrant_server_ann"] = lambda q,f:qdrant.query(q,f,False,records,args.k)
        # Match the historical arm order; rotate per query.
        order = [k for k in ("matrix_f32_exact","chroma_native","qdrant_server_exact","qdrant_server_ann","json_scalar_subset") if k in arms]
        measurements={k:[] for k in order}
        for j,(q,f,_) in enumerate(queries):
            for method in order[j%len(order):]+order[:j%len(order)]:
                if method=="json_scalar_subset" and j>=args.scalar_queries:
                    continue
                start=time.perf_counter()
                got=arms[method](q,f)
                elapsed=(time.perf_counter()-start)*1000
                recall,err=compare(got,oracle[j],records,f)
                measurements[method].append((elapsed,recall,got[0][0]==oracle[j][0][0],err))
        summaries={}
        for method, trials in measurements.items():
            summaries[method]={"all":stats([x[0] for x in trials]),
                 "first_query_after_readback_ms":round(trials[0][0],4),
                 "warm":stats([x[0] for x in trials[1:]]) if len(trials)>1 else None,
                 "mean_recall":statistics.mean(x[1] for x in trials),
                 "min_recall":min(x[1] for x in trials),
                 "top1_correct":sum(x[2] for x in trials),
                 "max_score_error":max(x[3] for x in trials)}
            if method in ("matrix_f32_exact","json_scalar_subset","qdrant_server_exact"):
                require(summaries[method]["min_recall"]==1 and
                        summaries[method]["top1_correct"]==len(trials) and
                        summaries[method]["max_score_error"]<.0001,
                        f"exact equivalence failed: {method}")
        paired={}
        if "json_scalar_subset" in measurements:
            scalar_trials=measurements["json_scalar_subset"]
            for method in order:
                if method!="json_scalar_subset":
                    paired[method]={"n":len(scalar_trials),"median_scalar_over_arm":round(
                        statistics.median(a[0]/b[0] for a,b in zip(scalar_trials,measurements[method])),3)}
        return {"synthetic_only":True,"python":platform.python_version(),"platform":platform.system(),
                "versions":backends,"requested_cpu_threads":args.threads,"records":args.records,
                "dimensions":args.dimensions,"query_count":args.queries,"seed":args.seed,
                "top_k":args.k, "build":build,"measurements":summaries,
                "scalar_paired_speedup":paired}
    finally:
        if qdrant is not None:
            qdrant.close()
        if temp is not None:
            temp.cleanup()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records",type=int,default=6144)
    parser.add_argument("--dimensions",type=int,default=1024)
    parser.add_argument("--queries",type=int,default=32)
    parser.add_argument("--seed",type=int,default=32790)
    parser.add_argument("--k",type=int,default=10)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--scalar-queries",type=int,default=8)
    parser.add_argument("--chroma",action="store_true",help="benchmark optional installed ChromaDB")
    parser.add_argument("--qdrant",action="store_true",help="benchmark dedicated local Qdrant server")
    parser.add_argument("--qdrant-port",type=int,default=6333)
    parser.add_argument("--output",help="write JSON to a new file without overwriting existing files")
    args=parser.parse_args()
    if not (1<=args.records<=100000 and 8<=args.dimensions<=8192 and 1<=args.queries<=1000
            and 0<=args.scalar_queries<=args.queries and 1<=args.k<=args.records
            and 1<=args.threads<=64 and 0<=args.seed<=2**32-1 and 1<=args.qdrant_port<=65535
            and args.records*args.dimensions<=100_000_000):
        parser.error("parameters out of range")
    report=benchmark(args)
    output=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if args.output:
        with open(args.output,"x",encoding="utf-8") as file:
            file.write(output)
    print(output,end="")


if __name__=="__main__":
    main()
