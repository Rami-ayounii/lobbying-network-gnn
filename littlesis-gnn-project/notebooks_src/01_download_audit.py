# %% [markdown]
# # LittleSis GNN · 01 — Download and audit (Kaggle, CPU, internet on)
#
# Downloads the LittleSis bulk data (CC BY-SA 4.0, littlesis.org) into this notebook's output,
# records checksums, and audits the raw data **without assuming its field names**: every table's
# schema is printed so the later phases can be written against what is really there.
#
# Nothing here trains a model or chooses the subset. The subset rule is proposed after reading
# this audit and fixed before any model runs.

# %%
import gzip, hashlib, json, os, platform, re, sys, time
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

OUT = "/kaggle/working"
RAW = f"{OUT}/raw"
os.makedirs(RAW, exist_ok=True)
START = datetime.now(timezone.utc).isoformat(timespec="seconds")
print({"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "started_utc": START})
pd.set_option("display.max_columns", 60, "display.width", 200, "display.max_colwidth", 80)

# %%
# Internet check: which hosts can this notebook reach?
import socket
net = {}
for host in ["pypi.org", "www.google.com", "github.com", "littlesis.org", "raw.githubusercontent.com"]:
    try:
        net[host] = socket.gethostbyname(host)
    except OSError as e:
        net[host] = f"FAILED: {e}"
print(json.dumps(net, indent=1))
assert not all(str(v).startswith("FAILED") for v in net.values()), "No internet at all: turn on Internet in the notebook settings (phone-verified account)."

# %% [markdown]
# ## 1. Download (gzipped JSON) and fingerprint

# %%
BASE = "https://littlesis.org/database/public_data/"
FILES = ["entities.json.gz", "relationships.json.gz"]
HEADERS = {"User-Agent": "research-notebook/1.0 (academic link-prediction study)"}
manifest = {}
for name in FILES:
    path = f"{RAW}/{name}"
    url = BASE + name
    t0 = time.time()
    with requests.get(url, headers=HEADERS, stream=True, timeout=600, allow_redirects=True) as r:
        ctype = r.headers.get("Content-Type", "")
        print(name, "HTTP", r.status_code, "|", ctype, "| final URL", r.url)
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        headers = {k: r.headers.get(k) for k in ("Content-Length", "Last-Modified", "ETag", "Content-Type")}
    with open(path, "rb") as f:
        head = f.read(2)
    if head != b"\x1f\x8b":
        snippet = open(path, "rb").read(400)
        raise RuntimeError(f"{name} is not gzip (bot protection page?). First bytes: {snippet!r}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    manifest[name] = {"url": url, "final_url": r.url, "bytes": os.path.getsize(path), "sha256": h.hexdigest(),
                      "http_headers": headers, "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "seconds": round(time.time() - t0, 1)}
    print(json.dumps(manifest[name], indent=1))
manifest["licence"] = "CC BY-SA 4.0 (LittleSis bulk data page); attribution: LittleSis.org"
json.dump(manifest, open(f"{RAW}/MANIFEST.json", "w"), indent=2)

# %% [markdown]
# ## 2. Parse without assuming the structure

# %%
def load_json_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        first = f.read(1)
        f.seek(0)
        if first == "[" or first == "{":
            try:
                obj = json.load(f)
                fmt = "json"
            except json.JSONDecodeError:
                f.seek(0)
                obj = [json.loads(line) for line in f if line.strip()]
                fmt = "jsonlines"
        else:
            obj = [json.loads(line) for line in f if line.strip()]
            fmt = "jsonlines"
    wrapper = None
    if isinstance(obj, dict):
        keys = list(obj.keys())
        lists = [k for k in keys if isinstance(obj[k], list)]
        print("top-level dict keys:", keys[:20])
        wrapper = lists[0] if lists else None
        obj = obj[wrapper] if wrapper else [obj]
    rows = []
    nested = Counter()
    for it in obj:
        if isinstance(it, dict) and isinstance(it.get("attributes"), dict):   # JSON:API style
            row = {k: v for k, v in it.items() if k != "attributes"}
            row.update(it["attributes"])
            nested["attributes"] += 1
        else:
            row = it
        rows.append(row)
    print(f"format={fmt} wrapper={wrapper} records={len(rows):,} json:api attributes={nested['attributes']:,}")
    print("first record:", json.dumps(rows[0], default=str)[:1500])
    return rows


def to_frame(rows):
    df = pd.DataFrame(rows)
    for c in df.columns:     # lists / dicts -> JSON text so parquet can store them
        if df[c].map(lambda v: isinstance(v, (list, dict))).any():
            df[c] = df[c].map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict)) else v)
    return df


ent = to_frame(load_json_gz(f"{RAW}/entities.json.gz"))
rel = to_frame(load_json_gz(f"{RAW}/relationships.json.gz"))
print(ent.shape, rel.shape)

# %%
def schema(df, name):
    out = pd.DataFrame({"dtype": df.dtypes.astype(str), "non_null": df.notna().sum(), "null_%": (100 * df.isna().mean()).round(1),
                        "n_unique": [df[c].nunique(dropna=True) if df[c].dtype == object or df[c].dtype.kind in "iub" else np.nan for c in df.columns],
                        "example": [str(df[c].dropna().iloc[0])[:70] if df[c].notna().any() else "" for c in df.columns]})
    print(f"\n=== {name}: {len(df):,} rows x {df.shape[1]} columns ===")
    print(out.to_string())
    return out

schema(ent, "entities"); schema(rel, "relationships")

# %% [markdown]
# ## 3. Identify the key columns (printed, then asserted)

# %%
def pick(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

E_ID = pick(ent, ["id", "entity_id"])
E_NAME = pick(ent, ["name"])
E_TYPE = pick(ent, ["primary_ext", "primary_type", "type"])
E_BLURB = pick(ent, ["blurb", "summary", "description"])
E_TYPES = pick(ent, ["types", "extensions"])
R_ID = pick(rel, ["id", "relationship_id"])
R_E1 = pick(rel, ["entity1_id", "entity_1_id", "source"])
R_E2 = pick(rel, ["entity2_id", "entity_2_id", "target"])
R_CAT = pick(rel, ["category_id", "category"])
keys = dict(E_ID=E_ID, E_NAME=E_NAME, E_TYPE=E_TYPE, E_BLURB=E_BLURB, E_TYPES=E_TYPES, R_ID=R_ID, R_E1=R_E1, R_E2=R_E2, R_CAT=R_CAT)
print(keys)
assert E_ID and R_E1 and R_E2 and R_CAT, "could not find the key columns; see the schema above"
tag_cols = [c for c in ent.columns if "tag" in c.lower()] + [c for c in rel.columns if "tag" in c.lower()]
date_cols = [c for c in rel.columns if any(k in c.lower() for k in ("date", "start", "end", "current", "year"))]
money_cols = [c for c in rel.columns if any(k in c.lower() for k in ("amount", "currency", "value"))]
print("tag columns:", tag_cols, "| date-like:", date_cols, "| money-like:", money_cols)

# %% [markdown]
# ## 4. Entities

# %%
audit = {"run": {"notebook": "01_download_audit", "started_utc": START}, "manifest": {k: v for k, v in manifest.items() if isinstance(v, dict)},
         "keys": keys, "tag_columns": tag_cols, "date_columns": date_cols, "money_columns": money_cols}
audit["entities"] = {"rows": int(len(ent)), "unique_ids": int(ent[E_ID].nunique()), "duplicate_ids": int(ent[E_ID].duplicated().sum())}
if E_TYPE:
    vc = ent[E_TYPE].value_counts(dropna=False)
    audit["entities"]["primary_type"] = {str(k): int(v) for k, v in vc.items()}
    print(vc)
if E_TYPES:
    t = Counter()
    for v in ent[E_TYPES].dropna():
        try:
            items = json.loads(v) if isinstance(v, str) and v.startswith("[") else [x.strip() for x in str(v).split(",")]
        except json.JSONDecodeError:
            items = [str(v)]
        t.update(items)
    audit["entities"]["types_top40"] = dict(t.most_common(40))
    print(pd.Series(dict(t.most_common(40))))
if E_NAME:
    dup_names = ent[E_NAME].str.lower().str.strip().duplicated(keep=False)
    audit["entities"]["rows_sharing_a_name"] = int(dup_names.sum())
    print("entities sharing an exact (case-insensitive) name with another:", int(dup_names.sum()))
audit["entities"]

# %% [markdown]
# ## 5. Relationships: categories, direction, validity

# %%
CAT_NAMES = {1: "Position", 2: "Education", 3: "Membership", 4: "Family", 5: "Donation", 6: "Transaction", 7: "Lobbying",
             8: "Social", 9: "Professional", 10: "Ownership", 11: "Hierarchy", 12: "Generic"}   # from littlesis-rails relationship.rb
cat = rel[R_CAT]
vc = cat.value_counts(dropna=False)
cat_tab = pd.DataFrame({"count": vc, "share_%": (100 * vc / len(rel)).round(2)})
cat_tab.index = [f"{i} {CAT_NAMES.get(int(i), '?')}" if str(i).isdigit() else str(i) for i in cat_tab.index]
print(cat_tab.to_string())
ids = set(ent[E_ID])
e1, e2 = rel[R_E1], rel[R_E2]
checks = {"rows": int(len(rel)), "unique_ids": int(rel[R_ID].nunique()) if R_ID else None,
          "self_loops": int((e1 == e2).sum()), "endpoint_missing": int((e1.isna() | e2.isna()).sum()),
          "endpoint_not_in_entities": int((~e1.isin(ids) | ~e2.isin(ids)).sum()),
          "exact_duplicates_(e1,e2,cat)": int(rel.duplicated([R_E1, R_E2, R_CAT]).sum()),
          "unordered_pair_duplicates_(pair,cat)": int(pd.DataFrame({"a": np.minimum(e1, e2), "b": np.maximum(e1, e2), "c": cat}).duplicated().sum())}
audit["relationships"] = {**checks, "categories": {k: int(v) for k, v in cat_tab["count"].items()}}
print(json.dumps(checks, indent=1))

# %%
# Which entity types appear at each end of each category (direction conventions)
if E_TYPE:
    tmap = ent.set_index(E_ID)[E_TYPE]
    sig = pd.DataFrame({"cat": cat, "t1": e1.map(tmap), "t2": e2.map(tmap)})
    sig_tab = sig.value_counts().rename("count").reset_index().sort_values(["cat", "count"], ascending=[True, False])
    print(sig_tab.to_string(index=False))
    audit["type_signatures"] = [{k: (int(v) if isinstance(v, (np.integer,)) else str(v)) for k, v in r.items()} for r in sig_tab.to_dict("records")]

# %%
# Extra relationship fields: description, dates, amounts, current flags
for c in [c for c in rel.columns if c not in (R_ID, R_E1, R_E2, R_CAT)]:
    s = rel[c]
    print(f"\n--- {c}: non-null {s.notna().mean():.1%}, unique {s.nunique(dropna=True):,}")
    print(s.dropna().astype(str).value_counts().head(8).to_string())
    audit.setdefault("relationship_fields", {})[c] = {"non_null_share": round(float(s.notna().mean()), 4), "unique": int(s.nunique(dropna=True))}

# %% [markdown]
# ## 6. Graph shape (all categories, undirected, entities with at least one relationship)

# %%
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

valid = rel[e1.isin(ids) & e2.isin(ids) & (e1 != e2)]
nodes = pd.Index(pd.unique(pd.concat([valid[R_E1], valid[R_E2]])))
a, b = nodes.get_indexer(valid[R_E1]), nodes.get_indexer(valid[R_E2])
deg = np.bincount(np.concatenate([a, b]), minlength=len(nodes))
A = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(nodes), len(nodes)))
ncomp, lab = connected_components(A, directed=False)
sizes = np.bincount(lab)
shape = {"entities_with_relationships": int(len(nodes)), "entities_without": int(len(ids) - len(nodes)),
         "relationships_valid": int(len(valid)), "degree_1_share": round(float((deg == 1).mean()), 4),
         "median_degree": float(np.median(deg)), "mean_degree": round(float(deg.mean()), 2), "max_degree": int(deg.max()),
         "components": int(ncomp), "largest_component_share": round(float(sizes.max() / len(nodes)), 4)}
audit["graph_shape"] = shape
print(json.dumps(shape, indent=1))
print("degree quantiles:", {q: float(np.quantile(deg, q)) for q in (0.5, 0.75, 0.9, 0.99, 0.999)})

# %% [markdown]
# ## 7. Candidate fields for a climate / energy subset (counts only; no rule chosen here)

# %%
KEYWORDS = ["oil", "gas", "petroleum", "coal", "energy", "fossil", "climate", "carbon", "emission", "pipeline",
            "fracking", "drilling", "refin", "utility", "electric", "power", "mining", "lng", "methane", "renewable"]
text_cols = [c for c in (E_NAME, E_BLURB, E_TYPES) if c] + [c for c in tag_cols if c in ent.columns]
kw = []
for k in KEYWORDS:
    pat = re.compile(rf"\b{k}", re.I)
    row = {"keyword": k}
    for c in text_cols:
        row[c] = int(ent[c].astype(str).str.contains(pat, na=False).sum())
    kw.append(row)
kw = pd.DataFrame(kw)
print(kw.to_string(index=False))
audit["keyword_hits"] = kw.to_dict("records")
for c in tag_cols:
    if c in ent.columns:
        t = Counter()
        for v in ent[c].dropna():
            t.update(json.loads(v) if isinstance(v, str) and v.startswith("[") else [str(v)])
        print(f"\nTop tags in {c}:", t.most_common(60))
        audit.setdefault("tags_top60", {})[c] = t.most_common(60)

# %% [markdown]
# ## 8. Save tidy copies for the next phase and the audit summary

# %%
ent.to_parquet(f"{OUT}/entities.parquet", index=False)
rel.to_parquet(f"{OUT}/relationships.parquet", index=False)
audit["run"]["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
json.dump(audit, open(f"{OUT}/audit_summary.json", "w"), indent=2, default=str)
print("saved:", sorted(os.listdir(OUT)))
