import time

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)
from pymilvus.exceptions import MilvusException


# -------------------------
# 1. Alapbeállítások
# -------------------------

MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"

HDF5_PATH = r"C:\Users\user\vector-db-benchmark\datasets\glove-25-angular\glove-25-angular.hdf5"

TOP_K = 10
NQ = 1000

IVF_NLIST = 4096
IVF_NPROBE_LIST = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384]

HNSW_M = 32
HNSW_EFCONSTRUCT = 300
HNSW_EF_LIST = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536]


def connect_milvus():
    # 2. Kapcsolódás a Milvus szerverhez
    connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT)
    print(f"Connected to Milvus at {MILVUS_HOST}:{MILVUS_PORT}")


def load_glove25_dataset(path):
    # 3. Adathalmaz betöltése
    print(f"Loading HDF5 dataset: {path}")

    with h5py.File(path, "r") as f:
        base = f["train"][:]
        queries = f["test"][:]
        ground_truth = f["neighbors"][:]

    print(f"Base: {base.shape}")
    print(f"Query: {queries.shape}")
    print(f"GT: {ground_truth.shape}")

    return base, queries, ground_truth


def create_collection(name, dim):
    # 4. Collection létrehozása
    if utility.has_collection(name):
        Collection(name).drop()
        print(f"Dropped existing collection: {name}")

    schema = CollectionSchema([
        FieldSchema("id", DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema("emb", DataType.FLOAT_VECTOR, dim=dim),
    ])

    collection = Collection(name, schema)
    print(f"Created collection: {name}")
    return collection


def insert_base_vectors(collection, base, chunk_size=50000):
    # 5. Base vektorok beszúrása
    n = base.shape[0]
    ids_all = np.arange(n, dtype=np.int64)

    start_time = time.time()

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        ids = ids_all[start:end]
        vectors = base[start:end].tolist()

        collection.insert([ids, vectors])

    collection.flush()

    insert_time = time.time() - start_time
    print(f"Inserted {n} vectors into {collection.name} in {insert_time:.2f} s")

    return insert_time


def run_search_benchmark(collection, queries, ground_truth, search_param, top_k=10, nq=1000):
    # 6. Keresési mérések futtatása
    nq = min(nq, queries.shape[0])

    latencies = []
    recalls = []

    for query_index in range(nq):
        query_vector = queries[query_index].tolist()

        start_time = time.time()

        result = collection.search(
            data=[query_vector],
            anns_field="emb",
            param=search_param,
            limit=top_k,
            output_fields=[]
        )

        latency_ms = (time.time() - start_time) * 1000
        latencies.append(latency_ms)

        result_ids = [hit.id for hit in result[0]]
        true_ids = ground_truth[query_index, :top_k].tolist()

        intersection = len(set(result_ids) & set(true_ids))
        recalls.append(intersection / top_k)

    latencies = np.array(latencies)
    recalls = np.array(recalls)

    # 7. Keresési eredmények összesítése
    return {
        "lat_ms": latencies.mean(),
        "p95_ms": np.percentile(latencies, 95),
        "recall": recalls.mean(),
    }


def add_result(results, family, variant, param, insert_s, build_s, load_s, metrics):
    # 8. Mérési eredmény eltárolása
    results.append({
        "family": family,
        "variant": variant,
        "param": param,
        "insert_s": insert_s,
        "build_s": build_s,
        "load_s": load_s,
        "lat_ms": metrics["lat_ms"],
        "p95_ms": metrics["p95_ms"],
        "recall": metrics["recall"],
    })


def run_flat(base, queries, ground_truth, dim, results):
    # 9. FLAT referenciaindex mérése
    print("\n====== FLAT baseline ======")

    collection = create_collection("glove25_flat_sweep", dim)
    insert_time = insert_base_vectors(collection, base)

    # 9.1. FLAT index felépítése
    collection.create_index(
        "emb",
        {
            "index_type": "FLAT",
            "metric_type": "COSINE",
            "params": {}
        }
    )

    # 9.2. Collection betöltése memóriába
    start_time = time.time()
    collection.load()
    load_time = time.time() - start_time

    # 9.3. FLAT keresési mérés
    metrics = run_search_benchmark(
        collection,
        queries,
        ground_truth,
        search_param={"metric_type": "COSINE", "params": {}},
        top_k=TOP_K,
        nq=NQ
    )

    print(
        f"FLAT -> lat={metrics['lat_ms']:.2f} ms, "
        f"p95={metrics['p95_ms']:.2f} ms, "
        f"recall@{TOP_K}={metrics['recall']:.4f}"
    )

    add_result(
        results,
        family="FLAT",
        variant="FLAT",
        param=None,
        insert_s=insert_time,
        build_s=0.0,
        load_s=load_time,
        metrics=metrics,
    )

    # 9.4. Ideiglenes collection törlése
    collection.drop()


def run_ivf_sweep(base, queries, ground_truth, dim, results, index_type):
    # 10. IVF alapú index mérése
    print(f"\n====== {index_type} sweep (nprobe) ======")

    collection_name = f"glove25_{index_type.lower()}_sweep"
    collection = create_collection(collection_name, dim)
    insert_time = insert_base_vectors(collection, base)

    index_params = {
        "index_type": index_type,
        "metric_type": "COSINE",
        "params": {"nlist": IVF_NLIST}
    }

    try:
        # 10.1. IVF index felépítése
        start_time = time.time()
        collection.create_index("emb", index_params, timeout=600)
        build_time = time.time() - start_time

        print(f"{index_type} index build finished in {build_time:.2f} s")

        # 10.2. Collection betöltése memóriába
        start_time = time.time()
        collection.load()
        load_time = time.time() - start_time

        # 10.3. Paramétersöprés különböző nprobe értékekkel
        for nprobe in IVF_NPROBE_LIST:
            print(f"  {index_type} nprobe={nprobe}")

            search_param = {
                "metric_type": "COSINE",
                "params": {"nprobe": nprobe}
            }

            metrics = run_search_benchmark(
                collection,
                queries,
                ground_truth,
                search_param=search_param,
                top_k=TOP_K,
                nq=NQ
            )

            print(
                f"   -> lat={metrics['lat_ms']:.2f} ms, "
                f"p95={metrics['p95_ms']:.2f} ms, "
                f"recall@{TOP_K}={metrics['recall']:.4f}"
            )

            add_result(
                results,
                family=index_type,
                variant=f"nprobe={nprobe}",
                param=nprobe,
                insert_s=insert_time,
                build_s=build_time,
                load_s=load_time,
                metrics=metrics,
            )

    except MilvusException as error:
        # 10.4. Hiba kezelése sikertelen indexépítés vagy mérés esetén
        print(f"{index_type} index építés vagy mérés közben hiba történt.")
        print(error)

    finally:
        # 10.5. Ideiglenes collection törlése
        collection.drop()


def run_hnsw_sweep(base, queries, ground_truth, dim, results):
    # 11. HNSW index mérése
    print("\n====== HNSW sweep (ef) ======")

    collection = create_collection("glove25_hnsw_sweep", dim)
    insert_time = insert_base_vectors(collection, base)

    index_params = {
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "params": {
            "M": HNSW_M,
            "efConstruction": HNSW_EFCONSTRUCT
        }
    }

    try:
        # 11.1. HNSW index felépítése
        start_time = time.time()
        collection.create_index("emb", index_params, timeout=600)
        build_time = time.time() - start_time

        print(f"HNSW index build finished in {build_time:.2f} s")

        # 11.2. Collection betöltése memóriába
        start_time = time.time()
        collection.load()
        load_time = time.time() - start_time

        # 11.3. Paramétersöprés különböző ef értékekkel
        for ef in HNSW_EF_LIST:
            print(f"  HNSW ef={ef}")

            search_param = {
                "metric_type": "COSINE",
                "params": {"ef": ef}
            }

            metrics = run_search_benchmark(
                collection,
                queries,
                ground_truth,
                search_param=search_param,
                top_k=TOP_K,
                nq=NQ
            )

            print(
                f"   -> lat={metrics['lat_ms']:.2f} ms, "
                f"p95={metrics['p95_ms']:.2f} ms, "
                f"recall@{TOP_K}={metrics['recall']:.4f}"
            )

            add_result(
                results,
                family="HNSW",
                variant=f"ef={ef}",
                param=ef,
                insert_s=insert_time,
                build_s=build_time,
                load_s=load_time,
                metrics=metrics,
            )

    except MilvusException as error:
        # 11.4. Hiba kezelése sikertelen indexépítés vagy mérés esetén
        print("HNSW index építés vagy mérés közben hiba történt.")
        print(error)

    finally:
        # 11.5. Ideiglenes collection törlése
        collection.drop()


def plot_results(df):
    # 12. Eredmények kirajzolása
    plt.figure(figsize=(8, 6))

    # 12.1. FLAT referencia pont kirajzolása
    flat = df[df["family"] == "FLAT"]
    if not flat.empty:
        plt.scatter(
            flat["lat_ms"],
            flat["recall"],
            label="FLAT",
            marker="x",
            s=80
        )

    # 12.2. ANN-indexek görbéinek kirajzolása
    for family in ["IVF_FLAT", "IVF_SQ8", "HNSW"]:
        subset = df[df["family"] == family]

        if subset.empty:
            continue

        subset = subset.sort_values("lat_ms")

        plt.plot(
            subset["lat_ms"],
            subset["recall"],
            marker="o",
            label=family
        )

    # 12.3. Ábra formázása
    plt.xlabel("Átlagos késleltetés (ms)")
    plt.ylabel(f"Recall@{TOP_K}")
    plt.title("Indexvizsgálat")
    plt.grid(True, alpha=0.3)
    plt.xscale("log")
    plt.legend(title="Index")
    plt.tight_layout()
    plt.show()


def main():
    # 13. Teljes mérési folyamat futtatása
    connect_milvus()

    # 13.1. Adathalmaz betöltése
    base, queries, ground_truth = load_glove25_dataset(HDF5_PATH)
    dim = base.shape[1]

    results = []

    # 13.2. Indexek mérése
    run_flat(base, queries, ground_truth, dim, results)
    run_ivf_sweep(base, queries, ground_truth, dim, results, "IVF_FLAT")
    run_ivf_sweep(base, queries, ground_truth, dim, results, "IVF_SQ8")
    run_hnsw_sweep(base, queries, ground_truth, dim, results)

    # 13.3. Eredmények táblázatba rendezése
    df = pd.DataFrame(results)

    print("\n======= SUMMARY (param sweep) =======")
    print(df)

    # 13.4. Eredmények mentése CSV-fájlba
    df.to_csv("milvus_glove25_param_sweep_results.csv", index=False)

    # 13.5. Eredmények kirajzolása
    plot_results(df)


if __name__ == "__main__":
    main()