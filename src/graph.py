"""Stage 2: graph analytics in Neo4j (Cypher + Graph Data Science + vector index).

Graph: (:Provider)-[:SHARES_TRAIN|SHARES_TEST {w: shared beneficiaries}]->(:Provider)
SHARES_TEST holds a random 10% of edges, hidden from every GDS projection, used
only to evaluate link prediction.
"""
import json
import os
import time

import pandas as pd
from neo4j import GraphDatabase

URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
AUTH = ("neo4j", os.environ.get("NEO4J_PASSWORD", "fraudgraph123"))
OUT = "data/processed"
EMB_DIM = 64


def log(msg):
    print(f"[graph] {msg}", flush=True)


CYPHER = {
    "index_npi": "CREATE INDEX provider_npi IF NOT EXISTS FOR (p:Provider) ON (p.npi)",
    "drop_graph": "CALL gds.graph.drop('train', false) YIELD graphName RETURN graphName",
    # native projection: only training edges, undirected, summed weights
    "project": """
        CALL gds.graph.project('train', 'Provider',
          {SHARES_TRAIN: {orientation: 'UNDIRECTED', properties: {w: {property: 'w', aggregation: 'SUM'}}}})
        YIELD nodeCount, relationshipCount RETURN nodeCount, relationshipCount""",
    "louvain": """
        CALL gds.louvain.write('train', {relationshipWeightProperty: 'w', writeProperty: 'community',
                                         maxLevels: 10, concurrency: 1})
        YIELD communityCount, modularity RETURN communityCount, modularity""",
    "pagerank": """
        CALL gds.pageRank.write('train', {relationshipWeightProperty: 'w', writeProperty: 'pagerank'})
        YIELD nodePropertiesWritten RETURN nodePropertiesWritten""",
    "degree": """
        CALL gds.degree.write('train', {writeProperty: 'degree'})
        YIELD nodePropertiesWritten RETURN nodePropertiesWritten""",
    "wdegree": """
        CALL gds.degree.write('train', {relationshipWeightProperty: 'w', writeProperty: 'wdegree'})
        YIELD nodePropertiesWritten RETURN nodePropertiesWritten""",
    "triangles": """
        CALL gds.localClusteringCoefficient.write('train', {writeProperty: 'clustering'})
        YIELD averageClusteringCoefficient RETURN averageClusteringCoefficient""",
    "fastrp": f"""
        CALL gds.fastRP.write('train', {{embeddingDimension: {EMB_DIM}, iterationWeights: [0.0, 1.0, 1.0, 0.5],
                                        relationshipWeightProperty: 'w', randomSeed: 42,
                                        writeProperty: 'embedding'}})
        YIELD nodePropertiesWritten RETURN nodePropertiesWritten""",
    "vector_index": f"""
        CREATE VECTOR INDEX provider_embedding IF NOT EXISTS FOR (p:Provider) ON (p.embedding)
        OPTIONS {{indexConfig: {{`vector.dimensions`: {EMB_DIM}, `vector.similarity_function`: 'cosine'}}}}""",
    "await": "CALL db.awaitIndexes(1800)",
    # descriptive: excluded-to-excluded ties vs. what random mixing would give
    "homophily": """
        MATCH (a:Provider)-[r:SHARES_TRAIN|SHARES_TEST]->(b:Provider)
        RETURN count(r) AS edges, sum(CASE WHEN a.label = 1 AND b.label = 1 THEN 1 ELSE 0 END) AS pos_pos,
               sum(CASE WHEN a.label + b.label = 1 THEN 1 ELSE 0 END) AS pos_neg""",
    "community_summary": """
        MATCH (p:Provider) WHERE p.community IS NOT NULL
        RETURN p.community AS community, p.state AS state, p.ptype AS ptype, p.label AS label""",
    "export_nodes": """
        MATCH (p:Provider)
        RETURN p.npi AS npi, p.community AS community, p.pagerank AS pagerank, p.degree AS degree,
               p.wdegree AS wdegree, p.clustering AS clustering, p.embedding AS embedding""",
    # kNN in embedding space, served by the Neo4j vector index
    "knn": """
        UNWIND $ids AS id
        MATCH (p:Provider {npi: id})
        CALL db.index.vector.queryNodes('provider_embedding', $k, p.embedding) YIELD node, score
        WITH id, node, score WHERE node.npi <> id
        RETURN id AS query_npi, node.npi AS neighbor_npi, score""",
}


def run(session, name, **params):
    t = time.time()
    res = session.run(CYPHER[name], **params).data()
    log(f"{name}: {res[:1] if res else 'ok'} ({time.time() - t:.0f}s)")
    return res


def main():
    drv = GraphDatabase.driver(URI, auth=AUTH)
    for _ in range(60):
        try:
            drv.verify_connectivity()
            break
        except Exception:
            time.sleep(5)
    stats = {}
    with drv.session() as s:
        run(s, "index_npi")
        run(s, "await")
        run(s, "drop_graph")
        stats["projection"] = run(s, "project")[0]
        stats["louvain"] = run(s, "louvain")[0]
        run(s, "pagerank")
        run(s, "degree")
        run(s, "wdegree")
        stats["clustering"] = run(s, "triangles")[0]
        run(s, "fastrp")
        run(s, "vector_index")
        run(s, "await")
        stats["homophily"] = run(s, "homophily")[0]

        nodes = pd.DataFrame(s.run(CYPHER["export_nodes"]).data())
        emb = pd.DataFrame(nodes["embedding"].apply(
            lambda v: v if isinstance(v, list) else [0.0] * EMB_DIM).tolist(),
            columns=[f"emb_{i}" for i in range(EMB_DIM)])
        nodes = pd.concat([nodes.drop(columns=["embedding"]), emb], axis=1)
        nodes.to_parquet(f"{OUT}/graph_nodes.parquet", index=False)
        log(f"exported {len(nodes):,} node feature rows")

        comm = pd.DataFrame(s.run(CYPHER["community_summary"]).data())
        comm.to_parquet(f"{OUT}/community_members.parquet", index=False)

    with open(f"{OUT}/graph_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2, default=str)
    drv.close()


def knn(ids, k=51):
    """Vector-index kNN for a list of NPIs; used by model.py with TRAIN labels only."""
    drv = GraphDatabase.driver(URI, auth=AUTH)
    rows = []
    with drv.session() as s:
        for i in range(0, len(ids), 200):
            rows += s.run(CYPHER["knn"], ids=ids[i:i + 200], k=k).data()
    drv.close()
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
