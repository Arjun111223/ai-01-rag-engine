"""Offline knowledge corpus so the RAG demo runs with zero network access."""

DOCS = {
"kubernetes-ops": """
Kubernetes schedules containers onto nodes using a scheduler that scores feasible nodes.
A Pod is the smallest deployable unit and may contain one or more containers sharing a network namespace.
Horizontal Pod Autoscaler scales replica count based on observed CPU utilisation or custom metrics.

Liveness probes restart an unhealthy container while readiness probes remove it from the Service endpoints.
A rolling update replaces Pods gradually using maxSurge and maxUnavailable to preserve availability.
If a rollout fails the deployment can be reverted with a rollback to the previous ReplicaSet revision.

Resource requests reserve capacity for a Pod while limits cap the maximum it may consume.
A Pod exceeding its memory limit is terminated by the kernel OOM killer and restarted by the kubelet.
""",

"vector-databases": """
A vector database stores high dimensional embeddings and retrieves nearest neighbours by cosine or dot product similarity.
Exact search is linear in corpus size, so production systems use approximate nearest neighbour indexes such as HNSW or IVF-PQ.
HNSW builds a navigable small world graph giving logarithmic search time at the cost of higher memory.

Hybrid search combines a sparse lexical retriever such as BM25 with dense vector retrieval.
Reciprocal rank fusion merges the two ranked lists without needing calibrated scores.
Reranking with a cross encoder improves precision at the top of the list because it attends over the query and the document jointly.

Chunking strategy dominates retrieval quality. Overlapping chunks prevent an answer that straddles a boundary from being lost.
""",

"llm-safety": """
Prompt injection occurs when untrusted content in the context window overrides the system instructions of a model.
Indirect prompt injection hides the attack inside a retrieved document or a web page rather than the user message.
Defences include strict input output separation, instruction hierarchies, and treating all retrieved text as data rather than instructions.

Hallucination is the generation of fluent text that is not supported by the provided evidence.
Grounded generation reduces hallucination by forcing every claim to cite a retrieved passage.
Faithfulness metrics measure the fraction of answer claims that are entailed by the retrieved context.

Jailbreaks attempt to bypass alignment training using role play, encoding tricks or many shot attacks.
""",

"mlops-practice": """
A feature store provides consistent feature computation for both training and online serving, eliminating training serving skew.
A model registry versions model artefacts with lineage, metrics and the exact data snapshot used for training.
Champion challenger deployment runs a new model in shadow mode against production traffic before promotion.

Data drift is a change in the input distribution while concept drift is a change in the relationship between inputs and the target.
Population stability index above 0.25 is a common alarm threshold for a production feature.
Automated retraining pipelines trigger on drift alarms, validate on a holdout set and only promote if the challenger beats the champion.
""",
}

EVAL_CASES = [
    {"q": "How does hybrid search combine retrievers?",
     "gold_keywords": ["reciprocal rank fusion", "bm25"]},
    {"q": "What is indirect prompt injection?",
     "gold_keywords": ["retrieved document", "injection"]},
    {"q": "What threshold of population stability index triggers an alarm?",
     "gold_keywords": ["0.25", "population stability index"]},
    {"q": "What happens when a pod exceeds its memory limit?",
     "gold_keywords": ["oom killer", "terminated"]},
    {"q": "Why is reranking with a cross encoder useful?",
     "gold_keywords": ["cross encoder", "precision"]},
]
