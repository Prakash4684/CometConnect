
import argparse
import json
import os
import time
import resource
import sys

from pathlib import Path


# 1. Parse experimental configurations

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="CometConnect CPU benchmarking"
    )

    parser.add_argument('--model-name', required=True)
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--instruction', default='')
    parser.add_argument('--threads', type=int,
                        choices=[2, 8], required=True)

    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--warmup-runs', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=50)

    return parser.parse_args()


# 2. Configure CPU threading

def configure_cpu_environment(threads):

    thread_count = str(threads)

    os.environ['OMP_NUM_THREADS'] = thread_count
    os.environ['MKL_NUM_THREADS'] = thread_count
    os.environ['OPENBLAS_NUM_THREADS'] = thread_count
    os.environ['VECLIB_MAXIMUM_THREADS'] = thread_count

    os.environ['TOKENIZERS_PARALLELISM'] = 'false'


# 3. Execute the benchmark

def main():

    args = parse_arguments()

    configure_cpu_environment(args.threads)

    import numpy as np
    import pandas as pd
    import torch
    import psutil

    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    process = psutil.Process(os.getpid())

    benchmark_dir = Path(__file__).resolve().parent


    # 4. Define memory measurement functions

    def get_rss_mib():

        return process.memory_info().rss / (1024 ** 2)


    def get_peak_rss_mib():

        peak_rss = resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss

        if sys.platform == 'darwin':
            return peak_rss / (1024 ** 2)

        return peak_rss / 1024


    # 5. Load benchmark inputs

    events = pd.read_csv(
        benchmark_dir / 'benchmark_events.csv',
        dtype={'id': str},
        keep_default_na=False
    )

    with open(
        benchmark_dir / 'student_profiles.json', 'r'
    ) as file:

        profiles = json.load(file)

    event_texts = events['combined_feature'].tolist()

    baseline_memory = get_rss_mib()


    # 6. Load the semantic model

    start_time = time.perf_counter()

    model = SentenceTransformer(
        args.model_id,
        device='cpu',
        local_files_only=True
    )

    model_loading_seconds = (
        time.perf_counter() - start_time
    )

    model_loaded_memory = get_rss_mib()


    # 7. Benchmark offline event encoding

    def encode_events():

        return model.encode(
            event_texts,
            batch_size=args.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

    # Offline warm-up runs
    for _ in range(2):
        encode_events()

    offline_times = []

    for _ in range(5):

        start_time = time.perf_counter()

        event_embeddings = encode_events()

        elapsed_time = time.perf_counter() - start_time

        offline_times.append(elapsed_time)

    indexed_memory = get_rss_mib()


    # 8. Define the recommendation function

    def recommend(interests):

        query = args.instruction + ' '.join(interests)

        query_embedding = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        scores = cosine_similarity(
            query_embedding,
            event_embeddings
        ).flatten()

        top_indices = np.argsort(-scores)[:args.top_k]

        recommendations = events.iloc[top_indices].copy()

        recommendations['similarity_score'] = (
            scores[top_indices]
        )

        return recommendations


    # 9. Benchmark online recommendation latency

    request_times = []
    memory_samples = []
    profile_results = []

    for profile_id, interests in profiles.items():

        for _ in range(args.warmup_runs):
            recommend(interests)

        profile_times = []

        for _ in range(args.repeats):

            start_time = time.perf_counter()

            recommendations = recommend(interests)

            elapsed_time = time.perf_counter() - start_time

            latency_ms = elapsed_time * 1000

            profile_times.append(latency_ms)
            request_times.append(latency_ms)

            memory_samples.append(get_rss_mib())

        profile_results.append({
            'profile_id': profile_id,
            'mean_latency_ms': float(np.mean(profile_times)),
            'median_latency_ms': float(np.median(profile_times)),
            'p95_latency_ms': float(np.percentile(profile_times, 95)),
            'recommended_event_ids': recommendations['id'].tolist(),
            'raw_latencies_ms': profile_times
        })


    # 10. Compile experimental results

    results = {
        'model_name': args.model_name,
        'model_id': args.model_id,
        'device': 'cpu',
        'cpu_threads': torch.get_num_threads(),
        'interop_threads': torch.get_num_interop_threads(),

        'number_of_events': len(events),
        'number_of_profiles': len(profiles),
        'number_of_requests': len(request_times),

        'model_loading_seconds': model_loading_seconds,

        'offline_mean_seconds': float(np.mean(offline_times)),
        'offline_median_seconds': float(np.median(offline_times)),
        'offline_std_seconds': float(np.std(offline_times, ddof=1)),
        'offline_events_per_second': (
            len(events) / float(np.mean(offline_times))
        ),

        'mean_latency_ms': float(np.mean(request_times)),
        'median_latency_ms': float(np.median(request_times)),
        'std_latency_ms': float(np.std(request_times, ddof=1)),
        'p95_latency_ms': float(np.percentile(request_times, 95)),
        'max_latency_ms': float(np.max(request_times)),

        'baseline_memory_mib': baseline_memory,
        'model_loaded_memory_mib': model_loaded_memory,
        'indexed_memory_mib': indexed_memory,
        'final_memory_mib': get_rss_mib(),
        'max_sampled_online_memory_mib': max(memory_samples),
        'peak_process_memory_mib': get_peak_rss_mib(),

        'offline_raw_times_seconds': offline_times,
        'profile_results': profile_results
    }

    print(json.dumps(results))


if __name__ == '__main__':
    main()
