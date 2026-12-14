import time
import numpy as np

target_token_lengths = [8, 16, 64, 128, 256, 512]

def generate_input(target_tokens):
    return " ".join(["hello"] * (target_tokens - 2))

def benchmark(sentence, runs, predict):

    elapsed_times = []

    for i in range(runs):
        start_time = time.perf_counter()

        predict(sentence)

        end_time = time.perf_counter()

        pipeline_elapsed = (end_time - start_time)

        pipeline_elapsed_ms = pipeline_elapsed * 1000

        elapsed_times.append(pipeline_elapsed_ms)

    return elapsed_times

def prediction_statistics(prediction_data):
    mean = str(round(np.mean(prediction_data), 4))
    p50 = str(round(np.percentile(prediction_data, 50), 4))
    p95 = str(round(np.percentile(prediction_data, 95), 4))
    p99 = str(round(np.percentile(prediction_data, 99), 4))

    predictions_per_second = str(round((len(prediction_data) / sum(prediction_data)) * 1000, 3))

    formatted_mean = f"mean: {mean}ms"
    formatted_p50 = f"p50: {p50}ms"
    formatted_p95 = f"p95: {p95}ms"
    formatted_p99 = f"p99: {p99}ms"
    formatted_predictions_per_second = f"predictions per second: {predictions_per_second}"

    return formatted_predictions_per_second, formatted_mean, formatted_p50, formatted_p95, formatted_p99

if __name__ == "__main__":
    from scripts.pytorch_baseline import predict, tokenizer

    for length in target_token_lengths:
        sentence = generate_input(length)

        token_count = tokenizer(sentence, return_tensors="pt")["input_ids"].shape[-1]

        assert token_count == length

        print(f"requested token length: {length}")
        print(f"tokenized token length: {token_count}")

        warm_up_predictions = benchmark(sentence, 10, predict)
        normal_predictions = benchmark(sentence, 1000, predict)

        print("#" * 30)
        print(f"warmup predictions: {len(warm_up_predictions)}")
        for statistic in prediction_statistics(warm_up_predictions):
            print(statistic)

        print("#" * 30)
        print(f"normal predictions: {len(normal_predictions)}")
        for statistic in prediction_statistics(normal_predictions):
            print(statistic)
        print("#" * 30)