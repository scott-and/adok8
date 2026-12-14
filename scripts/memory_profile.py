import psutil
import threading

from scripts.benchmark import generate_input, target_token_lengths

def monitor_memory(stop_event):
    print("Monitoring memory")

    memory_peak = 0

    while not stop_event.is_set():
        current_memory = get_process_memory()
        if current_memory > memory_peak:
            memory_peak = current_memory
        stop_event.wait(0.001)

    print(f"peak sampled rss: {memory_peak:.2f}MiB")


def get_process_memory():
    process = psutil.Process()
    process_memory = round((process.memory_info().rss / 1024) / 1024, 2)

    return process_memory

if __name__ == "__main__":
    before_model_load_memory = get_process_memory()

    predictions = 1000
    polling_period = 100

    def profile_memory(sentence, predictions_, polling_period_):
        stop_event = threading.Event()
        monitor = threading.Thread(target=monitor_memory, args=(stop_event,))

        periodic_rss_record = []
        after_first_inference_memory = 0
        monitor.start()

        try:
            for i in range(1, predictions_ + 1):

                predict(sentence)

                if i == 1:
                    after_first_inference_memory = get_process_memory()

                if i % polling_period_ == 0:
                    periodic_rss_record.append(get_process_memory())

            return after_first_inference_memory, periodic_rss_record

        finally:
            stop_event.set()
            monitor.join()

    from scripts.pytorch_baseline import predict
    after_model_load_memory = get_process_memory()

    for length in target_token_lengths:
        print(f"\ntoken length: {length}")
        sentence = generate_input(length)
        memory_statistics = profile_memory(sentence, predictions, polling_period)
        print(memory_statistics)