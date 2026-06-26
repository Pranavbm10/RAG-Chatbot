import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from ingestion import initialize_rag, DATA_DIR, get_current_fingerprint
import warnings

# Suppress Streamlit caching warnings since we are running headless
warnings.filterwarnings("ignore", category=UserWarning, module="streamlit")

class DataChangeHandler(FileSystemEventHandler):
    def on_any_event(self, event):
        if not event.is_directory:
            print(f"\n[Watchdog] Detected change: {event.event_type} -> {event.src_path}")
            print(f"[Watchdog] Re-indexing documents in background...")
            
            # Recalculate fingerprint and rebuild ChromDB
            current_fp = get_current_fingerprint(DATA_DIR)
            
            try:
                # Passing current_fp forces the ingestion pipeline to skip caching logic 
                # (if modified appropriately in ingestion.py)
                initialize_rag(DATA_DIR, current_fp)
                print("[Watchdog] Re-indexing complete! New data is ready.\n")
            except Exception as e:
                print(f"[Watchdog] Error during re-indexing: {e}\n")

if __name__ == "__main__":
    print(f"Starting backend watcher for directory: {DATA_DIR}")
    print("Watching for file changes, additions, and deletions...")
    
    # Do an initial run just in case
    print("Performing initial index check...")
    current_fp = get_current_fingerprint(DATA_DIR)
    initialize_rag(DATA_DIR, current_fp)
    
    observer = Observer()
    observer.schedule(DataChangeHandler(), path=DATA_DIR, recursive=True)
    observer.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
