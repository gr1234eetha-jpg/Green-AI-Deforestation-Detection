import time
import psutil


class EnergyMonitor:
    """Lightweight system-usage monitor; CodeCarbon estimate is optional."""
    def __init__(self):
        self.tracker = None
        try:
            from codecarbon import EmissionsTracker
            self.tracker = EmissionsTracker(
                project_name="green_ai_deforestation",
                save_to_file=False,
                log_level="error"
            )
        except Exception:
            self.tracker = None
        self.started_at = None
        self.cpu_start = 0.0
        self.ram_start = 0

    def start(self):
        psutil.cpu_percent(interval=None)
        self.cpu_start = psutil.cpu_percent(interval=0.2)
        self.ram_start = psutil.virtual_memory().used
        self.started_at = time.perf_counter()
        if self.tracker:
            try:
                self.tracker.start()
            except Exception:
                self.tracker = None

    def stop(self):
        duration = time.perf_counter() - self.started_at if self.started_at else 0.0
        cpu_end = psutil.cpu_percent(interval=0.2)
        ram_end = psutil.virtual_memory().used
        emissions_kg = None
        if self.tracker:
            try:
                emissions_kg = self.tracker.stop()
            except Exception:
                emissions_kg = None
        return {
            "duration_seconds": duration,
            "cpu_start_percent": self.cpu_start,
            "cpu_end_percent": cpu_end,
            "ram_change_mb": (ram_end - self.ram_start) / (1024 * 1024),
            "estimated_co2_kg": emissions_kg,
            "note": "CPU/RAM are system readings; CO2 is an estimate when CodeCarbon is available."
        }
