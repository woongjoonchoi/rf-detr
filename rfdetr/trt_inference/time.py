import time
from enum import Enum

import attrs


def create_timestamp_ms() -> int:
    return int(time.perf_counter_ns() / 1000000)


def create_timestamp_ns() -> int:
    return int(time.perf_counter_ns() / 1000)


def create_timestamp_ns() -> int:
    return time.perf_counter_ns()


class TimeUnit(Enum):
    SEC = "sec"
    MILLI = "ms"
    MICRO = "us"
    NANO = "ns"


@attrs.frozen
class Time:
    value: int
    unit: TimeUnit

    def convert(self, unit: TimeUnit = TimeUnit.MILLI):
        val = float(self.value)
        if self.unit == TimeUnit.NANO:
            if unit == TimeUnit.MICRO:
                val /= 1000
            elif unit == TimeUnit.MILLI:
                val /= 1000000
            elif unit == TimeUnit.SEC:
                val /= 1000000000
        elif self.unit == TimeUnit.MICRO:
            if unit == TimeUnit.MILLI:
                val /= 1000
            elif unit == TimeUnit.SEC:
                val /= 1000000
        elif self.unit == TimeUnit.MILLI:
            if unit == TimeUnit.SEC:
                val /= 1000
        return val

    @staticmethod
    def now():
        return Time(value=create_timestamp_ns(), unit=TimeUnit.NANO)


class Timer:
    start_timestamp_ns: int

    def __init__(self):
        self.start_timestamp_ns = 0

    def __enter__(self):
        self.start_timestamp_ns = create_timestamp_ns()
        return self

    def measure(self) -> Time:
        return Time(
            value=create_timestamp_ns() - self.start_timestamp_ns, unit=TimeUnit.NANO
        )

    def __exit__(self, exc_type, exc_value, traceback):
        pass
