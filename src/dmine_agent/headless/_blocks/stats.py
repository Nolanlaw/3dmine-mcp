"""Ordered column statistics with a rare exact accumulator for large magnitudes."""

from dataclasses import dataclass
from fractions import Fraction
import math
from sys import float_info

import numpy as np

from .dialect import XYZ


@dataclass(slots=True)
class Column:
    count: int = 0
    total: float | Fraction = 0.
    minimum: float = math.inf
    maximum: float = -math.inf

    def _add_large(self, values):
        # Convert each original binary64 value without rounding. Division by
        # count happens before converting the result back to binary64.
        self.total = sum(map(Fraction, values), Fraction(self.total))

    def batch(self, values):
        if not len(values):
            return
        low, high = float(values.min()), float(values.max())
        self.minimum = min(self.minimum, low)
        self.maximum = max(self.maximum, high)
        self.count += len(values)
        if (isinstance(self.total, Fraction) or
                max(abs(low), abs(high), abs(self.total)) >= float_info.max / (len(values) + 2)):
            self._add_large(values)
        else:
            # Preserve the file-order rounding of the ordinary scalar reader.
            values[0] += self.total
            np.cumsum(values, out=values)
            self.total = float(values[-1])

    def scalar(self, text, name, sentinel, line):
        stripped = text.strip()
        try:
            value = float(text) if stripped else sentinel
        except ValueError as exc:
            exc.add_note(f"block text value at line {line}")
            raise
        if not math.isfinite(value):
            raise ValueError(f"nonfinite block text value at line {line}")
        if not stripped or (name not in XYZ and value == sentinel):
            if name in XYZ:
                raise ValueError(f"missing coordinate at line {line}")
            return
        self.count += 1
        if isinstance(self.total, Fraction) or not math.isfinite(self.total + value):
            self._add_large((value,))
        else:
            self.total += value
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)

    def summary(self, rows):
        if not self.count:
            return dict(count=0, missing=rows, min=None, max=None, mean=None)
        mean = float(self.total / self.count)
        if not all(map(math.isfinite, (self.minimum, self.maximum, mean))):
            raise ValueError("nonfinite block text statistics")
        return dict(count=self.count, missing=rows - self.count, min=self.minimum, max=self.maximum, mean=mean)
