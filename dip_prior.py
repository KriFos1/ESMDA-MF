"""Joint Gaussian prior for resistivity fields and one apparent-dip latent."""

import numpy as np


class DipPrior:
    """Conditional field prior preserving the ensemble's dip/field regression."""

    def __init__(self, field_prior, mean, std, regression):
        self.field = field_prior
        self.regression = np.asarray(regression, dtype=float)
        self.dip_std = float(std)
        if self.regression.shape != field_prior.mean.shape or not np.isfinite(self.regression).all() \
                or not np.isfinite([mean, std]).all() or std <= 0:
            raise ValueError('Invalid dip prior moments')
        self.mean = np.r_[field_prior.mean, mean]
        self.std = np.r_[np.sqrt(np.asarray(field_prior.std) ** 2 + (self.regression * std) ** 2), std]

    def color(self, values, transpose=False):
        values = np.asarray(values, dtype=float)
        vector = values.ndim == 1
        values = values.reshape(len(self.mean), -1)
        if transpose:
            fields = self.field.color(values[:-1], transpose=True)
            dip = self.dip_std * (values[-1] + self.regression @ values[:-1])
        else:
            dip = self.dip_std * values[-1]
            fields = self.field.color(values[:-1]) + self.regression[:, None] * dip[None, :]
        result = np.vstack([fields, dip])
        return result[:, 0] if vector else result

    def whiten(self, offsets):
        offsets = np.asarray(offsets, dtype=float)
        vector = offsets.ndim == 1
        offsets = offsets.reshape(len(self.mean), -1)
        fields = self.field.whiten(offsets[:-1] - self.regression[:, None] * offsets[-1])
        result = np.vstack([fields, offsets[-1] / self.dip_std])
        return result[:, 0] if vector else result


def condition_fields(fields, dip, std_floor=.05):
    """Return residual fields and a regularized regression on the dip ensemble."""
    fields, dip = np.asarray(fields, dtype=float), np.asarray(dip, dtype=float)
    if fields.ndim != 2 or dip.shape != (fields.shape[1],) or len(dip) < 3 \
            or not np.isfinite(fields).all() or not np.isfinite(dip).all() or std_floor <= 0:
        raise ValueError('Invalid joint field/dip ensemble')
    mean = float(dip.mean())
    anomalies = dip - mean
    variance = float(anomalies @ anomalies / (len(dip) - 1))
    std = max(np.sqrt(variance), float(std_floor))
    regression = ((fields - fields.mean(axis=1, keepdims=True)) @ anomalies
                  / ((len(dip) - 1) * std ** 2))
    return fields - regression[:, None] * anomalies, mean, std, regression
