r"""
Estimates of :math:`\sigma(F^2)` for structure factors extracted from a powder pattern by Rietveld partitioning,
for refinement programs that write none.

``sqrt``
    :math:`\sigma(F^2) = \sqrt{F^2_{meas}}`, the traditional choice. It depends on the arbitrary scale of :math:`F^2`
    (rescaling :math:`F^2` by :math:`k` changes :math:`F^2/\sigma` by :math:`\sqrt{k}`), so it says nothing about the
    data and can't be compared between histograms.

``profile``
    The profile esds propagated through the Rietveld partition. The program obtains

    .. math:: I_{hkl}^{obs} = \sum_i w_{hkl,i}\,(y^{obs}_i - b_i), \qquad
              w_{hkl,i} = \frac{y_{hkl,i}}{y^{calc}_i - b_i}

    so that :math:`\sigma^2(I_{hkl}) = \sum_i w_{hkl,i}^2\,\sigma^2(y^{obs}_i)`. The profiles of the individual
    reflections :math:`y_{hkl,i}` are rarely written out, so the pattern is split into *peak groups* at every minimum
    of the calculated Bragg profile :math:`y^{calc} - b`, and :math:`w_{hkl,i}` is taken as constant within a group.
    Every reflection then has the relative uncertainty of its group,

    .. math:: \frac{\sigma(F^2_{hkl})}{F^2_{hkl}} = \frac{\sqrt{V_g}}{N_g}, \qquad
              N_g = \sum_{i \in g} (y^{obs}_i - b_i), \quad V_g = \sum_{i \in g} \sigma^2(y^{obs}_i)

    In groups without significant net intensity (:math:`N_g < 2\sqrt{V_g}`), the conversion from counts to
    :math:`F^2` comes from the model instead, :math:`F^2_{calc}/N^{calc}_g`, which avoids dividing by about zero.

    Counting statistics alone underestimate :math:`\sigma` when the model doesn't fit the data, so :math:`\sigma` is
    multiplied by the goodness of fit of the histogram, :math:`\sqrt{\chi^2_\nu}`.

    Like the partition itself, this ignores the extra uncertainty of splitting exactly or heavily overlapped
    reflections, so it is a lower bound there; but it doesn't depend on the scale, and follows the counting
    statistics and the resolution of each histogram.
"""

from dataclasses import dataclass

import numpy as np

__all__ = ['SigmaProfile', 'peak_groups', 'reflection_groups', 'sigma_profile', 'sigma_sqrt']


def sigma_sqrt(f2_meas: np.ndarray) -> np.ndarray:
    """
    :math:`\\sigma(F^2) = \\sqrt{F^2_{meas}}`.

    Negative :math:`F^2` count as zero, and zeros take the smallest non-zero :math:`\\sigma` of the set, since a
    :math:`\\sigma` must be positive.
    """
    sigma = np.sqrt(np.clip(np.asarray(f2_meas, dtype=float), 0.0, None))
    positive = sigma > 0
    if positive.any() and not positive.all():
        sigma[~positive] = sigma[positive].min()
    return sigma


def peak_groups(y_net_calc: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """
    Split a pattern into peak groups at every local minimum of the calculated Bragg profile.

    :param y_net_calc: calculated profile minus background
    :param valid: points used in the refinement; excluded points also split groups
    :return: group index of each point, from 0; ``-1`` for points without calculated Bragg intensity or not used
    """
    y_net_calc = np.asarray(y_net_calc, dtype=float)
    inside = y_net_calc > 0
    if valid is not None:
        inside &= np.asarray(valid, dtype=bool)
    if not inside.any():
        return np.full(y_net_calc.shape, -1)
    y = np.where(inside, y_net_calc, 0.0)
    # A local minimum opens a new group (<= on the left, so the first point of a flat valley floor stays behind)
    minima = inside & (y <= np.roll(y, 1)) & (y < np.roll(y, -1))
    minima[0] = minima[-1] = False
    # A group also opens after a gap (no Bragg intensity, or excluded points)
    starts = inside & (minima | ~np.roll(inside, 1))
    starts[0] = inside[0]
    groups = np.cumsum(starts) - 1
    groups[~inside] = -1
    return groups


def reflection_groups(groups: np.ndarray, ttheta: np.ndarray, refl_ttheta: np.ndarray) -> np.ndarray:
    """
    The peak group of each reflection: that of the grouped point nearest to its position.

    Reflections at a group boundary, in a gap or outside the pattern go to the nearest group.

    :param groups: group index of each point, from :func:`peak_groups`
    :param ttheta: 2θ of each point, increasing
    :param refl_ttheta: 2θ of each reflection, in the same units
    :raises ValueError: if no point is in a group
    """
    grouped = np.flatnonzero(np.asarray(groups) >= 0)
    if grouped.size == 0:
        raise ValueError('No points with calculated Bragg intensity')
    refl_ttheta = np.asarray(refl_ttheta, dtype=float)
    x = np.asarray(ttheta, dtype=float)[grouped]
    if grouped.size == 1:
        return np.full(refl_ttheta.shape, groups[grouped[0]])
    # The grouped points on either side of each reflection, then the closer of the two
    right = np.clip(np.searchsorted(x, refl_ttheta), 1, x.size - 1)
    left = right - 1
    nearest = np.where(np.abs(x[right] - refl_ttheta) < np.abs(x[left] - refl_ttheta), right, left)
    return np.asarray(groups)[grouped[nearest]]


@dataclass
class SigmaProfile:
    """The result of :func:`sigma_profile`."""

    sigma: np.ndarray
    """:math:`\\sigma(F^2)` of each reflection"""
    group: np.ndarray
    """Peak group of each reflection"""
    n_groups: int
    """Number of peak groups in the pattern"""
    n_model_scaled: int
    """Reflections whose counts-to-:math:`F^2` conversion came from the model (groups without significant net
    intensity, or :math:`F^2_{meas} = 0`)"""
    n_outside: int
    """Reflections outside the grouped range of the pattern, assigned to the nearest group"""


def sigma_profile(
    *,
    ttheta: np.ndarray,
    y_obs: np.ndarray,
    y_sigma: np.ndarray,
    y_bkg: np.ndarray,
    y_calc: np.ndarray,
    refl_ttheta: np.ndarray,
    f2_meas: np.ndarray,
    f2_calc: np.ndarray,
    weights: np.ndarray | None = None,
    gof: float = 1.0,
    significance: float = 2.0,
) -> SigmaProfile:
    """
    :math:`\\sigma(F^2)` from the profile esds, per peak group, scaled by the goodness of fit.

    :param ttheta: 2θ of each profile point, increasing
    :param y_obs: observed intensity
    :param y_sigma: esd of the observed intensity
    :param y_bkg: background
    :param y_calc: calculated intensity, background included
    :param refl_ttheta: 2θ of each reflection, in the same units and frame (e.g. zero shift) as ``ttheta``
    :param f2_meas: :math:`F^2` from the partition
    :param f2_calc: :math:`F^2` from the model
    :param weights: least-squares weights; points with weight 0 (excluded regions) are left out
    :param gof: goodness of fit of the histogram, :math:`\\sqrt{\\chi^2_\\nu}`; ``1`` for no scaling
    :param significance: net intensity of a group, in units of its esd, below which the model's conversion is used
    :raises ValueError: if no point has calculated Bragg intensity
    """
    y_obs, y_bkg, y_calc = (np.asarray(a, dtype=float) for a in (y_obs, y_bkg, y_calc))
    f2_meas, f2_calc = np.asarray(f2_meas, dtype=float), np.asarray(f2_calc, dtype=float)
    ttheta, refl_ttheta = np.asarray(ttheta, dtype=float), np.asarray(refl_ttheta, dtype=float)

    valid = np.isfinite(y_obs) & np.isfinite(y_calc) & np.isfinite(y_bkg)
    if weights is not None:
        valid &= np.asarray(weights) > 0
    net_calc = np.where(valid, y_calc - y_bkg, 0.0)
    groups = peak_groups(net_calc, valid)
    group = reflection_groups(groups, ttheta, refl_ttheta)
    n_groups = int(groups.max()) + 1

    # Net observed and calculated counts, and their variance, per group
    sel = groups >= 0
    n_obs = np.bincount(groups[sel], weights=(y_obs - y_bkg)[sel], minlength=n_groups)[group]
    n_calc = np.bincount(groups[sel], weights=net_calc[sel], minlength=n_groups)[group]
    var = np.bincount(groups[sel], weights=np.asarray(y_sigma, dtype=float)[sel] ** 2, minlength=n_groups)[group]

    # Counts-to-F² conversion: from the observation where the group is significant and F²_meas > 0, else the model
    observed = (n_obs >= significance * np.sqrt(var)) & (f2_meas > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        conversion = np.where(observed, f2_meas / n_obs, np.where(n_calc > 0, f2_calc / n_calc, 0.0))
    sigma = gof * np.sqrt(var) * conversion

    grouped_ttheta = ttheta[sel]
    n_outside = int(((refl_ttheta < grouped_ttheta[0]) | (refl_ttheta > grouped_ttheta[-1])).sum())
    return SigmaProfile(
        sigma=sigma, group=group, n_groups=n_groups, n_model_scaled=int((~observed).sum()), n_outside=n_outside
    )
