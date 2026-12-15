"""Close-up of one stretch of the inversion curtain against the benchmark.

Columns: benchmark, estimate, ensemble column profile; rows: log10 Rh, log10 Rv.
The profile panels show, at ``--profile-x``, the posterior p1-p99 band and mean
of the window that paints that column at the bit, with the benchmark column;
the dashed lines are the curtain white threshold as a p1-p99 envelope. The
estimate is the at-drilling (nearest-bit) ensemble mean on the constant-lightness
hue scale, with the posterior variance washed into lightness exactly as in
``plot_curtain.py --uncertainty-lightness`` (variance normalised by the
percentile over the whole curtain, cells above the threshold white). The well
path is drawn on every panel, coloured by the fidelity that assimilated each
logging point (1D blue, 2D orange). All panels share the x/z limits; each row
shares one colour bar. ``plot_curtain_overview.py`` reuses the helpers for the
whole well.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import norm

from plot_curtain import (build_curtain, centers_to_edges, fidelity_of, hue_colormap, load_checkpoints,
                          member_fields, uncertainty_rgba)
from run_DA_sequential import meter_to_feet

FIDELITY_COLORS = {'1D': 'tab:blue', '2D': 'tab:orange'}
KEYS = ('Rh', 'Rv')


def parse_args(argv=None):
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, default=here.parent / 'Dashboard/benchmarks/Benchmark-3')
    parser.add_argument('--x-range', type=float, nargs=2, default=(850., 1150.), help='Section x limits [ft]')
    parser.add_argument('--z-limits', type=float, nargs=2, default=None,
                        help='Shared TVD limits [ft] (default: the painted estimate inside the x range)')
    parser.add_argument('--profile-x', type=float, default=1005., help='x of the ensemble column panel [ft]')
    parser.add_argument('--profile-md', type=float, default=None,
                        help='Place the column panel at this measured depth along the well [ft], counted from '
                             'the first well-path station; overrides --profile-x')
    add_style_arguments(parser)
    args = parser.parse_args(argv)
    if args.x_range[1] <= args.x_range[0]:
        parser.error('--x-range must be increasing')
    return args


def add_style_arguments(parser):
    parser.add_argument('--uncertainty-percentile', type=float, default=95.)
    parser.add_argument('--uncertainty-strength', type=float, default=.75)
    parser.add_argument('--uncertainty-white-threshold', type=float, default=.35)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--dpi', type=int, default=200)


def load_benchmark(benchmark):
    with h5py.File(Path(benchmark) / 'globalmodel.h5', 'r') as handle:
        middle = handle['formation/Rh'].shape[1] // 2
        fields = {key: handle[f'formation/{key}'][:, middle, :] for key in KEYS}
        x_ft = handle['formation/x'][:, 0] * meter_to_feet
        z_ft = handle['formation/z'][:, 0] * meter_to_feet
    return fields, centers_to_edges(x_ft), centers_to_edges(z_ft)


def x_at_md(benchmark, md_ft):
    """Well-path x [ft] at measured depth ``md_ft`` counted from the first well-path station."""
    with h5py.File(Path(benchmark) / 'globalmodel.h5', 'r') as handle:
        distance = handle['wellpath/Distance'][:, 0] * meter_to_feet
        x_ft = handle['wellpath/X'][:, 0] * meter_to_feet
    md = distance - distance[0]
    if not md[0] <= md_ft <= md[-1]:
        raise ValueError(f'MD {md_ft:g} ft outside the well path (0-{md[-1]:.1f} ft)')
    return float(np.interp(md_ft, md, x_ft))


def well_path(checkpoints, spacing):
    """Bit position (window centre) and assimilating fidelity of every logging point."""
    x = np.array([result['shift_ft']['x'] + result['dims'][0] / 2 * spacing[0] for _, result in checkpoints])
    z = np.array([result['shift_ft']['z'] + result['dims'][2] / 2 * spacing[1] for _, result in checkpoints])
    return x, z, [fidelity_of(result) for _, result in checkpoints]


def draw_path(axis, x, z, fidelities, width=2.2, marker_size=7):
    """Segment i -> i+1 takes the colour of point i+1, the point whose data it reaches."""
    points = np.column_stack([x, z])
    segments = np.stack([points[:-1], points[1:]], axis=1)
    colors = [FIDELITY_COLORS[fidelity] for fidelity in fidelities[1:]]
    axis.add_collection(LineCollection(segments, colors=colors, linewidths=width, zorder=3))
    axis.scatter(x, z, c=[FIDELITY_COLORS[fidelity] for fidelity in fidelities], s=marker_size, zorder=4,
                 edgecolors='k', linewidths=.3)


def column_ensemble(checkpoints, x_ft):
    """Posterior members (log10) of the column at ``x_ft`` from the window that paints it at the bit.

    That is the window whose bit column contains ``x_ft``; ties go to the later window, as in the
    nearest-bit painting. Returns (index, checkpoint, cell-centre TVD, {'Rh','Rv': members x nz}).
    """
    chosen = None
    for index, result in checkpoints:
        nx, _, nz = result['dims']
        dx, dz = result['spacing_ft'][0], result['spacing_ft'][2]
        if int(np.floor((x_ft - result['shift_ft']['x']) / dx)) == nx // 2:
            chosen = index, result
    if chosen is None:
        raise RuntimeError(f'No window has its bit at x = {x_ft:g} ft')
    index, result = chosen
    members = [member_fields(params, result['dims'], result.get('rv_ratio_bounds', (1., 5.)),
                             result.get('rv_hard_cap_ohmm'), result.get('anisotropy', 'probit'))
               for params in result.get('posterior_ensemble_params', result['posterior_params'])]
    nx = result['dims'][0]
    column = (lambda field: field) if not members[0][2] else (lambda field: field[nx // 2])
    samples = {key: np.array([column(member[slot]) for member in members]) / np.log(10.)
               for slot, key in ((0, 'Rh'), (1, 'Rv'))}
    z = result['shift_ft']['z'] + (np.arange(nz) + .5) * dz
    return index, result, z, samples


def prepare(args):
    """At-bit curtain, its variance scale, the benchmark and the well path of a run."""
    checkpoints = load_checkpoints(args.run_dir)
    if not checkpoints:
        raise RuntimeError(f'No checkpoints in {args.run_dir}')
    canvas_rh, canvas_rv, _, origin, spacing, variance_rh, variance_rv = build_curtain(
        checkpoints, include_variance=True, paint='nearest-bit')
    # Same normalisation as the full confidence curtain: percentile over the whole curtain.
    finite = np.concatenate([variance_rh[np.isfinite(variance_rh)], variance_rv[np.isfinite(variance_rv)]])
    n_x, n_z = canvas_rh.shape
    reference, ref_x_edges, ref_z_edges = load_benchmark(args.benchmark)
    well_x, well_z, fidelities = well_path(checkpoints, spacing)
    return SimpleNamespace(
        checkpoints=checkpoints, spacing=spacing,
        estimates={'Rh': (canvas_rh, variance_rh), 'Rv': (canvas_rv, variance_rv)},
        variance_scale=float(np.percentile(finite, args.uncertainty_percentile)),
        x_edges=origin[0] + np.arange(n_x + 1) * spacing[0], z_edges=origin[1] + np.arange(n_z + 1) * spacing[1],
        reference=reference, ref_x_edges=ref_x_edges, ref_z_edges=ref_z_edges,
        ref_x=0.5 * (ref_x_edges[1:] + ref_x_edges[:-1]), ref_z=0.5 * (ref_z_edges[1:] + ref_z_edges[:-1]),
        well_x=well_x, well_z=well_z, fidelities=fidelities, cmap=hue_colormap())


def painted_depths(state, x0, x1):
    """TVD extent of the painted estimate between x0 and x1."""
    columns = (state.x_edges[1:] > x0) & (state.x_edges[:-1] < x1)
    rows = np.isfinite(state.estimates['Rh'][0][columns]).any(axis=0)
    if not rows.any():
        raise RuntimeError(f'The estimate does not cover x = {x0:g}..{x1:g} ft yet')
    return state.z_edges[:-1][rows].min(), state.z_edges[1:][rows].max()


def benchmark_norms(state, x0, x1, z_top, z_bottom):
    """Per-quantity colour limits: the 2-98th percentile of the benchmark inside the view."""
    inside = np.ix_((state.ref_z >= z_top) & (state.ref_z <= z_bottom),
                    (state.ref_x >= x0) & (state.ref_x <= x1))
    return {key: Normalize(*np.nanpercentile(np.log10(state.reference[key][inside]), [2, 98]), clip=True)
            for key in KEYS}


def draw_maps(fig, maps, state, args, x_limits, z_limits, norms, profile_xs=(), path_width=2.2,
              marker_size=7, colorbar_fraction=.035):
    """2x2 maps (rows Rh/Rv; columns benchmark/at-bit estimate), one colour bar per row.

    Returns the fidelity counts of the drawn well path.
    """
    (x0, x1), (z_top, z_bottom) = x_limits, z_limits
    for row, key in enumerate(KEYS):
        axis = maps[row, 0]
        axis.pcolormesh(state.ref_x_edges, state.ref_z_edges, np.log10(state.reference[key]), cmap=state.cmap,
                        norm=norms[key], shading='flat', rasterized=True)
        axis.set_title(f'Benchmark log10 {key}')
        axis = maps[row, 1]
        field, variance = state.estimates[key]
        rgba = uncertainty_rgba(np.log10(np.exp(field)).T, variance.T, state.cmap, norms[key],
                                state.variance_scale, args.uncertainty_strength, args.uncertainty_white_threshold)
        axis.imshow(rgba, extent=(state.x_edges[0], state.x_edges[-1], state.z_edges[0], state.z_edges[-1]),
                    origin='lower', interpolation='nearest', aspect='auto')
        axis.set_title(f'Estimated log10 {key} (at bit)')
        bar = fig.colorbar(ScalarMappable(norm=norms[key], cmap=state.cmap), ax=maps[row, :].tolist(),
                           fraction=colorbar_fraction, pad=.02)
        bar.set_label(f'log10 {key} [ohm m]')
    keep = (state.well_x >= x0 - state.spacing[0]) & (state.well_x <= x1 + state.spacing[0])
    fidelities = [fidelity for fidelity, kept in zip(state.fidelities, keep) if kept]
    for axis in maps.flat:
        draw_path(axis, state.well_x[keep], state.well_z[keep], fidelities, path_width, marker_size)
        for profile_x in profile_xs:
            axis.axvline(profile_x, color='k', ls='--', lw=.8, zorder=5)
        axis.set_xlim(x0, x1)
        axis.set_ylim(z_bottom, z_top)
        axis.set_aspect('equal', adjustable='box')
        axis.label_outer()
    for axis in maps[:, 0]:
        axis.set_ylabel('TVD [ft]')
    for axis in maps[1, :]:
        axis.set_xlabel('X [ft]')
    return {fidelity: fidelities.count(fidelity) for fidelity in FIDELITY_COLORS}


def draw_profiles(axes, state, args, x_ft, label, legend=True, note=True):
    """Rh and Rv ensemble column at ``x_ft``: p1-p99 band, mean, benchmark and the white threshold."""
    index, result, profile_z, samples = column_ensemble(state.checkpoints, x_ft)
    ref_column = int(np.argmin(np.abs(state.ref_x - x_ft)))
    bit_z = state.well_z[[i for i, (point, _) in enumerate(state.checkpoints) if point == index][0]]
    # Curtain white threshold: the variance above which the cell is painted white, drawn as the
    # Gaussian-equivalent p1-p99 envelope around the mean, comparable with the band.
    white_std = np.sqrt(args.uncertainty_white_threshold * state.variance_scale)
    for axis, key in zip(axes, KEYS):
        low, high = np.percentile(samples[key], [1, 99], axis=0)
        mean = samples[key].mean(axis=0)
        axis.fill_betweenx(profile_z, low, high, step='mid', color='0.6', alpha=.5, lw=0,
                           label='ensemble p1-p99')
        for sign in (-1, 1):
            axis.step(mean + sign * norm.ppf(.99) * white_std, profile_z, where='mid', color='tab:purple',
                      ls='--', lw=1., label='white threshold (p1-p99 equiv.)' if sign > 0 else None)
        axis.step(mean, profile_z, where='mid', color='k', lw=1.4, label='ensemble mean')
        axis.plot(np.log10(state.reference[key][:, ref_column]), state.ref_z, color='red', lw=1.4,
                  label='benchmark')
        axis.axhline(bit_z, color=FIDELITY_COLORS[fidelity_of(result)], ls=':', lw=1.2, label='bit TVD')
        axis.set_title(f'log10 {key} at {label}', fontsize=10)
        axis.set_xlabel(f'log10 {key} [ohm m]')
        axis.grid(alpha=.3)
    if legend:
        axes[0].legend(fontsize=8, loc='lower right', framealpha=.8)
    text = f'point {index} ({fidelity_of(result)})'
    if note:
        text += f', {samples["Rh"].shape[0]} members\nwhite above std {white_std:.3f} log10'
    axes[-1].text(.02, .02, text, transform=axes[-1].transAxes, fontsize=8)
    return index, result


def path_legend(fig, counts, anchor, fontsize=9):
    handles = [Line2D([], [], color=color, lw=2.2, marker='o', ms=4, mec='k', mew=.3,
                      label=f'{fidelity} points ({counts[fidelity]})')
               for fidelity, color in FIDELITY_COLORS.items()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=anchor, ncol=2, fontsize=fontsize,
               frameon=False)


def render(args):
    profile_label = f'x = {args.profile_x:g} ft'
    if args.profile_md is not None:
        args.profile_x = x_at_md(args.benchmark, args.profile_md)
        profile_label = f'MD {args.profile_md:g} ft (x = {args.profile_x:.1f} ft)'
    state = prepare(args)
    x0, x1 = args.x_range
    z_top, z_bottom = sorted(args.z_limits) if args.z_limits is not None else painted_depths(state, x0, x1)
    norms = benchmark_norms(state, x0, x1, z_top, z_bottom)

    fig = plt.figure(figsize=(13.5, 10.5))
    # Third grid column is a spacer for the row colour bars, which are cut from the map panels.
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, .22, .8], hspace=.2, wspace=.06)
    axes = np.empty((2, 3), dtype=object)
    axes[0, 0] = fig.add_subplot(grid[0, 0])
    for row in range(2):
        for column, slot in zip(range(3), (0, 1, 3)):
            if (row, column) != (0, 0):
                axes[row, column] = fig.add_subplot(grid[row, slot], sharey=axes[0, 0],
                                                    sharex=axes[0, 0] if column < 2 else None)
    counts = draw_maps(fig, axes[:, :2], state, args, (x0, x1), (z_top, z_bottom), norms, [args.profile_x])
    draw_profiles(axes[:, 2], state, args, args.profile_x, profile_label)
    for axis in axes[:, 2]:
        axis.tick_params(labelleft=False)
    path_legend(fig, counts, (.45, .955))
    fig.suptitle(f'{args.run_dir.name}: x = {x0:g}-{x1:g} ft, at-drilling estimate\n'
                 f'variance wash p{args.uncertainty_percentile:g} of the whole curtain, '
                 f'white above {args.uncertainty_white_threshold:g}', fontsize=10, y=.995)
    output = args.output or args.run_dir / f'curtain-section-{x0:g}-{x1:g}.png'
    fig.savefig(output, dpi=args.dpi, bbox_inches='tight')
    plt.close(fig)
    return output, (z_top, z_bottom), len(state.checkpoints)


def main(argv=None):
    output, z_limits, count = render(parse_args(argv))
    print(f'{count} checkpoints, TVD {z_limits[0]:.0f}-{z_limits[1]:.0f} ft -> {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
