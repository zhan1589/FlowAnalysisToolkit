"""
Reconstruct pressure from a RACLETTE subject's MRI velocity and view it next to the ground truth:

    python examples/view_raclette.py --root <path to the 7p_2Venc folder> [--subject 1]
"""

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datahandler.raclette import RacletteSubject, aorta_centerline, solve_series_pressure
from utilities.error_metrics import rmse_per_frame
from utilities.reference_point import ReferencePoint
from visualization.volume_viewer import (
    Points,
    Polyline,
    difference_field,
    series_fields,
    view_flow,
    with_shared_clim,
)


def raclette_view(mri, gt, pressure, centerline, reference, **viewer_kwargs):
    """
    The comparison view: the MRI's magnitude and speed, the reconstructed ``pressure``, the
    ground truth's speed and pressure (each hidden outside the GT's own, smaller lumen), and the
    pressure error. Speed and pressure each share one colour range with their ground truth, so
    equal colours mean equal values. The three pressure fields mark the ``centerline`` (yellow,
    its last point magenta) and the ``reference`` point (lime). Returns ``view_flow``'s viewer.
    """
    if not mri.is_aligned_with(gt):
        raise ValueError(
            "gt is not aligned with mri (grid, origin, rotation or times differ); load it with "
            "on_mri_grid=True, times='mri'."
        )
    reconstructed = dataclasses.replace(mri, p=pressure)
    fields = {f.name: f for f in series_fields(reconstructed)
              + series_fields(gt, " (ground truth)")}
    for quantity in ("Speed", "Pressure"):
        truth = f"{quantity} (ground truth)"
        fields[quantity], fields[truth] = with_shared_clim(fields[quantity], fields[truth])
    fields["Pressure error"] = difference_field(
        fields["Pressure"], fields["Pressure (ground truth)"], "Pressure error"
    )
    markers = (
        Polyline(centerline, color="yellow", label="centreline"),
        Points(np.asarray(centerline)[-1], color="magenta", label="centreline end"),
        Points(reference, color="lime", label="reference point"),
    )
    for name in ("Pressure", "Pressure (ground truth)", "Pressure error"):
        fields[name] = dataclasses.replace(fields[name], overlays=markers)
    return view_flow(reconstructed, fields=list(fields.values()), **viewer_kwargs)


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct pressure from a RACLETTE subject's MRI velocity and view it next "
                    "to the ground truth."
    )
    parser.add_argument("--root", required=True, type=Path,
                        help="the downloaded 7p_2Venc folder holding the VirtualSubject_nNNN "
                             "folders")
    parser.add_argument("--subject", default="1",
                        help="subject number (1 -> VirtualSubject_n001) or folder name "
                             "(default: 1)")
    args = parser.parse_args()

    # A number selects VirtualSubject_nNNN; anything else is taken as the folder name.
    subject_id = int(args.subject) if args.subject.isdigit() else args.subject
    subject = RacletteSubject.from_root(args.root, subject_id)
    print(f"Loading {subject.name} from {args.root}", flush=True)
    mri = subject.load_mri()
    gt = subject.load_ground_truth(on_mri_grid=True, times="mri")

    # Pressure is only known up to a per-frame constant: pin it to the ground truth at the
    # proximal end of the aorta's centreline (inside both lumens in every frame), so the two
    # pressure fields are directly comparable and every pressure is relative to the aortic inlet.
    both = mri.mask & gt.mask
    centerline = aorta_centerline(mri, mask=both)
    ref = tuple(int(c) for c in centerline[0])
    print(f"Reconstructing pressure (reference point {ref}, the proximal end of the "
          f"centreline)...", flush=True)
    start = time.perf_counter()
    pressure = solve_series_pressure(mri, ReferencePoint(ref, gt.p[(slice(None),) + ref]))
    print(f"  done in {time.perf_counter() - start:.1f} s")

    rmse = rmse_per_frame(pressure, gt.p, both)
    print(f"  RMSE vs. ground truth: mean {rmse.mean():.0f} Pa, worst {rmse.max():.0f} Pa "
          f"(frame {rmse.argmax()}); ground-truth range {np.ptp(gt.p[both]):.0f} Pa")

    # No progress bar here: the wait is mostly the one-off VTK/PyVista import.
    print("Opening viewer...", flush=True)
    raclette_view(mri, gt, pressure, centerline, ref)


if __name__ == "__main__":
    main()
