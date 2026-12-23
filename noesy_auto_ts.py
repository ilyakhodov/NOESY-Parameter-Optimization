# -*- coding: utf-8 -*-
"""TopSpin 4 / Jython 2.7. Run from the TopSpin command line: noesy_auto_ts"""
import os
import json
import tempfile

# If the Jupyter Python interpreter is not on TopSpin’s PATH, specify its sys.executable here.
PYTHON3 = os.environ.get("NOESY_PYTHON3") or "python3"


def run_noesy():
    dataset = CURDATA()
    if not dataset or len(dataset) < 4:
        raise ValueError(u"Откройте двумерный NOESY в TopSpin.")
    name, expno, procno, root = [unicode(v) for v in dataset[:4]]
    folder = os.path.join(root, name, expno)
    ser = os.path.join(folder, "ser")
    pdata = os.path.join(folder, "pdata", procno)
    for path in (ser, os.path.join(pdata, "procs"), os.path.join(pdata, "proc2s")):
        if not os.path.isfile(path):
            raise IOError(u"Отсутствует файл: " + path)
    reports = os.path.join(os.path.expanduser("~"), "noesy_reports")
    if not os.path.isdir(reports):
        os.makedirs(reports)
    dest = tempfile.mkdtemp(prefix="noesy_", dir=reports)
    report = os.path.join(dest, "NOESY.pdf")
    log = os.path.join(dest, "processing.log")
    # Redirect child streams at the OS level: no Jython subprocess pump threads.
    from java.io import File
    from java.lang import ProcessBuilder
    from java.util import ArrayList
    engine_path = os.path.join(dest, "noesy_engine.py")
    with open(engine_path, "wb") as stream:
        stream.write(ENGINE.encode("utf-8"))
    args = ArrayList()
    for arg in (PYTHON3, "-u", engine_path, ser, pdata, report):
        args.add(unicode(arg))
    builder = ProcessBuilder(args)
    builder.environment().put("MPLBACKEND", "Agg")
    builder.environment().put("PYTHONIOENCODING", "utf-8")
    builder.redirectErrorStream(True)
    builder.redirectOutput(File(log))
    process = builder.start()
    try:
        code = process.waitFor()
    finally:
        if process.isAlive():
            process.destroyForcibly().waitFor()
    if code or not os.path.isfile(os.path.join(dest, "result.json")):
        with open(log, "rb") as stream:
            stream.seek(max(0, os.path.getsize(log)-1800))
            tail = stream.read().decode("utf-8", "replace")
        raise RuntimeError(u"Расчёт прерван. Журнал: " + log + u"\n" + tail)
    with open(os.path.join(dest, "result.json"), "rb") as stream:
        result = json.load(stream)
        target = str(result["procno"])
    if list(map(unicode, CURDATA()[:4])) != [name, expno, procno, root]:
        raise RuntimeError(u"Активный набор изменился. Результат сохранён в " +
                           os.path.join(folder, "pdata", target))
    XCMD("rep " + target, wait=WAIT_TILL_DONE)
    if list(map(unicode, CURDATA()[:4])) != [name, expno, target, root]:
        raise RuntimeError(u"Откройте сохранённый результат: " + os.path.join(folder, "pdata", target))
    report_note = u"PDF пропущен. Подробности в журнале."
    if os.path.isfile(report):
        report_note = u"PDF: " + report
        try:
            from java.awt import Desktop
            from java.io import File
            Desktop.getDesktop().open(File(report))
        except Exception:
            pass
    MSG(u"Результат: PROCNO " + target + u"\n" + result["choice"] + u"\n" + report_note +
        u"\nЖурнал: " + log)


# Source code of the numerical engine, written to a temporary file and run by external Python.
ENGINE = ur'''
import sys
import json
import re
import os
import tempfile
from pathlib import Path

print("Python:", sys.executable, flush=True)
try:
    import numpy as np
except ImportError as exc:
    sys.exit("Для расчёта нужен NumPy. %s: %s" % (sys.executable, exc))

try:
    from scipy.optimize import least_squares
    from scipy.signal import find_peaks
except ImportError:
    from types import SimpleNamespace
    print("Подбор пиков и фазы: NumPy.", flush=True)

    def find_peaks(values, height, distance):
        # Flat maxima use their midpoint. Prefer taller peaks within distance.
        edges = np.r_[0, np.flatnonzero(np.diff(values) != 0) + 1, len(values)]
        candidates = []
        for start, end in zip(edges[1:-2], edges[2:-1]):
            if (values[start] >= height and values[start] > values[start-1]
                    and values[start] > values[end]):
                candidates.append((start+end-1)//2)
        selected = []
        occupied = np.zeros(len(values), dtype=bool)
        for i in sorted(candidates, key=lambda k: values[k], reverse=True):
            if not occupied[i]:
                selected.append(i)
                occupied[max(0, i-distance+1):i+distance] = True
        return np.asarray(sorted(selected), dtype=int), {}

    def least_squares(fun, start, bounds, loss="linear", f_scale=1.0):
        # Bounded pattern search in coordinates scaled to their allowed ranges.
        lower, upper = np.asarray(bounds, dtype=float)
        span = upper-lower
        point = (np.asarray(start, dtype=float)-lower)/span

        def objective(pos):
            residuals = np.asarray(fun(lower + span*pos), dtype=float)
            if loss == "soft_l1":
                magnitude = np.hypot(1.0, residuals/f_scale)
                return np.sum(residuals**2/(1.0+magnitude))
            return np.sum(residuals**2)

        value = objective(point)
        step = 0.125
        for iteration in range(400):
            previous = point.copy()
            for axis in range(len(point)):
                origin = point.copy()
                for sign in (-1, 1):
                    probe = origin.copy()
                    probe[axis] = np.clip(origin[axis]+sign*step, 0., 1.)
                    trial = objective(probe)
                    if trial < value:
                        point, value = probe, trial
            if np.array_equal(point, previous):
                step *= 0.5
                if step < 1.e-6:
                    break
            else:
                probe = np.clip(2*point-previous, 0., 1.)
                trial = objective(probe)
                if trial < value:
                    point, value = probe, trial
        return SimpleNamespace(x=lower+span*point)


def phase_correction(signal, phc0, phc1, dimension):
    """Replicates MATLAB PhaseCorrection; both phases are specified in degrees."""
    if dimension == "rows":
        n = signal.shape[0]
    elif dimension == "columns":
        n = signal.shape[1]
    else:
        raise ValueError("dimension должна быть 'rows' или 'columns'")

    ramp = np.arange(1, n + 1) / n
    factor = np.exp(1j * np.deg2rad(phc0 + phc1 * ramp))
    if dimension == "rows":
        return signal * factor[:, None]
    # In the original code, phaseCorrection' denotes a conjugate transpose.
    return signal * factor.conj()[None, :]


def plot_spectrum(x, y, spectrum, title):
    real = spectrum.real
    peak = real.max()
    levels = peak * (0.95 * np.linspace(0, 1, 20)**2 + 0.0005)
    fig, ax = plt.subplots(layout="constrained")
    if real.min() < peak:
        ax.contour(x, y, real, levels=np.unique(levels))
    ax.set_xlim(np.max(x), np.min(x))
    ax.set_ylim(np.max(y), np.min(y))
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set(xlabel="[F2] ¹H, ppm", ylabel="[F1] ¹H, ppm", title=title)
    return fig


def read_processed_bruker(directory):
    """Reads the 2rr component and ppm axes of the full two-dimensional spectrum."""
    axes = []
    blocks = []
    for name in ("proc2s", "procs"):
        path = directory / name
        params = {}
        for line in path.read_text(encoding="latin-1").splitlines():
            if line.startswith("##$") and "=" in line:
                key, value = line[3:].split("=", 1)
                params[key] = value.strip()

        size = int(params["SI"])
        tile = int(params["XDIM"])
        if size < 2 or tile < 0:
            raise ValueError(f"Некорректные SI или XDIM в {name}")
        if int(params.get("STSR", 0)) or int(params.get("STSI", 0)) not in (0, size):
            raise ValueError("Чтение частичного спектра (STSR/STSI) не поддерживается")
        blocks.append(min(tile or size, size))
        step = float(params["SW_p"]) / (float(params["SF"]) * size)
        axes.append(float(params["OFFSET"]) - step * np.arange(size))

    # After the loop, params holds the parameters of the direct dimension (procs).
    endian = {0: "<", 1: ">"}[int(params["BYTORDP"])]
    kind = {0: "i4", 2: "f8"}[int(params["DTYPP"])]
    y, x = axes
    h, w = blocks
    ny, nx = (len(y) + h - 1) // h, (len(x) + w - 1) // w
    data = np.fromfile(directory / "2rr", dtype=endian + kind)
    if data.size != ny * nx * h * w:
        raise ValueError("Размер 2rr не соответствует SI и XDIM в procs/proc2s")
    tiles = data.reshape(ny, nx, h, w)
    real = tiles.transpose(0, 2, 1, 3).reshape(ny * h, nx * w)[:len(y), :len(x)]
    return x, y, np.ldexp(real.astype(float), int(params["NC_proc"]))


def plot_bruker(directory, x, y, real):
    """Plots positive and negative contours of the processed spectrum."""
    path = directory / "clevels"
    if path.exists():
        text = path.read_text(encoding="latin-1")
        values = text.split("##$LEVELS=", 1)[1].split("\n", 1)[1].split("##", 1)[0]
        levels = np.unique(np.fromstring(values, sep=" "))
    else:
        base = np.abs(real).max() * np.geomspace(0.0005, 0.95, 20)
        levels = np.unique(np.r_[-base, base])

    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    handles = []
    for sign, color, label in [(1, "#10589a", "Положительные"),
                               (-1, "#b73128", "Отрицательные")]:
        selected = levels[(levels * sign > 0) & (levels > real.min()) & (levels < real.max())]
        if selected.size:
            ax.contour(x, y, real, levels=selected, colors=color, linewidths=0.7,
                       linestyles="solid")
            handles.append(Line2D([], [], color=color, label=label))
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), aspect="equal",
           xlabel="F2 · ¹H (ppm)", ylabel="F1 · ¹H (ppm)", title="Двумерный спектр ¹H–¹H")
    if handles:
        ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=9)
    return fig


def remove_receiver_delay(traces, path, details=None):
    """Compensates for receiver delay in complex samples before apodization."""
    params = {}
    acqus = path.parent / "acqus"
    if acqus.exists():
        for line in acqus.read_text(encoding="latin-1").splitlines():
            if line.startswith("##$") and "=" in line:
                key, value = line[3:].split("=", 1)
                params[key] = value.strip()
    delay = float(params.get("GRPDLY", -1))
    source = "GRPDLY"
    if delay < 0 and {"DSPFVS", "DECIM"} <= params.keys():
        try:
            from nmrglue.fileio.bruker import bruker_dsp_table
            delay = bruker_dsp_table[int(params["DSPFVS"])][int(params["DECIM"])]
            source = "DSPFVS/DECIM"
        except (ImportError, KeyError):
            pass
    if delay < 0:
        envelope = np.median(np.abs(traces[:, :120]), axis=0)
        delay = float(1 + np.argmax(np.diff(envelope)))
        source = "оценка по огибающей"
    if not np.isfinite(delay) or not 0 <= delay < traces.shape[1] - 1:
        raise ValueError("Недопустимая групповая задержка")
    print(f"Задержка F2: {delay:g} комплексных отсчётов ({source}).")
    if details is not None:
        details["receiver"] = np.median(abs(traces[:, :150]), axis=0), delay
    whole = int(delay)
    if delay > whole:
        # Fractional left shift with zero padding beyond the acquired record.
        n = 2 * traces.shape[1]
        rotation = np.exp(2j * np.pi * np.fft.fftfreq(n) * (delay - whole))
        shifted = np.fft.ifft(np.fft.fft(traces, n=n, axis=1) * rotation, axis=1)
        return shifted[:, whole:traces.shape[1] - 1]
    return traces[:, whole:]


def noise_sigma(data):
    """Median of MAD-based noise estimates for the quieter half of non-overlapping regions."""
    estimates = []
    for block in np.array_split(data, 8, axis=0):
        for tile in np.array_split(block, 8, axis=1):
            estimates.append(1.4826 * np.median(np.abs(tile - np.median(tile))))
    estimates = np.sort(estimates)
    return float(np.median(estimates[:len(estimates) // 2]))


def fit_line(pair):
    """Estimates the dispersive amplitude of both quadratures in peak-height units."""
    pos = np.arange(len(pair)) - len(pair) // 2
    scale = np.max(np.hypot(pair[:, 0], pair[:, 1]))
    if scale == 0:
        return None
    pair = pair / scale

    def project(shape):
        t = (pos - shape[0]) / shape[1]
        absorption = 1 / (1 + t*t)
        design = np.column_stack((absorption, t * absorption, np.ones_like(t)))
        coeff = np.linalg.lstsq(design, pair, rcond=None)[0]
        return design @ coeff - pair, coeff

    sol = least_squares(lambda shape: project(shape)[0].ravel(), [0, 1.5],
                        bounds=([-2.5, 0.4], [2.5, 5.0]))
    residual, coeff = project(sol.x)
    if np.sqrt(np.mean(residual**2)) > 0.16 or np.linalg.norm(coeff[0]) < 0.4:
        return None
    return coeff[1] / np.linalg.norm(coeff[0])


def diagonal_peaks(real, x, y, sigma):
    # Locate the physical diagonal even for different point counts or offsets.
    rows = np.arange(len(y))
    cols = np.rint((y-x[0])/(x[1]-x[0])).astype(int)
    keep = (rows >= 8) & (rows < len(y)-8) & (cols >= 8) & (cols < len(x)-8)
    rows, cols = rows[keep], cols[keep]
    if not len(rows):
        return rows, cols
    amplitude = abs(real[rows, cols])
    peaks, _ = find_peaks(amplitude, height=max(25*sigma, .001*amplitude.max()), distance=16)
    return rows[peaks], cols[peaks]


def fit_phase(real, quadrature, axis, locations, dim):
    """Fits small PH0/PH1 corrections; every third suitable peak is reserved for validation."""
    samples = []
    for i, j in zip(*locations):
        k = j if dim == "F2" else i
        index = (i, slice(j-8,j+9)) if dim == "F2" else (slice(i-8,i+9),j)
        dispersion = fit_line(np.column_stack((real[index], quadrature[index])))
        if dispersion is not None:
            samples.append((k, *dispersion))
    if len(samples) < 5:
        print(f"{dim}: мало пригодных пиков, сохранена исходная фаза.")
        return np.zeros(len(axis))
    indices, d0, d90 = np.array(samples).T
    train = np.arange(len(indices)) % 3 != 1
    position = (indices - indices[train].mean()) / len(axis)

    def residual(offsets):
        angle = np.deg2rad(offsets[0] + offsets[1]*position)
        return d0*np.cos(angle) + d90*np.sin(angle)

    sol = least_squares(lambda par: residual(par)[train], [0, 0],
                        bounds=([-20, -60], [20, 60]), loss="soft_l1", f_scale=0.08)
    before = np.mean(np.abs(d0[~train]))
    after = np.mean(np.abs(residual(sol.x)[~train]))
    print(f"{dim}: пики для подбора/проверки {train.sum()}/{(~train).sum()}, "
          f"дисперсионная доля на проверке {before:.3f} → {after:.3f}.")
    if after >= before or np.mean(abs(residual(sol.x)[train])) >= np.mean(abs(d0[train])):
        print(f"{dim}: сохранена исходная фаза.")
        return np.zeros(len(axis))
    p0, p1 = sol.x
    pivot = np.interp(indices[train].mean(), np.arange(len(axis)), axis)
    print(f"{dim}: поправка PH0={p0:+.2f}° при {pivot:.3f} ppm, PH1={p1:+.2f}° на полосу.")
    return p0 + p1*(np.arange(len(axis)) - indices[train].mean()) / len(axis)


def refine_phase(basis, x, y, diagonal_weight=1.):
    """Validate a joint linear phase correction on both peak classes."""
    base = basis[0]
    diagonal, cross = automatic_regions(correct_baseline(base), x, y)
    if len(diagonal) < 2 or len(cross) < 4:
        print("Мало пиков для независимой проверки обеих групп: сохранена фаза по линиям.")
        return np.zeros(4), (len(x)//2, len(y)//2)
    iy, ix = np.array(diagonal + cross).T
    groups = np.arange(len(ix)) >= len(diagonal)
    train = np.r_[np.arange(len(diagonal)) % 3 != 1, (np.arange(len(cross)) // 2) % 3 != 1]
    pivot = (ix[train].mean(), iy[train].mean())
    offset = np.arange(-8, 9)
    rows = np.stack(np.broadcast_arrays(iy[:, None], iy[:, None]+offset), axis=1)
    cols = np.stack(np.broadcast_arrays(ix[:, None]+offset, ix[:, None]), axis=1)
    samples = np.stack([s[rows, cols] for s in basis])
    samples /= base[iy, ix][None, :, None, None]
    def residual(params):
        p2, slope2, p1, slope1 = params
        t = np.deg2rad(p2 + slope2*(cols-pivot[0])/len(x))
        u = np.deg2rad(p1 + slope1*(rows-pivot[1])/len(y))
        a, b, c, d = samples
        real = (a*np.cos(t)+b*np.sin(t))*np.cos(u) + (c*np.cos(t)+d*np.sin(t))*np.sin(u)
        return np.minimum(real, 0)

    zero = np.zeros(4)
    def objective(params):
        r = residual(params)
        return np.concatenate([(1. if g else np.sqrt(diagonal_weight))*r[train & (groups == g)].ravel() /
                               np.sqrt(np.sum(train & (groups == g))) for g in (False, True)])
    sol = least_squares(objective, zero, bounds=([-12,-35,-12,-35],[12,35,12,35]),
                        loss="soft_l1", f_scale=.02)
    old, new = residual(zero), residual(sol.x)
    for subset in (train, ~train):
        improvements = []
        for g in (False, True):
            mask = subset & (groups == g)
            before, after = [float(np.sqrt(np.mean(r[mask]**2))) for r in (old,new)]
            improvements.append(before-after)
        if (min(improvements) < -1e-10 or sum(improvements) <= 1e-10
                or (diagonal_weight > 1 and improvements[0] <= 1e-10)):
            print("Совместная поправка отклонена по проверке двух групп.")
            return zero,pivot
    print("Дополнительные PH0/PH1 по F2 и F1 (градусы):", np.round(sol.x, 2),
          f"при опорной точке {np.interp(pivot[0], np.arange(len(x)), x):.3f} ppm.")
    return sol.x, pivot


def process_raw_ser(path, diagnostics=False, compare_lb=False, auto_select=False, details=None):
    """Phase-sensitive reconstruction of two-dimensional NOESY (States-TPPI)."""
    directory = Path(sys.argv[2])
    if not directory.is_dir():
        directory = path.parent  # Also supports files collected in a single directory.
    params = []
    for name in ("procs", "proc2s"):
        lines = (directory / name).read_text(encoding="latin-1").splitlines()
        params.append(dict(line[3:].split("=", 1) for line in lines
                           if line.startswith("##$") and "=" in line))
    direct, indirect = params
    def acquisition(name):
        text = (path.parent / name).read_text(encoding="latin-1")
        return dict(line[3:].split("=", 1) for line in text.splitlines()
                    if line.startswith("##$") and "=" in line)

    acq, acq1 = acquisition("acqus"), acquisition("acqu2s")
    rows, words = int(acq1["TD"]), int(acq["TD"])
    if int(acq1["FnMODE"]) != 5 or int(acq["DTYPA"]) != 0:
        raise ValueError("Этот расчёт поддерживает States-TPPI (FnMODE=5), int32 (DTYPA=0)")
    if rows < 2 or rows % 2 or words < 2 or words % 2:
        raise ValueError("Для парных квадратур нужны чётные TD в обоих измерениях")
    size = path.stat().st_size
    stride = size // (4*rows)
    if size != rows*stride*4 or stride not in (words, ((words+255)//256)*256):
        raise ValueError(f"Размер ser {size} не согласуется с TD {rows} × {words}")
    dtype = {0: "<i4", 1: ">i4"}[int(acq["BYTORDA"])]
    raw = np.fromfile(path, dtype=dtype).reshape(rows, stride)[:, :words]
    print(f"ser: {rows} × {words}, {size} байт, FnMODE=5, {dtype}", flush=True)
    traces = raw[:, ::2] + 1j * raw[:, 1::2]
    traces = remove_receiver_delay(traces, path, details)
    n2, n1 = int(direct["SI"]), int(indirect["SI"])
    def phase(par, n, sign):
        degrees = float(par["PHC0"]) + float(par["PHC1"]) * np.arange(n) / n
        return np.exp(sign * 1j * np.deg2rad(degrees))

    def window(size, sine, shift, first):
        if sine:
            values = np.sin(np.linspace(np.pi/shift, np.pi, size))**2
        else:
            values = np.ones(size)
        values[0] *= first
        return values

    def transform(processed, adjust2=0, adjust1=0, lb_f1=0, cosine=True, phased=True,
                  weights=(2, 2, 1., 1.)):
        ssb2, ssb1, fcor2, fcor1 = weights
        signal = traces
        if processed:
            signal = traces * window(traces.shape[1], cosine, ssb2, fcor2)
        # The F2 transform sign corresponds to a descending ppm axis.
        f2 = np.fft.fftshift(np.fft.ifft(signal, n=n2, axis=1), axes=1) * n2
        if processed and phased:
            f2 *= phase(direct, n2, -1) * np.exp(-1j * np.deg2rad(adjust2))
        pairs = f2.real[::2] - 1j * f2.real[1::2]
        if processed:
            window1 = window(rows // 2, cosine, ssb1, fcor1)
            if lb_f1:
                t1 = np.arange(rows // 2) / float(indirect["SW_p"])
                window1 *= np.exp(-np.pi * lb_f1 * t1)
            pairs *= window1[:, None]
        f1 = np.fft.fft(pairs, n=n1, axis=0)
        if processed and phased:
            f1 *= (phase(indirect, n1, 1) * np.exp(1j * np.deg2rad(adjust1)))[:, None]
        return f1.real

    axes = []
    for par in params:
        n = int(par["SI"])
        step = float(par["SW_p"]) / (float(par["SF"]) * n)
        axes.append(float(par["OFFSET"]) - step * np.arange(n))

    initial = transform(True)
    sigma = noise_sigma(initial)
    delta2 = fit_phase(initial, transform(True, 90), axes[0], diagonal_peaks(initial, *axes, sigma), "F2")
    updated = transform(True, delta2)
    delta1 = fit_phase(updated, transform(True, delta2, 90), axes[1], diagonal_peaks(updated, *axes, sigma), "F1")
    previous = transform(True, delta2, delta1)
    basis = (previous, transform(True, delta2+90, delta1),
             transform(True, delta2, delta1+90), transform(True, delta2+90, delta1+90))
    (p2, slope2, p1, slope1), pivot = refine_phase(basis, axes[0], axes[1])
    final2 = delta2 + p2 + slope2*(np.arange(n2)-pivot[0])/n2
    final1 = delta1 + p1 + slope1*(np.arange(n1)-pivot[1])/n1
    final = transform(True, final2, final1)
    if auto_select:
        phases = [("TopSpin", 0, 0), ("подбор по линиям", delta2, delta1),
                  ("уточнённая фаза", final2, final1)]
        extra, origin = refine_phase(basis, axes[0], axes[1], diagonal_weight=4.)
        if np.any(extra):
            d2 = delta2 + extra[0] + extra[1]*(np.arange(n2)-origin[0])/n2
            d1 = delta1 + extra[2] + extra[3]*(np.arange(n1)-origin[1])/n1
            phases.insert(-1, ("приоритет диагонали", d2, d1))
        if details is not None:
            details["stages"] = [("Аподизация cos²", transform(True, phased=False)),
                                 ("Фаза TopSpin", initial), ("Фаза по сечениям", previous),
                                 ("Совместная фаза F2/F1", final)]
            details["2Hz"] = correct_baseline(transform(True, final2, final1, lb_f1=2))
        best, name, recipe = select_processing(transform, phases, *axes, final, details=details)
        if details is not None:
            phase_choice, cosine, lb, bg, weights = recipe
            settings = {}
            for dim, par, correction in zip(("F2", "F1"), params, phase_choice[1:]):
                ramp = np.broadcast_to(correction, (int(par["SI"]),))
                slope = (ramp[-1]-ramp[0])*len(ramp)/(len(ramp)-1)
                settings[dim] = {"PHC0": float(par["PHC0"])+float(ramp[0]),
                                 "PHC1": float(par["PHC1"])+float(slope),
                                 "WDW": 4 if cosine else (1 if dim == "F1" and lb else 0),
                                 "SSB": weights[0 if dim == "F2" else 1],
                                 "FCOR": weights[2 if dim == "F2" else 3], "LB": lb if dim == "F1" else 0,
                                 "PH_mod": 1}
            details["recipe"] = dict(mirror_tolerance_ppm=1.5*max(abs(xaxis[1]-xaxis[0]) for xaxis in axes),
                                     mirror_pairs_ppm=[[[float(axes[0][j]),float(axes[1][i])]
                                                        for i,j in details["regions"][1][k:k+2]]
                                                       for k in range(0,len(details["regions"][1]),2)],
                                     volume_tolerance=VOLUME_TOLERANCE, control_ppm={key:[[float(axes[0][j]),float(axes[1][i])] for i,j in pts] for key,pts in zip(("diagonal","cross"),details["regions"])}, parameters=settings, window_function="QSINE" if cosine else "rectangular",
                                     exponential_F1_Hz=lb, baseline=bg, choice=name,
                                     ani_rt1=details.get("ani_rt1", {"threshold":None}),
                                     regularization_F2=details.get("regularization_F2", {"lambda": 0.0}))
        return axes[0], axes[1], transform(False), best, name
    if compare_lb:
        return axes[0], axes[1], transform(False), final, transform(True, final2, final1, lb_f1=2)
    if diagnostics:
        return axes[0], axes[1], previous, final
    return axes[0], axes[1], transform(False), final


def correct_baseline(spectrum):
    """Three passes of median subtraction, preserving the original matrix."""
    corrected = spectrum.copy()
    for _ in range(3):
        corrected -= np.median(corrected, axis=1, keepdims=True)
        corrected -= np.median(corrected, axis=0, keepdims=True)
    return corrected


def local_contour_floor(corrected, sigma):
    # After correction, the baseline is close to zero.
    absolute = np.abs(corrected)
    rows = 1.4826 * np.median(absolute, axis=1, keepdims=True)
    columns = 1.4826 * np.median(absolute, axis=0, keepdims=True)
    return 6 * np.maximum(sigma, np.maximum(rows, columns))


def contour_levels(before, after):
    """Common scale for ser data using the formula in processing_2d_noesy_old2.py."""
    peak = max(np.max(np.abs(before)), np.max(np.abs(after)))
    return peak * np.geomspace(0.0005, 0.95, 17)


def profile_baseline(data, y):
    rows = data - np.median(data, axis=1, keepdims=True)
    activity = np.median(abs(rows), axis=1)
    background = activity <= np.percentile(activity,20)
    return rows - np.median(rows[background], axis=0)


VOLUME_TOLERANCE = 0.50


def measure_candidate(data, diagonal, sites):
    """Metrics are calculated before applying visibility thresholds."""
    lobes, widths, centers = [], [], []
    for i, j in diagonal:
        centers.append(data[i, j])
        for line in (data[i, j-8:j+9], data[i-8:i+9, j]):
            if line[8] == 0:
                widths.append(np.inf)
                lobes.append(np.inf)
                continue
            line = line / line[8]
            lobes.append(max(0., -line.min()))
            # Full width at half maximum, interpolated between samples.
            crossings = []
            for wing in (line[8::-1], line[8:]):
                below = np.flatnonzero(wing <= 0.5)
                if not len(below):
                    crossings.append(np.inf)
                else:
                    k = below[0]
                    crossings.append(k-1 + (wing[k-1]-.5)/(wing[k-1]-wing[k]))
            widths.append(sum(crossings))
    volumes, noise = [], []
    ring = np.ones((19, 19), dtype=bool)
    ring[5:14, 5:14] = False
    for i, j in sites:
        volumes.append(data[i-3:i+4, j-2:j+3].sum())
        border = data[i-9:i+10, j-9:j+10][ring]
        noise.append(1.4826*np.median(abs(border-np.median(border))))
    return tuple(np.asarray(v) for v in (lobes, widths, centers, volumes, noise))


def automatic_regions(data, x, y):
    """Fixed reference regions. Require isolated, locally significant peaks of either sign."""
    ny, nx = data.shape
    diagonal, cross = [], []
    if min(ny,nx) < 21:
        return diagonal, cross
    amplitude = np.abs(data - np.median(data))
    dx, dy = abs(x[1]-x[0]), abs(y[1]-y[0])
    noise = 1.4826*np.median(abs(data-np.median(data)))
    threshold = max(7*noise, np.finfo(float).eps*amplitude.max())
    # Both members must pass the same tests on the measured spectrum.
    def significant(i,j,cross_peak):
        if not (9<=i<ny-9 and 9<=j<nx-9) or amplitude[i,j]<=threshold:
            return False
        if amplitude[i-2:i+3,j-2:j+3].max()>amplitude[i,j]:
            return False
        patch = data[i-9:i+10,j-9:j+10]
        rim = np.r_[patch[:4].ravel(),patch[-4:].ravel(),patch[4:-4,:4].ravel(),patch[4:-4,-4:].ravel()]
        center = np.median(rim)
        if abs(data[i,j]-center)<=7*max(noise,1.4826*np.median(abs(rim-center))):
            return False
        if cross_peak:
            _,_,_,volume,local_noise = measure_candidate(data,[],[(i,j)])
            return local_noise[0]>0 and abs(volume[0])>7*local_noise[0]*np.sqrt(35)
        return True

    area = amplitude[9:ny-9,9:nx-9]
    padded = np.pad(area,((0,-area.shape[0]%9),(0,-area.shape[1]%9)),constant_values=-np.inf)
    h,w = padded.shape[0]//9,padded.shape[1]//9
    blocks = padded.reshape(h,9,w,9).transpose(0,2,1,3).reshape(h,w,81)
    offsets = blocks.argmax(axis=2)
    tolerance = 1.5*max(dx,dy)
    for tile in np.argsort(blocks.max(axis=2),axis=None)[::-1]:
        r,c = divmod(int(tile),w)
        di,dj = divmod(int(offsets[r,c]),9)
        i,j = 9+9*r+di, 9+9*c+dj
        if amplitude[i,j]<=threshold:
            break
        delta = abs(x[j]-y[i])
        is_diag = delta<=tolerance
        if not is_diag and delta<=8*(dx+dy):
            continue
        group = diagonal if is_diag else cross
        if len(group)>=6 or any(abs(i-u)<10 and abs(j-v)<10 for u,v in group):
            continue
        if not significant(i,j,not is_diag):
            continue
        if is_diag:
            _, widths, _, _, _ = measure_candidate(data,[(i,j)],[])
            if not np.all(np.isfinite(widths)):
                continue
            diagonal.append((i,j))
        else:
            rows = np.flatnonzero(abs(y-x[j])<=tolerance)
            cols = np.flatnonzero(abs(x-y[i])<=tolerance)
            matches = []
            for u in rows:
                for v in cols:
                    if data[u,v]*data[i,j]<=0 or not significant(u,v,True):
                        continue
                    if any(abs(u-a)<10 and abs(v-b)<10 for a,b in cross):
                        continue
                    distance = (y[u]-x[j])**2 + (x[v]-y[i])**2
                    matches.append((distance,-amplitude[u,v],int(u),int(v)))
            if not matches:
                continue
            _,_,u,v = min(matches)
            cross.extend([(i,j),(u,v)])
        if len(diagonal)==6 and len(cross)==6:
            break
    return diagonal,cross


def ani_profile(data):
    """Manoleras & Norton (1992), eqs. 1 and 2; eta=3."""
    profile = np.zeros(data.shape[1])
    for j,column in enumerate(data.T):
        signs = np.sign(column)
        starts = np.r_[0, np.flatnonzero(signs[1:] != signs[:-1])+1]
        peaks = np.maximum.reduceat(abs(column), starts)
        peaks = peaks[peaks > 0]
        if len(peaks) < 4:
            continue
        mean = peaks.mean()
        while True:
            peaks = peaks[peaks <= 3*mean]
            updated = peaks.mean()
            if mean-updated <= .01*mean:
                break
            mean = updated
        profile[j] = 3*updated
    return profile


def rt1_filter(data, error, threshold):
    """Eqs. 3–5; simultaneous updates, preserve endpoints and unmeasured columns."""
    level = threshold*error[error>0].min()
    coeff = np.minimum(1.,level/np.where(error>0,error,level))
    active = (error>level)
    active[[0,-1]] = False
    j = np.flatnonzero(active & (np.roll(error,1)>0) & (np.roll(error,-1)>0))
    result = data.copy()
    if not j.size:
        return result, j
    original = data[:,j]
    result[:,j] = np.sign(original)*np.maximum(0,abs(original)-error[j])
    left,right = (1-coeff[j])*coeff[j-1], (1-coeff[j])*coeff[j+1]
    center = 2*coeff[j]
    for _ in range(10):
        smooth = (left*result[:,j-1]+center*result[:,j]+right*result[:,j+1])/(left+center+right)
        result[:,j] = np.clip(smooth,original-error[j],original+error[j])
    return result,j


def select_processing(transform, phase_options, x, y, reference, details=None):
    control = correct_baseline(reference)
    diagonal, sites = automatic_regions(control,x,y)
    if details is not None:
        details["regions"] = diagonal,sites
    print(f"Диапазоны F2 {x.min():.3f}…{x.max():.3f}, F1 {y.min():.3f}…{y.max():.3f} ppm.")
    print("Доступные области (F2, F1), ppm:", {
        key: [(round(float(x[j]),3), round(float(y[i]),3)) for i,j in points]
        for key, points in (("диагональ", diagonal), ("кросс-пики", sites))})
    if not diagonal or not sites:
        print("Сравнение пропущено: нужны области обоих типов.")
        return control, "Контроль 0 Гц (недостаточно областей)", (phase_options[-1], True, 0, "медиана", (2, 2, 1., 1.))
    ref_lobes, ref_widths, ref_centers, ref_volumes, ref_noise = measure_candidate(control, diagonal, sites)
    if any(not np.all(np.isfinite(v)) or np.any(v == 0)
           for v in (ref_widths, ref_centers, ref_volumes, ref_noise)):
        print("Ненадёжные контрольные метрики: сохранён контроль 0 Гц.")
        return control, "Контроль 0 Гц", (phase_options[-1], True, 0, "медиана", (2, 2, 1., 1.))
    recipe = (phase_options[-1], True, 0, "медиана", (2, 2, 1., 1.))
    best = control
    best_name = "уточнённая фаза, cos², 0 Гц, медиана"
    def cross_lobes(data):
        penalties = []
        for i,j in sites:
            center = data[i,j]
            if center == 0:
                return np.inf
            for line in (data[i,j-8:j+9], data[i-8:i+9,j]):
                penalties.append(max(0., -np.min(line/center)))
        return np.mean(np.square(penalties))

    def joint_score(data, diag_lobes):
        return float(np.sqrt((2*np.mean(diag_lobes**2) + cross_lobes(data))/3))

    reference_score = best_score = joint_score(control,ref_lobes)
    best_stats = (0., 0., 1.)
    tried = passed = 0
    def evaluate(candidate):
        lobes, widths, centers, volumes, noise = measure_candidate(candidate, diagonal, sites)
        integral_change = np.max(abs(volumes/ref_volumes - 1))
        widening = np.max(widths/ref_widths - 1)
        noise_ratio = np.max(noise/ref_noise)
        checks = dict(интеграл=integral_change <= VOLUME_TOLERANCE, ширина=widening <= .05,
                      шум=noise_ratio <= 1.10,
                      знак=np.all(centers*ref_centers > 0) and np.all(volumes*ref_volumes > 0))
        return joint_score(candidate,lobes), integral_change, widening, noise_ratio, checks

    from itertools import product
    for phase_choice in phase_options:
        phase_name, f2, f1 = phase_choice
        for cosine in (True,False):
            shifts = (2,3,4) if cosine else (2,)
            for weights in product(shifts, shifts, (1.,.5), (1.,.5)):
                for lb in (0,1,2,3,4,8,12):
                    data = transform(True,f2,f1,lb_f1=lb,cosine=cosine,weights=weights)
                    for bg,candidate in (("без коррекции фона",data),("медиана",correct_baseline(data)),
                                         ("профиль F1",profile_baseline(data,y))):
                        tried += 1
                        score,change,width,noise,checks = evaluate(candidate)
                        ok = all(checks.values()) and np.isfinite(score)
                        if not ok:
                            continue
                        passed += 1
                        if score < best_score - 1e-12:
                            best_score,best = score,candidate
                            recipe = phase_choice,cosine,lb,bg,weights
                            best_stats = change,width,noise
                            window = "QSINE" if cosine else "прямоугольное"
                            best_name = (f"{phase_name}, {window}, LB F1={lb} Гц, {bg}, "
                                         f"SSB F2/F1={weights[:2]}, FCOR F2/F1={weights[2:]}")
        print(f"Перебрано {tried} вариантов.", flush=True)
    print(f"Допуски прошли {passed} из {tried}. Выбор: {best_name}.")
    print(f"Совместный RMS лепестков диагональных и кросс-пиков: {100*reference_score:.2f}% → "
          f"{100*best_score:.2f}%. Макс. изменение интеграла {100*best_stats[0]:.2f}%, "
          f"макс. уширение {100*best_stats[1]:.2f}%, наибольшее отношение шума {best_stats[2]:.3f}.")
    # First-difference Tikhonov penalty along F2 with reflecting boundaries.
    # Reflection diagonalizes the discrete Neumann Laplacian via an even FFT.
    original = best
    size = original.shape[1]
    coeff = np.fft.rfft(np.concatenate((original, original[:, ::-1]), axis=1), axis=1)
    penalty = 4*np.sin(np.pi*np.arange(size+1)/(2*size))**2
    indices = tuple(np.array(sites).T)
    old_lobes, old_width, _, old_volume, old_noise = measure_candidate(original, diagonal, sites)
    old_snr = abs(original[indices])/old_noise
    old_diag = np.sqrt(np.mean(old_lobes**2))
    best_gain, strength, noise_change = 1., 0., 1.
    for lam in (.01,.025,.05,.1,.2,.4):
        candidate = np.fft.irfft(coeff/(1+lam*penalty), n=2*size, axis=1)[:,:size]
        lobes,width,_,volume,noise = measure_candidate(candidate,diagonal,sites)
        if not (np.all(noise>0) and np.all(old_snr>0)):
            continue
        gains = (abs(candidate[indices])/noise)/old_snr
        gain = float(np.median(gains))
        ratio = float(np.median(noise/old_noise))
        score,_,_,_,checks = evaluate(candidate)
        if (all(checks.values()) and gain > best_gain and ratio < 1
                and np.all(gains>=.98) and np.all(candidate[indices]*original[indices]>0)
                and np.all(abs(volume/old_volume-1)<=VOLUME_TOLERANCE) and np.all(width<=1.05*old_width)
                and np.sqrt(np.mean(lobes**2)) <= old_diag + 1e-10
                and score <= best_score + 1e-10):
            best,best_gain,strength,noise_change = candidate,gain,lam,ratio
    final_diag = float(np.sqrt(np.mean(measure_candidate(best,diagonal,sites)[0]**2)))
    reference_diag = float(np.sqrt(np.mean(ref_lobes**2)))
    print(f"Диагональные лепестки RMS: {100*reference_diag:.2f}% → {100*final_diag:.2f}%.")
    if details is not None:
        details["regularization_F2"] = {"method":"Tikhonov first difference, reflecting boundaries",
                                        "lambda":strength,"median_SNR_ratio":best_gain,
                                        "median_noise_ratio":noise_change,
                                        "diagonal_RMS_reference":reference_diag,"diagonal_RMS_final":final_diag}
    print(f"F2: lambda={strength:g}, медианное S/N ×{best_gain:.4f}, шум ×{noise_change:.4f}.")
    best_name += f", регуляризация F2 λ={strength:g}"
    # Compare all thresholds on identical high-noise columns and fixed background pixels.
    unfiltered = best
    error = ani_profile(unfiltered)
    report = {"method":"ANI/RT1, Manoleras & Norton 1992", "eta":3, "iterations":10,
              "threshold":None, "trials":[]}
    if details is not None:
        details["ani_rt1"] = report
    positive = error[error>0]
    if not positive.size:
        return best,best_name,recipe
    band = (error >= np.percentile(positive,90)) & (error > positive.min())
    if not band.any():
        return best,best_name,recipe
    sample = unfiltered[:,band]
    mask = abs(sample) <= error[band]
    for i,j in diagonal+sites:
        mask[max(0,i-9):i+10,abs(np.flatnonzero(band)-j)<=9] = False
    if mask.sum()<32:
        return best,best_name,recipe
    before = np.sqrt(np.mean(sample[mask]**2))
    if not before:
        return best,best_name,recipe
    # A common offset comparable to noise invalidates the zero-crossing estimate.
    if np.median(abs(np.median(sample,axis=0))/error[band]) > 1./3:
        print("ANI/RT1: фон смещён относительно нуля; фильтр пропущен.")
        return best,best_name,recipe
    lobes0,width0,centers0,vol0,_ = measure_candidate(unfiltered,diagonal,sites)
    score0 = joint_score(unfiltered,lobes0)
    best_ratio = 1.
    # Additional conservative T values restrict treatment to the noisiest 1–10% of columns.
    thresholds = {1.,10.,30.,50.}
    thresholds.update(float(np.percentile(positive,q)/positive.min()) for q in (90,95,98,99))
    for threshold in sorted(thresholds,reverse=True):
        filtered,cols = rt1_filter(unfiltered,error,threshold)
        for fraction in (1.,.5,.25,.125):
            candidate = filtered if fraction == 1. else unfiltered + fraction*(filtered-unfiltered)
            ratio = float(np.sqrt(np.mean(candidate[:,band][mask]**2))/before)
            lobes,width,centers,vol,_ = measure_candidate(candidate,diagonal,sites)
            volume_change = float(np.max(abs(vol/vol0-1)))
            _,_,_,_,checks = evaluate(candidate)
            valid = (all(checks.values()) and volume_change<=VOLUME_TOLERANCE and np.all(width<=1.05*width0)
                     and np.all(abs(candidate[indices]/unfiltered[indices]-1)<=.07)
                     and np.all(abs(centers/centers0-1)<=.07) and joint_score(candidate,lobes)<=score0+1e-10)
            report["trials"].append(dict(T=threshold,fraction=fraction,columns=len(cols),noise_ratio=ratio,
                                         max_volume_change=volume_change,passed=bool(valid)))
            if valid and ratio < best_ratio-1.e-8:
                best,best_ratio = candidate,ratio
                report["threshold"] = threshold
                report["fraction"] = fraction
    print("ANI/RT1:",json.dumps(report,ensure_ascii=False),flush=True)
    if report["threshold"] is not None:
        best_name += f", ANI/RT1 T={report['threshold']:.4g}, доля={report['fraction']:g}"
    return best, best_name, recipe


def plot_processing_details(x, y, before, chosen, name, levels, details):
    envelope, delay = details["receiver"]
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    ax.plot(envelope, color="#165993")
    ax.axvspan(0, delay, color="#cbd6dd", alpha=.55)
    ax.axvline(delay, color="#ac402b", label=f"Начало сигнала: {delay:g}")
    ax.set(title="Исходный ser · переходный участок F2", xlabel="Комплексный отсчёт",
           ylabel="Медиана |сигнала| по записям")
    ax.legend()
    stages = details["stages"]
    fig, panels = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True, layout="constrained")
    region_x, region_y = np.ones(len(x), bool), np.ones(len(y), bool)
    for ax, (title, data) in zip(panels.flat, [("Только Фурье", before), *stages, ("После выбора", chosen)]):
        z = data[np.ix_(region_y, region_x)]
        for signed, color in ((levels, "#165993"), (-levels[::-1], "#b33930")):
            valid = signed[(signed > z.min()) & (signed < z.max())]
            if valid.size:
                ax.contour(x[region_x], y[region_y], z, levels=valid, colors=color, linewidths=.6,
                           linestyles="solid")
        ax.set(xlim=(x[region_x][0],x[region_x][-1]), ylim=(y[region_y][0],y[region_y][-1]), aspect="equal", title=title)
    fig.supxlabel("F2, ppm")
    fig.supylabel("F1, ppm")
    fig.suptitle("Этапы контрольной обработки · общие уровни old2, без маски")
    fig, panels = plt.subplots(2, 3, figsize=(13, 6.8), layout="constrained")
    broad = details["2Hz"]
    reference = correct_baseline(stages[-1][1])
    for col,(i,j) in enumerate(details["regions"][0][:3]):
        ppm = x[j]
        for ax, axis, index, dim in ((panels[0,col], x, (i, slice(None)), "F2"),
                                     (panels[1,col], y, (slice(None), j), "F1")):
            mask = abs(axis-ppm) < .12
            if not mask.any():
                continue
            for data, label, style in ((stages[1][1], "TopSpin", ":"),
                                       (broad, "Проверка 2 Гц", "--"),
                                       (chosen, "Выбранный", "-")):
                ax.plot(axis[mask], 100*data[index][mask]/abs(reference[i,j]), style, label=label)
            ax.axhline(0, color="0.55", lw=.65)
            ax.set(xlim=(axis[mask][0],axis[mask][-1]), ylim=(-5,4), xlabel=f"{dim}, ppm",
                   title=f"{ppm:.3f} ppm")
    panels[0,0].legend(fontsize=8)
    fig.supylabel("% от |вершины контроля|")
    fig.suptitle("Диагональ · боковые лепестки в увеличенном масштабе")

    fig, panels = plt.subplots(2, 3, figsize=(13, 6.3), layout="constrained")
    baseline_input = stages[-1][1]
    profile = profile_baseline(baseline_input, y)
    for col,(i,j) in enumerate(details["regions"][1][:3]):
        px,py = x[j],y[i]
        for ax, axis, index, center, dim in ((panels[0,col], x, (i,slice(None)), px, "F2"),
                                              (panels[1,col], y, (slice(None),j), py, "F1")):
            mask = abs(axis-center) < .12
            if not mask.any():
                continue
            for data, label, style in ((baseline_input, "Без коррекции", ":"),
                                       (profile, "Профиль F1", "--"), (reference, "Медиана", "-")):
                if data is None:
                    continue
                ax.plot(axis[mask], data[index][mask]/1e6, style, label=label)
            ax.set(xlim=(axis[mask][0],axis[mask][-1]), xlabel=f"{dim}, ppm",
                   title=f"F2 {px:.3f} / F1 {py:.3f}")
            ax.axhline(0, color="0.55", lw=.65)
    panels[0,0].legend(fontsize=8)
    fig.supylabel("Интенсивность, млн усл. ед.")
    fig.suptitle("Слабые сигналы · влияние коррекции фона при одинаковой фазе и 0 Гц")

    sites = details["regions"][1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
    fig.suptitle("Контрольные кросс-пики после полной обработки")
    if not sites:
        for ax in axes:
            ax.set_axis_off()
        fig.text(.5,.5,"Нет надёжных контрольных кросс-пиков для сравнения.",ha="center")
        return
    _,_,_,reference_volume,reference_noise = measure_candidate(reference, [], sites)
    _,_,_,final_volume,final_noise = measure_candidate(chosen, [], sites)
    labels = [f"Пара {k//2+1}   {x[j]:.3f} / {y[i]:.3f}" for k,(i,j) in enumerate(sites)]
    axes[0].set_yticks(np.arange(len(labels)),labels=labels)
    axes[0].set_ylabel("Положение пика F2 / F1, ppm")
    for ax,initial,final,title in zip(axes,(reference_volume,reference_noise),
                                     (final_volume,final_noise),("Объём пика","Локальный шум")):
        values = np.full(len(sites),np.nan)
        valid = np.isfinite(initial) & (initial != 0) & np.isfinite(final)
        values[valid] = 100*(final[valid]/initial[valid]-1)
        finite = values[np.isfinite(values)]
        limit = 1.4*max(5.,max(abs(finite),default=0.),100*VOLUME_TOLERANCE if ax is axes[0] else 0.)
        ax.set(xlim=(-limit,limit),xlabel="Изменение относительно контроля, %",title=title)
        ax.axvline(0,color="0.4",lw=.8)
        ax.grid(axis="y",alpha=.15)
        if ax is axes[0]:
            for edge in (-100*VOLUME_TOLERANCE,100*VOLUME_TOLERANCE):
                ax.axvline(edge,ls="--",color="0.5",lw=1)
        for k,value in enumerate(values):
            if not np.isfinite(value):
                ax.text(0,k,"нет оценки",va="center")
                continue
            ax.barh(k,value,height=.45,color="#28678a" if ax is axes[0] else "#39795e")
            ax.annotate(f"{value:+.1f}%",(value,k),xytext=(4 if value>=0 else -4,0),
                        textcoords="offset points",ha="left" if value>=0 else "right",va="center")
    axes[0].invert_yaxis()
    fig.supxlabel("Контроль: уточнённая фаза, cos², LB F1 = 0 Гц, медианный фон. Пунктир: допуск объёма ±50%.",fontsize=10)


def export_winner(source, data, recipe, destination):
    # Construct all files before making a numeric PROCNO visible to TopSpin.
    import shutil
    import errno
    candidate = int(source.name) + 1
    stage = Path(tempfile.mkdtemp(prefix=".noesy-", dir=str(source.parent)))
    try:
        if not np.all(np.isfinite(data)) or not np.any(data):
            raise ValueError("Пустой спектр или нечисловые интенсивности")
        scale = int(np.ceil(np.log2(np.max(abs(data)) / (2**30))))
        quantized = np.rint(np.ldexp(data, -scale)).astype(np.int32)
        tiles = []
        for dim, stem, size in (("F1", "proc2", data.shape[0]), ("F2", "proc", data.shape[1])):
            template = (source / (stem+"s")).read_bytes().decode("latin-1")
            def field(key):
                return int(re.search(r"(?m)^##\$"+key+r"= *([+-]?\d+)", template).group(1))
            if field("SI") != size or field("STSR") or field("STSI") not in (0, size):
                raise ValueError("Требуется полный спектр SI без STSR/STSI")
            tile = min(field("XDIM") or size, size)
            if tile < 1:
                raise ValueError("Некорректный XDIM")
            tiles.append(tile)
            updates = dict(recipe["parameters"][dim], NC_proc=scale, DTYPP=0,
                           BYTORDP=0, YMAX_p=int(quantized.max()), YMIN_p=int(quantized.min()))
            for key, value in updates.items():
                template, count = re.subn(r"(?m)^(##\$"+key+r"=)[^\r\n]*",
                                           lambda m: m[1]+" "+str(value), template)
                if count != 1:
                    raise ValueError("Некорректный параметр "+key+" в "+stem+"s")
            for suffix in ("", "s"):
                (stage / (stem+suffix)).write_bytes(template.encode("latin-1"))
        h, w = tiles
        rows, cols = data.shape
        padded = np.pad(quantized, ((0, -rows % h), (0, -cols % w)))
        binary = padded.reshape(padded.shape[0]//h,h,padded.shape[1]//w,w).transpose(0,2,1,3)
        binary.astype("<i4").tofile(stage / "2rr")
        _, _, decoded = read_processed_bruker(stage)
        if not np.array_equal(decoded, np.ldexp(quantized.astype(float), scale)):
            raise IOError("Ошибка обратного чтения 2rr")
        recipe["source_procno"] = source.name
        recipe["note"] = ("Матрица 2rr включает все операции Python. Команда xfb использует "
                          "штатное окно WDW; сочетание cos² с экспонентой и коррекция "
                          "фона Python описаны в рецепте. Регуляризация F2 и выбранный ANI/RT1 включены в 2rr; для повторения нужен скрипт.")
        (stage / "noesy_parameters.json").write_text(json.dumps(recipe, ensure_ascii=False,
                                                     indent=2), encoding="utf-8")
        while True:
            target = source.parent / str(candidate)
            if not os.path.lexists(str(target)):
                try:
                    os.rename(str(stage), str(target))
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) and not target.exists():
                        raise
            candidate += 1
        destination.write_text(json.dumps({"procno": candidate, "choice": recipe.get("choice", "")}), encoding="utf-8")
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def plot_raw_ser(x, y, before, corrected, name, details):
    sigma = noise_sigma(corrected)
    floor = local_contour_floor(corrected, sigma)
    levels = contour_levels(before, corrected)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True,
                             layout="constrained")
    titles = ("До · Фурье-преобразование", f"После · автоматический выбор\n{name}")
    for ax, data, title, local in zip(axes, (before, corrected), titles, (None, floor)):
        low, high = data.min(), data.max()
        for level in levels:
            # The mask depends on the contour level; peak intensities are preserved.
            visible = data if local is None else np.ma.masked_where(local > level, data)
            if np.ma.isMaskedArray(visible) and visible.count() == 0:
                continue
            for signed, color in ((level, "#165993"), (-level, "#b33930")):
                if low < signed < high:
                    ax.contour(x, y, visible, levels=[signed], colors=color,
                               linewidths=0.65, linestyles="solid", corner_mask=False)
        ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), aspect="equal",
               xlabel="F2 · ¹H (ppm)", title=title)
    axes[0].set_ylabel("F1 · ¹H (ppm)")
    fig.suptitle("¹H–¹H · синие контуры положительные, красные отрицательные")
    plot_processing_details(x, y, before, corrected, name, levels, details)


def main():
    global plt
    report = Path(sys.argv[3])
    details = {}
    x, y, before, winner, name = process_raw_ser(Path(sys.argv[1]), auto_select=True, details=details)
    export_winner(Path(sys.argv[2]), winner, details["recipe"], report.with_name("result.json"))
    try:
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        plot_raw_ser(x, y, before, winner, name, details)
        with PdfPages(str(report.with_suffix(".tmp.pdf"))) as pdf:
            for number in plt.get_fignums():
                pdf.savefig(plt.figure(number))
        report.with_suffix(".tmp.pdf").replace(report)
    except Exception as exc:
        print("PDF пропущен:", exc)


if __name__ == "__main__":
    main()
'''

try:
    run_noesy()
except Exception as exc:
    MSG(u"NOESY: " + unicode(exc))
