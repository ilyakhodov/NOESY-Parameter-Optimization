"""Two-dimensional NOESY processing based on Processing_2D_NMR_NOESY.mlx.

Usage: python processing_2d_noesy_auto.py NOESY.mat
For Bruker: python processing_2d_noesy_auto.py path/to/pdata/1
Dependencies: numpy, scipy, matplotlib. Input: a MAT file readable by scipy.io.loadmat.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.optimize import least_squares
from scipy.signal import find_peaks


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


def fit_phase(real, quadrature, axis, sigma, dim):
    """Fits small PH0/PH1 corrections; every third suitable peak is reserved for validation."""
    diag = np.abs(real.diagonal())
    peaks, _ = find_peaks(diag, height=max(25*sigma, 0.001*diag.max()), distance=16)
    samples = []
    for k in peaks:
        if k < 8 or k + 8 >= len(axis):
            continue
        region = slice(k-8, k+9)
        index = (k, region) if dim == "F2" else (region, k)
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


def refine_diagonal(basis, x, sigma):
    """Global linear phase for the entire map, estimated from two cross-sections of each peak."""
    base = basis[0]
    diag = np.abs(np.diag(base))
    peaks, _ = find_peaks(diag, height=max(25*sigma, .001*diag.max()), distance=16)
    peaks = peaks[(peaks >= 8) & (peaks < len(x)-8)]
    if len(peaks) < 6:
        return np.zeros(4), len(x)//2
    train = np.arange(len(peaks)) % 3 != 1
    pivot = np.mean(peaks[train])
    offset = np.arange(-8, 9)
    k = peaks[:, None]
    rows = np.stack(np.broadcast_arrays(k, k+offset), axis=1)
    cols = rows[:, ::-1, :]
    samples = np.stack([s[rows, cols] for s in basis])
    # Normalize by the original peak maximum and its sign; give each peak equal weight.
    samples /= base[peaks, peaks][None, :, None, None]
    def residual(params):
        p2, slope2, p1, slope1 = params
        t = np.deg2rad(p2 + slope2*(cols-pivot)/len(x))
        u = np.deg2rad(p1 + slope1*(rows-pivot)/len(x))
        a, b, c, d = samples
        real = (a*np.cos(t)+b*np.sin(t))*np.cos(u) + (c*np.cos(t)+d*np.sin(t))*np.sin(u)
        return np.minimum(real, 0)

    zero = np.zeros(4)
    sol = least_squares(lambda p: residual(p)[train].ravel(), zero,
                        bounds=([-12, -35, -12, -35], [12, 35, 12, 35]),
                        loss="soft_l1", f_scale=.02)
    old = residual(zero)
    new = residual(sol.x)
    def score(r, which):
        return np.sqrt(np.mean(r[which]**2))
    valid = ~train
    print(f"Диагональ: {train.sum()} пиков для подбора и {valid.sum()} для проверки; "
          f"RMS противоположного знака на проверке "
          f"{100*score(old, valid):.2f}% → {100*score(new, valid):.2f}%.")
    if score(new, valid) >= score(old, valid) or score(new, train) >= score(old, train):
        print("Дополнительная коррекция отклонена.")
        return zero, pivot
    print("Дополнительные PH0/PH1 по F2 и F1 (градусы):", np.round(sol.x, 2),
          f"при опорной точке {np.interp(pivot, np.arange(len(x)), x):.3f} ppm.")
    return sol.x, pivot


def process_raw_ser(path, diagnostics=False, compare_lb=False, auto_select=False, details=None):
    """Phase-sensitive reconstruction for the ibuprofen_cdcl3/6 dataset (States-TPPI)."""
    directory = path.parent / "pdata" / "1"
    if not directory.is_dir():
        directory = path.parent  # Also supports files collected in a single directory.
    params = []
    for name in ("procs", "proc2s"):
        lines = (directory / name).read_text(encoding="latin-1").splitlines()
        params.append(dict(line[3:].split("=", 1) for line in lines
                           if line.startswith("##$") and "=" in line))
    direct, indirect = params
    rows, words = int(indirect["TDeff"]), int(direct["TDeff"])
    if ((rows, words) != (512, 2048) or int(indirect["MC2"]) != 4
            or path.stat().st_size != rows * words * 4):
        raise ValueError("Режим ser рассчитан на приложенный эксперимент 6 (512 × 2048, MC2=4)")
    raw = np.fromfile(path, dtype="<i4").reshape(rows, words)
    traces = raw[:, ::2] + 1j * raw[:, 1::2]
    traces = remove_receiver_delay(traces, path, details)
    n2, n1 = int(direct["SI"]), int(indirect["SI"])
    def phase(par, n, sign):
        degrees = float(par["PHC0"]) + float(par["PHC1"]) * np.arange(n) / n
        return np.exp(sign * 1j * np.deg2rad(degrees))

    def transform(processed, adjust2=0, adjust1=0, lb_f1=0, cosine=True, phased=True):
        signal = traces
        if processed and cosine:
            window2 = np.cos(np.linspace(0, np.pi / 2, traces.shape[1])) ** 2
            signal = traces * window2
        # The F2 transform sign corresponds to a descending ppm axis.
        f2 = np.fft.fftshift(np.fft.ifft(signal, n=n2, axis=1), axes=1) * n2
        if processed and phased:
            f2 *= phase(direct, n2, -1) * np.exp(-1j * np.deg2rad(adjust2))
        pairs = f2.real[::2] - 1j * f2.real[1::2]
        if processed:
            window1 = np.ones(rows // 2)
            if cosine:
                window1 = np.cos(np.linspace(0, np.pi / 2, rows // 2)) ** 2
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
    delta2 = fit_phase(initial, transform(True, 90), axes[0], sigma, "F2")
    updated = transform(True, delta2)
    delta1 = fit_phase(updated, transform(True, delta2, 90), axes[1], sigma, "F1")
    previous = transform(True, delta2, delta1)
    basis = (previous, transform(True, delta2+90, delta1),
             transform(True, delta2, delta1+90), transform(True, delta2+90, delta1+90))
    (p2, slope2, p1, slope1), pivot = refine_diagonal(basis, axes[0], sigma)
    final2 = delta2 + p2 + slope2*(np.arange(n2)-pivot)/n2
    final1 = delta1 + p1 + slope1*(np.arange(n1)-pivot)/n1
    final = transform(True, final2, final1)
    if auto_select:
        phases = [("TopSpin", 0, 0), ("подбор по линиям", delta2, delta1),
                  ("уточнённая фаза", final2, final1)]
        if details is not None:
            details["stages"] = [("Аподизация cos²", transform(True, phased=False)),
                                 ("Фаза TopSpin", initial), ("Фаза по сечениям", previous),
                                 ("Уточнение по диагонали", final)]
            details["2Hz"] = correct_baseline(transform(True, final2, final1, lb_f1=2))
            details["trials"] = []
        best, name = select_processing(transform, phases, *axes, final, details=details)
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
    background = ((y > 8.5) & (y < 10)) | ((y > 13) & (y < 14))
    return rows - np.median(rows[background], axis=0)


def measure_candidate(data, diagonal, sites):
    """Metrics are calculated before applying visibility thresholds."""
    lobes, widths, centers = [], [], []
    for i, j in diagonal:
        centers.append(data[i, j])
        for line in (data[i, j-8:j+9], data[i-8:i+9, j]):
            if line[8] == 0:
                raise ValueError("Нулевая интенсивность опорной диагонали")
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


def select_processing(transform, phase_options, x, y, reference, details=None):
    """Selection for experiment 6. Tolerances define a compromise for a survey spectrum."""
    diagonal = [(np.abs(y-p).argmin(), np.abs(x-p).argmin())
                for p in (.932, 1.534, 2.482, 3.745, 7.133)]
    sites = [(np.abs(y-py).argmin(), np.abs(x-px).argmin())
             for px, py in ((.932, 3.731), (1.879, 7.133), (3.616, 3.875))]
    control = correct_baseline(reference)
    ref_lobes, ref_widths, ref_centers, ref_volumes, ref_noise = measure_candidate(control, diagonal, sites)
    if any(not np.all(np.isfinite(v)) or np.any(v == 0)
           for v in (ref_widths, ref_centers, ref_volumes, ref_noise)):
        print("Ненадёжные контрольные метрики: сохранён контроль 0 Гц.")
        return control, "Контроль 0 Гц"
    best = control
    best_name = "уточнённая фаза, cos², 0 Гц, медиана"
    best_score = float(np.sqrt(np.mean(ref_lobes**2)))
    best_stats = (0., 0., 1.)
    tried = passed = 0
    rejected = dict(интеграл=0, ширина=0, шум=0, знак=0)
    for phase_name, f2, f1 in phase_options:
        for cosine in (True, False):
            for lb in (0, 1, 2, 3, 4, 8, 12):
                data = transform(True, f2, f1, lb_f1=lb, cosine=cosine)
                for bg, candidate in (("без коррекции фона", data), ("медиана", correct_baseline(data)),
                                      ("профиль F1", profile_baseline(data, y))):
                    tried += 1
                    lobes, widths, centers, volumes, noise = measure_candidate(candidate, diagonal, sites)
                    integral_change = np.max(abs(volumes/ref_volumes - 1))
                    widening = np.max(widths/ref_widths - 1)
                    noise_ratio = np.max(noise/ref_noise)
                    checks = dict(интеграл=integral_change <= .07, ширина=widening <= .05,
                                  шум=noise_ratio <= 1.10,
                                  знак=np.all(centers*ref_centers > 0) and np.all(volumes*ref_volumes > 0))
                    if details is not None:
                        window = "cos²" if cosine else "прямоуг."
                        label = f"{phase_name} · {window} · {bg}"
                        details["trials"].append((label, lb, tuple(checks.values())))
                    if phase_name == "уточнённая фаза" and cosine and lb == 2 and bg == "медиана":
                        print(f"Проверка 2 Гц: |Δ интеграла| до {100*integral_change:.2f}%, "
                              f"уширение до {100*widening:.2f}%, отношение локального шума до {noise_ratio:.3f}.")
                    if not all(checks.values()):
                        for criterion, ok in checks.items():
                            rejected[criterion] += int(not ok)
                        continue
                    passed += 1
                    score = float(np.sqrt(np.mean(lobes**2)))
                    if score < best_score - 1e-12:
                        best_score, best = score, candidate
                        window = "cos²" if cosine else "прямоугольное окно"
                        best_name = f"{phase_name}, {window}, {lb} Гц, {bg}"
                        best_stats = integral_change, widening, noise_ratio
    print("Отсев по критериям (причины могут совпадать):", rejected)
    print(f"Допуски прошли {passed} из {tried}. Выбор: {best_name}.")
    print(f"RMS максимальных лепестков F1/F2: {100*np.sqrt(np.mean(ref_lobes**2)):.2f}% → "
          f"{100*best_score:.2f}%. Макс. изменение интеграла {100*best_stats[0]:.2f}%, "
          f"макс. уширение {100*best_stats[1]:.2f}%, наибольшее отношение шума {best_stats[2]:.3f}.")
    return best, best_name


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
    region_x, region_y = (x >= .3) & (x <= 8), (y >= .3) & (y <= 8)
    for ax, (title, data) in zip(panels.flat, [("Только Фурье", before), *stages, ("После выбора", chosen)]):
        z = data[np.ix_(region_y, region_x)]
        for signed, color in ((levels, "#165993"), (-levels[::-1], "#b33930")):
            valid = signed[(signed > z.min()) & (signed < z.max())]
            if valid.size:
                ax.contour(x[region_x], y[region_y], z, levels=valid, colors=color, linewidths=.6,
                           linestyles="solid")
        ax.set(xlim=(8,.3), ylim=(8,.3), aspect="equal", title=title)
    fig.supxlabel("F2, ppm")
    fig.supylabel("F1, ppm")
    fig.suptitle("Этапы контрольной обработки · общие уровни old2, без маски")
    fig, panels = plt.subplots(2, 3, figsize=(13, 6.8), layout="constrained")
    broad = details["2Hz"]
    reference = correct_baseline(stages[-1][1])
    for col, ppm in enumerate((.932, 2.482, 7.133)):
        i, j = np.abs(y-ppm).argmin(), np.abs(x-ppm).argmin()
        for ax, axis, index, dim in ((panels[0,col], x, (i, slice(None)), "F2"),
                                     (panels[1,col], y, (slice(None), j), "F1")):
            mask = abs(axis-ppm) < .12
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
    for col, (px, py) in enumerate(((.932, 3.731), (1.879, 7.133), (3.616, 3.875))):
        i, j = np.abs(y-py).argmin(), np.abs(x-px).argmin()
        for ax, axis, index, center, dim in ((panels[0,col], x, (i,slice(None)), px, "F2"),
                                              (panels[1,col], y, (slice(None),j), py, "F1")):
            mask = abs(axis-center) < .12
            for data, label, style in ((baseline_input, "Без коррекции", ":"),
                                       (profile, "Профиль F1", "--"), (reference, "Медиана", "-")):
                ax.plot(axis[mask], data[index][mask]/1e6, style, label=label)
            ax.set(xlim=(axis[mask][0],axis[mask][-1]), xlabel=f"{dim}, ppm",
                   title=f"F2 {px:.3f} / F1 {py:.3f}")
            ax.axhline(0, color="0.55", lw=.65)
    panels[0,0].legend(fontsize=8)
    fig.supylabel("Интенсивность, млн усл. ед.")
    fig.suptitle("Слабые сигналы · влияние коррекции фона при одинаковой фазе и 0 Гц")

    rows = details["trials"]
    if not rows:
        return
    from matplotlib.colors import ListedColormap
    # Rows represent phase, window and baseline combinations; columns represent LB values.
    labels = list(dict.fromkeys(row[0] for row in rows))
    lbs = sorted({row[1] for row in rows})
    table = np.zeros((len(labels), len(lbs)), dtype=int)
    fig, ax = plt.subplots(figsize=(12, 8), layout="constrained")
    for label, lb, checks in rows:
        i, j = labels.index(label), lbs.index(lb)
        failed = "".join(code for code, ok in zip("ИШФЗ", checks) if not ok)
        table[i,j] = len(failed)
        ax.text(j, i, failed or "✓", ha="center", va="center", fontsize=9)
    ax.imshow(table, cmap=ListedColormap(["#82c9aa","#f2eedc","#f4dcc3","#ebc5b8","#e0ada5"]),
              vmin=-.5, vmax=4.5, aspect="auto")
    ax.set_xticks(range(len(lbs)), labels=lbs)
    ax.set_yticks(range(len(labels)), labels=labels, fontsize=9)
    ax.set_xlabel("Дополнительное уширение F1, Гц")
    ax.set_title("Выбор: " + name + "\n✓ прошёл   И интеграл   Ш ширина   Ф фон   З знак", fontsize=12)
    fig.suptitle(f"Проверка всех {len(rows)} комбинаций · буквы показывают причины отсева")


def plot_raw_ser(path):
    details = {}
    x, y, before, corrected, name = process_raw_ser(path, auto_select=True, details=details)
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
    return fig


def compare_f1_profiles(path):
    """Comparison over fixed regions of the ibuprofen_cdcl3/6 experiment."""
    x, y, before, data = process_raw_ser(path)
    median = correct_baseline(data)
    profile = profile_baseline(data, y)
    delta = profile - median
    levels = contour_levels(before, median)
    maps, axes = plt.subplots(1, 3, figsize=(15, 5.3), sharex=True, sharey=True,
                              layout="constrained")
    for ax, spectrum, title in zip(axes, (median, profile, delta),
                                   ("A · медиана строк и столбцов", "B · профиль по фоновым окнам",
                                    "Разность B − A")):
        for sign, color in [(1, "#185d95"), (-1, "#b63832")]:
            used = np.sort(sign * levels)
            used = used[(used > spectrum.min()) & (used < spectrum.max())]
            if used.size:
                ax.contour(x, y, spectrum, levels=used, colors=color, linewidths=.45,
                           linestyles="solid")
        ax.set(xlim=(8, .3), ylim=(8, .3), aspect="equal", xlabel="F2, ppm", title=title)
    axes[0].set_ylabel("F1, ppm")
    maps.suptitle("Одинаковые абсолютные уровни · синий (+), красный (−)")
    sites = [(0.932, 3.731), (1.879, 7.133), (3.616, 3.875)]
    detail, axs = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    print("F2/F1 ppm   шум A/B   интеграл A/B (усл. ед. × ppm²)   Δинт.   r(F2/F1)")
    for col, (px, py) in enumerate(sites):
        j, i = np.abs(x-px).argmin(), np.abs(y-py).argmin()
        ring = np.ones((19, 19), dtype=bool)
        ring[5:14, 5:14] = False
        noise, volume = [], []
        for spectrum in (median, profile):
            border = spectrum[i-9:i+10, j-9:j+10][ring]
            noise.append(1.4826*np.median(np.abs(border - np.median(border))))
            box = spectrum[i-3:i+4, j-2:j+3]
            volume.append(box.sum() * abs((x[1]-x[0])*(y[1]-y[0])))
        correlations = []
        for row, (coord, selection, dim) in enumerate([
                (x[j-8:j+9], (i, slice(j-8, j+9)), "F2"),
                (y[i-8:i+9], (slice(i-8, i+9), j), "F1")]):
            ax = axs[row, col]
            correlations.append(np.corrcoef(median[selection], profile[selection])[0, 1])
            for spec, label, style in [(median, "A", "-"), (profile, "B", "--"),
                                       (delta, "B − A", ":")]:
                ax.plot(coord, spec[selection], style, label=label)
            ax.set(xlim=(coord[0], coord[-1]), xlabel=f"{dim}, ppm",
                   title=f"F2 {px:.3f} / F1 {py:.3f}")
            ax.axhline(0, color="gray", lw=.5)
        print(f"{px:.3f}/{py:.3f}   {noise[0]:.3g}/{noise[1]:.3g}   "
              f"{volume[0]:+.3g}/{volume[1]:+.3g}   "
              f"{100*(volume[1]/volume[0]-1):+.1f}%   "
              f"{correlations[0]:.4f}/{correlations[1]:.4f}")
    axs[0, 0].legend()
    detail.suptitle("Сечения в одинаковых точках · амплитуды без нормировки")
    return maps, detail


def plot_diagonal(path):
    x, y, previous, final = process_raw_ser(path, diagnostics=True)
    sites = (0.932, 2.482, 7.133)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for col, center in enumerate(sites):
        i, j = np.abs(y-center).argmin(), np.abs(x-center).argmin()
        for row, (axis, index, dim) in enumerate(((x, (i, slice(None)), "F2"),
                                                  (y, (slice(None), j), "F1"))):
            ax = axes[row, col]
            mask = np.abs(axis-center) < 0.12
            scale = abs(previous[i, j]) / 100
            for matrix, style, label in ((previous, "--", "Прежняя фаза"),
                                         (final, "-", "Уточнённая фаза")):
                ax.plot(axis[mask], matrix[index][mask]/scale, style, label=label)
            ax.set(xlim=(center+.12, center-.12), ylim=(-5, 4),
                   xlabel=f"{dim}, ppm", title=f"{center:.3f} ppm")
            ax.axhline(0, color="0.55", linewidth=.6)
    axes[0,0].legend(fontsize=8)
    for ax in axes[:,0]:
        ax.set_ylabel("% от |вершины|")
    fig.suptitle("Диагональные пики · увеличение области около базовой линии")
    return fig


def compare_f1_broadening(path):
    """Two reconstructions with a common phase and absolute old2 contour levels."""
    x, y, before, control, broadened = process_raw_ser(path, compare_lb=True)
    control = correct_baseline(control)
    broadened = correct_baseline(broadened)
    levels = contour_levels(before, control)
    maps, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True,
                              layout="constrained")
    for ax, data, title in zip(axes, (control, broadened), ("Контроль · 0 Гц", "Уширение F1 · 2 Гц")):
        for signed, color in ((levels, "#165993"), (-levels[::-1], "#b33930")):
            used = signed[(signed > data.min()) & (signed < data.max())]
            if used.size:
                ax.contour(x, y, data, levels=used, colors=color, linewidths=.65, linestyles="solid")
        ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), aspect="equal", xlabel="F2, ppm", title=title)
    axes[0].set_ylabel("F1, ppm")
    maps.suptitle("Общая шкала old2 · синий (+), красный (−)")
    slices, panels = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, ppm in zip(panels, (.932, 2.482, 7.133)):
        i, j = np.abs(y-ppm).argmin(), np.abs(x-ppm).argmin()
        region = slice(i-8, i+9)
        for data, label, style in ((control, "0 Гц", "--"), (broadened, "2 Гц", "-")):
            line = data[region, j]
            ax.plot(y[region], 100*line/abs(control[i, j]), style, label=label)
            lobe = max(0., -np.min(line/data[i, j]))
            print(f"{ppm:.3f} ppm, {label}: лепесток F1 {100*lobe:.2f}% от вершины.")
        ax.axhline(0, color="0.6", lw=.6)
        ax.set(xlim=(y[i-8], y[i+8]), ylim=(-5, 4), xlabel="F1, ppm", title=f"{ppm:.3f} ppm")
    panels[0].set_ylabel("% от |вершины контроля|")
    panels[0].legend()
    slices.suptitle("Диагональные сечения · увеличение около базовой линии")
    return maps, slices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mat_file", nargs="?", default="NOESY.mat")
    parser.add_argument("--compare-f1", action="store_true", help="Сравнить фоновые коррекции на ser эксперимента 6")
    parser.add_argument("--diagonal", action="store_true", help="Показать сечения диагональных пиков до и после уточнения фазы")
    parser.add_argument("--compare-lb", action="store_true", help="Сравнить уширение F1 0 и 2 Гц для ser")
    args = parser.parse_args()
    path = Path(args.mat_file)
    if path.name == "ser":
        try:
            if args.compare_lb:
                compare_f1_broadening(path)
            elif args.diagonal:
                plot_diagonal(path)
            elif args.compare_f1:
                compare_f1_profiles(path)
            else:
                plot_raw_ser(path)
        except (OSError, KeyError, ValueError) as exc:
            parser.error(f"Ошибка чтения ser: {exc}")
        plt.show()
        return
    if path.is_dir() or path.name in {"2rr", "2ri", "2ir", "2ii"}:
        directory = path if path.is_dir() else path.parent
        try:
            x, y, real = read_processed_bruker(directory)
        except (OSError, KeyError, ValueError, ZeroDivisionError) as exc:
            parser.error(f"Ошибка чтения Bruker: {exc}")
        plot_bruker(directory, x, y, real)
        plt.show()
        return
    names = ("fid", "XAxis", "YAxis")
    data = loadmat(args.mat_file, variable_names=names)
    missing = [name for name in names if name not in data]
    if missing:
        parser.error("В MAT-файле отсутствуют переменные: " + ", ".join(missing))

    fid = data["fid"]
    x, y = data["XAxis"].squeeze(), data["YAxis"].squeeze()
    if fid.ndim != 2 or min(fid.shape) < 2:
        parser.error("fid должна быть двумерной матрицей размером не менее 2 × 2")
    vectors = x.ndim == y.ndim == 1 and fid.shape == (y.size, x.size)
    grids = x.shape == y.shape == fid.shape
    if not (vectors or grids):
        parser.error("XAxis соответствует столбцам fid, YAxis — строкам. "
                     "Также допустимы координатные сетки того же размера, что и fid.")

    raw = np.fft.fft2(fid)
    corrected = phase_correction(raw, 100, 0, "rows")
    corrected = phase_correction(corrected, -80, 0, "columns")
    plot_spectrum(x, y, raw, "NOESY — исходный спектр")
    plot_spectrum(x, y, corrected, "NOESY — после фазовой коррекции")
    plt.show()


if __name__ == "__main__":
    main()
