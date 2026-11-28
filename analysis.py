"""Analyse tab of the campaigns bench-pykokkos-cpp-openmp and bench-pykokkos-cpp-cuda: pykokkos against C++.

The runs of the campaign are pykokkos (canoP of main), one per case (key bench.case, written in the
ini but read by no code) and number of steps (simulation.nstepmax: 50 and 250 on CPU; on GPU 50 and a
count per case, so that the difference outweighs the noise of the outputs, see the README). The C++ version
(a778bf4a) is not in the campaign: its runs were made outside the studio, with the same ini converted
to its format (a copy of bench.py outside canoP), and only their metrics are kept,
in cpp_reference.json next to this file (not versioned by the campaign).

ms/step = (ALL(n2) - ALL(n1)) / (n2 - n1), ALL the time Kalypsso::ALL of canoP.log (the minimum when
there are several runs); Mcell/s = cells / time per step; ratio = Mcell/s pykokkos / Mcell/s C++.
The initial and final outputs are in both ALL and go away in the difference. The node of each run is
asked to Slurm (sacct): the runs of a case on different nodes compare less well (the same GPU model
can run twice slower on another node).
"""

import base64
import io
import json
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
# case: (dimension, max_refine, cells of a block per direction)
CASES = {"2d_l11_b4": (2, 11, 4), "2d_l11_b16": (2, 11, 16), "3d_l7_b4": (3, 7, 4), "3d_l7_b8": (3, 7, 8),
         "3d_l8_b8": (3, 8, 8)}
CPP_COLOR, PK_COLOR = "#2a78d6", "#eb6834"  # categorical slots 1 and 2 (validated palette)
_cache = {"all": {}, "node": {}, "plot": (None, None)}


def _label(case):
    dim, level, bx = CASES[case]
    p = "²" if dim == 2 else "³"
    return "%dD %d%s, blocs %d%s" % (dim, 2 ** level, p, bx, p)


def _all_s(path):
    """(Kalypsso::ALL, dimension) of a log (cached by modification time), or (None, None).

    The dimension is that of the executable that ran (mV_z in the volume integrals: 3D): a run
    submitted for canoP_3d runs canoP_2d if the campaign was submitted again in 2D before it started.
    """
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None, None
    hit = _cache["all"].get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    with open(path, encoding="utf-8", errors="replace") as fd:
        text = fd.read()
    m = re.findall(r"Kalypsso::ALL\s+time\s*:\s*([0-9.eE+-]+)", text)
    value = (float(m[-1]), 3 if re.search(r"\]\s+mV_z\s", text) else 2) if m else (None, None)
    _cache["all"][path] = (mtime, value)
    return value


def _node(run_dir):
    """Node of a run, from its Slurm job (sacct), or "?"."""
    try:
        with open(os.path.join(run_dir, "canoP_job.id"), encoding="utf-8") as fd:
            job_id = fd.read().strip()
    except OSError:
        return "?"
    if not job_id:
        return "?"
    if job_id not in _cache["node"]:
        try:
            out = subprocess.run(["sacct", "-n", "-X", "-P", "-j", job_id, "-o", "NodeList"], capture_output=True,
                                 text=True, timeout=15).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return "?"
        if not out or out == "None assigned":
            return "?"
        _cache["node"][job_id] = out.splitlines()[0].replace(".cluster", "")
    return _cache["node"][job_id]


def _backend():
    import signac

    proj = signac.get_project(HERE)
    launch = proj.doc.get("launch") or {}
    return launch.get("backend") or ("Cuda" if "cuda" in os.path.basename(HERE).lower() else "OpenMP"), proj


def _pykokkos(proj):
    """Per case: {steps: [(ALL, node)]} of the finished runs of this campaign."""
    cases = {}
    for job in proj.find_jobs():
        sp = job.sp()
        case = (sp.get("bench") or {}).get("case")
        steps = (sp.get("simulation") or {}).get("nstepmax")
        if case not in CASES or steps is None:
            continue
        value, dim = _all_s(os.path.join(job.path, "canoP.log"))
        if value is not None and dim == CASES[case][0]:  # runs of the wrong executable are left out
            cases.setdefault(case, {}).setdefault(int(steps), []).append((value, _node(job.path)))
    return cases


def _reference(backend):
    """C++ metrics of this backend: ({case: row}, nodes), from cpp_reference.json."""
    try:
        with open(os.path.join(HERE, "cpp_reference.json"), encoding="utf-8") as fd:
            ref = json.load(fd)
    except (OSError, ValueError):
        return {}, []
    nodes = [c["node"]["host"].replace(".cluster", "") for c in ref.get("contexts", {}).get(backend, [])]
    return {c["case"]: c for c in ref.get("cases", []) if c["backend"] == backend}, nodes


def _plot(lines, backend):
    """Bars of the Mcell/s of both versions per case, as a PNG data URL (cached on the values)."""
    key = json.dumps([(l["case"], l["pk_mcells"], l["cpp_mcells"]) for l in lines])
    if _cache["plot"][0] == key:
        return _cache["plot"][1]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = [l for l in lines if l["pk_mcells"] or l["cpp_mcells"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=100)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    width = 0.36
    for i, l in enumerate(shown):
        for dx, value, color in ((-width / 2, l["cpp_mcells"], CPP_COLOR), (width / 2, l["pk_mcells"], PK_COLOR)):
            if value:  # 2 px of surface between the two bars of a case
                ax.bar(i + dx, value, width, color=color, edgecolor="#fcfcfb", linewidth=2)
        if l["ratio"]:
            top = max(l["pk_mcells"] or 0, l["cpp_mcells"] or 0)
            ax.annotate("×%s" % l["ratio"], (i, top), textcoords="offset points", xytext=(0, 4), ha="center",
                        fontsize=8, color="#0b0b0b")
    ax.set_ylim(0, 1.15 * max(max(l["pk_mcells"] or 0, l["cpp_mcells"] or 0) for l in shown))
    ax.set_xticks(range(len(shown)))
    ax.set_xticklabels([_label(l["case"]).replace(", ", "\n") for l in shown], fontsize=8, color="#52514e")
    ax.set_ylabel("Mcell/s", color="#52514e")
    ax.tick_params(axis="y", colors="#52514e", labelsize=8)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#e1e0d9")
    ax.set_title("%s : Mcell/s par pas, C++ et pykokkos (×pykokkos/C++)" % backend, fontsize=9, color="#0b0b0b")
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=CPP_COLOR, label="C++ (a778bf4a)"), Patch(color=PK_COLOR, label="pykokkos (main)")],
              fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    _cache["plot"] = (key, url)
    return url


def analyse(points, x, y):
    """Table and bars of the comparison; the graph of the tab (x, y) is not used."""
    backend, proj = _backend()
    pk = _pykokkos(proj)
    ref, ref_nodes = _reference(backend)
    lines = []
    for case, (dim, level, bx) in CASES.items():
        cells = (2 ** level) ** dim
        line = {"case": case, "label": _label(case), "steps": "", "pk_ms": "", "pk_mcells": None, "cpp_ms": "",
                "cpp_mcells": None, "ratio": "", "pk_nodes": "", "warning": ""}
        runs = pk.get(case, {})
        if len(runs) >= 2:
            n1, n2 = min(runs), max(runs)
            a1, a2 = min(v for v, _ in runs[n1]), min(v for v, _ in runs[n2])
            step = (a2 - a1) / (n2 - n1)
            line["steps"] = "%d-%d" % (n1, n2)
            nodes = sorted({nd for n in (n1, n2) for _, nd in runs[n]})
            line["pk_nodes"] = ", ".join(nodes)
            if step > 0:
                line["pk_ms"], line["pk_mcells"] = "%.2f" % (1e3 * step), round(cells / step / 1e6, 1)
            if len(nodes) > 1:
                line["warning"] = "runs pykokkos sur plusieurs nœuds"
            elif ref_nodes and nodes[0] not in ref_nodes:
                line["warning"] = "pas le nœud du C++"
        elif runs:
            line["pk_nodes"] = "en attente du 2e run"
        r = ref.get(case)
        if r and r.get("mcell_s"):
            line["cpp_ms"], line["cpp_mcells"] = "%.2f" % r["ms_per_step"], round(r["mcell_s"], 1)
            if line["steps"] and r.get("steps") != line["steps"]:
                line["warning"] = "pas du C++ : %s" % r.get("steps")
        if line["pk_mcells"] and line["cpp_mcells"]:
            line["ratio"] = "%.2f" % (line["pk_mcells"] / line["cpp_mcells"])
        lines.append(line)
    result = {"backend": backend, "lines": lines, "cpp_nodes": ", ".join(ref_nodes) or "pas de référence C++",
              "plot": None}
    if any(l["pk_mcells"] or l["cpp_mcells"] for l in lines):
        result["plot"] = _plot(lines, backend)
    return result


def draw(ax, points, result, x, y):
    """Nothing on the graph of the tab: the comparison is in the panel."""


def panel(app):
    """Bars and table of the comparison in state.an_result."""
    v3, html = app.v3, app.html
    html.Div("Pas encore de résultat.", v_if="!an_result || !an_result.lines",
             classes="text-caption text-medium-emphasis pa-2")
    with html.Div(v_if="an_result && an_result.lines"):
        html.Div("{{ an_result.backend }} : pykokkos (cette campagne) contre C++ a778bf4a (hors studio, nœud "
                 "{{ an_result.cpp_nodes }})", classes="text-subtitle-2 mb-1")
        html.Img(v_if="an_result.plot", src=("an_result.plot",), style="max-width: 100%;")
        with v3.VTable(density="compact"):
            with html.Thead():
                with html.Tr():
                    for title in ("cas", "pas", "C++ ms/pas", "C++ Mcell/s", "pykokkos ms/pas", "pykokkos Mcell/s",
                                  "pykokkos / C++", "nœuds pykokkos", ""):
                        html.Th(title)
            with html.Tbody():
                with html.Tr(v_for="l in an_result.lines", key="l.case"):
                    for k in ("label", "steps", "cpp_ms", "cpp_mcells", "pk_ms", "pk_mcells", "ratio", "pk_nodes"):
                        html.Td("{{ l.%s }}" % k, classes="mono")
                    html.Td("{{ l.warning }}", classes="text-warning")
        html.Div("ms/pas = (ALL(n2) − ALL(n1)) / (n2 − n1), n1-n2 la colonne pas ; Mcell/s = cellules / temps par "
                 "pas. Mêmes ini pour les deux versions (converti au format C++ pour a778bf4a).",
                 classes="text-caption text-medium-emphasis mt-1")
