"""Parse a two-job ORCA output (neutral singlet, anion doublet at same geometry)."""
import re, sys, json
HA2EV = 27.211386245988
def parse(path):
    txt = open(path, errors="replace").read()
    res = dict(ok=False)
    en = [float(x) for x in re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", txt)]
    res["n_energies"] = len(en)
    res["term_normal"] = txt.count("ORCA TERMINATED NORMALLY")
    times = re.findall(r"TOTAL RUN TIME: (\d+) days (\d+) hours (\d+) minutes (\d+) seconds", txt)
    res["wall_s"] = [int(d) * 86400 + int(h) * 3600 + int(m) * 60 + int(s) for d, h, m, s in times]
    # orbital energies of the FIRST job (neutral closed shell)
    i0 = txt.find("ORBITAL ENERGIES")
    if i0 >= 0:
        seg = txt[i0:i0 + 400000]
        occ, ev = [], []
        for line in seg.splitlines()[4:]:
            m = re.match(r"\s*(\d+)\s+(\d\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", line)
            if not m:
                if occ and line.strip() == "": break
                continue
            occ.append(float(m.group(2))); ev.append(float(m.group(4)))
        if occ and 0.0 in occ:
            nocc = max(k for k, o in enumerate(occ) if o > 0.5)
            res["homo_ev"], res["lumo_ev"] = ev[nocc], ev[nocc + 1]
            res["gap_ev"] = ev[nocc + 1] - ev[nocc]
    if len(en) >= 2:
        res["E_neutral_eh"], res["E_anion_eh"] = en[0], en[1]
        res["ea_ev"] = (en[0] - en[1]) * HA2EV      # vertical electron affinity, positive = anion more stable
    m = re.search(r"Number of basis functions\s*\.\.\.\s*(\d+)", txt); res["nbf"] = int(m.group(1)) if m else None
    # ORCA sometimes reports a converged anion at a wrong (far too high) energy (5 of 5,089 jobs in the 10-23 campaign: EA of -4,300..+350 eV);
    # a vertical EA outside [-4, 4] eV is not physical for these molecules -> not ok
    res["ea_implausible"] = ("ea_ev" in res) and abs(res["ea_ev"]) > 4.0
    res["ok"] = ("gap_ev" in res) and ("ea_ev" in res) and res["term_normal"] >= 1 and len(en) >= 2 and not res["ea_implausible"]
    return res
if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, json.dumps(parse(p)))
