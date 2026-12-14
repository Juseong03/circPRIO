from figure_style import *


def tables():
    h = rd("results/table1_verified.tsv").set_index("model")
    v = rd("results/means.tsv").set_index(["population", "model"])
    diff = (
        rd("results/contrasts.tsv")
        .query("population=='B' and metric=='MRR'")
        .set_index("comparator")
    )
    desc = {
        "circPRIO": ["Full circPRIO", "Yes", "Duplexes + summaries", "Yes"],
        "circPRIO (w/o J)": [
            "Without splice-site encoder",
            "No",
            "Duplexes + summaries",
            "Yes",
        ],
        "GJset": ["Without intron pairing", "Yes", "None", "Yes"],
        "circPRIO (w/o G)": [
            "Without gene architecture",
            "Yes",
            "Duplexes + summaries",
            "No",
        ],
        "Gset": ["Gene architecture only", "No", "None", "Yes"],
        "SUM-SET": ["Regional summaries only", "Yes", "Summaries", "Yes"],
        "circPRIO-point": [
            "Independent scoring (BCE)",
            "Yes",
            "Duplexes + summaries",
            "Yes",
        ],
        "head_B": [
            "Independent scoring + ranking",
            "Yes",
            "Duplexes + summaries",
            "Yes",
        ],
        "head_C": ["Joint scoring (BCE)", "Yes", "Duplexes + summaries", "Yes"],
    }
    names = (
        display
        | {k: x[0] for k, x in desc.items()}
        | {
            "R3": "3-kb pairing search",
            "R10": "10-kb pairing search",
            "R30": "30-kb pairing search",
            "NR-IPE": "Without repeat fractions (duplexes)",
            "NR-SUM": "Without repeat fractions (summaries)",
            "noOverlap": "Without duplex-overlap bias",
            "circPRIO (sites only)": "Splice-site sequences only",
            "CircCNNs-style baseline": "RCM + SpliceBERT",
            "min_intron": "Minimum flanking intron length",
            "RCM": "CircCNNs RCM",
            "random": "Random order",
        }
    )
    pd.DataFrame(
        [
            (m, names.get(m, m))
            for m in sorted(
                set(v.index.get_level_values(1)) | set(h.index) | set(names)
            )
        ],
        columns=["id", "display"],
    ).to_csv(P / "DISPLAY_NAMES.tsv", sep="\t", index=False)
    T1 = [[display.get(m, m)] + [f"{x:.3f}" for x in h.loc[m]] for m in order]
    T2 = []
    variants = [m for m in desc if m != "circPRIO"] + ["circPRIO"]
    for m in variants:
        a = desc[m]
        ci = "Reference"
        if m != "circPRIO":
            x = diff.loc[m]
            ci = f"{x.delta:+.4f} [{x.low:.4f}, {x.high:.4f}]"
        T2.append(a + [f"{v.loc[(q, m), 'MRR']:.3f}" for q in "AB"] + [ci])
    pd.DataFrame(T1, columns=["model"] + list(h)).to_csv(
        P / "results/Table1.tsv", index=False, sep="\t"
    )
    pd.DataFrame(
        T2, columns=["model", "sites", "pairing", "gene", "A", "B", "delta_B_CI"]
    ).to_csv(P / "results/Table2.tsv", index=False, sep="\t")


if __name__ == "__main__":
    tables()
